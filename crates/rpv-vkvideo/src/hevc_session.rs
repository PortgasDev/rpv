//! HEVC native parameter and picture chains, borrowing the common owned video session.
use crate::{
    CodecCaps, DeviceContext, hevc_validate, session::MAX_BITSTREAM, validate::Limits,
    video_session::VideoSession, vk_error,
};
use ash::{vk, vk::TaggedStructure};
use rpv_core::{Codec, ColorInfo, Error, Result};
use rpv_hevc::{Params, Picture};
use std::sync::Arc;
pub(crate) fn extent(p: &Params) -> vk::Extent2D {
    vk::Extent2D {
        width: p.sps.coded_width,
        height: p.sps.coded_height,
    }
}
pub(crate) fn capabilities(ctx: &DeviceContext, p: &Params) -> Result<CodecCaps> {
    hevc_validate::parameters(p)?;
    let c = ctx
        .requirements
        .codecs
        .iter()
        .find(|c| {
            c.codec == Codec::Hevc
                && c.profile == p.sps.profile.general_profile_idc
                && c.bit_depth == p.sps.depth
                && match c.output {
                    crate::OutputMode::Coincide => ctx.requirements.unified_layouts && c.coincide,
                    crate::OutputMode::Distinct => c.distinct,
                }
        })
        .cloned()
        .ok_or_else(|| Error::Unsupported("HEVC profile or bit depth unavailable".into()))?;
    crate::validate::level(p.sps.profile.general_level_idc, c.max_level)?;
    let e = extent(p);
    let dpb = p.sps.dpb.max_dec_pic_buffering_minus1[p.sps.max_sub_layers as usize] as u32 + 1;
    if e.width < c.min_extent.width
        || e.height < c.min_extent.height
        || e.width > c.max_extent.width
        || e.height > c.max_extent.height
        || dpb > c.max_dpb_slots
    {
        return Err(Error::Unsupported(
            "HEVC dimensions or DPB exceed device capabilities".into(),
        ));
    }
    Ok(c)
}
type Reference = (u8, vk::native::StdVideoDecodeH265ReferenceInfo);
/// AMD VCN 2 forgets every picture a decode does not list, so pictures only later ones use are
/// listed too. They are optional: one with no image (after a seek or damage) is left out.
fn with_kept(p: &Picture, limit: usize, has_image: impl Fn(usize) -> bool) -> Vec<Reference> {
    let mut listed = p.references.clone();
    for kept in &p.kept {
        if listed.len() < limit
            && has_image(kept.0 as usize)
            && !listed.iter().any(|r| r.0 == kept.0)
        {
            listed.push(*kept);
        }
    }
    listed
}
pub(crate) struct Session {
    gpu: VideoSession,
    pub params: Params,
}
impl std::ops::Deref for Session {
    type Target = VideoSession;
    fn deref(&self) -> &Self::Target {
        &self.gpu
    }
}
impl std::ops::DerefMut for Session {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.gpu
    }
}
pub(crate) fn pool_layers(p: &Params) -> u32 {
    let dpb = p.sps.dpb.max_dec_pic_buffering_minus1[p.sps.max_sub_layers as usize] as u32 + 1;
    crate::video_session::dpb_pool_layers(Codec::Hevc, Some(dpb))
}
impl Session {
    pub fn new(ctx: &Arc<DeviceContext>, params: Params) -> Result<Self> {
        let caps = capabilities(ctx, &params)?;
        let gpu = VideoSession::new(ctx, caps, extent(&params), pool_layers(&params))?;
        let mut s = Self { gpu, params };
        s.set_params(s.params.clone())?;
        Ok(s)
    }
    pub fn set_params(&mut self, params: Params) -> Result<bool> {
        let caps = capabilities(&self.ctx, &params)?;
        if extent(&params) != extent(&self.params)
            || caps.profile != self.caps.profile
            || caps.bit_depth != self.caps.bit_depth
            || pool_layers(&params) > self.pool_layers()
        {
            self.gpu.wait()?;
            self.reset();
            *self = Self::new(&self.ctx, params)?;
            return Ok(true);
        }
        self.gpu.wait()?;
        let handle = params
            .with_std(|vps, sps, pps| {
                let (a, b, c) = ([*vps], [*sps], [*pps]);
                let add = vk::VideoDecodeH265SessionParametersAddInfoKHR::default()
                    .std_vp_ss(&a)
                    .std_sp_ss(&b)
                    .std_pp_ss(&c);
                let mut codec = vk::VideoDecodeH265SessionParametersCreateInfoKHR::default()
                    .max_std_vps_count(1)
                    .max_std_sps_count(1)
                    .max_std_pps_count(1)
                    .parameters_add_info(&add);
                unsafe {
                    self.api.create_video_session_parameters(
                        &vk::VideoSessionParametersCreateInfoKHR::default()
                            .video_session(self.handle)
                            .push(&mut codec),
                        None,
                    )
                }
            })
            .map_err(vk_error)?;
        self.gpu.replace_parameters(handle);
        self.params = params;
        Ok(false)
    }
    pub fn picture(&mut self, p: &Picture, validated: bool) -> Result<bool> {
        const MAX_REFS: usize = 16;
        if !validated {
            let mut live = [false; 64];
            let live_len = self.slots.len().min(live.len());
            for (dst, src) in live[..live_len].iter_mut().zip(&self.slots) {
                *dst = src.is_some();
            }
            hevc_validate::picture(
                p,
                &Limits {
                    bytes: MAX_BITSTREAM,
                    slots: self.caps.max_dpb_slots,
                    refs: self.caps.max_active_refs,
                },
                &live[..live_len],
                &self.params,
            )?;
        }
        if p.references.len() > MAX_REFS {
            return Err(Error::Invalid(
                "HEVC reference count exceeds session limit".into(),
            ));
        }
        let distinct = self.gpu.is_distinct();
        let listed = if distinct {
            let limit = MAX_REFS.min(self.caps.max_active_refs as usize);
            with_kept(p, limit, |slot| self.gpu.reference_image(slot).is_some())
        } else {
            p.references.clone()
        };
        let n = listed.len();
        let out_image = self.gpu.acquire()?;
        let dpb_image = if distinct {
            self.gpu.acquire_dpb()?
        } else {
            out_image.clone()
        };
        let dst = out_image.resource();
        let dpb_res = dpb_image.resource();
        let (buffer, size) = self.gpu.prepare_bitstream(&p.bitstream)?;
        let mut resources = [vk::VideoPictureResourceInfoKHR::default(); MAX_REFS];
        let mut infos = [vk::VideoDecodeH265DpbSlotInfoKHR::default(); MAX_REFS];
        for (idx, (i, r)) in listed.iter().enumerate() {
            let img = self
                .gpu
                .reference_image(*i as usize)
                .ok_or_else(|| Error::Invalid("inactive HEVC reference slot".into()))?;
            resources[idx] = img.resource();
            infos[idx] = vk::VideoDecodeH265DpbSlotInfoKHR::default().std_reference_info(r);
        }
        let mut references = [vk::VideoReferenceSlotInfoKHR::default(); MAX_REFS];
        let mut bound = [vk::VideoReferenceSlotInfoKHR::default(); MAX_REFS + 1];
        for (idx, (((i, _), res), info)) in listed
            .iter()
            .zip(&resources[..n])
            .zip(&mut infos[..n])
            .enumerate()
        {
            let slot_ref = vk::VideoReferenceSlotInfoKHR::default()
                .slot_index(*i as i32)
                .picture_resource(res)
                .push(info);
            references[idx] = slot_ref;
            bound[idx] = slot_ref;
        }
        bound[n] = vk::VideoReferenceSlotInfoKHR::default()
            .slot_index(-1)
            .picture_resource(&dpb_res);
        let mut flags = vk::native::StdVideoDecodeH265ReferenceInfoFlags {
            _bitfield_align_1: [],
            _bitfield_1: vk::native::__BindgenBitfieldUnit::new([0; 1]),
            __bindgen_padding_0: [0; 3],
        };
        flags.set_unused_for_reference(u32::from(p.header.flags.IsReference() == 0));
        let reference = vk::native::StdVideoDecodeH265ReferenceInfo {
            flags,
            PicOrderCntVal: p.header.PicOrderCntVal,
        };
        let mut dpb = vk::VideoDecodeH265DpbSlotInfoKHR::default().std_reference_info(&reference);
        let setup = vk::VideoReferenceSlotInfoKHR::default()
            .slot_index(p.slot as i32)
            .picture_resource(&dpb_res)
            .push(&mut dpb);
        let mut codec = vk::VideoDecodeH265PictureInfoKHR::default()
            .std_picture_info(&p.header)
            .slice_segment_offsets(&p.offsets);
        let info = vk::VideoDecodeInfoKHR::default()
            .src_buffer(buffer.handle)
            .src_buffer_range(size)
            .dst_picture_resource(dst)
            .setup_reference_slot(&setup)
            .reference_slots(&references[..n])
            .push(&mut codec);
        let success =
            self.gpu
                .submit(&info, &bound[..=n], &out_image, &dpb_image, false, buffer)?;
        let a = &self.params.sps;
        let color = a.vui.as_ref().map_or(
            ColorInfo {
                matrix: 2,
                primaries: 2,
                transfer: 2,
                full_range: false,
            },
            |v| ColorInfo {
                matrix: v.data.matrix_coeffs,
                primaries: v.data.colour_primaries,
                transfer: v.data.transfer_characteristics,
                full_range: v.data.flags.video_full_range_flag() != 0,
            },
        );
        let depth = if self.gpu.caps.format == vk::Format::G8_B8R8_2PLANE_420_UNORM {
            8
        } else {
            10
        };
        let metadata = rpv_core::VideoMetadata::h26x(
            color,
            depth,
            a.vui
                .as_ref()
                .is_some_and(|v| v.data.flags.colour_description_present_flag() != 0),
            a.vui
                .as_ref()
                .is_some_and(|v| v.data.flags.video_signal_type_present_flag() != 0),
            a.vui
                .as_ref()
                .filter(|v| v.data.flags.chroma_loc_info_present_flag() != 0)
                .map(|v| {
                    [
                        v.data.chroma_sample_loc_type_top_field,
                        v.data.chroma_sample_loc_type_bottom_field,
                    ]
                }),
            p.hdr,
        );
        let mut metadata = crate::compression::hevc(metadata, &self.params, p);
        let ptl = &a.profile.flags;
        metadata.scan_mode = if ptl.general_interlaced_source_flag() != 0
            && ptl.general_progressive_source_flag() == 0
        {
            rpv_core::ScanMode::InterlacedTff
        } else if ptl.general_progressive_source_flag() != 0
            && ptl.general_interlaced_source_flag() == 0
        {
            rpv_core::ScanMode::Progressive
        } else {
            rpv_core::ScanMode::Unknown
        };
        self.gpu.slots[p.slot as usize] = Some(
            self.gpu
                .frame(
                    out_image,
                    p.pts,
                    a.width,
                    a.height,
                    color,
                    [a.crop[0] * 2, a.crop[2] * 2],
                )
                .with_metadata(metadata),
        );
        if distinct {
            self.gpu.dpb_slots[p.slot as usize] = Some(dpb_image);
        }
        Ok(success)
    }
    pub fn reset(&mut self) {
        self.gpu.reset();
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    use rpv_core::{Demuxer, StreamKind};
    #[test]
    fn kept_pictures_are_listed_once_and_only_with_an_image() {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../test-data/conformance/hevc/fate/RPS_B_qualcomm_5.bit");
        let mut demux = rpv_bridge::BridgeDemuxer::open(&path).unwrap();
        let info = demux
            .streams()
            .iter()
            .find(|s| s.kind == StreamKind::Video)
            .unwrap()
            .clone();
        let mut parser = rpv_hevc::Parser::new(&info).unwrap();
        let mut seen = 0;
        while let Some(packet) = demux.read_packet().unwrap() {
            if packet.stream != info.index {
                continue;
            }
            for event in parser.push(&packet).unwrap() {
                let rpv_hevc::Event::Decode(p) = event else {
                    continue;
                };
                let slots = |list: &[Reference]| list.iter().map(|r| r.0).collect::<Vec<_>>();
                let used = slots(&p.references);
                assert!(p.kept.iter().all(|r| r.0 != p.slot));
                assert_eq!(slots(&with_kept(&p, 16, |_| false)), used);
                assert_eq!(slots(&with_kept(&p, used.len(), |_| true)), used);
                let mut all = slots(&with_kept(&p, 16, |_| true));
                assert_eq!(all[..used.len()], used);
                seen += all.len() - used.len();
                all.sort_unstable();
                all.dedup();
                assert_eq!(
                    all.len(),
                    slots(&with_kept(&p, 16, |_| true)).len(),
                    "a slot was listed twice"
                );
            }
        }
        assert!(seen > 0, "the sample must exercise kept pictures");
    }
}
