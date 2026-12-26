//! Bounded recovery-point SEI parsing; unrelated payloads remain opaque.
use crate::syntax::invalid;
use rpv_core::{
    Result,
    bits::{BitReader, unescape},
};
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RecoveryPoint {
    pub frame_count: u32,
    pub exact_match: bool,
    pub broken_link: bool,
}
pub fn recovery_point(nal: &[u8]) -> Result<Option<RecoveryPoint>> {
    if nal.first().is_none_or(|b| b & 0x9f != 6) || nal.len() > 64 * 1024 * 1024 {
        return Err(invalid("H.264 SEI NAL"));
    }
    let bytes = unescape(&nal[1..]);
    let mut at = 0;
    let mut point = None;
    fn number(bytes: &[u8], at: &mut usize) -> Result<usize> {
        let mut value = 0usize;
        loop {
            let b = *bytes
                .get(*at)
                .ok_or_else(|| invalid("truncated H.264 SEI length"))?;
            *at += 1;
            value = value
                .checked_add(b as usize)
                .ok_or_else(|| invalid("H.264 SEI length overflow"))?;
            if b != 255 {
                return Ok(value);
            }
        }
    }
    while at < bytes.len() {
        if bytes[at] == 0x80 && bytes[at + 1..].iter().all(|&b| b == 0) {
            return Ok(point);
        }
        let kind = number(&bytes, &mut at)?;
        let size = number(&bytes, &mut at)?;
        let end = at
            .checked_add(size)
            .filter(|&end| end <= bytes.len())
            .ok_or_else(|| invalid("truncated H.264 SEI payload"))?;
        if kind == 6 {
            let mut r = BitReader::new(&bytes[at..end]);
            let frame_count = r.ue()?;
            if frame_count > 65535 {
                return Err(invalid("H.264 recovery distance exceeds MaxFrameNum"));
            }
            let exact_match = r.flag()?;
            let broken_link = r.flag()?;
            r.u(2)?;
            point = Some(RecoveryPoint {
                frame_count,
                exact_match,
                broken_link,
            });
        }
        at = end;
    }
    Err(invalid("H.264 SEI trailing bits missing"))
}
/// The x264 build named by a user data unregistered SEI payload of `nal`
/// (`x264 - core N` after the 16-byte UUID, read like FFmpeg's
/// `sscanf("x264 - core %d")`, with FFmpeg's `core 0000…1` case read as
/// 67). Malformed SEI yields `None`: the version is advisory.
pub fn x264_build(nal: &[u8]) -> Option<u32> {
    if nal.first().is_none_or(|b| b & 0x9f != 6) || nal.len() > 64 * 1024 * 1024 {
        return None;
    }
    let bytes = unescape(&nal[1..]);
    let mut at = 0;
    let mut build = None;
    let number = |at: &mut usize| -> Option<usize> {
        let mut value = 0usize;
        loop {
            let b = *bytes.get(*at)?;
            *at += 1;
            value = value.checked_add(b as usize)?;
            if b != 255 {
                return Some(value);
            }
        }
    };
    while at < bytes.len() && !(bytes[at] == 0x80 && bytes[at + 1..].iter().all(|&b| b == 0)) {
        let kind = number(&mut at)?;
        let size = number(&mut at)?;
        let end = at.checked_add(size).filter(|&end| end <= bytes.len())?;
        if kind == 5 && size >= 16 {
            let text = &bytes[at + 16..end];
            let text = &text[..text.iter().position(|&b| b == 0).unwrap_or(text.len())];
            if let Some(n) = scan_x264(text) {
                if n == 1 && text.starts_with(b"x264 - core 0000") {
                    build = Some(67);
                } else if n > 0 {
                    build = Some(n as u32);
                }
            }
        }
        at = end;
    }
    build
}

/// Reads `pic_struct` (4 bits) from an H.264 `pic_timing` SEI payload (`kind == 1`).
/// Returns `None` when `pic_struct_present_flag` is zero or the payload is malformed.
pub fn pic_struct(nal: &[u8], sps: &crate::syntax::Sps) -> Option<u8> {
    let vui = sps.vui.as_ref()?;
    if !vui.pic_struct {
        return None;
    }
    if nal.first().is_none_or(|b| b & 0x9f != 6) || nal.len() > 64 * 1024 * 1024 {
        return None;
    }
    let bytes = unescape(&nal[1..]);
    let mut at = 0;
    let mut found = None;
    let number = |at: &mut usize| -> Option<usize> {
        let mut value = 0usize;
        loop {
            let b = *bytes.get(*at)?;
            *at += 1;
            value = value.checked_add(b as usize)?;
            if b != 255 {
                return Some(value);
            }
        }
    };
    while at < bytes.len() && !(bytes[at] == 0x80 && bytes[at + 1..].iter().all(|&b| b == 0)) {
        let kind = number(&mut at)?;
        let size = number(&mut at)?;
        let end = at.checked_add(size).filter(|&end| end <= bytes.len())?;
        if kind == 1 {
            let mut r = BitReader::new(&bytes[at..end]);
            if let Some(hrd) = vui.nal_hrd.as_ref().or(vui.vcl_hrd.as_ref()) {
                let cpb_bits = hrd.cpb_removal_delay_length_minus1 + 1;
                let dpb_bits = hrd.dpb_output_delay_length_minus1 + 1;
                r.u(cpb_bits).ok()?;
                r.u(dpb_bits).ok()?;
            }
            found = Some(r.u(4).ok()? as u8);
        }
        at = end;
    }
    found
}

/// Returns `true` if `nal` is an H.264 SEI containing a `pic_timing` (`kind == 1`) payload.
pub(crate) fn has_pic_timing(nal: &[u8]) -> bool {
    if nal.first().is_none_or(|b| b & 0x9f != 6) || nal.len() > 64 * 1024 * 1024 {
        return false;
    }
    let bytes = unescape(&nal[1..]);
    let mut at = 0;
    let number = |at: &mut usize| -> Option<usize> {
        let mut value = 0usize;
        loop {
            let b = *bytes.get(*at)?;
            *at += 1;
            value = value.checked_add(b as usize)?;
            if b != 255 {
                return Some(value);
            }
        }
    };
    while at < bytes.len() && !(bytes[at] == 0x80 && bytes[at + 1..].iter().all(|&b| b == 0)) {
        let Some(kind) = number(&mut at) else {
            return false;
        };
        let Some(size) = number(&mut at) else {
            return false;
        };
        let Some(end) = at.checked_add(size).filter(|&end| end <= bytes.len()) else {
            return false;
        };
        if kind == 1 {
            return true;
        }
        at = end;
    }
    false
}

/// `sscanf(text, "x264 - core %d")`: each format space skips any white
/// space, the literals must match and `%d` reads an optionally signed
/// decimal after white space (saturating where C leaves it undefined).
fn scan_x264(text: &[u8]) -> Option<i64> {
    let space = |b: u8| matches!(b, b' ' | b'\t' | b'\n' | 0x0b | 0x0c | b'\r');
    let mut at = 0;
    let skip = |at: &mut usize| {
        while text.get(*at).copied().is_some_and(space) {
            *at += 1;
        }
    };
    for (i, literal) in [&b"x264"[..], &b"-"[..], &b"core"[..]].iter().enumerate() {
        if i > 0 {
            skip(&mut at);
        }
        if !text[at..].starts_with(literal) {
            return None;
        }
        at += literal.len();
    }
    skip(&mut at);
    let negative = match text.get(at) {
        Some(b'-') => {
            at += 1;
            true
        }
        Some(b'+') => {
            at += 1;
            false
        }
        _ => false,
    };
    let digits = text[at..].iter().take_while(|b| b.is_ascii_digit()).count();
    if digits == 0 {
        return None;
    }
    let value = text[at..at + digits].iter().fold(0i64, |v, &d| {
        (v * 10 + i64::from(d - b'0')).min(i64::from(i32::MAX) + 1)
    });
    Some(if negative {
        -value
    } else {
        value.min(i64::from(i32::MAX))
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn user_data(text: &[u8]) -> Vec<u8> {
        let mut nal = vec![6, 5, (16 + text.len()) as u8];
        nal.extend_from_slice(&[0xdc; 16]);
        nal.extend_from_slice(text);
        nal.push(0x80);
        nal
    }

    #[test]
    fn x264_build_reads_the_user_data_version_like_ffmpeg() {
        assert_eq!(
            x264_build(&user_data(b"x264 - core 129 r2230 1cffe9f - H.264")),
            Some(129)
        );
        assert_eq!(x264_build(&user_data(b"x264-core 68\0junk")), Some(68));
        assert_eq!(x264_build(&user_data(b"x264 - core 0000 r1")), None);
        assert_eq!(x264_build(&user_data(b"x264 - core 00001")), Some(67));
        assert_eq!(x264_build(&user_data(b"x264 - core -5")), None);
        assert_eq!(x264_build(&user_data(b"x265 - core 3")), None);
        assert_eq!(x264_build(&user_data(b"x264 - core")), None);
        // Recovery-point payloads and malformed SEI name no build.
        assert_eq!(x264_build(&[6, 6, 1, 0xc4, 0x80]), None);
        assert_eq!(x264_build(&[6, 5, 40, 0]), None);
    }
    #[test]
    fn recovery_point_preserves_the_recovery_distance_and_flags() {
        assert_eq!(
            recovery_point(&[6, 6, 1, 0xc4, 0x80]).unwrap(),
            Some(RecoveryPoint {
                frame_count: 0,
                exact_match: true,
                broken_link: false
            })
        );
        assert_eq!(
            recovery_point(&[6, 6, 1, 0x71, 0x80]).unwrap(),
            Some(RecoveryPoint {
                frame_count: 2,
                exact_match: true,
                broken_link: false
            })
        );
        assert!(recovery_point(&[6, 6, 2, 0xc4]).is_err());
        assert_eq!(recovery_point(&[6, 5, 2, 0, 0, 0x80]).unwrap(), None);
    }
    #[test]
    fn pic_struct_reads_with_and_without_hrd_and_rejects_malformed() {
        let mut sps = crate::syntax::Sps {
            id: 0,
            profile: 100,
            constraints: 0,
            level: 40,
            chroma: 1,
            separate_plane: false,
            depth_luma: 8,
            depth_chroma: 8,
            qp_bypass: false,
            scaling_present: false,
            scaling: ash::vk::native::StdVideoH264ScalingLists {
                scaling_list_present_mask: 0,
                use_default_scaling_matrix_mask: 0,
                ScalingList4x4: [[16; 16]; 6],
                ScalingList8x8: [[16; 64]; 6],
            },
            log2_frame_num: 4,
            poc_type: 0,
            log2_poc: 4,
            delta_always_zero: false,
            offset_non_ref: 0,
            offset_top_bottom: 0,
            offsets: Vec::new(),
            max_refs: 2,
            gaps_allowed: false,
            width_mbs: 4,
            height_map_units: 4,
            frame_only: true,
            mbaff: false,
            direct_8x8: true,
            crop: [0; 4],
            width: 64,
            height: 64,
            vui: Some(crate::syntax::Vui {
                aspect: 0,
                sar: [1, 1],
                overscan: None,
                video_format: 5,
                video_signal: false,
                color: rpv_core::ColorInfo {
                    matrix: 2,
                    primaries: 2,
                    transfer: 2,
                    full_range: false,
                },
                colour_description: false,
                chroma_loc: None,
                timing: None,
                nal_hrd: None,
                vcl_hrd: None,
                low_delay_hrd: false,
                pic_struct: false,
                restriction: false,
                motion_over_boundaries: true,
                reorder: 0,
                max_dpb: 4,
            }),
        };
        // Without pic_struct_present_flag -> None
        assert_eq!(pic_struct(&[6, 1, 1, 0x30, 0x80], &sps), None);
        // With pic_struct_present_flag and no HRD: top 4 bits = 3 (TFF)
        sps.vui.as_mut().unwrap().pic_struct = true;
        assert_eq!(pic_struct(&[6, 1, 1, 0x30, 0x80], &sps), Some(3));
        assert!(has_pic_timing(&[6, 1, 1, 0x30, 0x80]));
        assert!(!has_pic_timing(&[6, 6, 1, 0xc4, 0x80]));
        // With HRD: cpb_removal_delay=4 bits, dpb_output_delay=4 bits, then pic_struct=4 (BFF)
        let hrd = ash::vk::native::StdVideoH264HrdParameters {
            cpb_cnt_minus1: 0,
            bit_rate_scale: 0,
            cpb_size_scale: 0,
            reserved1: 0,
            bit_rate_value_minus1: [0; 32],
            cpb_size_value_minus1: [0; 32],
            cbr_flag: [0; 32],
            initial_cpb_removal_delay_length_minus1: 0,
            cpb_removal_delay_length_minus1: 3,
            dpb_output_delay_length_minus1: 3,
            time_offset_length: 0,
        };
        sps.vui.as_mut().unwrap().nal_hrd = Some(hrd);
        assert_eq!(pic_struct(&[6, 1, 2, 0xab, 0x40, 0x80], &sps), Some(4));
        // Malformed / truncated -> None
        assert_eq!(pic_struct(&[6, 1, 1, 0xab, 0x80], &sps), None);
        assert_eq!(pic_struct(&[6, 1, 5, 0x00], &sps), None);
    }
}
