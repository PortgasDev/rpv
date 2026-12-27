//! Lazy GPU BWDIF deinterlacing and moving-comb probe pass.
//!
//! Zero VRAM is allocated until a frame actually needs deinterlacing or a GPU comb probe.
//! Outputs native planar `R8_UNORM` (8-bit) or `R16_UNORM` (10/12-bit, low-aligned) images in
//! `SHADER_READ_ONLY_OPTIMAL` with `crop = [0, 0]`, copied from a per-slot storage buffer so
//! `shaderStorageImageExtendedFormats` is never required.

use super::*;
use rpv::deinterlace::CombScore;
use rpv::image_quality;
use rpv::playback::Frame;
use rpv_image_vk::graph::Packing;

/// Parameters for one deinterlaced field pass over `cur`.
pub struct DeintRequest<'a> {
    pub prev: Option<&'a Frame>,
    pub next: Option<&'a Frame>,
    pub parity: u8,
    pub is_first_field: bool,
    pub picture_id: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct DeintParams {
    width: u32,
    height: u32,
    crop_x: u32,
    crop_y: u32,
    depth: u32,
    channel: u32,
    top_shift: u32,
    parity: u32,
    is_first_field: u32,
    temporal_flags: u32,
    out_offset_words: u32,
    out_row_words: u32,
}

impl DeintParams {
    fn as_bytes(&self) -> &[u8] {
        unsafe {
            std::slice::from_raw_parts(
                std::ptr::from_ref(self).cast::<u8>(),
                std::mem::size_of::<Self>(),
            )
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct OutShape {
    widths: [u32; 3],
    heights: [u32; 3],
    depth: u32,
    gbr: bool,
    sub: [u8; 2],
}

impl OutShape {
    fn from_frame(frame: &Frame) -> Res<Self> {
        let [w, h] = [frame.width(), frame.height()];
        if w == 0 || h == 0 {
            return Err("deinterlace: zero frame extent".into());
        }
        match frame {
            Frame::Gpu(g) => {
                let depth = if g.format == vk::Format::G8_B8R8_2PLANE_420_UNORM {
                    8
                } else {
                    10
                };
                let cw = w.div_ceil(2);
                let ch = h.div_ceil(2);
                Ok(Self {
                    widths: [w, cw, cw],
                    heights: [h, ch, ch],
                    depth,
                    gbr: false,
                    sub: [1, 1],
                })
            }
            Frame::Cpu(c) => {
                let (packing, sub, depth) = image_quality::layout(c.format);
                let cw = w.div_ceil(1 << sub[0]);
                let ch = h.div_ceil(1 << sub[1]);
                Ok(Self {
                    widths: [w, cw, cw],
                    heights: [h, ch, ch],
                    depth: u32::from(depth),
                    gbr: packing == Packing::Gbr,
                    sub,
                })
            }
        }
    }

    fn format(&self) -> vk::Format {
        if self.depth == 8 {
            vk::Format::R8_UNORM
        } else {
            vk::Format::R16_UNORM
        }
    }

    fn row_words(&self, plane: usize) -> u32 {
        let px_per_word = if self.depth == 8 { 4u32 } else { 2u32 };
        self.widths[plane].div_ceil(px_per_word)
    }

    fn plane_offset_words(&self, plane: usize) -> u32 {
        let mut off = 0u32;
        for i in 0..plane {
            off += self.row_words(i) * self.heights[i];
        }
        off
    }

    fn total_bytes(&self) -> u64 {
        let mut words = 0u64;
        for i in 0..3 {
            words += u64::from(self.row_words(i)) * u64::from(self.heights[i]);
        }
        words * 4
    }
}

struct DeintOutSlot {
    images: [vk::Image; 3],
    memories: [vk::DeviceMemory; 3],
    views: [vk::ImageView; 3],
    shape: OutShape,
    initialized: bool,
}

impl DeintOutSlot {
    fn destroy(&mut self, device: &ash::Device) {
        unsafe {
            for i in 0..3 {
                if self.views[i] != vk::ImageView::null() {
                    device.destroy_image_view(self.views[i], None);
                    self.views[i] = vk::ImageView::null();
                }
                if self.images[i] != vk::Image::null() {
                    device.destroy_image(self.images[i], None);
                    self.images[i] = vk::Image::null();
                }
                if self.memories[i] != vk::DeviceMemory::null() {
                    device.free_memory(self.memories[i], None);
                    self.memories[i] = vk::DeviceMemory::null();
                }
            }
        }
    }
}

struct CpuPlaneSlot {
    images: [vk::Image; 3],
    memories: [vk::DeviceMemory; 3],
    views: [vk::ImageView; 3],
    staging: vk::Buffer,
    staging_mem: vk::DeviceMemory,
    staging_size: u64,
    mapped: *mut u8,
    shape: OutShape,
    packing: Packing,
    top_shift: bool,
    frame_id: Option<u64>,
    in_flight_mask: u8,
    last_seq: u64,
    initialized: bool,
}

impl CpuPlaneSlot {
    fn destroy(&mut self, device: &ash::Device) {
        unsafe {
            if !self.mapped.is_null() {
                device.unmap_memory(self.staging_mem);
                self.mapped = std::ptr::null_mut();
            }
            if self.staging != vk::Buffer::null() {
                device.destroy_buffer(self.staging, None);
                self.staging = vk::Buffer::null();
            }
            if self.staging_mem != vk::DeviceMemory::null() {
                device.free_memory(self.staging_mem, None);
                self.staging_mem = vk::DeviceMemory::null();
            }
            for i in 0..3 {
                if self.views[i] != vk::ImageView::null() {
                    device.destroy_image_view(self.views[i], None);
                    self.views[i] = vk::ImageView::null();
                }
                if self.images[i] != vk::Image::null() {
                    device.destroy_image(self.images[i], None);
                    self.images[i] = vk::Image::null();
                }
                if self.memories[i] != vk::DeviceMemory::null() {
                    device.free_memory(self.memories[i], None);
                    self.memories[i] = vk::DeviceMemory::null();
                }
            }
        }
    }
}

/// Prepared deinterlace pass ready to record into a command buffer after views are bound.
pub(super) struct PreparedDeint {
    pub(super) views: [vk::ImageView; 3],
    slot: usize,
    shape: OutShape,
    src_layout: vk::ImageLayout,
    params: [DeintParams; 3],
    plane_views: [[vk::ImageView; 3]; 3], // [plane][prev, cur, next]
    uploads: Vec<PendingUpload>,
    pub(super) wait_sems: Vec<(vk::Semaphore, u64)>,
    pub(super) gpu_leases: Vec<rpv_vkvideo::GpuFrame>,
    comb_probe: Option<PreparedComb>,
}

/// Prepared GPU comb probe pass (used standalone when deinterlacing is not yet latched).
pub(super) struct PreparedComb {
    slot: usize,
    src_layout: vk::ImageLayout,
    prev_view: vk::ImageView,
    cur_view: vk::ImageView,
    params: DeintParams,
    gpu_leases: Vec<rpv_vkvideo::GpuFrame>,
    pub(super) wait_sems: Vec<(vk::Semaphore, u64)>,
}

struct PendingUpload {
    cpu_slot: usize,
    offsets: [u64; 3],
    widths: [u32; 3],
    heights: [u32; 3],
    packed_uv: bool,
}

pub(super) struct Deinterlacer {
    bwdif_pipeline: vk::Pipeline,
    bwdif_layout: vk::PipelineLayout,
    bwdif_ds_layout: vk::DescriptorSetLayout,
    comb_pipeline: vk::Pipeline,
    comb_layout: vk::PipelineLayout,
    comb_ds_layout: vk::DescriptorSetLayout,
    pool: vk::DescriptorPool,
    bwdif_sets: [vk::DescriptorSet; 3 * FRAMES_IN_FLIGHT],
    comb_sets: [vk::DescriptorSet; FRAMES_IN_FLIGHT],
    out_bufs: [Option<(vk::Buffer, vk::DeviceMemory, u64)>; FRAMES_IN_FLIGHT],
    out_slots: [Option<DeintOutSlot>; FRAMES_IN_FLIGHT],
    cpu_pool: [Option<CpuPlaneSlot>; 6],
    cpu_seq: u64,
    comb_bufs: [(vk::Buffer, vk::DeviceMemory, *mut u32); FRAMES_IN_FLIGHT],
    comb_pending: [bool; FRAMES_IN_FLIGHT],
    pub(super) retained_gpu: [Vec<rpv_vkvideo::GpuFrame>; FRAMES_IN_FLIGHT],
}

fn image_binding(binding: u32) -> vk::DescriptorSetLayoutBinding<'static> {
    vk::DescriptorSetLayoutBinding::default()
        .binding(binding)
        .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
        .descriptor_count(1)
        .stage_flags(vk::ShaderStageFlags::COMPUTE)
}

fn storage_binding(binding: u32) -> vk::DescriptorSetLayoutBinding<'static> {
    vk::DescriptorSetLayoutBinding::default()
        .binding(binding)
        .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
        .descriptor_count(1)
        .stage_flags(vk::ShaderStageFlags::COMPUTE)
}

fn create_planar_img(
    device: &ash::Device,
    mem_type: &impl Fn(u32, vk::MemoryPropertyFlags) -> Res<u32>,
    width: u32,
    height: u32,
    format: vk::Format,
) -> Res<(vk::Image, vk::DeviceMemory, vk::ImageView)> {
    unsafe {
        let image = device.create_image(
            &vk::ImageCreateInfo::default()
                .image_type(vk::ImageType::TYPE_2D)
                .format(format)
                .extent(vk::Extent3D {
                    width,
                    height,
                    depth: 1,
                })
                .mip_levels(1)
                .array_layers(1)
                .samples(vk::SampleCountFlags::TYPE_1)
                .tiling(vk::ImageTiling::OPTIMAL)
                .usage(vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::SAMPLED)
                .sharing_mode(vk::SharingMode::EXCLUSIVE),
            None,
        )?;
        let req = device.get_image_memory_requirements(image);
        let mem = match device.allocate_memory(
            &vk::MemoryAllocateInfo::default()
                .allocation_size(req.size)
                .memory_type_index(mem_type(
                    req.memory_type_bits,
                    vk::MemoryPropertyFlags::DEVICE_LOCAL,
                )?),
            None,
        ) {
            Ok(m) => m,
            Err(e) => {
                device.destroy_image(image, None);
                return Err(e.into());
            }
        };
        if let Err(e) = device.bind_image_memory(image, mem, 0) {
            device.destroy_image(image, None);
            device.free_memory(mem, None);
            return Err(e.into());
        }
        let view = match device.create_image_view(
            &vk::ImageViewCreateInfo::default()
                .image(image)
                .view_type(vk::ImageViewType::TYPE_2D)
                .format(format)
                .subresource_range(
                    vk::ImageSubresourceRange::default()
                        .aspect_mask(vk::ImageAspectFlags::COLOR)
                        .level_count(1)
                        .layer_count(1),
                ),
            None,
        ) {
            Ok(v) => v,
            Err(e) => {
                device.destroy_image(image, None);
                device.free_memory(mem, None);
                return Err(e.into());
            }
        };
        Ok((image, mem, view))
    }
}

fn create_buffer_mem(
    device: &ash::Device,
    mem_type: &impl Fn(u32, vk::MemoryPropertyFlags) -> Res<u32>,
    size: u64,
    usage: vk::BufferUsageFlags,
    props: vk::MemoryPropertyFlags,
) -> Res<(vk::Buffer, vk::DeviceMemory)> {
    unsafe {
        let buf = device.create_buffer(
            &vk::BufferCreateInfo::default()
                .size(size.max(16))
                .usage(usage)
                .sharing_mode(vk::SharingMode::EXCLUSIVE),
            None,
        )?;
        let req = device.get_buffer_memory_requirements(buf);
        let mem = match device.allocate_memory(
            &vk::MemoryAllocateInfo::default()
                .allocation_size(req.size)
                .memory_type_index(mem_type(req.memory_type_bits, props)?),
            None,
        ) {
            Ok(m) => m,
            Err(e) => {
                device.destroy_buffer(buf, None);
                return Err(e.into());
            }
        };
        if let Err(e) = device.bind_buffer_memory(buf, mem, 0) {
            device.destroy_buffer(buf, None);
            device.free_memory(mem, None);
            return Err(e.into());
        }
        Ok((buf, mem))
    }
}

fn load_module(device: &ash::Device, compressed: &[u8]) -> Res<vk::ShaderModule> {
    let words = rpv_image_vk::decompress_spv(compressed)?;
    unsafe {
        Ok(device
            .create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&words), None)?)
    }
}

impl Deinterlacer {
    pub(super) fn new(
        device: &ash::Device,
        cache: vk::PipelineCache,
        mem_type: &impl Fn(u32, vk::MemoryPropertyFlags) -> Res<u32>,
    ) -> Res<Self> {
        let bwdif_mod = load_module(
            device,
            include_bytes!(concat!(env!("OUT_DIR"), "/deinterlace-bwdif.spv.z")),
        )?;
        let comb_mod = match load_module(
            device,
            include_bytes!(concat!(env!("OUT_DIR"), "/deinterlace-comb.spv.z")),
        ) {
            Ok(m) => m,
            Err(e) => unsafe {
                device.destroy_shader_module(bwdif_mod, None);
                return Err(e);
            },
        };

        let result = unsafe {
            (|| -> Res<Self> {
                let bwdif_bindings = [
                    image_binding(0),
                    image_binding(1),
                    image_binding(2),
                    storage_binding(3),
                ];
                let bwdif_ds_layout = device.create_descriptor_set_layout(
                    &vk::DescriptorSetLayoutCreateInfo::default().bindings(&bwdif_bindings),
                    None,
                )?;
                let comb_bindings = [image_binding(0), image_binding(1), storage_binding(4)];
                let comb_ds_layout = device.create_descriptor_set_layout(
                    &vk::DescriptorSetLayoutCreateInfo::default().bindings(&comb_bindings),
                    None,
                )?;
                let pc = [vk::PushConstantRange::default()
                    .stage_flags(vk::ShaderStageFlags::COMPUTE)
                    .size(std::mem::size_of::<DeintParams>() as u32)];
                let bwdif_layout = device.create_pipeline_layout(
                    &vk::PipelineLayoutCreateInfo::default()
                        .set_layouts(&[bwdif_ds_layout])
                        .push_constant_ranges(&pc),
                    None,
                )?;
                let comb_layout = device.create_pipeline_layout(
                    &vk::PipelineLayoutCreateInfo::default()
                        .set_layouts(&[comb_ds_layout])
                        .push_constant_ranges(&pc),
                    None,
                )?;
                let infos = [
                    vk::ComputePipelineCreateInfo::default()
                        .layout(bwdif_layout)
                        .stage(
                            vk::PipelineShaderStageCreateInfo::default()
                                .stage(vk::ShaderStageFlags::COMPUTE)
                                .module(bwdif_mod)
                                .name(c"bwdif"),
                        ),
                    vk::ComputePipelineCreateInfo::default()
                        .layout(comb_layout)
                        .stage(
                            vk::PipelineShaderStageCreateInfo::default()
                                .stage(vk::ShaderStageFlags::COMPUTE)
                                .module(comb_mod)
                                .name(c"comb_metric"),
                        ),
                ];
                let pipes = device
                    .create_compute_pipelines(cache, &infos, None)
                    .map_err(|(_, e)| e)?;
                let (bwdif_pipeline, comb_pipeline) = (pipes[0], pipes[1]);

                let pool_sizes = [
                    vk::DescriptorPoolSize {
                        ty: vk::DescriptorType::SAMPLED_IMAGE,
                        descriptor_count: (3 * 3 * FRAMES_IN_FLIGHT + 2 * FRAMES_IN_FLIGHT) as u32,
                    },
                    vk::DescriptorPoolSize {
                        ty: vk::DescriptorType::STORAGE_BUFFER,
                        descriptor_count: (3 * FRAMES_IN_FLIGHT + FRAMES_IN_FLIGHT) as u32,
                    },
                ];
                let pool = device.create_descriptor_pool(
                    &vk::DescriptorPoolCreateInfo::default()
                        .max_sets((3 * FRAMES_IN_FLIGHT + FRAMES_IN_FLIGHT) as u32)
                        .pool_sizes(&pool_sizes),
                    None,
                )?;
                let bwdif_layouts = [bwdif_ds_layout; 3 * FRAMES_IN_FLIGHT];
                let bwdif_vec = device.allocate_descriptor_sets(
                    &vk::DescriptorSetAllocateInfo::default()
                        .descriptor_pool(pool)
                        .set_layouts(&bwdif_layouts),
                )?;
                let comb_layouts = [comb_ds_layout; FRAMES_IN_FLIGHT];
                let comb_vec = device.allocate_descriptor_sets(
                    &vk::DescriptorSetAllocateInfo::default()
                        .descriptor_pool(pool)
                        .set_layouts(&comb_layouts),
                )?;

                let mut comb_bufs = [(
                    vk::Buffer::null(),
                    vk::DeviceMemory::null(),
                    std::ptr::null_mut(),
                ); FRAMES_IN_FLIGHT];
                for entry in &mut comb_bufs {
                    let (buf, mem) = create_buffer_mem(
                        device,
                        mem_type,
                        16,
                        vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_DST,
                        vk::MemoryPropertyFlags::HOST_VISIBLE
                            | vk::MemoryPropertyFlags::HOST_COHERENT,
                    )?;
                    let ptr = device
                        .map_memory(mem, 0, 16, vk::MemoryMapFlags::empty())?
                        .cast::<u32>();
                    *entry = (buf, mem, ptr);
                }

                Ok(Self {
                    bwdif_pipeline,
                    bwdif_layout,
                    bwdif_ds_layout,
                    comb_pipeline,
                    comb_layout,
                    comb_ds_layout,
                    pool,
                    bwdif_sets: bwdif_vec.try_into().unwrap(),
                    comb_sets: comb_vec.try_into().unwrap(),
                    out_bufs: std::array::from_fn(|_| None),
                    out_slots: std::array::from_fn(|_| None),
                    cpu_pool: std::array::from_fn(|_| None),
                    cpu_seq: 0,
                    comb_bufs,
                    comb_pending: [false; FRAMES_IN_FLIGHT],
                    retained_gpu: std::array::from_fn(|_| Vec::new()),
                })
            })()
        };
        unsafe {
            device.destroy_shader_module(bwdif_mod, None);
            device.destroy_shader_module(comb_mod, None);
        }
        result
    }

    pub(super) fn destroy(&mut self, device: &ash::Device) {
        unsafe {
            for slot in &mut self.out_slots {
                if let Some(mut s) = slot.take() {
                    s.destroy(device);
                }
            }
            for buf in &mut self.out_bufs {
                if let Some((b, m, _)) = buf.take() {
                    device.destroy_buffer(b, None);
                    device.free_memory(m, None);
                }
            }
            for slot in &mut self.cpu_pool {
                if let Some(mut s) = slot.take() {
                    s.destroy(device);
                }
            }
            for (b, m, ptr) in &mut self.comb_bufs {
                if !ptr.is_null() {
                    device.unmap_memory(*m);
                    *ptr = std::ptr::null_mut();
                }
                if *b != vk::Buffer::null() {
                    device.destroy_buffer(*b, None);
                    *b = vk::Buffer::null();
                }
                if *m != vk::DeviceMemory::null() {
                    device.free_memory(*m, None);
                    *m = vk::DeviceMemory::null();
                }
            }
            for v in &mut self.retained_gpu {
                v.clear();
            }
            device.destroy_descriptor_pool(self.pool, None);
            device.destroy_pipeline(self.bwdif_pipeline, None);
            device.destroy_pipeline(self.comb_pipeline, None);
            device.destroy_pipeline_layout(self.bwdif_layout, None);
            device.destroy_pipeline_layout(self.comb_layout, None);
            device.destroy_descriptor_set_layout(self.bwdif_ds_layout, None);
            device.destroy_descriptor_set_layout(self.comb_ds_layout, None);
        }
    }

    /// Reads back a completed comb probe from `slot` after its fence has signaled.
    pub(super) fn collect_comb(&mut self, slot: usize) -> Option<CombScore> {
        if !self.comb_pending[slot] {
            return None;
        }
        self.comb_pending[slot] = false;
        let ptr = self.comb_bufs[slot].2;
        if ptr.is_null() {
            return None;
        }
        unsafe {
            let combed_tiles = *ptr.add(0);
            let total_tiles = *ptr.add(1);
            let combed_pixels = *ptr.add(2);
            Some(CombScore {
                combed_tiles,
                total_tiles,
                combed_pixels,
            })
        }
    }

    pub(super) fn clear_retained(&mut self, slot: usize) {
        self.retained_gpu[slot].clear();
        let bit = 1u8 << slot;
        for s in self.cpu_pool.iter_mut().flatten() {
            s.in_flight_mask &= !bit;
        }
    }

    pub(super) fn cancel_pending_comb(&mut self) {
        self.comb_pending = [false; FRAMES_IN_FLIGHT];
    }

    fn ensure_out_slot(
        &mut self,
        device: &ash::Device,
        mem_type: &impl Fn(u32, vk::MemoryPropertyFlags) -> Res<u32>,
        slot: usize,
        shape: OutShape,
    ) -> Res<[vk::ImageView; 3]> {
        let need_bytes = shape.total_bytes();
        if self.out_bufs[slot].is_none_or(|(_, _, sz)| sz < need_bytes) {
            if let Some((b, m, _)) = self.out_bufs[slot].take() {
                unsafe {
                    device.destroy_buffer(b, None);
                    device.free_memory(m, None);
                }
            }
            let (b, m) = create_buffer_mem(
                device,
                mem_type,
                need_bytes,
                vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_SRC,
                vk::MemoryPropertyFlags::DEVICE_LOCAL,
            )?;
            self.out_bufs[slot] = Some((b, m, need_bytes));
        }
        if self.out_slots[slot]
            .as_ref()
            .is_none_or(|s| s.shape != shape)
        {
            if let Some(mut old) = self.out_slots[slot].take() {
                old.destroy(device);
            }
            let fmt = shape.format();
            let mut images = [vk::Image::null(); 3];
            let mut memories = [vk::DeviceMemory::null(); 3];
            let mut views = [vk::ImageView::null(); 3];
            for i in 0..3 {
                match create_planar_img(device, mem_type, shape.widths[i], shape.heights[i], fmt) {
                    Ok((img, mem, view)) => {
                        images[i] = img;
                        memories[i] = mem;
                        views[i] = view;
                    }
                    Err(e) => {
                        let mut partial = DeintOutSlot {
                            images,
                            memories,
                            views,
                            shape,
                            initialized: false,
                        };
                        partial.destroy(device);
                        return Err(e);
                    }
                }
            }
            self.out_slots[slot] = Some(DeintOutSlot {
                images,
                memories,
                views,
                shape,
                initialized: false,
            });
        }
        Ok(self.out_slots[slot].as_ref().unwrap().views)
    }

    fn acquire_cpu_slot(
        &mut self,
        device: &ash::Device,
        mem_type: &impl Fn(u32, vk::MemoryPropertyFlags) -> Res<u32>,
        flight: usize,
        frame: &rpv_core::VideoFrame,
        locked: &[usize],
    ) -> Res<(usize, Option<PendingUpload>, [vk::ImageView; 3], bool)> {
        let id = frame.identity();
        if let Some(idx) = self
            .cpu_pool
            .iter()
            .position(|s| s.as_ref().is_some_and(|slot| slot.frame_id == Some(id)))
        {
            let slot = self.cpu_pool[idx].as_mut().unwrap();
            self.cpu_seq = self.cpu_seq.wrapping_add(1);
            slot.last_seq = self.cpu_seq;
            slot.in_flight_mask |= 1u8 << flight;
            return Ok((idx, None, slot.views, slot.top_shift));
        }

        let (packing, sub, depth) = image_quality::layout(frame.format);
        let [w, h] = [frame.width, frame.height];
        let cw = w.div_ceil(1 << sub[0]);
        let ch = h.div_ceil(1 << sub[1]);
        let shape = OutShape {
            widths: [w, cw, cw],
            heights: [h, ch, ch],
            depth: u32::from(depth),
            gbr: packing == Packing::Gbr,
            sub,
        };
        let packed_uv = matches!(packing, Packing::Nv12 | Packing::P010);
        let top_shift = packing == Packing::P010;
        let comp = if depth > 8 { 2usize } else { 1 };
        let staging_need = image_quality::canonical_len(frame)?;

        // Pick an empty slot, or LRU not locked by this call and not in use by either flight slot.
        let idx = (0..self.cpu_pool.len())
            .find(|i| self.cpu_pool[*i].is_none())
            .or_else(|| {
                (0..self.cpu_pool.len())
                    .filter(|i| !locked.contains(i))
                    .filter(|i| {
                        self.cpu_pool[*i]
                            .as_ref()
                            .is_some_and(|s| s.in_flight_mask == 0)
                    })
                    .min_by_key(|i| self.cpu_pool[*i].as_ref().map_or(0, |s| s.last_seq))
            })
            .ok_or("deinterlace: no free CPU upload slot")?;

        let reuse_ok = self.cpu_pool[idx].as_ref().is_some_and(|s| {
            s.shape == shape && s.packing == packing && s.staging_size >= staging_need
        });
        if !reuse_ok {
            if let Some(mut old) = self.cpu_pool[idx].take() {
                old.destroy(device);
            }
            let (staging, staging_mem) = create_buffer_mem(
                device,
                mem_type,
                staging_need,
                vk::BufferUsageFlags::TRANSFER_SRC,
                vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
            )?;
            let mapped = unsafe {
                device
                    .map_memory(staging_mem, 0, staging_need, vk::MemoryMapFlags::empty())?
                    .cast::<u8>()
            };
            let img_fmt = if depth == 8 {
                vk::Format::R8_UNORM
            } else {
                vk::Format::R16_UNORM
            };
            let uv_fmt = if depth == 8 {
                vk::Format::R8G8_UNORM
            } else {
                vk::Format::R16G16_UNORM
            };
            let mut images = [vk::Image::null(); 3];
            let mut memories = [vk::DeviceMemory::null(); 3];
            let mut views = [vk::ImageView::null(); 3];
            let plane_count = if packed_uv { 2 } else { 3 };
            for i in 0..plane_count {
                let fmt = if i == 0 || !packed_uv {
                    img_fmt
                } else {
                    uv_fmt
                };
                match create_planar_img(device, mem_type, shape.widths[i], shape.heights[i], fmt) {
                    Ok((img, mem, view)) => {
                        images[i] = img;
                        memories[i] = mem;
                        views[i] = view;
                    }
                    Err(e) => {
                        let mut partial = CpuPlaneSlot {
                            images,
                            memories,
                            views,
                            staging,
                            staging_mem,
                            staging_size: staging_need,
                            mapped,
                            shape,
                            packing,
                            top_shift,
                            frame_id: None,
                            in_flight_mask: 0,
                            last_seq: 0,
                            initialized: false,
                        };
                        partial.destroy(device);
                        return Err(e);
                    }
                }
            }
            if packed_uv {
                views[2] = views[1];
            }
            self.cpu_pool[idx] = Some(CpuPlaneSlot {
                images,
                memories,
                views,
                staging,
                staging_mem,
                staging_size: staging_need,
                mapped,
                shape,
                packing,
                top_shift,
                frame_id: None,
                in_flight_mask: 0,
                last_seq: 0,
                initialized: false,
            });
        }

        let slot = self.cpu_pool[idx].as_mut().unwrap();
        let dst = unsafe { std::slice::from_raw_parts_mut(slot.mapped, staging_need as usize) };
        image_quality::write_canonical_into(frame, dst)?;
        let y_bytes = u64::from(w) * u64::from(h) * comp as u64;
        let uv_bytes = u64::from(cw) * u64::from(ch) * comp as u64 * if packed_uv { 2 } else { 1 };
        let offsets = [0, y_bytes, y_bytes + uv_bytes];
        self.cpu_seq = self.cpu_seq.wrapping_add(1);
        slot.frame_id = Some(id);
        slot.in_flight_mask |= 1u8 << flight;
        slot.last_seq = self.cpu_seq;
        Ok((
            idx,
            Some(PendingUpload {
                cpu_slot: idx,
                offsets,
                widths: shape.widths,
                heights: shape.heights,
                packed_uv,
            }),
            slot.views,
            top_shift,
        ))
    }

    #[allow(clippy::too_many_arguments)]
    fn resolve_source(
        &mut self,
        device: &ash::Device,
        mem_type: &impl Fn(u32, vk::MemoryPropertyFlags) -> Res<u32>,
        flight: usize,
        frame: &Frame,
        locked: &mut Vec<usize>,
        uploads: &mut Vec<PendingUpload>,
        wait_sems: &mut Vec<(vk::Semaphore, u64)>,
        gpu_leases: &mut Vec<rpv_vkvideo::GpuFrame>,
    ) -> Res<([vk::ImageView; 3], [u32; 2], bool, bool)> {
        match frame {
            Frame::Gpu(g) => {
                if !wait_sems
                    .iter()
                    .any(|&(s, v)| s == g.ready.0 && v >= g.ready.1)
                {
                    if let Some(existing) = wait_sems.iter_mut().find(|(s, _)| *s == g.ready.0) {
                        existing.1 = existing.1.max(g.ready.1);
                    } else {
                        wait_sems.push(g.ready);
                    }
                }
                gpu_leases.push(g.clone());
                let top_shift = g.format != vk::Format::G8_B8R8_2PLANE_420_UNORM;
                Ok(([g.luma, g.chroma, g.chroma], g.crop, true, top_shift))
            }
            Frame::Cpu(c) => {
                let (idx, up, views, top_shift) =
                    self.acquire_cpu_slot(device, mem_type, flight, c, locked)?;
                locked.push(idx);
                if let Some(u) = up {
                    uploads.push(u);
                }
                let packed_uv = matches!(
                    image_quality::layout(c.format).0,
                    Packing::Nv12 | Packing::P010
                );
                Ok((views, [0, 0], packed_uv, top_shift))
            }
        }
    }

    pub(super) fn prepare_deinterlace(
        &mut self,
        device: &ash::Device,
        mem_type: &impl Fn(u32, vk::MemoryPropertyFlags) -> Res<u32>,
        flight: usize,
        cur: &Frame,
        req: &DeintRequest<'_>,
        run_comb: bool,
    ) -> Res<PreparedDeint> {
        let shape = OutShape::from_frame(cur)?;
        let out_views = self.ensure_out_slot(device, mem_type, flight, shape)?;

        let mut locked = Vec::with_capacity(3);
        let mut uploads = Vec::with_capacity(3);
        let mut wait_sems = Vec::with_capacity(3);
        let mut gpu_leases = Vec::with_capacity(3);

        let (cur_views, cur_crop, cur_packed, cur_top) = self.resolve_source(
            device,
            mem_type,
            flight,
            cur,
            &mut locked,
            &mut uploads,
            &mut wait_sems,
            &mut gpu_leases,
        )?;

        let compat = |other: &Frame| -> bool {
            let Ok(os) = OutShape::from_frame(other) else {
                return false;
            };
            os == shape
                && matches!(
                    (cur, other),
                    (Frame::Gpu(_), Frame::Gpu(_)) | (Frame::Cpu(_), Frame::Cpu(_))
                )
        };

        let mut prev_views = cur_views;
        let mut has_prev = false;
        if let Some(prev) = req.prev.filter(|f| compat(f)) {
            let (v, _, _, _) = self.resolve_source(
                device,
                mem_type,
                flight,
                prev,
                &mut locked,
                &mut uploads,
                &mut wait_sems,
                &mut gpu_leases,
            )?;
            prev_views = v;
            has_prev = true;
        }

        let mut next_views = cur_views;
        let mut has_next = false;
        if let Some(next) = req.next.filter(|f| compat(f)) {
            let (v, _, _, _) = self.resolve_source(
                device,
                mem_type,
                flight,
                next,
                &mut locked,
                &mut uploads,
                &mut wait_sems,
                &mut gpu_leases,
            )?;
            next_views = v;
            has_next = true;
        }

        let temporal_flags = u32::from(has_prev) | (u32::from(has_next) << 1);
        let mut params = [DeintParams {
            width: 0,
            height: 0,
            crop_x: 0,
            crop_y: 0,
            depth: shape.depth,
            channel: 0,
            top_shift: u32::from(cur_top),
            parity: u32::from(req.parity & 1),
            is_first_field: u32::from(req.is_first_field),
            temporal_flags,
            out_offset_words: 0,
            out_row_words: 0,
        }; 3];
        let mut plane_views = [[vk::ImageView::null(); 3]; 3];
        for i in 0..3 {
            let (cx, cy) = if i == 0 {
                (cur_crop[0], cur_crop[1])
            } else {
                (cur_crop[0] >> shape.sub[0], cur_crop[1] >> shape.sub[1])
            };
            let channel = if i > 0 && cur_packed { i as u32 } else { 0 };
            params[i] = DeintParams {
                width: shape.widths[i],
                height: shape.heights[i],
                crop_x: cx,
                crop_y: cy,
                depth: shape.depth,
                channel,
                top_shift: u32::from(cur_top),
                parity: u32::from(req.parity & 1),
                is_first_field: u32::from(req.is_first_field),
                temporal_flags,
                out_offset_words: shape.plane_offset_words(i),
                out_row_words: shape.row_words(i),
            };
            plane_views[i] = [prev_views[i], cur_views[i], next_views[i]];
        }

        let src_layout = if matches!(cur, Frame::Gpu(_)) {
            vk::ImageLayout::GENERAL
        } else {
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL
        };

        let comb_probe = run_comb.then(|| PreparedComb {
            slot: flight,
            src_layout,
            prev_view: prev_views[0],
            cur_view: cur_views[0],
            params: DeintParams {
                temporal_flags: u32::from(has_prev),
                ..params[0]
            },
            gpu_leases: Vec::new(),
            wait_sems: Vec::new(),
        });

        Ok(PreparedDeint {
            views: out_views,
            slot: flight,
            shape,
            src_layout,
            params,
            plane_views,
            uploads,
            wait_sems,
            gpu_leases,
            comb_probe,
        })
    }

    pub(super) fn prepare_comb_probe(
        &mut self,
        flight: usize,
        cur: &rpv_vkvideo::GpuFrame,
        prev: Option<&rpv_vkvideo::GpuFrame>,
    ) -> Res<PreparedComb> {
        let depth = if cur.format == vk::Format::G8_B8R8_2PLANE_420_UNORM {
            8u32
        } else {
            10u32
        };
        let top_shift = depth > 8;
        let mut wait_sems = vec![cur.ready];
        let mut gpu_leases = vec![cur.clone()];
        let mut prev_view = cur.luma;
        let mut has_prev = false;
        if let Some(p) = prev
            .filter(|p| p.width == cur.width && p.height == cur.height && p.format == cur.format)
        {
            if let Some(existing) = wait_sems.iter_mut().find(|(s, _)| *s == p.ready.0) {
                existing.1 = existing.1.max(p.ready.1);
            } else {
                wait_sems.push(p.ready);
            }
            gpu_leases.push(p.clone());
            prev_view = p.luma;
            has_prev = true;
        }
        Ok(PreparedComb {
            slot: flight,
            src_layout: vk::ImageLayout::GENERAL,
            prev_view,
            cur_view: cur.luma,
            params: DeintParams {
                width: cur.width,
                height: cur.height,
                crop_x: cur.crop[0],
                crop_y: cur.crop[1],
                depth,
                channel: 0,
                top_shift: u32::from(top_shift),
                parity: 0,
                is_first_field: 1,
                temporal_flags: u32::from(has_prev),
                out_offset_words: 0,
                out_row_words: 0,
            },
            gpu_leases,
            wait_sems,
        })
    }

    pub(super) unsafe fn record_comb_probe(
        &mut self,
        device: &ash::Device,
        cb: vk::CommandBuffer,
        probe: &PreparedComb,
    ) {
        let slot = probe.slot;
        let (comb_buf, _, _) = self.comb_bufs[slot];
        let img_infos = [
            vk::DescriptorImageInfo::default()
                .image_view(probe.prev_view)
                .image_layout(probe.src_layout),
            vk::DescriptorImageInfo::default()
                .image_view(probe.cur_view)
                .image_layout(probe.src_layout),
        ];
        let buf_info = [vk::DescriptorBufferInfo::default()
            .buffer(comb_buf)
            .range(16)];
        let writes = [
            vk::WriteDescriptorSet::default()
                .dst_set(self.comb_sets[slot])
                .dst_binding(0)
                .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                .image_info(&img_infos[0..1]),
            vk::WriteDescriptorSet::default()
                .dst_set(self.comb_sets[slot])
                .dst_binding(1)
                .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                .image_info(&img_infos[1..2]),
            vk::WriteDescriptorSet::default()
                .dst_set(self.comb_sets[slot])
                .dst_binding(4)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(&buf_info),
        ];
        unsafe {
            device.update_descriptor_sets(&writes, &[]);
            device.cmd_fill_buffer(cb, comb_buf, 0, 16, 0);
            let clear_barrier = [vk::MemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::TRANSFER)
                .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                .dst_access_mask(vk::AccessFlags2::SHADER_READ | vk::AccessFlags2::SHADER_WRITE)];
            device.cmd_pipeline_barrier2(
                cb,
                &vk::DependencyInfo::default().memory_barriers(&clear_barrier),
            );
            device.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, self.comb_pipeline);
            device.cmd_bind_descriptor_sets(
                cb,
                vk::PipelineBindPoint::COMPUTE,
                self.comb_layout,
                0,
                &[self.comb_sets[slot]],
                &[],
            );
            device.cmd_push_constants(
                cb,
                self.comb_layout,
                vk::ShaderStageFlags::COMPUTE,
                0,
                probe.params.as_bytes(),
            );
            device.cmd_dispatch(
                cb,
                probe.params.width.div_ceil(16),
                probe.params.height.div_ceil(16),
                1,
            );
            let host_barrier = [vk::MemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                .src_access_mask(vk::AccessFlags2::SHADER_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::HOST)
                .dst_access_mask(vk::AccessFlags2::HOST_READ)];
            device.cmd_pipeline_barrier2(
                cb,
                &vk::DependencyInfo::default().memory_barriers(&host_barrier),
            );
        }
        self.retained_gpu[slot].extend(probe.gpu_leases.iter().cloned());
        self.comb_pending[slot] = true;
    }

    pub(super) unsafe fn record_deinterlace(
        &mut self,
        device: &ash::Device,
        cb: vk::CommandBuffer,
        prep: &PreparedDeint,
    ) {
        let slot = prep.slot;
        let sub = vk::ImageSubresourceRange::default()
            .aspect_mask(vk::ImageAspectFlags::COLOR)
            .level_count(1)
            .layer_count(1);
        let layers = vk::ImageSubresourceLayers::default()
            .aspect_mask(vk::ImageAspectFlags::COLOR)
            .layer_count(1);

        // 1. Upload any newly staged CPU planes.
        if !prep.uploads.is_empty() {
            let mut pre_barriers = Vec::with_capacity(prep.uploads.len() * 3);
            for up in &prep.uploads {
                let s = self.cpu_pool[up.cpu_slot].as_ref().unwrap();
                let count = if up.packed_uv { 2 } else { 3 };
                for i in 0..count {
                    pre_barriers.push(
                        vk::ImageMemoryBarrier2::default()
                            .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                            .src_access_mask(if s.initialized {
                                vk::AccessFlags2::SHADER_READ
                            } else {
                                vk::AccessFlags2::NONE
                            })
                            .dst_stage_mask(vk::PipelineStageFlags2::TRANSFER)
                            .dst_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                            .old_layout(if s.initialized {
                                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL
                            } else {
                                vk::ImageLayout::UNDEFINED
                            })
                            .new_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
                            .image(s.images[i])
                            .subresource_range(sub),
                    );
                }
            }
            unsafe {
                device.cmd_pipeline_barrier2(
                    cb,
                    &vk::DependencyInfo::default().image_memory_barriers(&pre_barriers),
                );
            }
            let mut post_barriers = Vec::with_capacity(pre_barriers.len());
            for up in &prep.uploads {
                let s = self.cpu_pool[up.cpu_slot].as_mut().unwrap();
                let count = if up.packed_uv { 2 } else { 3 };
                for i in 0..count {
                    let region = [vk::BufferImageCopy::default()
                        .buffer_offset(up.offsets[i])
                        .image_subresource(layers)
                        .image_extent(vk::Extent3D {
                            width: up.widths[i],
                            height: up.heights[i],
                            depth: 1,
                        })];
                    unsafe {
                        device.cmd_copy_buffer_to_image(
                            cb,
                            s.staging,
                            s.images[i],
                            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                            &region,
                        );
                    }
                    post_barriers.push(
                        vk::ImageMemoryBarrier2::default()
                            .src_stage_mask(vk::PipelineStageFlags2::TRANSFER)
                            .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                            .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                            .dst_access_mask(vk::AccessFlags2::SHADER_READ)
                            .old_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
                            .new_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
                            .image(s.images[i])
                            .subresource_range(sub),
                    );
                }
                s.initialized = true;
            }
            unsafe {
                device.cmd_pipeline_barrier2(
                    cb,
                    &vk::DependencyInfo::default().image_memory_barriers(&post_barriers),
                );
            }
        }

        // 2. Dispatch BWDIF for all 3 planes into the per-slot output buffer.
        let (out_buf, _, out_sz) = self.out_bufs[slot].unwrap();
        unsafe {
            device.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, self.bwdif_pipeline);
        }
        for i in 0..3 {
            let set = self.bwdif_sets[slot * 3 + i];
            let views = prep.plane_views[i];
            let img_infos = [
                vk::DescriptorImageInfo::default()
                    .image_view(views[0])
                    .image_layout(prep.src_layout),
                vk::DescriptorImageInfo::default()
                    .image_view(views[1])
                    .image_layout(prep.src_layout),
                vk::DescriptorImageInfo::default()
                    .image_view(views[2])
                    .image_layout(prep.src_layout),
            ];
            let buf_info = [vk::DescriptorBufferInfo::default()
                .buffer(out_buf)
                .range(out_sz)];
            let writes = [
                vk::WriteDescriptorSet::default()
                    .dst_set(set)
                    .dst_binding(0)
                    .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                    .image_info(&img_infos[0..1]),
                vk::WriteDescriptorSet::default()
                    .dst_set(set)
                    .dst_binding(1)
                    .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                    .image_info(&img_infos[1..2]),
                vk::WriteDescriptorSet::default()
                    .dst_set(set)
                    .dst_binding(2)
                    .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                    .image_info(&img_infos[2..3]),
                vk::WriteDescriptorSet::default()
                    .dst_set(set)
                    .dst_binding(3)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .buffer_info(&buf_info),
            ];
            unsafe {
                device.update_descriptor_sets(&writes, &[]);
                device.cmd_bind_descriptor_sets(
                    cb,
                    vk::PipelineBindPoint::COMPUTE,
                    self.bwdif_layout,
                    0,
                    &[set],
                    &[],
                );
                device.cmd_push_constants(
                    cb,
                    self.bwdif_layout,
                    vk::ShaderStageFlags::COMPUTE,
                    0,
                    prep.params[i].as_bytes(),
                );
                device.cmd_dispatch(
                    cb,
                    prep.params[i].out_row_words.div_ceil(8),
                    prep.params[i].height.div_ceil(8),
                    1,
                );
            }
        }

        // 3. Copy output buffer into 3 planar SHADER_READ_ONLY_OPTIMAL images.
        let out_slot = self.out_slots[slot].as_mut().unwrap();
        let old_layout = if out_slot.initialized {
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL
        } else {
            vk::ImageLayout::UNDEFINED
        };
        let mem_barrier = [vk::MemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
            .src_access_mask(vk::AccessFlags2::SHADER_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::TRANSFER)
            .dst_access_mask(vk::AccessFlags2::TRANSFER_READ)];
        let pre_out = out_slot.images.map(|img| {
            vk::ImageMemoryBarrier2::default()
                .src_stage_mask(
                    vk::PipelineStageFlags2::COMPUTE_SHADER
                        | vk::PipelineStageFlags2::FRAGMENT_SHADER,
                )
                .src_access_mask(if out_slot.initialized {
                    vk::AccessFlags2::SHADER_READ
                } else {
                    vk::AccessFlags2::NONE
                })
                .dst_stage_mask(vk::PipelineStageFlags2::TRANSFER)
                .dst_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                .old_layout(old_layout)
                .new_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
                .image(img)
                .subresource_range(sub)
        });
        unsafe {
            device.cmd_pipeline_barrier2(
                cb,
                &vk::DependencyInfo::default()
                    .memory_barriers(&mem_barrier)
                    .image_memory_barriers(&pre_out),
            );
            for i in 0..3 {
                let comp = if prep.shape.depth == 8 { 1u32 } else { 2u32 };
                let row_len_px = prep.shape.row_words(i) * (4 / comp);
                let byte_off = u64::from(prep.shape.plane_offset_words(i)) * 4;
                device.cmd_copy_buffer_to_image(
                    cb,
                    out_buf,
                    out_slot.images[i],
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    &[vk::BufferImageCopy::default()
                        .buffer_offset(byte_off)
                        .buffer_row_length(row_len_px)
                        .image_subresource(layers)
                        .image_extent(vk::Extent3D {
                            width: prep.shape.widths[i],
                            height: prep.shape.heights[i],
                            depth: 1,
                        })],
                );
            }
            let post_out = out_slot.images.map(|img| {
                vk::ImageMemoryBarrier2::default()
                    .src_stage_mask(vk::PipelineStageFlags2::TRANSFER)
                    .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                    .dst_stage_mask(
                        vk::PipelineStageFlags2::COMPUTE_SHADER
                            | vk::PipelineStageFlags2::FRAGMENT_SHADER,
                    )
                    .dst_access_mask(vk::AccessFlags2::SHADER_READ)
                    .old_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
                    .new_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
                    .image(img)
                    .subresource_range(sub)
            });
            device.cmd_pipeline_barrier2(
                cb,
                &vk::DependencyInfo::default().image_memory_barriers(&post_out),
            );
        }
        out_slot.initialized = true;
        self.retained_gpu[slot].extend(prep.gpu_leases.iter().cloned());

        if let Some(probe) = &prep.comb_probe {
            unsafe {
                self.record_comb_probe(device, cb, probe);
            }
        }
    }
}
