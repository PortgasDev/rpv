//! Neural planning, sliced restoration, paired RIFE, camera RIFE, and async quality shader jobs.
use super::quality::{
    Owner, Quality, Restore, SavedSlot, quality_sync_open_forced, should_compile_quality_async,
};
use super::*;
use rpv::{
    image_quality::{self, Key},
    neural::{
        self, Choice, Content, ContentLatch, Net, NetOff, NeuralKey, Situation, StrengthLatch,
    },
    neural_slices::{self, PairedScheduler, PairedStep, Scheduler},
    plan_cost,
    playback::Frame,
};
use rpv_image_vk::{
    Result as ImageResult,
    graph::Settings,
    production::{DeviceOwner, Input, NeuralNet, PreparedShaders, SourceViews},
};
use std::{cell::RefCell, rc::Rc, sync::Arc};

/// The network side of the quality path: the models loading in the background, the one-time
/// check of the device, and the plan kept across pipeline rebuilds (its memory is the big one).
pub(super) struct NeuralState {
    pub(super) models: Option<Arc<std::sync::OnceLock<neural::Models>>>,
    /// Whether the int8 path works on this device; checked the first time a network is wanted.
    device_ok: Option<bool>,
    /// Networks refused for non-room errors at a source extent, with why.
    pub(super) refused: Vec<(Net, [u32; 2], NetOff)>,
    /// Networks that ran out of room at a specific `(net, source_extent, canvas)` geometry.
    /// Cleared on file change or 250 ms after a window shrink settles.
    pub(super) no_room: Vec<(Net, [u32; 2], [u32; 2])>,
    /// Settle deadline after a window shrink before clearing `no_room`.
    no_room_clear_at: Option<std::time::Instant>,
    /// Networks too slow for this file's frame rate (a step above the slice, or late three frames
    /// in a row): refused until the file changes. More slices than a frame gets draws is `fit`.
    pub(super) slow: Vec<(Net, [u32; 2], NetOff)>,
    /// Why the last decision runs no network (or not yet): none while one runs.
    pub(super) off: Option<NetOff>,
    /// The first network the last decision wanted, given up for this file, and why (the 2x one
    /// before the 1x anime network that runs in its place).
    pub(super) skipped: Option<(Net, NetOff)>,
    /// The file's compression strength as the decision sees it, latched.
    strength: StrengthLatch,
    /// The scan's verdict on the file, latched: unknown until it answers, then it stays.
    pub(super) content: ContentLatch,
    pub(super) plans: Option<(Net, [u32; 2], Rc<RefCell<rpv_nn::Plan>>)>,
    /// The 1x anime shaders compiled by the plan worker.
    pub(super) prepared: Option<Arc<PreparedShaders>>,
    /// Persistent `rpv-nn` shader/pipeline bank shared across plans and files on this GPU.
    pub(super) nn_bank: Option<Arc<rpv_nn::PipelineBank>>,
    /// Small MRU/LRU cache (oldest at index 0) of compiled `PreparedShaders` keyed by `Settings`.
    pub(super) shader_cache: Vec<Arc<PreparedShaders>>,
    /// The cost entry the plan above was made from, when it came from the cache: removed if the
    /// plan proves wrong for the file, so the next open measures again.
    pub(super) cost_entry: Option<std::path::PathBuf>,
    /// The slices of the plan above, its step costs cut for this screen
    /// ([`neural_slices::restoration_cut_for`]); cut anew when the screen changes.
    pub(super) cuts: Vec<std::ops::Range<usize>>,
    /// The step costs of the plan above, measured when it was created or read from the cache.
    pub(super) costs: Vec<f64>,
    /// Draws each source frame gets on this screen, from the player loop (none until known).
    pub(super) frame_draws: Option<u32>,
    /// Time between two presents on this screen, from the same inputs as the draws.
    pub(super) present_ns: Option<u64>,
    /// The step costs of the restoration plans known, kept across files: whether one fits.
    fit: neural_slices::Fit,
    /// Frames whose network finished in time / frames shown classic, from pipelines already gone.
    pub(super) base: (u64, u64),
    /// The frame that follows the one on screen, prepared for the first slice.
    pub(super) next: Option<Next>,
    pub(super) next_seen: Option<u64>,
    next_cpu_scratch: Vec<u8>,
    /// The (network, extent) the picture wants and has no plan for yet.
    pub(super) want: Option<(Net, [u32; 2])>,
    /// The worker creating that plan: self-test, memory and cost of each step, off the render thread.
    pub(super) job: Option<Job>,
    /// Command buffers and fences of the slices, which are submitted on their own after the
    /// refresh's presenting submit; made when the first slice is recorded.
    pub(super) slices: Option<SliceSlots>,
    /// "rife2x": RIFE with its passes and scheduler, the worker building them, and what was
    /// decided for this file and frame size.
    pub(super) paired: Option<Paired>,
    pub(super) paired_job: Option<PairedJob>,
    pub(super) paired_size: Option<[u32; 2]>,
    pub(super) paired_tried: bool,
    /// The paired plan is refused for this file and frame size: its typed reason.
    pub(super) paired_refused: Option<rpv::stats::EngineReason>,
    /// The paired plan could not be built: no models directory or no RIFE manifest.
    pub(super) paired_missing: Option<rpv::stats::EngineReason>,
    /// Why the mode the last `paired_mode` applied is not the setting.
    pub(super) mode_off: Option<rpv::stats::InterpOff>,
    /// This file's `rife2x off` line for a reason of the file (content, HDR, size) was printed.
    pub(super) paired_said: bool,
    /// This file's `rife2x plan` line was printed.
    paired_announced: bool,
    /// This file's restoration decision as "rife2x" reads it ([`neural::rife2x_restoration`]): a
    /// network, no network once final for the file, none until then.
    pub(super) restoration: Option<bool>,
    /// A frame of the open file is drawn (set by `paired_mode`, which runs only for one): the start
    /// screen's black picture does not decide for the file.
    pub(super) file_drawing: bool,
    /// "rife2x" is set aside for a restoration network / was set aside once in this file
    /// ([`neural::beside_step`]): at most one off and one on per file.
    pub(super) paired_aside: bool,
    pub(super) paired_turned: bool,
    /// The file's background scan is over: answered, failed or never started (from the playback,
    /// each refresh). Until then an unknown content may still become anime.
    pub(super) scan_over: bool,
    /// `neural_net`'s answer of this refresh, handed over by its decision.
    pub(super) restoration_net: Option<Net>,
    /// The network the last decision chose for the file and the source extent, its plan ready or
    /// not: what the interpolation beside it reads ([`neural::interp_beside`]).
    pub(super) decided: Option<(Net, [u32; 2])>,
    /// The interpolation mode the last `paired_mode` applied.
    pub(super) interp: rpv::interp::Mode,
    /// The networks of this file the interpolation went off beside, too slow with it
    /// ([`neural::late_step`]); keyed like `slow` and as long lived.
    pub(super) interp_yielded: Vec<(Net, [u32; 2])>,
    /// The clock stood still at the last refresh.
    pub(super) still: bool,
    /// The clock moved again a while before this instant: the card may still be slow.
    pub(super) awake_ns: u64,
    /// The last draw processed a new picture: what the GPU profile writes as `new_frame=1`.
    pub(super) new_picture: bool,
    /// Coexistence with restoration was refused for the current file/size (e.g. insufficient draws
    /// or live late fallback): `Completa` falls back to `Câmera` while keeping restoration on.
    pub(super) paired_co_refused: bool,
    /// Cached RIFE per-step costs read from disk for `size`, so coexistence refusal avoids VRAM alloc.
    paired_cached_costs: Option<([u32; 2], Option<Vec<f64>>)>,
    /// Last logged unified `(net, size, draws)` configuration to avoid duplicate log lines.
    pub(super) unified_logged: Option<(Net, [u32; 2], Option<u32>)>,
    /// Shared RIFE runner retained across `Câmera ↔ Completa` switches at the same source size.
    pub(super) shared_rife: Option<camera_rife::SharedRife>,
    /// Unified `RIFE-Canvas` Camera-mode state machine, planar cache, and `Target::Video` slots.
    pub(super) camera_rife: camera_rife::CameraRife,
    /// Background builder for `SharedRife` in `Mode::Camera` (no `measure_steps`).
    camera_rife_job: Option<CameraRifeJob>,
    /// Set if `CameraRife` fails to build or execute; triggers classic `Motion` fallback.
    pub(super) camera_rife_failed: Option<rpv::stats::EngineReason>,
    pub(super) camera_rife_size: Option<[u32; 2]>,
    /// Current user interpolation setting (used to retain `shared_rife` across `Câmera ↔ Completa`).
    pub(super) interp_setting: rpv::interp::Mode,
    /// In-flight post-present `RestoreFinalize` slice committed once its fence signals.
    pub(super) pending_restore_finalize: Option<(Restore, Option<i64>)>,
    /// Background cold-cache compiler for `PreparedShaders` so cold opens present via `VideoGpu`.
    pub(super) quality_shader_job: Option<QualityShaderJob>,
    /// Cancelled shader jobs kept until finished so threads holding `DeviceContext` never leak.
    pub(super) stale_shader_jobs: Vec<(
        Arc<std::sync::atomic::AtomicBool>,
        std::thread::JoinHandle<()>,
    )>,
    /// Settings whose background shader compile returned a non-cancelled error (run sync fallback).
    pub(super) quality_shader_failed: Option<Settings>,
}
pub enum SynthDraw<'a> {
    Motion(&'a rpv::interp::CanvasSynth, &'a mut rpv_vkvideo::Motion),
    CameraRife(&'a rpv::interp::CameraRifeSynth, &'a Frame, &'a Frame),
}
/// "rife2x": RIFE alone on the file's frames, its two frame passes, its scheduler and the frames
/// it leases. Built by the plan worker; lives with the GPU state.
pub(super) struct Paired {
    scheduler: PairedScheduler,
    frames: PairFrames<rpv_vkvideo::GpuFrame>,
    /// Restoration IDs ready (`[held, ready]`) polled before picking an invented frame.
    restore_ready: Option<[Option<u64>; 2]>,
    /// The run started last: its file frame (a processor one as its device copy), the frame before
    /// it, the time its instants count from and the frame before's (none: the run does not pair).
    run: Option<(rpv_vkvideo::GpuFrame, u64, Option<i64>, Option<i64>)>,
    /// `RPV_RIFE2X_DUMP`, read when the plan is built.
    dump: Option<neural_slices::DumpCadence>,
    /// The cost of every RIFE step, measured when it was built.
    costs: Vec<f64>,
    /// The cost entry those costs came from or were stored in: removed if the plan cannot keep
    /// up, so the next file measures again.
    cost_entry: Option<std::path::PathBuf>,
    /// The `rife2x plan` line for this plan.
    plan_line: String,
    /// With the dump: the runner's source after each input pass (dropped before the runner).
    inputs: Option<DumpInputs>,
    /// "rife2x" is the effective mode: the scheduler runs and slices are submitted. Out of it the
    /// run state is reset and nothing is submitted; the plan stays for when it comes back.
    pub(super) engaged: bool,
    /// Set by `Invented::pick` when an in-flight paired run is abandoned; flushed onto `shared_rife`.
    pending_abandon: bool,
}
/// `RPV_RIFE2X_DUMP`: the runner's source buffer right after each input pass (width x height float
/// quads), copied in that slice into one of two host buffers tagged with the frame's identity, so a
/// dumped pair also writes the two inputs exactly as the runner received them.
struct DumpInputs {
    device: ash::Device,
    host: Vec<(vk::Buffer, vk::DeviceMemory)>,
    ids: [Option<u64>; 2],
    pub(super) next: usize,
    bytes: u64,
}
impl DumpInputs {
    fn new(device: &ash::Device, bytes: u64, kind: impl Fn(u32) -> Res<u32>) -> Res<DumpInputs> {
        let mut out = DumpInputs {
            device: device.clone(),
            host: Vec::new(),
            ids: [None; 2],
            next: 0,
            bytes,
        };
        for _ in 0..2 {
            let info = vk::BufferCreateInfo::default()
                .size(bytes)
                .usage(vk::BufferUsageFlags::TRANSFER_DST);
            let buffer = unsafe { device.create_buffer(&info, None) }?;
            let req = unsafe { device.get_buffer_memory_requirements(buffer) };
            let memory = kind(req.memory_type_bits).and_then(|kind| {
                let info = vk::MemoryAllocateInfo::default()
                    .allocation_size(req.size)
                    .memory_type_index(kind);
                Ok(unsafe { device.allocate_memory(&info, None) }?)
            });
            let memory = match memory {
                Ok(m) => m,
                Err(e) => {
                    unsafe { device.destroy_buffer(buffer, None) };
                    return Err(e);
                }
            };
            out.host.push((buffer, memory));
            unsafe { device.bind_buffer_memory(buffer, memory, 0) }?;
        }
        Ok(out)
    }
    /// Records the copy of `source` (just written by the input pass of frame `id`) into the next
    /// host buffer.
    unsafe fn record(&mut self, cb: vk::CommandBuffer, source: vk::Buffer, id: u64) {
        let k = self.next;
        self.next ^= 1;
        self.ids[k] = Some(id);
        let d = &self.device;
        let before = [vk::MemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
            .src_access_mask(vk::AccessFlags2::SHADER_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::TRANSFER)
            .dst_access_mask(vk::AccessFlags2::TRANSFER_READ)];
        // The next input pass rewrites the source after this read; the host reads the copy.
        let after = [vk::MemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::TRANSFER)
            .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER | vk::PipelineStageFlags2::HOST)
            .dst_access_mask(vk::AccessFlags2::SHADER_WRITE | vk::AccessFlags2::HOST_READ)];
        let region = [vk::BufferCopy::default().size(self.bytes)];
        unsafe {
            d.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().memory_barriers(&before));
            d.cmd_copy_buffer(cb, source, self.host[k].0, &region);
            d.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().memory_barriers(&after));
        }
    }
    /// The input of frame `id`, if it is one of the last two copied (their slices have completed).
    fn read(&self, id: u64) -> Res<Option<Vec<u8>>> {
        let Some(k) = self.ids.iter().position(|&i| i == Some(id)) else {
            return Ok(None);
        };
        let memory = self.host[k].1;
        let d = &self.device;
        let at = unsafe { d.map_memory(memory, 0, self.bytes, vk::MemoryMapFlags::empty()) }?;
        let bytes =
            unsafe { std::slice::from_raw_parts(at as *const u8, self.bytes as usize) }.to_vec();
        unsafe { d.unmap_memory(memory) };
        Ok(Some(bytes))
    }
}
impl Drop for DumpInputs {
    fn drop(&mut self) {
        for &(buffer, memory) in &self.host {
            unsafe {
                self.device.destroy_buffer(buffer, None);
                self.device.free_memory(memory, None);
            }
        }
    }
}
/// Shared RIFE runner and the measured or cached step costs.
type PairedParts = (camera_rife::SharedRife, plan_cost::PairedCosts);
pub(super) struct QualityShaderJob {
    pub(super) settings: Settings,
    pub(super) done: std::sync::mpsc::Receiver<rpv_image_vk::Result<Arc<PreparedShaders>>>,
    pub(super) stop: Arc<std::sync::atomic::AtomicBool>,
    pub(super) thread: std::thread::JoinHandle<()>,
}
struct CameraRifeJob {
    size: [u32; 2],
    done: std::sync::mpsc::Receiver<Result<camera_rife::SharedRife, String>>,
    stop: Arc<std::sync::atomic::AtomicBool>,
    thread: std::thread::JoinHandle<()>,
}
pub(super) struct PairedJob {
    size: [u32; 2],
    done: std::sync::mpsc::Receiver<Result<PairedParts, String>>,
    /// Checked between the build's stages and its measured runs: quit, close and a size change
    /// do not wait for the whole build.
    stop: Arc<std::sync::atomic::AtomicBool>,
    thread: std::thread::JoinHandle<()>,
}
/// The frames "rife2x" leases: the pool frame being written for an instant `(before, id,
/// eighths)` of a pair, the instants ready, and the file frame the last input pass read (held until
/// its slice completes).
pub(super) struct PairFrames<T> {
    pub(super) writing: Option<(u64, u64, u32, T)>,
    pub(super) ready: std::collections::VecDeque<(u64, u64, u32, T)>,
    pub(super) input: Option<T>,
}
impl<T> Default for PairFrames<T> {
    fn default() -> Self {
        Self {
            writing: None,
            ready: Default::default(),
            input: None,
        }
    }
}
impl<T: Clone> PairFrames<T> {
    /// Every slice submitted is complete; `ready` is what the scheduler handed out then.
    pub(super) fn completed(&mut self, ready: Option<neural_slices::Ready>) {
        self.input = None;
        let Some(r) = ready else {
            return;
        };
        if let Some((b, i, e, f)) = self.writing.take()
            && (b, i, e) == (r.before, r.id, r.eighths)
        {
            self.ready.push_back((b, i, e, f));
            // The scheduler remembers eight ready instants.
            while self.ready.len() > 8 {
                self.ready.pop_front();
            }
        }
    }
    /// Releases the ready instants whose pair's first frame is neither on screen nor ahead, and
    /// returns the frame of the latest instant up to `want` of the pair beside `on_screen`
    /// ([`neural_slices::shown_pair`]).
    pub(super) fn shown(
        &mut self,
        on_screen: u64,
        ahead: [Option<u64>; 3],
        ahead_kind: [Option<neural_slices::PairKind>; 3],
        want: Option<u32>,
    ) -> Option<T> {
        self.ready
            .retain(|(b, ..)| *b == on_screen || ahead.contains(&Some(*b)));
        let pair = neural_slices::shown_pair(on_screen, ahead, ahead_kind)?;
        let want = want?;
        self.ready
            .iter()
            .filter(|&&(b, i, e, _)| (b, i) == pair && e <= want)
            .max_by_key(|&&(_, _, e, _)| e)
            .map(|(.., f)| f.clone())
    }
}
impl rpv::interp::Invented for Paired {
    /// Beside a restoration network every pair gets only its middle instant: the invented picture
    /// ahead is restored as one frame.
    fn phased(&self) -> bool {
        self.restore_ready.is_none()
    }
    fn pick(
        &mut self,
        on_screen: u64,
        ahead: [Option<u64>; 3],
        ahead_kind: [Option<neural_slices::PairKind>; 3],
        want: Option<u32>,
        paused: bool,
    ) -> Option<rpv_vkvideo::GpuFrame> {
        let frame = self.frames.shown(on_screen, ahead, ahead_kind, want);
        let restored_ok = match (self.restore_ready, &frame) {
            (Some(ids), Some(f)) => ids.contains(&Some(f.identity())),
            (Some(_), None) => false,
            (None, _) => true,
        };
        let pick = self.scheduler.frame_kinds_gated(
            on_screen,
            ahead,
            ahead_kind,
            want,
            paused,
            restored_ok,
        );
        if pick.abandoned {
            self.pending_abandon = true;
            self.frames.writing = None;
            self.frames.input = None;
        }
        frame.filter(|_| pick.adopt == neural_slices::Adopt::Invented)
    }
}
/// The decode of `g` completes before a slice reads its planes.
pub(super) fn decode_wait(g: &rpv_vkvideo::GpuFrame) -> vk::SemaphoreSubmitInfo<'static> {
    vk::SemaphoreSubmitInfo::default()
        .semaphore(g.ready.0)
        .value(g.ready.1)
        .stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
}
/// The paired plan, the way the worker makes it: RIFE from the bundle (or an existing `SharedRife`
/// reused from `Mode::Camera`), its two frame passes, and the cost of each RIFE step.
#[allow(clippy::too_many_arguments)]
fn build_paired(
    owner: Arc<dyn DeviceOwner>,
    queue: vk::Queue,
    family: u32,
    bits: u32,
    manifest: &std::path::Path,
    hash: &[u8; 32],
    size: [u32; 2],
    costs: Option<(plan_cost::Cache, plan_cost::Key)>,
    shared_bank: Option<Arc<rpv_nn::PipelineBank>>,
    existing: Option<camera_rife::SharedRife>,
    stop: &std::sync::atomic::AtomicBool,
) -> Result<PairedParts, String> {
    use std::sync::atomic::Ordering::Relaxed;
    let e = |e: rpv_nn::Error| e.to_string();
    let closing = || {
        stop.load(Relaxed)
            .then(|| "the player is closing or the size changed".to_string())
            .map_or(Ok(()), Err)
    };
    closing()?;
    let mut shared = match existing {
        Some(mut s) if s.size == size => {
            s.reset();
            s
        }
        _ => camera_rife::build_shared_rife(owner, manifest, hash, size, shared_bank, stop)?,
    };
    let steps = shared.rife.steps();
    let budget = neural_slices::slice_budget_ms(true);
    let rife = std::cell::RefCell::new(&mut shared.rife);
    let costs = plan_cost::paired_costs_banded(
        costs.as_ref(),
        steps,
        budget,
        |counts| {
            let mut r = rife.borrow_mut();
            r.split_bands(counts).map_err(e)?;
            Ok(r.steps())
        },
        || {
            closing()?;
            let mut r = rife.borrow_mut();
            r.push(true);
            for _ in 0..10 {
                closing()?;
                r.measure_steps(queue, family, bits, 1, 1).map_err(e)?;
            }
            let mut samples = Vec::with_capacity(15);
            for _ in 0..15 {
                closing()?;
                samples.push(r.measure_steps(queue, family, bits, 0, 1).map_err(e)?);
            }
            r.reset();
            let minimum = neural_slices::min_steps(&samples);
            if tracing() {
                let total = |v: &[f64]| v.iter().sum::<f64>();
                let runs: Vec<String> =
                    samples.iter().map(|s| format!("{:.2}", total(s))).collect();
                eprintln!(
                    "rpv: rife2x measure {}x{} min_ms={:.2} median_ms={:.2} runs_ms={}",
                    size[0],
                    size[1],
                    total(&minimum),
                    total(&neural_slices::median_steps(&samples)),
                    runs.join(","),
                );
            }
            Ok::<_, String>(minimum)
        },
    )?;
    let _ = rife;
    Ok((shared, costs))
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum SliceOwner {
    Restore,
    RestoreFinalize,
    Paired,
    CameraRife,
}
/// Rotating command buffers and fences for the slice submits.
pub(super) struct SliceSlots {
    pub(super) cmds: Vec<vk::CommandBuffer>,
    pub(super) fences: Vec<vk::Fence>,
    pub(super) next: usize,
    /// The last slice slot submitted and its owner, not yet seen complete.
    pub(super) pending: Option<(usize, SliceOwner)>,
    /// Per slot: its fence is signaled or belongs to a submit that was accepted. A fence reset for a
    /// submit that then failed is never signaled: no wait may block on it.
    pub(super) waitable: [bool; SLICE_SLOTS],
}
impl SliceSlots {
    /// The fences a wait may block on (see `waitable`).
    fn waitable_fences(&self) -> Vec<vk::Fence> {
        self.fences
            .iter()
            .zip(self.waitable)
            .filter_map(|(&f, ok)| ok.then_some(f))
            .collect()
    }

    pub(super) fn wait_then_take(
        &mut self,
        fail_on_error: bool,
        wait: impl FnOnce(&[vk::Fence]) -> Result<(), vk::Result>,
    ) -> Result<Option<(usize, SliceOwner)>, vk::Result> {
        let fences = self.waitable_fences();
        if !fences.is_empty()
            && let Err(error) = wait(&fences)
            && fail_on_error
        {
            return Err(error);
        }
        Ok(self.pending.take())
    }
}
pub(super) const SLICE_SLOTS: usize = 3;
// `FrameIn` rewrites one of its `FRAME_IN_SETS` descriptor sets per recording, in turn, so the set it
// rewrites was last used `FRAME_IN_SETS` recordings ago. It records only in a paired slice, at most once
// per slice command buffer, and `slice_begin` waits for a slot's last submit before reusing it (a fence
// also covers every earlier submit on the queue); a failed submit drops the runner. A recording that old
// is in a slice at least `FRAME_IN_SETS` slices back, complete once `SLICE_SLOTS <= FRAME_IN_SETS`: at
// most `SLICE_SLOTS - 1` recordings are pending, never a set in use.
const _: () = assert!(SLICE_SLOTS <= rpv_nn::FRAME_IN_SETS);
/// What the worker hands back.
struct Done {
    /// Set when the worker ran the device check: whether it passed.
    device_ok: Option<bool>,
    outcome: Result<(rpv_nn::Plan, Vec<f64>), String>,
    /// The cache entry the costs were taken from (none when they were measured).
    cost_entry: Option<std::path::PathBuf>,
    prepared: Option<Arc<PreparedShaders>>,
}
pub(super) struct Job {
    net: Net,
    extent: [u32; 2],
    done: Option<std::sync::mpsc::Receiver<Done>>,
    stop: Arc<std::sync::atomic::AtomicBool>,
    thread: std::thread::JoinHandle<()>,
    accept_prepared: bool,
}
/// A network plan with its slices.
pub(super) type SlicedPlan = (Rc<RefCell<rpv_nn::Plan>>, Vec<std::ops::Range<usize>>);
pub(super) struct Next {
    pub(super) id: u64,
    /// The decoded picture behind it, with interpolation on.
    pub(super) raw: Option<u64>,
    pub(super) cpu: Option<Vec<u8>>,
    pub(super) gpu: Option<Frame>,
    /// The picture on screen itself, held without the network's output.
    pub(super) own: bool,
}
impl NeuralState {
    pub(super) fn new(key: NeuralKey) -> Self {
        Self {
            models: (key != NeuralKey::Off).then(neural::load_in_background),
            device_ok: None,
            refused: vec![],
            no_room: vec![],
            no_room_clear_at: None,
            slow: vec![],
            off: None,
            skipped: None,
            strength: StrengthLatch::default(),
            content: ContentLatch::default(),
            plans: None,
            prepared: None,
            nn_bank: None,
            shader_cache: vec![],
            cost_entry: None,
            cuts: vec![],
            costs: vec![],
            frame_draws: None,
            present_ns: None,
            fit: neural_slices::Fit::default(),
            base: (0, 0),
            next: None,
            next_seen: None,
            next_cpu_scratch: Vec::new(),
            want: None,
            job: None,
            slices: None,
            paired: None,
            paired_job: None,
            paired_size: None,
            paired_tried: false,
            paired_refused: None,
            paired_missing: None,
            mode_off: None,
            paired_said: false,
            paired_announced: false,
            restoration: None,
            file_drawing: false,
            paired_aside: false,
            paired_turned: false,
            scan_over: false,
            restoration_net: None,
            decided: None,
            interp: rpv::interp::Mode::Off,
            interp_yielded: vec![],
            still: false,
            awake_ns: 0,
            new_picture: false,
            paired_co_refused: false,
            paired_cached_costs: None,
            unified_logged: None,
            shared_rife: None,
            camera_rife: camera_rife::CameraRife::default(),
            camera_rife_job: None,
            camera_rife_failed: None,
            camera_rife_size: None,
            interp_setting: rpv::interp::Mode::Off,
            pending_restore_finalize: None,
            quality_shader_job: None,
            stale_shader_jobs: vec![],
            quality_shader_failed: None,
        }
    }
    /// Frees the slice command buffers and fences; the device is idle.
    pub(super) fn destroy_slices(&mut self, device: &ash::Device, pool: vk::CommandPool) {
        self.paired = None;
        self.camera_rife.destroy(device);
        self.shared_rife = None;
        if let Some(slots) = self.slices.take() {
            unsafe {
                device.free_command_buffers(pool, &slots.cmds);
                for f in slots.fences {
                    device.destroy_fence(f, None);
                }
            }
        }
    }
    pub(super) fn take_next_cpu_scratch(&mut self) -> Vec<u8> {
        let mut buf = std::mem::take(&mut self.next_cpu_scratch);
        buf.clear();
        buf
    }
    pub(super) fn recycle_next_cpu_scratch(&mut self, cpu: Option<Vec<u8>>) {
        if let Some(mut buf) = cpu
            && buf.capacity() >= self.next_cpu_scratch.capacity()
        {
            buf.clear();
            self.next_cpu_scratch = buf;
        }
    }
    pub(super) fn set_next(&mut self, next: Option<Next>) {
        if let Some(old) = self.next.take() {
            self.recycle_next_cpu_scratch(old.cpu);
        }
        self.next = next;
    }
    pub(super) fn discard_prepared(&mut self) {
        self.prepared = None;
        if let Some(job) = &mut self.job {
            job.accept_prepared = false;
        }
    }
    pub(super) fn note_no_room(&mut self, net: Net, source: [u32; 2], canvas: [u32; 2]) {
        if !self.no_room.contains(&(net, source, canvas)) {
            self.no_room.push((net, source, canvas));
            // Retry periodically in case external GPU memory pressure clears.
            if self.no_room_clear_at.is_none() {
                self.no_room_clear_at =
                    Some(std::time::Instant::now() + std::time::Duration::from_secs(30));
            }
        }
    }
    pub(super) fn is_no_room(&self, net: Net, source: [u32; 2], canvas: [u32; 2]) -> bool {
        self.no_room.contains(&(net, source, canvas))
    }
    /// Schedules a 250 ms debounced clear of `no_room` whenever the window shrinks.
    pub(super) fn on_window_resize(
        &mut self,
        old: [u32; 2],
        new: [u32; 2],
        now: std::time::Instant,
    ) {
        let old_area = u64::from(old[0]) * u64::from(old[1]);
        let new_area = u64::from(new[0]) * u64::from(new[1]);
        if new_area < old_area && !self.no_room.is_empty() {
            self.no_room_clear_at = Some(now + std::time::Duration::from_millis(250));
        }
    }
    pub(super) fn poll_no_room_debounce(&mut self, now: std::time::Instant) -> bool {
        if self.no_room_clear_at.is_some_and(|at| now >= at) {
            self.no_room_clear_at = None;
            self.no_room.clear();
            return true;
        }
        false
    }
    pub(super) fn cancel_plan(&mut self) {
        self.discard_prepared();
        if let Some(job) = &mut self.job {
            job.stop.store(true, std::sync::atomic::Ordering::Relaxed);
            job.done.take();
        }
    }
    pub(super) fn reap_stale_shader_jobs(&mut self) {
        let mut keep = Vec::new();
        for (stop, thread) in self.stale_shader_jobs.drain(..) {
            if thread.is_finished() {
                let _ = thread.join();
            } else {
                keep.push((stop, thread));
            }
        }
        self.stale_shader_jobs = keep;
    }
    pub(super) fn cancel_quality_shader_job(&mut self) {
        if let Some(job) = self.quality_shader_job.take() {
            job.stop.store(true, std::sync::atomic::Ordering::Relaxed);
            drop(job.done);
            self.stale_shader_jobs.push((job.stop, job.thread));
        }
        self.reap_stale_shader_jobs();
    }
    pub(super) fn signal_stop(&self) {
        use std::sync::atomic::Ordering::Relaxed;
        if let Some(job) = &self.quality_shader_job {
            job.stop.store(true, Relaxed);
        }
        for (stop, _) in &self.stale_shader_jobs {
            stop.store(true, Relaxed);
        }
        if let Some(job) = &self.job {
            job.stop.store(true, Relaxed);
        }
        if let Some(job) = &self.paired_job {
            job.stop.store(true, Relaxed);
        }
        if let Some(job) = &self.camera_rife_job {
            job.stop.store(true, Relaxed);
        }
    }
    pub(super) fn has_compiling_workers(&self) -> bool {
        self.quality_shader_job
            .as_ref()
            .is_some_and(|j| !j.thread.is_finished())
            || self.stale_shader_jobs.iter().any(|(_, t)| !t.is_finished())
            || self.job.as_ref().is_some_and(|j| !j.thread.is_finished())
            || self
                .paired_job
                .as_ref()
                .is_some_and(|j| !j.thread.is_finished())
            || self
                .camera_rife_job
                .as_ref()
                .is_some_and(|j| !j.thread.is_finished())
    }
    /// Waits for the worker, if any, and drops what it made; the device must still be alive.
    pub(super) fn finish(&mut self) {
        if let Some(job) = self.quality_shader_job.take() {
            job.stop.store(true, std::sync::atomic::Ordering::Relaxed);
            drop(job.done);
            let _ = job.thread.join();
        }
        for (stop, thread) in self.stale_shader_jobs.drain(..) {
            stop.store(true, std::sync::atomic::Ordering::Relaxed);
            let _ = thread.join();
        }
        if let Some(job) = self.job.take() {
            job.stop.store(true, std::sync::atomic::Ordering::Relaxed);
            let _ = job.thread.join();
            drop(job.done);
        }
        if let Some(job) = self.paired_job.take() {
            job.stop.store(true, std::sync::atomic::Ordering::Relaxed);
            let _ = job.thread.join();
        }
        if let Some(job) = self.camera_rife_job.take() {
            job.stop.store(true, std::sync::atomic::Ordering::Relaxed);
            let _ = job.thread.join();
        }
    }
    pub(super) fn cache_prepared_shaders(&mut self, shaders: Arc<PreparedShaders>) {
        lru_insert(&mut self.shader_cache, 8, shaders, |a, b| {
            a.settings() == b.settings()
        });
    }
    pub(super) fn take_cached_shaders(&mut self, settings: &Settings) -> Option<Arc<PreparedShaders>> {
        lru_touch(&mut self.shader_cache, |s| s.settings() == settings).map(Arc::clone)
    }
    pub(super) fn has_cached_shaders(&self, settings: &Settings) -> bool {
        self.shader_cache.iter().any(|s| s.settings() == settings)
    }
}
pub(super) fn lru_insert<T>(entries: &mut Vec<T>, cap: usize, item: T, same: impl Fn(&T, &T) -> bool) {
    entries.retain(|existing| !same(existing, &item));
    entries.push(item);
    while entries.len() > cap {
        entries.remove(0);
    }
}
pub(super) fn lru_touch<T>(entries: &mut Vec<T>, matches: impl Fn(&T) -> bool) -> Option<&T> {
    let idx = entries.iter().position(matches)?;
    let hit = entries.remove(idx);
    entries.push(hit);
    entries.last()
}
/// The plan, the way a worker makes it: the device check the first time, the memory, and the
/// cost of each step. Each queue submission takes the submit lock by itself (`Owner`).
struct Request {
    ctx: Arc<rpv_vkvideo::DeviceContext>,
    bank: Arc<rpv_nn::PipelineBank>,
    net: Net,
    fma: bool,
    coop: bool,
    coop_k_tile: u32,
    coop_subgroup: bool,
    storage16: bool,
    has_memory_budget: bool,
    queue: vk::Queue,
    queue_family: u32,
    timestamp_bits: u32,
    model: neural::ValidatedNet,
    extent: [u32; 2],
    present_ns: Option<u64>,
    check_device: bool,
    /// Where the costs of a plan are kept and under which key; none: measure every time.
    costs: Option<(plan_cost::Cache, plan_cost::Key)>,
    prepare_render: Option<Settings>,
}
fn build_plan(r: Request, stop: &std::sync::atomic::AtomicBool) -> Done {
    use std::sync::atomic::Ordering::Relaxed;
    let owner: Arc<dyn DeviceOwner> = Arc::new(Owner {
        ctx: r.ctx,
        fma: r.fma,
        int8: true,
        coop: r.coop,
        coop_k_tile: r.coop_k_tile,
        coop_subgroup: r.coop_subgroup,
        storage16: r.storage16,
        has_memory_budget: r.has_memory_budget,
    });
    let mut device_ok = None;
    if r.check_device {
        let checked = rpv_nn::Plan::probe(&*owner).and_then(|()| {
            rpv_nn::Plan::self_test_cancellable(
                owner.clone(),
                r.queue,
                r.queue_family,
                rpv_nn::Precision::Int8,
                Some(stop),
            )
            .map(|_| ())
        });
        device_ok = Some(checked.is_ok());
        if let Err(e) = checked {
            return Done {
                device_ok,
                outcome: Err(format!("network off, {e}")),
                cost_entry: None,
                prepared: None,
            };
        }
    }
    let mut cost_entry = None;
    let outcome = (|| {
        if stop.load(Relaxed) {
            return Err("network off, the player is closing".to_string());
        }
        let [w, h] = r.extent;
        // `RPV_PROOF_NN_BUDGET_MIB`: a smaller budget, to prove what follows a plan that does not fit.
        let proof_cap = std::env::var("RPV_PROOF_NN_BUDGET_MIB")
            .ok()
            .and_then(|v| v.parse::<u64>().ok())
            .map_or(u64::MAX, |mib| mib << 20);
        let nn_budget = neural::effective_nn_budget(owner.available_vram_bytes(), 0).min(proof_cap);
        let parsed = r
            .model
            .load()
            .map_err(|e| format!("network off at {w}x{h}, {e}"))?;
        let mut plan = rpv_nn::Plan::new_with_bank_options_cancellable(
            owner.clone(),
            &parsed,
            r.extent,
            rpv_nn::Precision::Int8,
            nn_budget,
            r.bank,
            r.net == Net::Restore1xAnime,
            true,
            Some(stop),
        )
        .map_err(|e| format!("network off at {w}x{h}, {e}"))?;
        // Free FP32 `Model::consts` from RAM as soon as weights are uploaded to GPU memory.
        drop(parsed);
        if stop.load(Relaxed) {
            return Err("network off, the player is closing".to_string());
        }
        let measure = |plan: &mut rpv_nn::Plan| {
            // An uncached pass can exceed a display refresh period; batch calibration polls `stop`
            // and yields between small runs while keeping the per-step median.
            plan.measure_step_batches(r.queue, r.queue_family, r.timestamp_bits, 20, 15, 2, || {
                stop.load(Relaxed)
            })
            .map_err(|e| format!("network off, steps not measured: {e}"))
        };
        let store = |counts: &[u32], costs: &[f64]| {
            if !stop.load(Relaxed)
                && let Some((cache, key)) = &r.costs
                && plan_cost::worth_storing(
                    costs,
                    neural_slices::step_ceiling_ms(r.net, r.present_ns),
                )
            {
                let entry = plan_cost::Entry {
                    counts: counts.to_vec(),
                    costs: costs.to_vec(),
                };
                let _ = cache.save(key, &entry);
            }
        };
        // The second time a network is used at a size on this card its measured costs are read
        // back; an entry that does not fit this plan is ignored and the plan is measured.
        let found = r.costs.as_ref().and_then(|(cache, key)| cache.load(key));
        // The decision reads stored costs with the model's steps before any plan exists.
        debug_assert_eq!(plan.steps(), r.model.steps());
        if let plan_cost::Source::Cached(entry) = plan_cost::source(found, plan.steps()) {
            let split = entry.counts.iter().any(|&n| n > 1);
            if split {
                plan.split_bands(&entry.counts)
                    .map_err(|e| format!("network off, steps not split: {e}"))?;
            }
            if plan_cost::costs_fit(&entry, plan.steps()) {
                cost_entry = r.costs.as_ref().map(|(cache, key)| cache.path(key));
                return Ok((plan, entry.costs));
            }
            if split {
                // Already split with the stored counts: the bands' own costs are measured once.
                let costs = measure(&mut plan)?;
                store(&entry.counts, &costs);
                return Ok((plan, costs));
            }
        }
        let mut costs = measure(&mut plan)?;
        // A convolution above the grain is cut into row bands so a slice can end between them;
        // the slicer then gets the bands' own measured costs.
        let counts = rpv_nn::band_counts(&costs, rpv_nn::BAND_GRAIN_MS, rpv_nn::MAX_BANDS);
        if counts.iter().any(|&n| n > 1) {
            if stop.load(Relaxed) {
                return Err("network off, the player is closing".to_string());
            }
            plan.split_bands(&counts)
                .map_err(|e| format!("network off, steps not split: {e}"))?;
            costs = measure(&mut plan)?;
        }
        store(&counts, &costs);
        Ok((plan, costs))
    })();
    let prepared = r.prepare_render.and_then(|settings| {
        if outcome.is_err() || stop.load(Relaxed) {
            return None;
        }
        PreparedShaders::new_cancellable(owner, &settings, Some(stop))
            .ok()
            .map(Arc::new)
    });
    Done {
        device_ok,
        outcome,
        cost_entry,
        prepared,
    }
}
/// One plan shared by every pipeline built over the same source extent.
pub(super) struct SharedPlan(pub(super) Rc<RefCell<rpv_nn::Plan>>);
impl NeuralNet for SharedPlan {
    fn input(&self) -> (vk::Buffer, u64) {
        self.0.borrow().input()
    }
    fn output(&self) -> (vk::Buffer, u64) {
        self.0.borrow().output()
    }
    fn output_pair(&self) -> Option<[(vk::Buffer, u64); 2]> {
        self.0.borrow().output_pair()
    }
    fn output_slot(&self) -> usize {
        self.0.borrow().output_slot()
    }
    fn set_output_slot(&mut self, slot: usize) {
        self.0.borrow_mut().set_output_slot(slot);
    }
    fn preserves_input(&self) -> bool {
        self.0.borrow().preserves_input()
    }
    fn enable_dup_gate(&mut self, flag_buf: vk::Buffer, flag_word: u32) -> ImageResult<()> {
        NeuralNet::enable_dup_gate(&mut *self.0.borrow_mut(), flag_buf, flag_word)
    }
    fn output_size(&self) -> [u32; 3] {
        self.0.borrow().output_size()
    }
    fn luma_only(&self) -> bool {
        self.0.borrow().luma_only()
    }
    fn steps(&self) -> usize {
        self.0.borrow().steps()
    }
    unsafe fn record(
        &mut self,
        cb: vk::CommandBuffer,
        steps: std::ops::Range<usize>,
    ) -> ImageResult<()> {
        unsafe { NeuralNet::record(&mut *self.0.borrow_mut(), cb, steps) }
    }
    unsafe fn record_if_nonzero(
        &mut self,
        cb: vk::CommandBuffer,
        steps: std::ops::Range<usize>,
    ) -> ImageResult<bool> {
        unsafe { NeuralNet::record_if_nonzero(&mut *self.0.borrow_mut(), cb, steps) }
    }
}

impl Gpu {
    /// Complete motion is refused for the open file: its restoration decision is a network that
    /// cannot share the screen budget with "rife2x" (`Completa` struck through). Not yet decided: no.
    pub fn full_motion_refused(&self) -> bool {
        self.rife2x_beside_ro() == neural::Beside::Off
    }
    /// True only when `n.plans` belongs to the exact `(Net, extent)` currently decided for the file.
    fn plan_matches_decided(n: &NeuralState) -> bool {
        plan_entry_matches_decided(
            n.plans.as_ref().map(|(net, ext, _)| (*net, *ext)),
            n.decided,
        )
    }
    /// The network whose plan the unified cut shares the screen with: only a plan that matches the
    /// current decision, else the network decided for the file (its plan not built yet).
    pub(super) fn co_net(n: &NeuralState) -> Option<Net> {
        if Self::plan_matches_decided(n) {
            n.plans.as_ref().map(|(net, ..)| *net)
        } else {
            n.decided.map(|(net, _)| net)
        }
    }
    /// The unified cut of restoration and "rife2x" (`rife`: RIFE's step costs), every caller's:
    /// none beside a network "rife2x" never shares the screen with ([`neural::rife2x_shares_with`]).
    pub(super) fn co_cut(
        n: &NeuralState,
        rife: &[f64],
        draws: Option<u32>,
        interval_ns: Option<u64>,
    ) -> Option<neural_slices::UnifiedCut> {
        if !Self::co_net(n).is_none_or(neural::rife2x_shares_with) {
            return None;
        }
        neural_slices::unified_cut(&n.costs, rife, draws, interval_ns)
    }
    pub(super) fn co_fits_from_state(n: &NeuralState) -> Option<bool> {
        if n.paired_co_refused || !Self::co_net(n).is_none_or(neural::rife2x_shares_with) {
            return Some(false);
        }
        if !Self::plan_matches_decided(n) {
            return None;
        }
        let (draws, interval) = (n.frame_draws?, n.present_ns?);
        if let Some(p) = &n.paired {
            return Some(Self::co_cut(n, &p.costs, Some(draws), Some(interval)).is_some());
        }
        let room = neural_slices::unified_restore_room(&n.costs, Some(draws), Some(interval))?;
        if !room {
            return Some(false);
        }
        if let Some(sz) = n.paired_size
            && let Some((cached_sz, Some(cached))) = &n.paired_cached_costs
            && *cached_sz == sz
            && Self::co_cut(n, cached, Some(draws), Some(interval)).is_none()
        {
            return Some(false);
        }
        Some(true)
    }
    fn rife2x_beside_ro(&self) -> neural::Beside {
        let n = &self.quality_neural;
        if !neural::unified_co_enabled() {
            return neural::rife2x_beside(n.restoration);
        }
        neural::rife2x_beside_unified(n.restoration, Self::co_fits_from_state(n))
    }
    fn rife2x_beside(&mut self, size: Option<[u32; 2]>) -> neural::Beside {
        if !neural::unified_co_enabled() || self.quality_neural.restoration != Some(true) {
            return neural::rife2x_beside(self.quality_neural.restoration);
        }
        if let Some(sz) = size
            && self
                .quality_neural
                .paired_cached_costs
                .as_ref()
                .is_none_or(|(s, _)| *s != sz)
        {
            let cached = self
                .cost_key(neural::rife2x_hash(), sz, true, [0; 32])
                .and_then(|(c, k)| c.load(&k))
                .map(|e| e.costs);
            self.quality_neural.paired_cached_costs = Some((sz, cached));
        }
        self.rife2x_beside_ro()
    }
    /// Recomputes restoration and paired slice budgets/cuts after unified engagement changes or
    /// frame draws change, falling back cleanly if they no longer fit together.
    pub(super) fn sync_unified_cuts(&mut self) {
        let plan_current = Self::plan_matches_decided(&self.quality_neural);
        let can_co = neural::unified_co_enabled()
            && self.paired_engaged()
            && plan_current
            && self.quality_neural.paired.is_some();
        if can_co {
            let cut = {
                let n = &self.quality_neural;
                let p = n.paired.as_ref().unwrap();
                Self::co_cut(n, &p.costs, n.frame_draws, n.present_ns)
            };
            if let Some(cut) = cut {
                let n = &mut self.quality_neural;
                let (net, extent, plan) = n.plans.as_ref().unwrap();
                let (net, extent, plan) = (*net, *extent, plan.clone());
                if let Some(q) = self.pending_2x.as_mut().or(self.quality.as_mut())
                    && q.sliced.as_ref().is_some_and(|p| Rc::ptr_eq(p, &plan))
                    && let Some(s) = q.slicer.as_mut()
                    && n.cuts != cut.restore_cuts
                {
                    s.recut(cut.restore_cuts.clone());
                }
                n.cuts = cut.restore_cuts.clone();
                if let Some(p) = n.paired.as_mut() {
                    p.scheduler
                        .set_budget(cut.rife_budget_ms, cut.rife_budget_ms);
                    let log_key = (net, extent, n.frame_draws);
                    if n.unified_logged != Some(log_key) {
                        eprintln!(
                            "rpv: unified plan {net:?}+rife2x {}x{} draws={:?} restore_slices={} ({:.2} ms) rife_slices={} ({:.2} ms) total_ms={:.2}+{:.2}",
                            extent[0],
                            extent[1],
                            n.frame_draws,
                            n.cuts.len(),
                            cut.restore_budget_ms,
                            cut.rife_slices,
                            cut.rife_budget_ms,
                            n.costs.iter().sum::<f64>(),
                            p.costs.iter().sum::<f64>(),
                        );
                        n.unified_logged = Some(log_key);
                    }
                }
                return;
            }
            self.paired_event(neural_slices::PairedEvent::Mode { rife2x: false });
        }
        if !Self::plan_matches_decided(&self.quality_neural) {
            return;
        }
        let Some((net, extent, plan)) = &self.quality_neural.plans else {
            return;
        };
        let (net, extent, plan) = (*net, *extent, plan.clone());
        let (budget, cuts, old_cuts_len) = {
            let n = &self.quality_neural;
            let Some((budget, cuts)) =
                neural_slices::restoration_cut_for(net, &n.costs, n.frame_draws, n.present_ns)
            else {
                return;
            };
            if cuts == n.cuts {
                return;
            }
            (budget, cuts, n.cuts.len())
        };
        eprintln!(
            "rpv: neural plan {net:?} {}x{} cut anew slices={} budget_ms={budget:.2} (was {}), no rebuild",
            extent[0],
            extent[1],
            cuts.len(),
            old_cuts_len
        );
        if let Some(q) = self.restore_quality_mut()
            && q.sliced.as_ref().is_some_and(|p| Rc::ptr_eq(p, &plan))
            && let Some(s) = q.slicer.as_mut()
        {
            s.recut(cuts.clone());
        }
        self.quality_neural.cuts = cuts;
    }
    /// Takes the worker's result, if it has finished: the plan is kept (the picture switches to it
    /// at the next frame it draws) or the network is refused for that size, said once.
    pub(super) fn neural_poll(&mut self) {
        let Some(job) = self.quality_neural.job.as_ref() else {
            return;
        };
        let Some(done) = job.done.as_ref() else {
            if job.thread.is_finished() {
                let _ = self.quality_neural.job.take().unwrap().thread.join();
            }
            return;
        };
        let got = match done.try_recv() {
            Ok(d) => Some(d),
            Err(std::sync::mpsc::TryRecvError::Empty) => return,
            Err(std::sync::mpsc::TryRecvError::Disconnected) => None,
        };
        let job = self.quality_neural.job.take().unwrap();
        let _ = job.thread.join();
        let refuse = |me: &mut Self, message: String| {
            let why = NetOff::Failed(rpv::stats::EngineReason::classify(&message));
            neural::say_once(message);
            me.quality_neural.refused.push((job.net, job.extent, why));
        };
        let Some(done) = got else {
            refuse(self, "network off, the plan worker failed".into());
            return;
        };
        if let Some(ok) = done.device_ok {
            self.quality_neural.device_ok = Some(ok);
        }
        match done.outcome {
            Ok((plan, costs)) => {
                // A single step above the slice cannot be spread: it would hold up every
                // refresh it runs in, so the network is not used for this file.
                let budget =
                    neural_slices::step_ceiling_ms(job.net, self.quality_neural.present_ns);
                if let Some(big) = costs.iter().find(|c| **c > budget) {
                    neural::say_once(format!(
                        "network off, a step of {big:.2} ms is above the {budget} ms slice"
                    ));
                    let why = NetOff::StepAboveSlice(*big, budget);
                    self.quality_neural.slow.push((job.net, job.extent, why));
                    // Costs that came from the cache and made the plan unusable: measure next time.
                    if let Some(path) = &done.cost_entry {
                        plan_cost::remove(path);
                    }
                    return;
                }
                // The cut for this screen; none fits: the 2 ms cut, and the next decision skips
                // the plan for the candidate that fits.
                let n = &self.quality_neural;
                let (budget, cuts) = neural_slices::restoration_cut_for(
                    job.net,
                    &costs,
                    n.frame_draws,
                    n.present_ns,
                )
                .unwrap_or_else(|| (budget, neural_slices::slices(&costs, budget)));
                eprintln!(
                    "rpv: neural plan {:?} {}x{} steps={} slices={} cached={} budget_ms={:.2} total_ms={:.2} step_ms={:.2?}",
                    job.net,
                    job.extent[0],
                    job.extent[1],
                    costs.len(),
                    cuts.len(),
                    done.cost_entry.is_some(),
                    budget,
                    costs.iter().sum::<f64>(),
                    costs,
                );
                self.quality_neural.plans =
                    Some((job.net, job.extent, Rc::new(RefCell::new(plan))));
                let prepared = done.prepared.filter(|_| job.accept_prepared);
                if let Some(ref shaders) = prepared {
                    self.quality_neural
                        .cache_prepared_shaders(Arc::clone(shaders));
                }
                self.quality_neural.prepared = prepared;
                let n = &mut self.quality_neural;
                n.fit.learn(job.net, job.extent, Some(costs.clone()));
                n.cuts = cuts;
                n.costs = costs;
                self.quality_neural.cost_entry = done.cost_entry;
            }
            Err(message) => refuse(self, message),
        }
    }
    /// Starts the worker for the plan the picture wants, once the pipeline that may hold the
    /// previous plan is gone (its memory goes first). Nothing here waits.
    pub(super) fn neural_pump(&mut self, key: &Key) {
        // One worker measures on the queue at a time: this one waits for the paired build.
        if self.quality_neural.job.is_some() || self.quality_neural.paired_job.is_some() {
            return;
        }
        let Some((net, extent)) = self.quality_neural.want.take() else {
            return;
        };
        // Quality beats interpolation: free RIFE VRAM first if free device memory is tight.
        if self.quality_neural.paired.is_some()
            && !neural::vram_has_room(self.available_vram_bytes(), 0, 256 << 20)
        {
            self.paired_drop();
        }
        let Some(ctx) = self.decode_context.clone() else {
            return;
        };
        let Some(model) = self
            .quality_neural
            .models
            .as_ref()
            .and_then(|m| m.get())
            .and_then(|m| m.get(net))
            .cloned()
        else {
            return;
        };
        let bank = match self.ensure_nn_bank() {
            Ok(b) => b,
            Err(message) => {
                let why = NetOff::Failed(rpv::stats::EngineReason::classify(&message));
                neural::say_once(message);
                self.quality_neural.refused.push((net, extent, why));
                return;
            }
        };
        self.quality_neural.plans = None;
        self.quality_neural.prepared = None;
        let timestamp_bits = self.timestamp_bits();
        let costs = self.cost_key(neural::net_hash(net), extent, false, model.plan_layout());
        let prepare_render = {
            let mut k = key.clone();
            k.set_neural(true, net.is_2x())
                .then_some(k.settings)
                .filter(|cand| !self.quality_neural.has_cached_shaders(cand))
        };
        let request = Request {
            ctx,
            bank,
            net,
            fma: self.quality_fma,
            coop: self.quality_coop,
            coop_k_tile: self.quality_coop_k_tile,
            coop_subgroup: self.quality_coop_subgroup,
            storage16: self.quality_storage16,
            has_memory_budget: self.has_memory_budget,
            queue: self.queue,
            queue_family: self.queue_family,
            timestamp_bits,
            model,
            extent,
            present_ns: self.quality_neural.present_ns,
            check_device: self.quality_neural.device_ok.is_none(),
            costs,
            prepare_render,
        };
        let (tx, done) = std::sync::mpsc::channel();
        let stop = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let flag = stop.clone();
        match std::thread::Builder::new()
            .name("rpv-nn-plan".into())
            .spawn(move || {
                let _ = tx.send(build_plan(request, &flag));
            }) {
            Ok(thread) => {
                self.quality_neural.job = Some(Job {
                    net,
                    extent,
                    done: Some(done),
                    stop,
                    thread,
                    accept_prepared: true,
                });
            }
            Err(e) => {
                let message = format!("network off, no thread for the plan: {e}");
                let why = NetOff::Failed(rpv::stats::EngineReason::classify(&message));
                neural::say_once(message);
                self.quality_neural.refused.push((net, extent, why));
            }
        }
    }
    fn timestamp_bits(&self) -> u32 {
        unsafe {
            self.instance
                .get_physical_device_queue_family_properties(self.pdev)
        }
        .get(self.queue_family as usize)
        .map_or(0, |f| f.timestamp_valid_bits)
    }
    /// The plan-cost cache and the key of `model` at `extent` on this card; `paired`: the "rife2x"
    /// plan's entry (another file than any restoration plan's).
    fn cost_key(
        &self,
        model: Option<[u8; 32]>,
        extent: [u32; 2],
        paired: bool,
        plan_layout: [u8; 32],
    ) -> Option<(plan_cost::Cache, plan_cost::Key)> {
        let properties = unsafe { self.instance.get_physical_device_properties(self.pdev) };
        plan_cost::cache_dir().zip(model).map(|(dir, model)| {
            let cache = plan_cost::Cache::new(dir);
            static PRUNED: std::sync::Once = std::sync::Once::new();
            PRUNED.call_once(|| {
                let _ = cache.prune_stale();
            });
            (
                cache,
                plan_cost::Key {
                    model,
                    extent,
                    precision: rpv_nn::Precision::Int8,
                    device: properties
                        .device_name_as_c_str()
                        .map(|n| n.to_string_lossy().into_owned())
                        .unwrap_or_default(),
                    driver: properties.driver_version,
                    shaders: rpv_nn::shaders_digest_ext(
                        self.quality_coop && !rpv_nn::coop_disabled(),
                        rpv_nn::generic_forced(),
                        paired,
                        self.quality_coop_fp16,
                    ),
                    plan_layout,
                    paired,
                },
            )
        })
    }
    /// The network this picture gets, if any: `neural::decide`, then what the device allows. While
    /// the plan is being made (or the device checked) on the worker, the answer is `None`: the
    /// classic picture is shown, and the answer changes when the plan is ready.
    pub(super) fn neural_net(&mut self, key: &Key, loss: f64) -> Option<Net> {
        let runs = self.neural_net_decided(key, loss);
        // Reads the latch as the decision left it (an unknown verdict never latches).
        let latched = self.quality_neural.content.update(Content::Unknown);
        // The restoration files present: none without a loader; a loader still loading leaves
        // `runs` none, so its answer is not read.
        let models = self
            .quality_neural
            .models
            .as_ref()
            .and_then(|l| l.get())
            .map(neural::Models::available)
            .unwrap_or_default();
        self.quality_neural.restoration = neural::rife2x_restoration(
            runs,
            self.quality_options.neural,
            latched,
            self.quality_neural.scan_over,
            self.quality_neural.file_drawing,
            models,
        );
        self.quality_neural.restoration_net.take()
    }
    /// [`Self::neural_net`]'s decision: whether a restoration network is decided for the file (none
    /// while the models load), the network in `restoration_net` when its plan is ready.
    fn neural_net_decided(&mut self, key: &Key, loss: f64) -> Option<bool> {
        self.quality_neural
            .poll_no_room_debounce(std::time::Instant::now());
        let plan_matches_prev = Self::plan_matches_decided(&self.quality_neural);
        self.quality_neural.restoration_net = None;
        self.quality_neural.decided = None;
        self.quality_neural.skipped = None;
        if self.quality_options.neural == NeuralKey::Off {
            self.quality_neural.off = Some(NetOff::Setting);
            return Some(false);
        }
        self.quality_neural.want = None;
        self.neural_poll();
        // No loader: no network for this file; a loader still loading: not decided yet.
        let Some(loader) = self.quality_neural.models.as_ref() else {
            self.quality_neural.off = Some(NetOff::NoModels);
            return Some(false);
        };
        let Some(loaded) = loader.get() else {
            self.quality_neural.off = Some(NetOff::Loading);
            return None;
        };
        let models = loaded.available();
        let s = key.settings.source;
        let memory_ok = (plan_matches_prev
            && self
                .quality_neural
                .plans
                .as_ref()
                .is_some_and(|(_, e, _)| *e == s.extent))
            || neural::vram_has_room(
                self.available_vram_bytes(),
                0,
                neural::MIN_NEURAL_PLAN_BYTES,
            );
        let situation = Situation {
            key: self.quality_options.neural,
            detected: self.quality_neural.content.update(self.quality_content),
            source: s.visible,
            output: key.settings.output,
            hdr: matches!(key.settings.color.transfer, 16 | 18),
            strength: self.quality_neural.strength.update(loss),
            models,
            memory_ok,
        };
        let choice = neural::decide(&situation);
        // The larger 2x network where it serves, the 2x network, then the 1x anime network
        // (contract: 1x for anime always): each refused one gives way to the next.
        let mut candidates = match choice {
            Choice::Restore1x(Content::Anime) => vec![Net::Restore1xAnime],
            Choice::Restore1x(Content::Film) => vec![Net::Restore1xFilm],
            Choice::Upscale2x => neural::upscale_candidates(situation.source[1], models),
            _ => {
                self.quality_neural.off = neural::decide_off(&situation);
                return Some(false);
            }
        };
        // A candidate with no cut that fits the draws a frame gets, at any budget under the
        // ceiling ([`neural_slices::restoration_cut_for`]), would show some frames classic: skipped
        // while that holds, and the next candidate is tried. Derived at every decision from
        // stable inputs, never latched, so a refresh, monitor or pacing change reaches it both
        // ways. Costs unknown yet are read from stored costs first, so a plan that does not fit
        // is never built; stored costs stay: the fit belongs to the screen, not the card.
        // The "rife2x" plan is deliberately not covered: it sizes its own budget for four slice
        // refreshes and has its own late fallback, outside this stage's approved scope.
        let mut unfit = vec![];
        for &net in &candidates {
            let info = loader
                .get()
                .and_then(|m| m.get(net))
                .map(|m| (m.steps(), m.plan_layout()));
            if !self.quality_neural.fit.looked(net, s.extent)
                && let Some((steps, plan_layout)) = info
            {
                let stored = self
                    .cost_key(neural::net_hash(net), s.extent, false, plan_layout)
                    .and_then(|(cache, key)| cache.load(&key));
                // The check `build_plan` makes before it uses an entry.
                let costs = match plan_cost::source(stored, steps) {
                    plan_cost::Source::Cached(entry) => Some(entry.costs),
                    plan_cost::Source::Measure => None,
                };
                self.quality_neural.fit.learn(net, s.extent, costs);
            }
            let (draws, at) = (
                self.quality_neural.frame_draws,
                self.quality_neural.present_ns,
            );
            let (skip, say) = self.quality_neural.fit.blocked(net, s.extent, draws, at);
            if let Some(line) = say {
                eprintln!("rpv: image-neural: {line}");
            }
            if skip {
                unfit.push(net);
            }
        }
        let canvas = key.settings.canvas;
        let blocked = |me: &Self, net: Net| {
            // The 2x picture did not fit before for this geometry: this file takes the classic path.
            (net.is_2x() && me.quality_edge_blocked == Some((s.visible, canvas)))
                || me.quality_neural.is_no_room(net, s.extent, canvas)
                || me
                    .quality_neural
                    .refused
                    .iter()
                    .any(|r| (r.0, r.1) == (net, s.extent))
                || me
                    .quality_neural
                    .slow
                    .iter()
                    .any(|r| (r.0, r.1) == (net, s.extent))
                || unfit.contains(&net)
        };
        // Why a blocked candidate is: its refusal, else no room for this geometry, else no cut fits.
        let why = |me: &Self, net: Net| {
            let n = &me.quality_neural;
            if n.is_no_room(net, s.extent, canvas) {
                return NetOff::NoRoom;
            }
            match n
                .refused
                .iter()
                .chain(&n.slow)
                .find(|r| (r.0, r.1) == (net, s.extent))
            {
                Some(r) => r.2.clone(),
                None if unfit.contains(&net) => NetOff::TooFewDraws,
                None => NetOff::NoRoom,
            }
        };
        // The first choice given up for the file, kept beside the network that runs in its place.
        // The larger 2x network is a try in front of the 2x one: passing it over is no skip to
        // report (the picture is the 2x one either way), so the report reads as without it.
        let reported: Vec<Net> = candidates
            .iter()
            .copied()
            .filter(|n| *n != Net::Restore2xAnimeSd)
            .collect();
        let reported = if reported.is_empty() {
            &candidates[..]
        } else {
            &reported[..]
        };
        let (first, last) = (reported[0], reported[reported.len() - 1]);
        let first_off = blocked(self, first).then(|| why(self, first));
        let last_off = blocked(self, last).then(|| why(self, last));
        for net in &candidates {
            if blocked(self, *net) {
                // Its plan, if any, goes with the pipeline that is about to be replaced.
                if matches!(&self.quality_neural.plans, Some((n, e, _)) if (*n, *e) == (*net, s.extent))
                {
                    self.quality_neural.plans = None;
                }
            }
        }
        candidates.retain(|n| !blocked(self, *n));
        // One candidate, refused: its reason is `off`, not a skip.
        if first != last || !candidates.is_empty() {
            self.quality_neural.skipped = first_off.map(|w| (first, w));
        }
        let Some(&net) = candidates.first() else {
            self.quality_neural.off = last_off;
            return Some(false);
        };
        if self.quality_neural.device_ok.is_none()
            && (self.decode_context.is_none() || !self.quality_int8)
        {
            neural::say_once("network off, the device has no int8 dot product".into());
            self.quality_neural.device_ok = Some(false);
        }
        if self.quality_neural.device_ok == Some(false) {
            // No int8 path at all, or the worker's self-test of it failed.
            self.quality_neural.off =
                Some(if self.decode_context.is_none() || !self.quality_int8 {
                    NetOff::NoInt8
                } else {
                    NetOff::Failed(rpv::stats::EngineReason::SelfTestFailed)
                });
            return Some(false);
        }
        if let Some((n, e, _)) = &self.quality_neural.plans
            && (*n, *e) == (net, s.extent)
        {
            self.quality_neural.restoration_net = Some(net);
            self.quality_neural.decided = Some((net, s.extent));
            self.quality_neural.off = None;
            return Some(true);
        }
        self.quality_neural.off = Some(NetOff::Preparing);
        self.quality_neural.want = Some((net, s.extent));
        self.quality_neural.decided = Some((net, s.extent));
        Some(true)
    }
    /// The plan of `net` at the source extent, when the worker has made it.
    pub(super) fn neural_plan(&self, net: Net, extent: [u32; 2]) -> Option<SlicedPlan> {
        let (n, e, plan) = self.quality_neural.plans.as_ref()?;
        ((*n, *e) == (net, extent)).then(|| (plan.clone(), self.quality_neural.cuts.clone()))
    }
    /// A file was closed: what was refused for being too slow for it is tried again.
    pub fn neural_new_file(&mut self) {
        if self.pending_2x.is_some() {
            self.wait_slices();
            self.pending_2x.take();
        }
        self.quality_neural.set_next(None);
        self.quality_neural.next_seen = None;
        self.quality_neural.discard_prepared();
        self.quality_neural.no_room.clear();
        self.quality_neural.no_room_clear_at = None;
        self.quality_neural.slow.clear();
        self.quality_neural.interp_yielded.clear();
        self.quality_neural.strength.reset();
        self.quality_neural.content.reset();
        self.quality_neural.paired_tried = false;
        self.quality_neural.paired_refused = None;
        self.quality_neural.paired_missing = None;
        self.quality_neural.paired_said = false;
        self.quality_neural.paired_announced = false;
        self.quality_neural.restoration = None;
        self.quality_neural.file_drawing = false;
        self.quality_neural.paired_aside = false;
        self.quality_neural.paired_turned = false;
        self.quality_neural.paired_co_refused = false;
        self.quality_neural.paired_cached_costs = None;
        self.quality_neural.unified_logged = None;
        self.quality_neural.scan_over = false;
        self.quality_neural.decided = None;
        self.quality_neural.quality_shader_failed = None;
        self.quality_neural.cancel_quality_shader_job();
        self.quality_progressive_active = false;
        self.quality_rotated = false;
        // A plan of the next file's size is kept; the old file's run state is not.
        self.paired_event(neural_slices::PairedEvent::Seek);
        self.camera_rife_reset();
    }
    /// Clears latched content/neural decisions so a folder memory change applies live.
    pub fn reset_content_override(&mut self) {
        if self.pending_2x.is_some() {
            self.wait_slices();
            self.pending_2x.take();
        }
        self.quality_neural.set_next(None);
        self.quality_neural.next_seen = None;
        self.quality_neural.discard_prepared();
        self.quality_neural.content.reset();
        self.quality_neural.cancel_plan();
        self.quality_neural.plans = None;
        self.quality_neural.costs.clear();
        self.quality_neural.cuts.clear();
        self.quality_neural.cost_entry = None;
        self.quality_neural.want = None;
        self.quality_neural.off = None;
        self.quality_neural.skipped = None;
        self.quality_neural.decided = None;
        self.quality_neural.restoration = None;
        self.quality_neural.restoration_net = None;
        self.quality_neural.unified_logged = None;
        self.quality_neural.file_drawing = false;
        self.quality_neural.paired_tried = false;
        self.quality_neural.paired_refused = None;
        self.quality_neural.paired_missing = None;
        self.quality_neural.paired_said = false;
        self.quality_neural.paired_announced = false;
        self.quality_neural.paired_aside = false;
        self.quality_neural.paired_turned = false;
        self.quality_neural.paired_co_refused = false;
        self.paired_event(neural_slices::PairedEvent::Seek);
        if let Some(q) = self.quality.as_mut() {
            q.cache.invalidate();
            for slot in &mut q.saved {
                slot.invalidate();
            }
            q.saved_overlay = None;
            q.encoded_id = None;
            q.last_synth_id = None;
        }
        self.video_pts = None;
        self.must_present = true;
    }
    /// The picture is still being put together: the image graph not built yet, the network still
    /// read or planned, or the content not known before the file's scan ends. A load measured
    /// now is not the load of the choice on.
    pub fn image_settling(&self) -> bool {
        if !self.quality_enabled || self.quality_rotated {
            return false;
        }
        let n = &self.quality_neural;
        let running = self.quality.as_ref().is_some_and(|q| q.slicer.is_some());
        match &n.off {
            _ if self.quality.is_none() => true,
            None => !running,
            Some(NetOff::Loading | NetOff::Preparing) => true,
            Some(NetOff::Unknown) => !n.scan_over,
            Some(_) => false,
        }
    }
    /// The GPU side of the stats overlay: why the image graph is off, the active picture mode,
    /// the restoration network and why none runs, and the missed refreshes.
    pub fn fill_stats(&self, s: &mut rpv::stats::Stats) {
        let n = &self.quality_neural;
        s.quality_off = self.quality_off.clone();
        s.image_mode =
            rpv::stats::ImageMode::from_options(self.quality_requested, &self.quality_options);
        s.image_rotated = self.quality_enabled && self.quality_rotated;
        s.image_active = self.quality_enabled && !self.quality_rotated && self.quality.is_some();
        s.image_restore_active = s.image_active
            && self
                .quality
                .as_ref()
                .is_some_and(|q| q.pipeline.restored_buffer().is_some());
        s.missed = self.missed.count();
        if !self.quality_enabled || self.quality_rotated {
            // `quality_off` (or rotation bypass) says it for both.
            (s.net, s.net_off, s.net_skipped, s.net_ms) = (None, None, None, None);
            return;
        }
        // The network is in the pipeline once the draw after its decision rebuilt it.
        let running = n.off.is_none() && self.quality.as_ref().is_some_and(|q| q.slicer.is_some());
        s.net = n.decided;
        s.net_skipped = n.skipped.clone();
        s.net_off = match &n.off {
            None if !running => Some(NetOff::Preparing),
            off => off.clone(),
        };
        s.net_ms = match &n.plans {
            Some((net, extent, _)) if running && n.decided == Some((*net, *extent)) => {
                Some(n.costs.iter().sum::<f64>()).filter(|ms| *ms > 0.0)
            }
            _ => None,
        };
    }
    /// Why the interpolation mode the last `paired_mode` applied is not the setting.
    pub fn interp_mode_off(&self) -> Option<&rpv::stats::InterpOff> {
        self.quality_neural.mode_off.as_ref()
    }
    pub fn interp_target(
        &self,
        setting: rpv::interp::Mode,
    ) -> Result<rpv::interp::Target, &rpv::stats::QualityOff> {
        rpv::interp::Target::for_image(setting, self.quality_off.as_ref(), self.quality_supported())
    }
    pub fn proof_dump(&mut self, elapsed: std::time::Duration) {
        if let Some(s) = self.quality.as_mut().and_then(|q| q.slicer.as_mut()) {
            s.proof_dump(elapsed.as_nanos() as u64);
        }
    }
    /// Slices in the active restoration network plan (0 without one).
    pub fn restoration_slice_count(&self) -> usize {
        self.quality
            .as_ref()
            .and_then(|q| q.slicer.as_ref())
            .map_or(0, Scheduler::slice_count)
    }
    /// Decoded pictures whose restored picture is cached pre-OSD on device.
    pub fn saved_picture_ids(&self) -> [Option<u64>; 2] {
        self.quality
            .as_ref()
            .map_or([None, None], |q| q.kept().map(|k| k.map(|k| k.raw)))
    }
    /// Decoded pictures cached across all three pre-OSD slots (used by `CameraRife`).
    pub fn saved_picture_ids_all(&self) -> [Option<u64>; 3] {
        self.quality
            .as_ref()
            .map_or([None; 3], Quality::saved_ids_all)
    }
    /// Source picture currently held, ready, or sliced in the restoration scheduler.
    pub fn neural_tracked_id(&self) -> Option<u64> {
        self.quality
            .as_ref()
            .and_then(|q| q.slicer.as_ref())
            .and_then(Scheduler::tracked_id)
    }
    /// Told at every refresh whether the clock stands still. A card that rested is slow for a while,
    /// and the frames it makes late then say nothing of the network's speed.
    pub(super) fn neural_wake(&mut self, still: bool) {
        let n = &mut self.quality_neural;
        if std::mem::replace(&mut n.still, still) && !still {
            n.awake_ns = rpv_core::clock::monotonic_ns() + neural_slices::WAKE_NS;
        }
    }
    /// Whether the network's picture for source picture `id` is at hand: held by the pipeline, or
    /// saved restored.
    pub fn neural_holds(&self, id: u64) -> bool {
        self.quality.as_ref().is_some_and(|q| {
            q.pipeline.sliced_holds(id)
                || q.saved
                    .iter()
                    .filter_map(SavedSlot::kept)
                    .any(|k| k.network && k.raw == id)
        })
    }
    /// Frames whose network finished in time, and frames shown with the classic picture instead.
    pub fn neural_counts(&self) -> (u64, u64) {
        let (done, late) = self
            .quality
            .as_ref()
            .and_then(|q| q.slicer.as_ref())
            .map_or((0, 0), |s| s.counts());
        (
            self.quality_neural.base.0 + done,
            self.quality_neural.base.1 + late,
        )
    }
    /// The decoded frame behind the one about to be drawn, so the network can start on it. Cheap
    /// unless a network runs: a frame is prepared once per offer, whatever the number of
    /// refreshes, and again when a recut or a reset dropped its work.
    /// `raw` is the decoded picture behind it: kept with the run when `interpolating`, so the picture
    /// is also drawn and stored under its other name.
    pub fn set_next_frame(&mut self, next: Option<(&Frame, u64)>, interpolating: bool) {
        if self.restore_quality().is_none_or(|q| q.slicer.is_none()) {
            self.quality_neural.set_next(None);
            return;
        }
        // The picture held on screen goes first; what follows it stays offered.
        if self.neural_wants_own() {
            return;
        }
        let Some((f, raw)) = next else {
            self.quality_neural.set_next(None);
            self.quality_neural.next_seen = None;
            return;
        };
        let id = f.identity();
        // Offered once; again only when a recut or a reset dropped its work.
        let dropped = self
            .restore_quality_mut()
            .and_then(|q| q.slicer.as_mut())
            .is_some_and(|s| s.take_dropped(id));
        if self.quality_neural.next_seen == Some(id) && !dropped {
            return;
        }
        self.quality_neural.next_seen = Some(id);
        let raw = interpolating.then_some(raw);
        let next = match f {
            Frame::Cpu(c) => {
                let mut scratch = self.quality_neural.take_next_cpu_scratch();
                if image_quality::canonical_into(c, &mut scratch).is_ok() {
                    Some(Next {
                        id,
                        raw,
                        cpu: Some(scratch),
                        gpu: None,
                        own: false,
                    })
                } else {
                    self.quality_neural.recycle_next_cpu_scratch(Some(scratch));
                    None
                }
            }
            Frame::Gpu(g) => Some(Next {
                id,
                raw,
                cpu: None,
                gpu: Some(Frame::Gpu(g.clone())),
                own: false,
            }),
        };
        self.quality_neural.set_next(next);
    }
    /// Polls any pending slice command buffer and completes it under its owner.
    pub(super) fn poll_slices(&mut self, seq: u64, when: &str) {
        let Some((slot, owner)) = self.quality_neural.slices.as_ref().and_then(|s| s.pending)
        else {
            return;
        };
        let fence = self.quality_neural.slices.as_ref().unwrap().fences[slot];
        let done = unsafe { self.device.get_fence_status(fence) }.unwrap_or(true);
        if !done {
            return;
        }
        self.quality_neural.slices.as_mut().unwrap().pending = None;
        self.finish_slice(owner, seq, when);
    }
    fn restore_quality(&self) -> Option<&quality::Quality> {
        self.pending_2x.as_ref().or(self.quality.as_ref())
    }
    fn restore_quality_mut(&mut self) -> Option<&mut quality::Quality> {
        self.pending_2x.as_mut().or(self.quality.as_mut())
    }
    fn ensure_nn_bank(&mut self) -> Result<Arc<rpv_nn::PipelineBank>, String> {
        if let Some(bank) = &self.quality_neural.nn_bank {
            return Ok(Arc::clone(bank));
        }
        let Some(ctx) = self.decode_context.clone() else {
            return Err("network off, device context unavailable".to_string());
        };
        let owner: Arc<dyn DeviceOwner> = Arc::new(Owner {
            ctx,
            fma: self.quality_fma,
            int8: true,
            coop: self.quality_coop,
            coop_k_tile: self.quality_coop_k_tile,
            coop_subgroup: self.quality_coop_subgroup,
            storage16: self.quality_storage16,
            has_memory_budget: self.has_memory_budget,
        });
        let bank =
            Arc::new(rpv_nn::PipelineBank::new(owner).map_err(|e| format!("network off, {e}"))?);
        self.quality_neural.nn_bank = Some(Arc::clone(&bank));
        Ok(bank)
    }
    fn finish_slice(&mut self, owner: SliceOwner, seq: u64, when: &str) {
        match owner {
            SliceOwner::Restore => {
                if let Some(q) = self.restore_quality_mut() {
                    let dup = q.pipeline.sliced_finish_first_slice();
                    if let Some(s) = q.slicer.as_mut() {
                        s.completed_with(dup);
                    }
                    if std::mem::take(&mut q.lease_armed) {
                        q.lease = None;
                    }
                }
            }
            SliceOwner::RestoreFinalize => {
                if let Some((r, source_ns)) = self.quality_neural.pending_restore_finalize.take() {
                    let grain_opt = self.quality_options.grain;
                    if let Some(q) = self.quality.as_mut() {
                        q.last_source_ns = source_ns;
                        q.pipeline.neural_committed();
                        if r.slot < q.saved.len() && q.saved[r.slot].canvas.is_some() {
                            q.keep(r.slot, &r.key, r.raw, grain_opt);
                        }
                    }
                }
            }
            SliceOwner::Paired => self.paired_collect_done(seq, when),
            SliceOwner::CameraRife => {
                if let Some(shared) = self.quality_neural.shared_rife.as_mut() {
                    self.quality_neural.camera_rife.finish_pending_slice(shared);
                }
            }
        }
    }
    /// Waits for every slice in flight: before anything they use is replaced or destroyed.
    pub(super) fn wait_slices(&mut self) {
        let _ = self.wait_slices_with(false);
    }

    pub(super) fn wait_slices_with(&mut self, fail_on_error: bool) -> Result<(), vk::Result> {
        let was = if let Some(slots) = self.quality_neural.slices.as_mut() {
            slots.wait_then_take(fail_on_error, |fences| unsafe {
                self.device.wait_for_fences(fences, true, u64::MAX)
            })?
        } else {
            None
        };
        self.finish_slice(SliceOwner::Restore, self.present_id, "wait");
        match was {
            Some((_, SliceOwner::RestoreFinalize)) => {
                self.finish_slice(SliceOwner::RestoreFinalize, self.present_id, "wait");
            }
            Some((_, SliceOwner::Paired)) => {
                self.finish_slice(SliceOwner::Paired, self.present_id, "wait");
            }
            Some((_, SliceOwner::CameraRife)) => {
                self.finish_slice(SliceOwner::CameraRife, self.present_id, "wait");
            }
            _ => {}
        }
        Ok(())
    }
    pub(super) fn wait_pending_restore_finalize(&mut self) {
        let Some((slot, SliceOwner::RestoreFinalize)) =
            self.quality_neural.slices.as_ref().and_then(|s| s.pending)
        else {
            return;
        };
        let fence = self.quality_neural.slices.as_ref().unwrap().fences[slot];
        let _ = unsafe { self.device.wait_for_fences(&[fence], true, u64::MAX) };
        self.quality_neural.slices.as_mut().unwrap().pending = None;
        self.finish_slice(SliceOwner::RestoreFinalize, self.present_id + 1, "wait_rf");
    }
    /// Records the refresh's slice, if the scheduler has one, in a command buffer of its own and
    /// submits it after the present submit. Nothing waits for it here.
    unsafe fn submit_slice(&mut self) -> Res<()> {
        let Some(step) = self
            .restore_quality_mut()
            .and_then(|q| q.slicer.as_mut())
            .and_then(|s| s.step())
        else {
            return Ok(());
        };
        let (slot, cb, fence) = unsafe { self.slice_begin() }?;
        let q = self.restore_quality_mut().unwrap();
        unsafe { q.pipeline.sliced_record(cb, step.steps, step.first)? };
        q.lease_armed |= step.first;
        // The first slice reads the next frame's planes: it waits for that frame's decode.
        let mut waits = vec![];
        if step.first
            && let Some(Frame::Gpu(g)) = &q.lease
        {
            waits.push(decode_wait(g));
        }
        unsafe { self.slice_send(slot, cb, fence, &waits, SliceOwner::Restore)? };
        if step.first
            && let Some(q) = &mut self.pending_2x
        {
            q.pipeline.sliced_first_submitted();
        }
        Ok(())
    }
    /// A slice slot with its command buffer reset and begun (the slots are made on first use).
    pub(super) unsafe fn slice_begin(&mut self) -> Res<(usize, vk::CommandBuffer, vk::Fence)> {
        let slots = match &mut self.quality_neural.slices {
            Some(slots) => slots,
            none => {
                let cmds = unsafe {
                    self.device.allocate_command_buffers(
                        &vk::CommandBufferAllocateInfo::default()
                            .command_pool(self.pool)
                            .level(vk::CommandBufferLevel::PRIMARY)
                            .command_buffer_count(SLICE_SLOTS as u32),
                    )
                }?;
                let mut fences = vec![];
                for _ in 0..SLICE_SLOTS {
                    fences.push(unsafe {
                        self.device.create_fence(
                            &vk::FenceCreateInfo::default().flags(vk::FenceCreateFlags::SIGNALED),
                            None,
                        )
                    }?);
                }
                none.insert(SliceSlots {
                    cmds,
                    fences,
                    next: 0,
                    pending: None,
                    waitable: [true; SLICE_SLOTS],
                })
            }
        };
        let slot = slots.next;
        let (cb, fence) = (slots.cmds[slot], slots.fences[slot]);
        unsafe {
            // This slot's previous slice is SLICE_SLOTS submits old (none if its submit failed).
            if slots.waitable[slot] {
                self.device.wait_for_fences(&[fence], true, u64::MAX)?;
            }
            self.device
                .reset_command_buffer(cb, vk::CommandBufferResetFlags::empty())?;
            self.device.begin_command_buffer(
                cb,
                &vk::CommandBufferBeginInfo::default()
                    .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
            )?;
        }
        Ok((slot, cb, fence))
    }
    /// Ends and submits the slice begun in `slot`; its fence is polled on the next refresh.
    pub(super) unsafe fn slice_send(
        &mut self,
        slot: usize,
        cb: vk::CommandBuffer,
        fence: vk::Fence,
        waits: &[vk::SemaphoreSubmitInfo],
        owner: SliceOwner,
    ) -> Res<()> {
        unsafe { self.device.end_command_buffer(cb)? };
        let cbs = [vk::CommandBufferSubmitInfo::default().command_buffer(cb)];
        let _lock = self
            .decode_context
            .as_ref()
            .map(|c| c.lock_queue(self.queue));
        let slots = self.quality_neural.slices.as_mut().unwrap();
        // Until the submit is accepted nothing will signal the fence once it is reset.
        slots.waitable[slot] = false;
        unsafe {
            self.device.reset_fences(&[fence])?;
            self.device.queue_submit2(
                self.queue,
                &[vk::SubmitInfo2::default()
                    .wait_semaphore_infos(waits)
                    .command_buffer_infos(&cbs)],
                fence,
            )?;
        }
        let slots = self.quality_neural.slices.as_mut().unwrap();
        slots.waitable[slot] = true;
        slots.next = (slot + 1) % SLICE_SLOTS;
        slots.pending = Some((slot, owner));
        Ok(())
    }
    /// "rife2x" for this refresh on `frame`, the file frame on screen: the interpolation mode to
    /// apply for `setting` and whether it is "rife2x". Starts the paired plan when the scope wants it.
    /// When `interp_available` is false (motion engine failed), releases any paired plan and reports
    /// `Mode::Off` so stats and pacing never treat interpolation as active.
    pub fn paired_mode(
        &mut self,
        setting: rpv::interp::Mode,
        hdr: bool,
        frame: &Frame,
        interp_available: bool,
    ) -> (rpv::interp::Mode, bool) {
        use rpv::stats::InterpOff;
        if let Some(off) = paired_mode_unavailable_guard(interp_available) {
            self.paired_drop();
            let n = &mut self.quality_neural;
            n.interp = off.0;
            n.mode_off = None;
            return off;
        }
        let (mode, rife2x) = self.paired_mode_of(setting, hdr, frame);
        let beside_state = self.rife2x_beside_ro();
        let anime_shelf = self.quality_anime_shelf;
        let quality_content = self.quality_content;
        let n = &mut self.quality_neural;
        if rife2x {
            n.mode_off = None;
            n.interp = mode;
            return (mode, true);
        }
        let content = neural::rife2x_content(n.content.update(quality_content), anime_shelf);
        // Every classic answer, early returns included, goes through what the network beside it
        // can take, and says why it is not the setting.
        let beside = neural::interp_beside(n.decided, &n.interp_yielded, mode);
        n.interp = beside;
        n.mode_off = if beside == mode {
            neural::full_off(
                setting,
                content,
                hdr,
                neural::Effective::Classic(mode),
                beside_state,
                n.paired_refused,
                n.paired_missing,
            )
            .map(InterpOff::Full)
        } else if beside == rpv::interp::Mode::Off {
            Some(InterpOff::BesideNetwork)
        } else {
            Some(InterpOff::Full(neural::FullOff::Restoration))
        };
        (beside, false)
    }
    fn paired_mode_of(
        &mut self,
        setting: rpv::interp::Mode,
        hdr: bool,
        frame: &Frame,
    ) -> (rpv::interp::Mode, bool) {
        self.paired_poll_job();
        // This refresh draws a frame of the file: its draws decide the file's restoration.
        self.quality_neural.file_drawing = true;
        // A processor frame runs on its device copy, of the frame's size.
        let size = Some([frame.width(), frame.height()]);
        if self.quality_neural.paired_size != size {
            self.quality_neural.paired_size = size;
            self.quality_neural.paired_tried = false;
            self.quality_neural.paired_refused = None;
            self.quality_neural.paired_missing = None;
            self.quality_neural.paired_co_refused = false;
            self.quality_neural.paired_cached_costs = None;
            self.quality_neural.unified_logged = None;
            // A build for the old size ends at its next check; its result is discarded.
            self.paired_drop();
        }
        let latched = self.quality_neural.content.update(self.quality_content);
        let scanned = self.quality_neural.scan_over;
        let beside = self.rife2x_beside(size);
        let n = &self.quality_neural;
        let mut scope = neural::Scope {
            setting,
            content: neural::rife2x_content(latched, self.quality_anime_shelf),
            hdr,
            // A plan kept from the previous file engages only once this file's restoration
            // decision leaves room for it.
            paired: neural::paired_plan(n.paired.is_some(), n.paired_refused.is_some(), beside),
        };
        // Before the scan is over (an answer, an error or no scan at all), an unknown content may
        // still become anime.
        if neural::RIFE2X_RUNNER
            && !n.paired_said
            && let Some(why) = neural::rife2x_outside(&scope, scanned)
        {
            eprintln!("rpv: image-neural: rife2x off, {why}");
            self.quality_neural.paired_said = true;
        }
        // A plan (or its build, still running) leaves when the user leaves "all" or when a reason
        // of the file puts it outside "rife2x", freeing its VRAM immediately.
        let n = &self.quality_neural;
        let kept = n.paired.is_some()
            || n.paired_job
                .as_ref()
                .is_some_and(|j| !j.stop.load(std::sync::atomic::Ordering::Relaxed));
        if neural::kept_plan_leaves(kept, &scope, scanned) {
            if scope.setting != rpv::interp::Mode::All {
                eprintln!(
                    "rpv: image-neural: rife2x plan released, interp={:?}",
                    scope.setting
                );
            } else {
                eprintln!("rpv: image-neural: rife2x plan released, this file is outside rife2x");
            }
            self.paired_drop();
            self.quality_neural.paired_tried = false;
            self.quality_neural.paired_announced = false;
            let refused = self.quality_neural.paired_refused.is_some();
            scope.paired = neural::paired_plan(false, refused, beside);
        }
        let n = &self.quality_neural;
        if neural::rife2x_wanted(neural::RIFE2X_RUNNER, &scope) && n.paired_refused.is_none() {
            use neural::BesideStep as B;
            let mut build = false;
            match neural::beside_step(beside, n.paired_aside, n.paired_turned) {
                // Before this file's restoration decision is final nothing is built or engaged.
                B::Wait => {}
                // A restoration network would compete with RIFE for the slices (decided by the
                // owner: image quality wins), whether rife2x already ran or not. The plan and a
                // build go; if that network is refused for the file, rife2x comes back once.
                B::Aside => {
                    if !self.quality_neural.paired_aside {
                        eprintln!(
                            "rpv: image-neural: rife2x set aside, a restoration network runs on this file"
                        );
                        let n = &mut self.quality_neural;
                        (n.paired_aside, n.paired_turned) = (true, true);
                    }
                    self.paired_drop();
                    return (rpv::interp::Mode::Camera, false);
                }
                // A second network after rife2x came back: refused for the file, no more switches.
                B::Refuse => {
                    self.paired_refuse("a restoration network runs on this file".into());
                    return (rpv::interp::Mode::Camera, false);
                }
                B::Again => {
                    eprintln!(
                        "rpv: image-neural: rife2x allowed again, this file's restoration network was refused"
                    );
                    let n = &mut self.quality_neural;
                    (n.paired_aside, n.paired_tried) = (false, false);
                    build = true;
                }
                B::Go => build = true,
            }
            let n = &self.quality_neural;
            // One worker measures on the queue at a time: the paired build waits for the
            // restoration one.
            let idle = neural_slices::paired_builds(
                n.paired.is_some(),
                n.paired_tried,
                n.paired_job.is_some() || n.job.is_some(),
            );
            if let (Some(size), true, true) = (size, build, idle) {
                self.paired_build(size);
            }
        }
        let applied = match neural::applied_mode(neural::RIFE2X_RUNNER, &scope) {
            neural::Effective::Rife2x => (rpv::interp::Mode::All, true),
            neural::Effective::Classic(m) => (m, false),
        };
        self.paired_event(neural_slices::PairedEvent::Mode { rife2x: applied.1 });
        self.sync_unified_cuts();
        let n = &mut self.quality_neural;
        if !n.paired_announced
            && let Some(p) = n.paired.as_ref().filter(|p| p.engaged)
        {
            eprintln!("{}", p.plan_line);
            n.paired_announced = true;
        }
        applied
    }
    /// Applies `event` to the paired plan, if any ([`neural_slices::paired_action`]): every reset and
    /// drop waits for the slices in flight first.
    pub(super) fn paired_event(&mut self, event: neural_slices::PairedEvent) {
        use neural_slices::PairedAction as A;
        let plan = self.quality_neural.paired.as_ref().map(|p| p.engaged);
        match neural_slices::paired_event_action(plan, event) {
            A::Keep => {}
            A::Engage => {
                self.paired_drain_abandon();
                if let Some(p) = self.quality_neural.paired.as_mut() {
                    p.engaged = true;
                }
            }
            A::Reset { engaged } => {
                self.paired_reset();
                if let Some(p) = self.quality_neural.paired.as_mut() {
                    p.engaged = engaged;
                }
            }
            A::Drop => self.paired_drop(),
        }
    }
    /// Starts the worker for the paired plan. No models directory, no listed hash or no manifest:
    /// the plan stays missing for this file and the mode is the camera one.
    fn paired_build(&mut self, size: [u32; 2]) {
        let Some(ctx) = self.decode_context.clone() else {
            return;
        };
        self.quality_neural.paired_tried = true;
        let (Some(dir), Some(hash)) = (neural::models_dir(), neural::rife2x_hash()) else {
            eprintln!("rpv: rife2x off, no models directory");
            self.quality_neural.paired_missing = Some(rpv::stats::EngineReason::ModelMissing);
            return;
        };
        let manifest = dir.join(neural::RIFE2X_MANIFEST);
        if !manifest.is_file() {
            let why = format!("no {} in {}", neural::RIFE2X_MANIFEST, dir.display());
            eprintln!("rpv: rife2x off, {why}");
            self.quality_neural.paired_missing = Some(rpv::stats::EngineReason::ModelMissing);
            return;
        }
        let bits = self.timestamp_bits();
        let costs = self.cost_key(Some(hash), size, true, [0; 32]);
        let shared_bank = if self.quality_int8 {
            self.ensure_nn_bank().ok()
        } else {
            None
        };
        let (
            fma,
            int8,
            coop,
            coop_k_tile,
            coop_subgroup,
            storage16,
            has_memory_budget,
            queue,
            family,
        ) = (
            self.quality_fma,
            self.quality_int8,
            self.quality_coop,
            self.quality_coop_k_tile,
            self.quality_coop_subgroup,
            self.quality_storage16,
            self.has_memory_budget,
            self.queue,
            self.queue_family,
        );
        if let Some(job) = &self.quality_neural.camera_rife_job {
            job.stop.store(true, std::sync::atomic::Ordering::Relaxed);
        }
        let existing = if self
            .quality_neural
            .shared_rife
            .as_ref()
            .is_some_and(|s| s.size == size)
            && self.quality_neural.camera_rife_job.is_none()
        {
            self.wait_slices();
            self.quality_neural.camera_rife.reset_state(None);
            self.quality_neural.shared_rife.take()
        } else {
            None
        };
        let (tx, done) = std::sync::mpsc::channel();
        let stop = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let flag = stop.clone();
        match std::thread::Builder::new()
            .name("rpv-nn-plan".into())
            .spawn(move || {
                let owner: Arc<dyn DeviceOwner> = Arc::new(Owner {
                    ctx,
                    fma,
                    int8,
                    coop,
                    coop_k_tile,
                    coop_subgroup,
                    storage16,
                    has_memory_budget,
                });
                let _ = tx.send(build_paired(
                    owner,
                    queue,
                    family,
                    bits,
                    &manifest,
                    &hash,
                    size,
                    costs,
                    shared_bank,
                    existing,
                    &flag,
                ));
            }) {
            Ok(thread) => {
                self.quality_neural.paired_job = Some(PairedJob {
                    size,
                    done,
                    stop,
                    thread,
                });
            }
            Err(e) => self.paired_refuse(format!("no thread for its plan: {e}")),
        }
    }
    /// Takes the paired plan from its worker: memory refused, a step above the slice or any error
    /// refuse it for the file, the one refusal path (the mode is then the camera one).
    fn paired_poll_job(&mut self) {
        let Some(job) = self.quality_neural.paired_job.as_ref() else {
            return;
        };
        let got = match job.done.try_recv() {
            Ok(r) => r,
            Err(std::sync::mpsc::TryRecvError::Empty) => return,
            Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                Err("the plan worker failed".into())
            }
        };
        let job = self.quality_neural.paired_job.take().unwrap();
        let _ = job.thread.join();
        let stopped = job.stop.load(std::sync::atomic::Ordering::Relaxed);
        if !neural_slices::paired_result_kept(
            Some(job.size) == self.quality_neural.paired_size,
            stopped,
        ) {
            return;
        }
        let budget = neural_slices::slice_budget_ms(true);
        let restoring = Self::plan_matches_decided(&self.quality_neural);
        match got {
            Err(e) => self.paired_refuse(e),
            Ok((shared, receipt)) => {
                let keep_shared = matches!(
                    self.quality_neural.interp_setting,
                    rpv::interp::Mode::Camera | rpv::interp::Mode::All
                );
                let plan_cost::PairedCosts {
                    steps: costs,
                    path: mut entry,
                    cached,
                } = receipt;
                let (full_ms, after_new_ms, co_tag) = if restoring && neural::unified_co_enabled() {
                    let cut = {
                        let n = &self.quality_neural;
                        Self::co_cut(n, &costs, n.frame_draws, n.present_ns)
                    };
                    let Some(cut) = cut else {
                        if keep_shared {
                            self.replace_shared_rife(Some(shared));
                            self.quality_neural.camera_rife_size = Some(job.size);
                        }
                        self.quality_neural.paired_co_refused = true;
                        self.paired_refuse("does not fit beside restoration".into());
                        return;
                    };
                    (cut.rife_budget_ms, cut.rife_budget_ms, true)
                } else {
                    if let Some(big) = neural_slices::paired_step_above(&costs, budget) {
                        if keep_shared {
                            self.replace_shared_rife(Some(shared));
                            self.quality_neural.camera_rife_size = Some(job.size);
                        }
                        // Costs from the cache that refuse the plan (another budget): measured next time.
                        forget_costs(&mut entry);
                        let why = format!("a step of {big:.2} ms is above the {budget} ms slice");
                        self.paired_refuse(why);
                        return;
                    }
                    if neural_slices::paired_out_of_reach(&costs) {
                        if keep_shared {
                            self.replace_shared_rife(Some(shared));
                            self.quality_neural.camera_rife_size = Some(job.size);
                        }
                        forget_costs(&mut entry);
                        let total: f64 = costs.iter().sum();
                        let why = format!("{total:.1} ms per pair do not fit four slice refreshes");
                        self.paired_refuse(why);
                        return;
                    }
                    // A plan slower than normal gets larger ordinary slices, so a run still fits
                    // four slice refreshes (up to the ceiling).
                    (
                        neural_slices::paired_slice_ms(&costs),
                        neural_slices::AFTER_NEW_PICTURE_MS,
                        false,
                    )
                };
                // Proof dump of the invented pictures, off unless RPV_RIFE2X_DUMP names a directory.
                let dump = neural_slices::DumpCadence::new(
                    std::env::var_os("RPV_RIFE2X_DUMP"),
                    std::env::var("RPV_RIFE2X_DUMP_EVERY").ok().as_deref(),
                );
                let inputs = dump.as_ref().and(shared.frame_in.as_ref()).and_then(|fi| {
                    let host = vk::MemoryPropertyFlags::HOST_VISIBLE
                        | vk::MemoryPropertyFlags::HOST_COHERENT;
                    let kind = |bits| {
                        self.memory_type(bits, host | vk::MemoryPropertyFlags::HOST_CACHED)
                            .or_else(|_| self.memory_type(bits, host))
                    };
                    DumpInputs::new(&self.device, fi.buffer().1, kind)
                        .map_err(|e| eprintln!("rpv: rife2x dump: no input copies: {e}"))
                        .ok()
                });
                self.replace_shared_rife(Some(shared));
                self.quality_neural.camera_rife_size = Some(job.size);
                self.paired_replace(Some(Paired {
                    scheduler: PairedScheduler::with_budget(full_ms, after_new_ms),
                    plan_line: format!(
                        "rpv: rife2x plan {}x{} steps={} cached={cached} budget_ms={budget} total_ms={:.2} slice_ms={full_ms:.2} unified={co_tag}",
                        job.size[0],
                        job.size[1],
                        costs.len(),
                        costs.iter().sum::<f64>(),
                    ),
                    frames: PairFrames::default(),
                    restore_ready: None,
                    run: None,
                    dump,
                    costs,
                    // A give-up forgets the costs it was made from, cached or just measured.
                    cost_entry: entry,
                    inputs,
                    // Engaged by the next `paired_mode` when the mode is "rife2x".
                    engaged: false,
                    pending_abandon: false,
                }));
            }
        }
    }
    pub(super) fn paired_refuse(&mut self, why: String) {
        // Said at each refusal: every path here runs once per file and frame size (the latch
        // below, cleared by a new file or size), so the next one that gives up says so too.
        if self.quality_neural.paired_refused.is_none() {
            eprintln!("rpv: image-neural: rife2x off, {why}");
            self.quality_neural.paired_refused = Some(rpv::stats::EngineReason::classify(&why));
        }
        if matches!(
            self.quality_neural.paired_refused,
            Some(rpv::stats::EngineReason::OutOfMemory)
        ) {
            self.replace_shared_rife(None);
            self.quality_neural.camera_rife_size = None;
        }
        self.paired_drop();
    }
    /// Replaces or clears `shared_rife` safely: drains any in-flight neural/RIFE slice first
    /// so no live GPU command buffer can access freed `SharedRife` buffers or descriptors,
    /// and resets `CameraRife`'s runner-coupled state when an existing `SharedRife` is replaced.
    fn replace_shared_rife(&mut self, next: Option<camera_rife::SharedRife>) {
        if self.quality_neural.shared_rife.is_some()
            || self
                .quality_neural
                .slices
                .as_ref()
                .is_some_and(|s| s.pending.is_some())
        {
            self.wait_slices();
        }
        if self.quality_neural.shared_rife.is_some() {
            self.quality_neural.camera_rife.reset_state(None);
        }
        if let Some(s) = next.as_ref() {
            self.quality_neural
                .camera_rife
                .update_sizes(s.size, s.rife.internal_size());
        } else {
            self.quality_neural.camera_rife.update_sizes([0, 0], [0, 0]);
        }
        self.quality_neural.shared_rife = next;
    }
    /// Drops the paired state once no slice in flight uses it. A build in flight ends at its next
    /// check and is discarded when it arrives (`paired_poll_job`), never installed.
    fn paired_drop(&mut self) {
        if let Some(job) = &self.quality_neural.paired_job {
            job.stop.store(true, std::sync::atomic::Ordering::Relaxed);
        }
        self.paired_replace(None);
    }
    /// The one place the paired plan is replaced or dropped on a live device: the slices in flight,
    /// which use it, complete first.
    fn paired_replace(&mut self, new: Option<Paired>) {
        let dropping = new.is_none();
        let has_rife_pending = self.quality_neural.slices.as_ref().is_some_and(|s| {
            matches!(
                s.pending,
                Some((_, SliceOwner::Paired | SliceOwner::CameraRife))
            )
        });
        if self.quality_neural.paired.is_some() || has_rife_pending {
            self.wait_slices();
        }
        self.quality_neural.paired = new;
        let mut drop_shared = false;
        if dropping && let Some(shared) = self.quality_neural.shared_rife.as_mut() {
            let keep = matches!(
                self.quality_neural.interp_setting,
                rpv::interp::Mode::Camera | rpv::interp::Mode::All
            ) && self.quality_neural.paired_size == Some(shared.size)
                && !self.quality_neural.camera_rife.engaged;
            if keep {
                shared.reset();
            } else if !self.quality_neural.camera_rife.engaged {
                drop_shared = true;
            }
        }
        if drop_shared {
            self.replace_shared_rife(None);
            self.quality_neural.camera_rife_size = None;
        }
    }
    /// Seek or open: RIFE starts over, and the frames leased go back once no slice uses them.
    fn paired_reset(&mut self) {
        if self.quality_neural.paired.is_none() {
            return;
        }
        self.wait_slices();
        if let Some(p) = self.quality_neural.paired.as_mut() {
            p.scheduler.reset();
            p.pending_abandon = false;
            p.frames = PairFrames::default();
            p.run = None;
        }
        if let Some(shared) = self.quality_neural.shared_rife.as_mut() {
            shared.reset();
        }
    }
    /// Already-synthesized invented frame ready for `(on_screen, next)`, if any.
    pub fn paired_ready_for(&self, on_screen: u64, next: u64) -> Option<rpv_vkvideo::GpuFrame> {
        let p = self.quality_neural.paired.as_ref().filter(|p| p.engaged)?;
        p.frames
            .ready
            .iter()
            .find(|(b, i, ..)| (*b, *i) == (on_screen, next))
            .map(|(.., f)| f.clone())
    }
    /// Pair currently executing in RIFE `(before, id)`, if any.
    pub fn paired_running_pair(&self) -> Option<(u64, u64)> {
        self.quality_neural
            .paired
            .as_ref()
            .filter(|p| p.engaged)
            .and_then(|p| p.scheduler.running_pair())
    }
    /// Applies any pending RIFE abandonment queued by `Paired::pick` before starting or
    /// advancing a new push so an old abandonment can never poison a newly pushed generation.
    fn paired_drain_abandon(&mut self) {
        if let Some(p) = self.quality_neural.paired.as_mut()
            && let Some(shared) = self.quality_neural.shared_rife.as_mut()
        {
            apply_pending_abandon(&mut p.pending_abandon, || shared.rife.abandon());
        }
    }
    /// Before `Interp::frame`: the slice in flight, polled (never waited for: the input pass reads
    /// only the decoded frame, held until its slice completes, and the passes' own buffers); then
    /// the paired side, while "rife2x" runs.
    pub fn paired_source(&mut self) -> Option<&mut dyn rpv::interp::Invented> {
        self.quality_neural.paired.as_ref().filter(|p| p.engaged)?;
        self.poll_slices(self.present_id + 1, "pre");
        let plan_active = Self::plan_matches_decided(&self.quality_neural);
        if let Some(p) = self
            .quality_neural
            .paired
            .as_mut()
            .filter(|p| p.scheduler.settled_late())
        {
            if plan_active {
                self.quality_neural.paired_co_refused = true;
                self.paired_refuse("it could not keep up with the frames".into());
                self.sync_unified_cuts();
            } else {
                // Re-measure at the next open even if this open wrote the entry.
                forget_costs(&mut p.cost_entry);
                self.paired_refuse("it could not keep up with the frames".into());
            }
        }
        let restore_ready = self
            .quality
            .as_ref()
            .and_then(|q| q.slicer.as_ref())
            .map(neural_slices::Scheduler::finished_ids);
        self.paired_drain_abandon();
        let p = self.quality_neural.paired.as_mut()?;
        p.restore_ready = restore_ready;
        // Alone, the pairs after a drawing held on twos or threes invent three instants.
        let replays = restore_ready
            .is_none()
            .then(|| {
                self.quality_neural
                    .shared_rife
                    .as_ref()
                    .map(|s| s.rife.pair_steps())
            })
            .flatten();
        p.scheduler.set_replays(replays);
        Some(p as &mut dyn rpv::interp::Invented)
    }
    /// After the refresh's draw, before its slice: the slice of the refresh before has had the
    /// draw's wait for the screen to complete, so its pair is handed out here and the next run
    /// begins in this refresh. Polled only at the next refresh's start, a run's last slice cost a
    /// whole refresh more: 7 refreshes a run where every frame wants its invented picture, against
    /// 6.9 a frame at 165 Hz, so a scheduler that began one frame behind (an open) never caught up.
    pub fn paired_after_draw<'a>(
        &mut self,
        frames: impl Iterator<Item = &'a Frame>,
        device: impl FnMut(&Frame) -> Option<rpv_vkvideo::GpuFrame>,
    ) {
        if self
            .quality_neural
            .paired
            .as_ref()
            .is_some_and(|p| p.engaged)
        {
            self.paired_drain_abandon();
        }
        if !self
            .quality_neural
            .paired
            .as_ref()
            .is_some_and(|p| p.engaged)
        {
            return;
        }
        // The draw of this refresh is presented: `present_id` is this refresh.
        let seq = self.present_id;
        self.poll_slices(seq, "post");
        self.paired_start_at(seq, frames, device);
    }
    /// Handles a completed `SliceOwner::Paired` slice once its fence has signaled (`when`:
    /// "pre" before the refresh's draw, "post" after it, "draw" or "wait" during draw/reset).
    fn paired_collect_done(&mut self, seq: u64, when: &str) {
        let mut dump = None;
        if let Some(p) = self.quality_neural.paired.as_mut() {
            let ready = p.scheduler.completed();
            if let Some(r) = &ready {
                trace_at(
                    seq,
                    format_args!("ready {} {} {}/8 {when}", r.before, r.id, r.eighths),
                );
            }
            let pair = ready.and_then(|r| {
                let writing = p.frames.writing.as_ref()?;
                let run = p.run.as_ref().filter(|run| run.0.identity() == r.id)?;
                let before_pts = run.3?;
                ((writing.0, writing.1, writing.2) == (r.before, r.id, r.eighths))
                    .then(|| (r.before, run.0.clone(), before_pts, r.eighths))
            });
            if pair.is_some() && p.dump.as_mut().is_some_and(|d| d.pair()) {
                dump = pair;
            }
            p.frames.completed(ready);
        }
        if let Some((before, run, before_pts, eighths)) = dump
            && let Err(e) = unsafe { self.paired_dump(before, &run, before_pts, eighths) }
        {
            eprintln!("rpv: rife2x dump failed: {e}");
        }
    }
    /// `RPV_RIFE2X_DUMP`: the invented picture of the pair (`before`, `run`), as `FrameOut` wrote it,
    /// to `<dir>/<pts a>-<pts b>.yuv` (the middle instant, the picture the reference makes) or
    /// `<pts a>-<pts b>-<eighths>.yuv`, and its line in `<dir>/index.tsv`. Copied to the host in its
    /// own command after the slice fence, waited for (a dump may cost a late pair).
    unsafe fn paired_dump(
        &mut self,
        before: u64,
        run: &rpv_vkvideo::GpuFrame,
        before_pts: i64,
        eighths: u32,
    ) -> Res<()> {
        let Some(ctx) = self.decode_context.clone() else {
            return Ok(());
        };
        let p = self.quality_neural.paired.as_ref().unwrap();
        let dir = p.dump.as_ref().unwrap().dir.clone();
        let ten = run.format == vk::Format::G10X6_B10X6R10X6_2PLANE_420_UNORM_3PACK16;
        let (uv_offset, total) = rpv_nn::FrameOut::layout([run.width, run.height], ten);
        let d = &self.device;
        let host = unsafe {
            d.create_buffer(
                &vk::BufferCreateInfo::default()
                    .size(total)
                    .usage(vk::BufferUsageFlags::TRANSFER_DST),
                None,
            )
        }?;
        let req = unsafe { d.get_buffer_memory_requirements(host) };
        let memory = self
            .memory_type(
                req.memory_type_bits,
                vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
            )
            .and_then(|kind| {
                Ok(unsafe {
                    d.allocate_memory(
                        &vk::MemoryAllocateInfo::default()
                            .allocation_size(req.size)
                            .memory_type_index(kind),
                        None,
                    )
                }?)
            });
        let memory = match memory {
            Ok(m) => m,
            Err(e) => {
                unsafe { d.destroy_buffer(host, None) };
                return Err(e);
            }
        };
        let mut in_flight = false;
        let read = unsafe { self.paired_dump_copy(&ctx, host, memory, total, &mut in_flight) };
        if !in_flight {
            unsafe {
                d.destroy_buffer(host, None);
                d.free_memory(memory, None);
            }
        }
        let bytes = read?;
        let bits = if ten { 10 } else { 8 };
        std::fs::create_dir_all(&dir)?;
        let middle = eighths == neural_slices::MIDDLE_INSTANT[0];
        let name = match middle {
            true => format!("{before_pts}-{}.yuv", run.pts),
            false => format!("{before_pts}-{}-{eighths}.yuv", run.pts),
        };
        std::fs::write(dir.join(name), &bytes)?;
        use std::io::Write;
        let mut index = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(dir.join("index.tsv"))?;
        writeln!(
            index,
            "{before_pts}\t{}\t{before}\t{}\t{}\t{}\t{bits}\t{uv_offset}\t{total}\t{eighths}",
            run.pts,
            run.identity(),
            run.width,
            run.height,
        )?;
        if !middle {
            return Ok(());
        }
        // The two inputs of the pair as the runner received them: float quads, width x height.
        let inputs = self
            .quality_neural
            .paired
            .as_ref()
            .and_then(|p| p.inputs.as_ref());
        for (tag, id) in [("a", before), ("b", run.identity())] {
            match inputs.map(|i| i.read(id)).transpose()?.flatten() {
                Some(bytes) => std::fs::write(
                    dir.join(format!("{before_pts}-{}.in-{tag}.f32", run.pts)),
                    bytes,
                )?,
                None => eprintln!("rpv: rife2x dump: no input of frame {tag} ({id})"),
            }
        }
        Ok(())
    }
    /// The dump's copy of `FrameOut`'s buffer into `host` (bound here to `memory`), submitted and
    /// waited for; its bytes.
    unsafe fn paired_dump_copy(
        &self,
        ctx: &Arc<rpv_vkvideo::DeviceContext>,
        host: vk::Buffer,
        memory: vk::DeviceMemory,
        total: u64,
        in_flight: &mut bool,
    ) -> Res<Vec<u8>> {
        let d = &self.device;
        let _p = self.quality_neural.paired.as_ref().unwrap();
        unsafe { d.bind_buffer_memory(host, memory, 0) }?;
        let cb = unsafe {
            d.allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default()
                    .command_pool(self.pool)
                    .level(vk::CommandBufferLevel::PRIMARY)
                    .command_buffer_count(1),
            )
        }?[0];
        let fence = unsafe { d.create_fence(&vk::FenceCreateInfo::default(), None) }?;
        let done = (|| -> Res<()> {
            unsafe {
                d.begin_command_buffer(
                    cb,
                    &vk::CommandBufferBeginInfo::default()
                        .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                )?;
                let before_copy = [vk::MemoryBarrier2::default()
                    .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                    .src_access_mask(vk::AccessFlags2::MEMORY_WRITE)
                    .dst_stage_mask(vk::PipelineStageFlags2::TRANSFER)
                    .dst_access_mask(vk::AccessFlags2::TRANSFER_READ)];
                d.cmd_pipeline_barrier2(
                    cb,
                    &vk::DependencyInfo::default().memory_barriers(&before_copy),
                );
                let region = [vk::BufferCopy::default().size(total)];
                let shared = self.quality_neural.shared_rife.as_ref().unwrap();
                let out_buf = shared
                    .frame_out
                    .as_ref()
                    .map_or_else(|| shared.rife.output().0, |fo| fo.buffer().0);
                d.cmd_copy_buffer(cb, out_buf, host, &region);
                let to_host = [vk::MemoryBarrier2::default()
                    .src_stage_mask(vk::PipelineStageFlags2::TRANSFER)
                    .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                    .dst_stage_mask(vk::PipelineStageFlags2::HOST)
                    .dst_access_mask(vk::AccessFlags2::HOST_READ)];
                d.cmd_pipeline_barrier2(
                    cb,
                    &vk::DependencyInfo::default().memory_barriers(&to_host),
                );
                d.end_command_buffer(cb)?;
                let cbs = [vk::CommandBufferSubmitInfo::default().command_buffer(cb)];
                {
                    let _lock = ctx.lock_queue(self.queue);
                    d.queue_submit2(
                        self.queue,
                        &[vk::SubmitInfo2::default().command_buffer_infos(&cbs)],
                        fence,
                    )?;
                }
                *in_flight = true;
                d.wait_for_fences(&[fence], true, 2_000_000_000)?;
                *in_flight = false;
            }
            Ok(())
        })();
        if !*in_flight {
            unsafe {
                d.destroy_fence(fence, None);
                d.free_command_buffers(self.pool, &[cb]);
            }
        }
        done?;
        let bytes = unsafe {
            let at = d.map_memory(memory, 0, total, vk::MemoryMapFlags::empty())?;
            let bytes = std::slice::from_raw_parts(at as *const u8, total as usize).to_vec();
            d.unmap_memory(memory);
            bytes
        };
        Ok(bytes)
    }
    /// After `Interp::frame`: the run the scheduler wants, on one of the `frames` (the one on
    /// screen first); `device` gives the device frame a run reads (a processor frame's copy,
    /// uploaded on this refresh at the latest; `None`: no run this refresh).
    pub fn paired_start<'a>(
        &mut self,
        frames: impl Iterator<Item = &'a Frame>,
        device: impl FnMut(&Frame) -> Option<rpv_vkvideo::GpuFrame>,
    ) {
        self.paired_start_at(self.present_id + 1, frames, device);
    }
    fn paired_start_at<'a>(
        &mut self,
        seq: u64,
        frames: impl Iterator<Item = &'a Frame>,
        mut device: impl FnMut(&Frame) -> Option<rpv_vkvideo::GpuFrame>,
    ) {
        if !self
            .quality_neural
            .paired
            .as_ref()
            .is_some_and(|p| p.engaged)
        {
            return;
        }
        self.paired_drain_abandon();
        let Some(p) = self.quality_neural.paired.as_mut().filter(|p| p.engaged) else {
            return;
        };
        let Some(start) = p.scheduler.wants() else {
            return;
        };
        let (run, before_pts, from_pts) =
            find_paired_frames(frames, [start.id, start.before, start.from], |f| {
                (f.identity(), f.pts())
            });
        let Some(run) = run.and_then(&mut device) else {
            trace(seq, format_args!("nostart {} device", start.id));
            return;
        };
        let Some(p) = self.quality_neural.paired.as_mut() else {
            return;
        };
        // A frame whose decode (or upload: its own `ready`) has not completed waits for a later
        // refresh, as `start_ahead`.
        let decoded = unsafe { self.device.get_semaphore_counter_value(run.ready.0) }
            .is_ok_and(|v| v >= run.ready.1);
        if !decoded {
            trace(seq, format_args!("nostart {} decode", start.id));
            return;
        }
        // Without the earlier frame's time there is no instant for the pair: the run only loads
        // its frame (a cut), never a picture stamped with the run frame's own time.
        let (start, pts) = neural_slices::timed_start(start, before_pts, from_pts);
        let depth = if run.format == vk::Format::G8_B8R8_2PLANE_420_UNORM {
            8
        } else {
            10
        };
        let resolved = run
            .metadata()
            .resolve_for(depth, run.height)
            .metadata
            .color
            .value;
        let Some(shared) = self.quality_neural.shared_rife.as_mut() else {
            return;
        };
        shared.rife.set_color(
            rpv_nn::ColorMatrix::from_h273(resolved.matrix),
            resolved.range == rpv_core::video_metadata::Range::Full,
        );
        let (generation, steps) = shared.rife.push(start.cut);
        let pair = steps.end == shared.rife.steps();
        trace(
            seq,
            format_args!(
                "begin {} before {} from {} instants {:?} cut {} steps {:?} pair {pair}",
                start.id, start.before, start.from, start.instants, start.cut, steps
            ),
        );
        p.scheduler.begin(start, generation, &p.costs, steps, pair);
        p.run = Some((run, start.before, pts, before_pts));
    }
    /// After the refresh's draw: unified arbiter when restoration and RIFE are both active
    /// (priority 1: restoration slice; priority 2: RIFE slice, never on `new_picture` and never
    /// overlapping fences), or solo RIFE submission when restoration slicing is inactive.
    pub fn paired_submit(&mut self, motion: Option<&mut rpv_vkvideo::Motion>, motion_failed: bool) {
        // A stopped build is collected and discarded here too: after quality falls back nothing
        // calls `paired_mode`, and its result would hold its memory until exit.
        if self
            .quality_neural
            .paired_job
            .as_ref()
            .is_some_and(|j| j.stop.load(std::sync::atomic::Ordering::Relaxed))
        {
            self.paired_poll_job();
        }
        let new_picture = std::mem::take(&mut self.quality_neural.new_picture);
        let seq = self.present_id;
        let pending = self
            .quality_neural
            .slices
            .as_ref()
            .is_some_and(|s| s.pending.is_some());
        match paired_submit_gate(motion_failed, pending) {
            PairedSubmitGate::ReleaseMotionFailed => {
                if self.quality_neural.paired.is_some() || self.quality_neural.paired_job.is_some()
                {
                    self.paired_refuse("motion engine unavailable".into());
                }
                return;
            }
            PairedSubmitGate::WaitPending => {
                if let Some(p) = self.quality_neural.paired.as_mut().filter(|p| p.engaged) {
                    p.scheduler.note_refresh(new_picture);
                }
                return;
            }
            PairedSubmitGate::Proceed => {}
        }
        let restoring = self
            .restore_quality()
            .and_then(|q| q.slicer.as_ref())
            .is_some();
        if restoring && self.paired_engaged() {
            if new_picture {
                if let Some(p) = self.quality_neural.paired.as_mut() {
                    p.scheduler.note_refresh(true);
                }
                return;
            }
            self.start_ahead();
            if self
                .restore_quality()
                .and_then(|q| q.slicer.as_ref())
                .is_some_and(neural_slices::Scheduler::has_step)
            {
                if let Some(p) = self.quality_neural.paired.as_mut() {
                    p.scheduler.note_refresh(false);
                }
                unsafe { self.submit_slice_checked() };
                return;
            }
        }
        // The plan can be ready before the motion engine (cold shader cache): no RIFE slice until
        // it is in, so the pair is not refused for the file.
        if neural_slices::paired_waits_for_motion(motion.is_some(), motion_failed) {
            if self.paired_engaged() {
                trace(seq, format_args!("nomotion new {new_picture}"));
            }
            return;
        }
        if !self
            .quality_neural
            .paired
            .as_ref()
            .is_some_and(|p| p.engaged)
        {
            return;
        }
        self.paired_drain_abandon();
        let Some(p) = self.quality_neural.paired.as_mut().filter(|p| p.engaged) else {
            return;
        };
        let Some(step) = p.scheduler.step(new_picture) else {
            if self
                .quality_neural
                .paired
                .as_ref()
                .is_some_and(|p| p.engaged)
            {
                trace(seq, format_args!("noslice new {new_picture}"));
            }
            return;
        };
        trace_at(
            seq,
            format_args!(
                "slice {:?} first {} last {} new {new_picture}",
                step.rife, step.first, step.last
            ),
        );
        if let Err(e) = unsafe { self.paired_record(step, motion) } {
            // Whatever was recorded into the slice never runs (its command buffer is reset unsubmitted
            // at the slot's next use): the runner forgets it before the plan is dropped.
            if let Some(shared) = self.quality_neural.shared_rife.as_mut() {
                shared.rife.abandon();
            }
            self.paired_refuse(format!("a slice could not be submitted: {e}"));
        }
    }
    unsafe fn paired_record(
        &mut self,
        step: PairedStep,
        motion: Option<&mut rpv_vkvideo::Motion>,
    ) -> Res<()> {
        let Some((run, before, from_pts, _)) = self
            .quality_neural
            .paired
            .as_ref()
            .and_then(|p| p.run.clone())
        else {
            return Err("a slice without its run".into());
        };
        let (slot, cb, fence) = unsafe { self.slice_begin() }?;
        let p = self.quality_neural.paired.as_mut().unwrap();
        let shared = self
            .quality_neural
            .shared_rife
            .as_mut()
            .ok_or("paired slice without shared rife")?;
        let ten = run.format == vk::Format::G10X6_B10X6R10X6_2PLANE_420_UNORM_3PACK16;
        let mut waits = vec![];
        unsafe {
            if step.first {
                if let Some(frame_in) = shared.frame_in.as_mut() {
                    frame_in.record(
                        cb,
                        run.luma,
                        run.chroma,
                        run.extent(),
                        vk::ImageLayout::GENERAL,
                        ten,
                        run.crop,
                    )?;
                    if let Some(inputs) = p.inputs.as_mut() {
                        inputs.record(cb, frame_in.buffer().0, run.identity());
                    }
                } else {
                    shared.rife.set_frame_in(
                        run.luma,
                        run.chroma,
                        run.extent(),
                        vk::ImageLayout::GENERAL,
                        ten,
                        run.crop,
                    )?;
                }
                waits.push(decode_wait(&run));
                p.frames.input = Some(run.clone());
            }
            if step.last && shared.frame_out.is_none() {
                shared.rife.set_output_ten(ten);
            }
            shared.rife.set_timestep(step.eighths)?;
            if step.replay {
                shared.rife.replay(step.generation, cb, step.rife.clone())?;
            } else {
                shared
                    .rife
                    .record(step.generation, cb, step.rife.clone(), None)?;
            }
            if step.last {
                let out_buf = if let Some(frame_out) = shared.frame_out.as_mut() {
                    frame_out.record(cb, ten)?;
                    frame_out.buffer().0
                } else {
                    shared.rife.output().0
                };
                let motion = motion.ok_or("no motion engine for the invented frame")?;
                let from =
                    from_pts.ok_or("an invented picture without the earlier frame's time")?;
                let pts = neural_slices::instant_pts(from, run.pts, step.eighths);
                let made = motion.frame_from_buffer(cb, out_buf, &run, pts)?;
                p.frames.writing = Some((before, run.identity(), step.eighths, made));
            }
        }
        let generation = step.generation;
        unsafe { self.slice_send(slot, cb, fence, &waits, SliceOwner::Paired) }?;
        // Submitted: the picture whose features copy it carries is stored, and the pool image the
        // invented picture is copied into has a known layout from now on.
        if let Some(shared) = self.quality_neural.shared_rife.as_mut() {
            shared.rife.confirm(generation);
        }
        if let Some(p) = self.quality_neural.paired.as_mut()
            && step.last
            && let Some((.., made)) = &p.frames.writing
        {
            rpv_vkvideo::Motion::buffer_frame_submitted(made);
        }
        Ok(())
    }
    /// The largest network slice this pipeline sends after a present, from its plan's step costs;
    /// none without a network attached.
    pub(super) fn slice_peak_ns(&self) -> Option<u64> {
        let n = &self.quality_neural;
        self.quality.as_ref().and_then(|q| q.slicer.as_ref())?;
        let ms = n
            .cuts
            .iter()
            .filter_map(|r| n.costs.get(r.clone()))
            .map(|c| c.iter().sum::<f64>())
            .fold(0.0, f64::max);
        Some((ms * 1e6).round() as u64)
    }
    /// The picture held on screen waits to start its own run.
    fn neural_wants_own(&self) -> bool {
        let own = self.quality_neural.next.as_ref().filter(|n| n.own);
        let slicer = self.restore_quality().and_then(|q| q.slicer.as_ref());
        own.zip(slicer).is_some_and(|(n, s)| s.wants_own(n.id))
    }
    /// No network work that needs the refreshes: no slice run or slice in flight, no frame waiting
    /// to start one, no plan being made, no paired interpolation engaged.
    pub fn neural_idle(&self) -> bool {
        let n = &self.quality_neural;
        let next = n.next.as_ref().map(|next| next.id);
        self.pending_2x.is_none()
            && self
                .quality
                .as_ref()
                .and_then(|q| q.slicer.as_ref())
                .is_none_or(|s| s.idle(next))
            && n.slices.as_ref().is_none_or(|s| s.pending.is_none())
            && n.job.is_none()
            && n.paired_job.is_none()
            && n.camera_rife_job.is_none()
            && n.quality_shader_job.is_none()
            && !self.quality_progressive_active
            && n.want.is_none()
            && !self.paired_engaged()
            && !self.neural_wants_own()
    }
    pub(super) fn paired_engaged(&self) -> bool {
        self.quality_neural
            .paired
            .as_ref()
            .is_some_and(|p| p.engaged)
    }

    pub fn camera_rife_ready(&self) -> bool {
        self.quality_neural.shared_rife.is_some()
            && self.quality_neural.camera_rife_failed.is_none()
    }

    pub fn camera_rife_no_coop(&self) -> bool {
        camera_rife::no_coop_mode(self.quality_coop)
    }

    pub fn camera_rife_last_was_sliced(&self) -> bool {
        self.quality_neural.camera_rife.last_was_sliced
    }

    pub fn camera_rife_half1_est_ns(&self) -> u64 {
        self.quality_neural.camera_rife.half1_est_ns
    }

    pub fn camera_rife_slice_floor_ns(&self) -> u64 {
        let cr = &self.quality_neural.camera_rife;
        let source = if cr.active_source_size[0] > 0 && cr.active_source_size[1] > 0 {
            cr.active_source_size
        } else {
            self.quality_neural.camera_rife_size.unwrap_or([0, 0])
        };
        let internal = if cr.active_internal_size[0] > 0 && cr.active_internal_size[1] > 0 {
            cr.active_internal_size
        } else {
            self.quality_neural
                .shared_rife
                .as_ref()
                .map_or([0, 0], |s| s.rife.internal_size())
        };
        camera_rife::scaled_detect_slice_ns(source, internal)
    }

    pub fn camera_rife_is_dup_id(&self, id: u64) -> bool {
        self.quality_neural.camera_rife.is_dup_id(id)
    }

    pub fn camera_rife_pan_report(&self) -> Option<camera_rife::PanReport> {
        self.quality_neural.camera_rife.pan_report()
    }

    pub fn camera_rife_pan_report_for(&self, pair: (u64, u64)) -> Option<camera_rife::PanReport> {
        self.quality_neural.camera_rife.pan_report_matches(pair)
    }

    pub fn camera_rife_canonical_pair(&self, pair: (u64, u64)) -> (u64, u64) {
        self.quality_neural.camera_rife.canonical_pair(pair)
    }

    pub fn camera_rife_canonical_a_ns(&mut self, pair: (u64, u64), fallback_a_ns: i64) -> i64 {
        self.quality_neural
            .camera_rife
            .canonical_a_ns(pair, fallback_a_ns)
    }

    pub fn camera_rife_engaged(&self) -> bool {
        self.quality_neural.camera_rife.engaged
    }

    pub fn camera_rife_preparing(&self) -> bool {
        self.quality_neural.camera_rife_job.is_some()
    }

    pub fn camera_rife_resolve_distinct_pair<'a>(
        &mut self,
        a: &'a Frame,
        upcoming: impl IntoIterator<Item = &'a Frame>,
    ) -> Option<(&'a Frame, &'a Frame)> {
        self.quality_neural
            .camera_rife
            .resolve_distinct_pair(a, upcoming)
    }

    /// Synthesizes and downloads raw 8-bit 4:2:0 bytes at `t` for `RPV_INTERP_DEBUG` dumps.
    pub fn camera_rife_dump_pair(
        &mut self,
        frame_a: &Frame,
        frame_b: &Frame,
        t: f32,
    ) -> Res<(Vec<u8>, u32, u32)> {
        let pair = (frame_a.identity(), frame_b.identity());
        if !self.camera_rife_can_synth(pair) {
            return Err("camera-rife pair not ready for dump".into());
        }
        let mem_props = unsafe {
            self.instance
                .get_physical_device_memory_properties(self.pdev)
        };
        let mem_type = move |bits: u32, flags: vk::MemoryPropertyFlags| -> Res<u32> {
            mem_props
                .memory_types
                .iter()
                .enumerate()
                .take(mem_props.memory_type_count as usize)
                .find(|(i, mt)| (bits & (1 << i)) != 0 && mt.property_flags.contains(flags))
                .map(|(i, _)| i as u32)
                .ok_or_else(|| "no matching memory type".into())
        };
        let (slot, cb, fence) = unsafe { self.slice_begin()? };
        let dst_ten = false;
        let (shared_size, run_gen, finished_anchor, total_bytes, host_buf, host_mem, ptr) = {
            let shared = self
                .quality_neural
                .shared_rife
                .as_mut()
                .ok_or("missing shared rife")?;
            let cr = &mut self.quality_neural.camera_rife;
            let ep_a = cr.pair_a.as_ref().ok_or("missing pair_a")?.clone();
            let ep_b = cr.pair_b.as_ref().ok_or("missing pair_b")?.clone();
            let shared_size = shared.size;
            let (_, total_bytes) = rpv_nn::FrameOut::layout(shared_size, dst_ten);
            let device = self.device.clone();
            let res: Res<(u64, bool, vk::Buffer, vk::DeviceMemory, *mut u8)> = (|| unsafe {
                let run_gen = cr.generation;
                let mut finished_anchor = false;
                if cr.stage == camera_rife::PairStage::NeedFinishAnchor {
                    shared.rife.set_timestep_f32(0.5)?;
                    shared.rife.record_finish_anchor(run_gen, cb)?;
                    cr.stage = camera_rife::PairStage::Ready;
                    finished_anchor = true;
                }
                shared.rife.record_instant(run_gen, cb, t)?;
                let out_buf = if camera_rife::can_use_final_yuv(shared_size) {
                    let yuv_target = camera_rife::yuv_target_from_pair(&ep_a, Some(&ep_b), dst_ten);
                    shared.rife.record_final_yuv(run_gen, cb, &yuv_target)?;
                    shared.rife.output().0
                } else {
                    shared.rife.record_final_legacy(run_gen, cb)?;
                    if let Some(frame_out) = shared.frame_out.as_mut() {
                        frame_out.record(cb, dst_ten)?;
                        frame_out.buffer().0
                    } else {
                        shared.rife.output().0
                    }
                };
                let host_buf = device.create_buffer(
                    &vk::BufferCreateInfo::default()
                        .size(total_bytes)
                        .usage(vk::BufferUsageFlags::TRANSFER_DST),
                    None,
                )?;
                let req = device.get_buffer_memory_requirements(host_buf);
                let mem_idx = match mem_type(
                    req.memory_type_bits,
                    vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
                ) {
                    Ok(i) => i,
                    Err(e) => {
                        device.destroy_buffer(host_buf, None);
                        return Err(e);
                    }
                };
                let host_mem = match device.allocate_memory(
                    &vk::MemoryAllocateInfo::default()
                        .allocation_size(req.size)
                        .memory_type_index(mem_idx),
                    None,
                ) {
                    Ok(m) => m,
                    Err(e) => {
                        device.destroy_buffer(host_buf, None);
                        return Err(e.into());
                    }
                };
                if let Err(e) = device.bind_buffer_memory(host_buf, host_mem, 0) {
                    device.destroy_buffer(host_buf, None);
                    device.free_memory(host_mem, None);
                    return Err(e.into());
                }
                let ptr = match device.map_memory(
                    host_mem,
                    0,
                    total_bytes,
                    vk::MemoryMapFlags::empty(),
                ) {
                    Ok(p) => p.cast::<u8>(),
                    Err(e) => {
                        device.destroy_buffer(host_buf, None);
                        device.free_memory(host_mem, None);
                        return Err(e.into());
                    }
                };
                let pre = [vk::MemoryBarrier2::default()
                    .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                    .src_access_mask(vk::AccessFlags2::SHADER_WRITE)
                    .dst_stage_mask(vk::PipelineStageFlags2::TRANSFER)
                    .dst_access_mask(vk::AccessFlags2::TRANSFER_READ)];
                let post = [vk::MemoryBarrier2::default()
                    .src_stage_mask(vk::PipelineStageFlags2::TRANSFER)
                    .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                    .dst_stage_mask(vk::PipelineStageFlags2::HOST)
                    .dst_access_mask(vk::AccessFlags2::HOST_READ)];
                device.cmd_pipeline_barrier2(
                    cb,
                    &vk::DependencyInfo::default().memory_barriers(&pre),
                );
                device.cmd_copy_buffer(
                    cb,
                    out_buf,
                    host_buf,
                    &[vk::BufferCopy::default().size(total_bytes)],
                );
                device.cmd_pipeline_barrier2(
                    cb,
                    &vk::DependencyInfo::default().memory_barriers(&post),
                );
                Ok((run_gen, finished_anchor, host_buf, host_mem, ptr))
            })();
            match res {
                Ok((run_gen, finished_anchor, host_buf, host_mem, ptr)) => (
                    shared_size,
                    run_gen,
                    finished_anchor,
                    total_bytes,
                    host_buf,
                    host_mem,
                    ptr,
                ),
                Err(e) => {
                    unsafe {
                        let _ = device.end_command_buffer(cb);
                    }
                    return Err(e);
                }
            }
        };
        let mut waits = Vec::new();
        for f in [frame_a, frame_b] {
            if let Frame::Gpu(g) = f {
                waits.push(decode_wait(g));
            }
        }
        if let Err(e) = unsafe { self.slice_send(slot, cb, fence, &waits, SliceOwner::CameraRife) }
        {
            unsafe {
                self.device.unmap_memory(host_mem);
                self.device.destroy_buffer(host_buf, None);
                self.device.free_memory(host_mem, None);
            }
            return Err(e);
        }
        if finished_anchor && let Some(shared) = self.quality_neural.shared_rife.as_mut() {
            shared.rife.confirm(run_gen);
        }
        self.wait_slices();
        let [w, h] = shared_size;
        let (uv_off, _) = rpv_nn::FrameOut::layout(shared_size, dst_ten);
        let cw = w.div_ceil(2) as usize;
        let ch = h.div_ceil(2) as usize;
        let mut yuv420 = Vec::with_capacity((w as usize) * (h as usize) + cw * ch * 2);
        unsafe {
            let src = std::slice::from_raw_parts(ptr, total_bytes as usize);
            let y_len = (w as usize) * (h as usize);
            yuv420.extend_from_slice(&src[..y_len]);
            let uv = &src[uv_off as usize..];
            for i in 0..cw * ch {
                yuv420.push(uv[i * 2]);
            }
            for i in 0..cw * ch {
                yuv420.push(uv[i * 2 + 1]);
            }
            self.device.unmap_memory(host_mem);
            self.device.destroy_buffer(host_buf, None);
            self.device.free_memory(host_mem, None);
        }
        Ok((yuv420, w, h))
    }

    pub fn camera_rife_in_flight_pair(&self, pair: (u64, u64)) -> bool {
        let cr = &self.quality_neural.camera_rife;
        cr.matches_active_pair(pair)
            && matches!(
                cr.stage,
                camera_rife::PairStage::Detecting | camera_rife::PairStage::FinishingAnchor
            )
    }

    /// Bounded (<= 3 ms) wait for an in-flight `Detect`/`FinishingAnchor` slice matching `pair`
    /// so `Stride-1` pair boundaries do not drop a refresh to `late_pair`.
    pub fn camera_rife_wait_pending_pair(&mut self, pair: (u64, u64)) {
        let Some((slot, SliceOwner::CameraRife)) =
            self.quality_neural.slices.as_ref().and_then(|s| s.pending)
        else {
            return;
        };
        let cr = &self.quality_neural.camera_rife;
        if !cr.matches_active_pair(pair)
            || !matches!(
                cr.stage,
                camera_rife::PairStage::Detecting | camera_rife::PairStage::FinishingAnchor
            )
        {
            return;
        }
        let fence = self.quality_neural.slices.as_ref().unwrap().fences[slot];
        if unsafe { self.device.wait_for_fences(&[fence], true, 4_500_000) }.is_ok() {
            self.quality_neural.slices.as_mut().unwrap().pending = None;
            self.finish_slice(SliceOwner::CameraRife, self.present_id + 1, "wait_pair");
        }
    }

    pub fn camera_rife_has_cached_synth(&self, synth_id: u64) -> bool {
        self.quality_neural.camera_rife.last_drawn_synth_id == Some(synth_id)
            || self
                .quality_neural
                .camera_rife
                .synth_yuv
                .cached_views(synth_id)
                .is_some()
    }

    pub fn camera_rife_can_synth(&self, pair: (u64, u64)) -> bool {
        self.camera_rife_ready() && self.quality_neural.camera_rife.can_synth_pair(pair)
    }

    pub fn camera_rife_reset(&mut self) {
        let has_pending = self
            .quality_neural
            .slices
            .as_ref()
            .is_some_and(|s| matches!(s.pending, Some((_, SliceOwner::CameraRife))));
        if has_pending {
            self.wait_slices();
        }
        let shared = self.quality_neural.shared_rife.as_mut();
        self.quality_neural.camera_rife.reset_state(shared);
    }

    fn camera_rife_poll_job(&mut self) {
        let Some(job) = self.quality_neural.camera_rife_job.as_ref() else {
            return;
        };
        let got = match job.done.try_recv() {
            Ok(r) => r,
            Err(std::sync::mpsc::TryRecvError::Empty) => return,
            Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                Err("the camera RIFE worker failed".into())
            }
        };
        let job = self.quality_neural.camera_rife_job.take().unwrap();
        let _ = job.thread.join();
        if job.stop.load(std::sync::atomic::Ordering::Relaxed)
            || Some(job.size) != self.quality_neural.camera_rife_size
        {
            return;
        }
        match got {
            Ok(shared) => {
                self.replace_shared_rife(Some(shared));
                self.quality_neural.camera_rife_failed = None;
            }
            Err(e) => {
                eprintln!("rpv: camera-rife off, {e}");
                self.quality_neural.camera_rife_failed =
                    Some(rpv::stats::EngineReason::classify(&e));
            }
        }
    }

    /// Pre-draw hook for `Mode::Camera`: manages `SharedRife` lifecycle (reusing across
    /// `Câmera ↔ Completa` at the same source size) and polls completed slices.
    pub fn camera_rife_pre_draw(
        &mut self,
        setting: rpv::interp::Mode,
        effective: rpv::interp::Mode,
        rife2x: bool,
        frame: &Frame,
    ) -> bool {
        self.quality_neural.interp_setting = setting;
        self.camera_rife_poll_job();
        self.poll_slices(self.present_id + 1, "pre");

        if effective != rpv::interp::Mode::Camera || rife2x {
            if self.quality_neural.camera_rife.engaged {
                if let Some(job) = &self.quality_neural.camera_rife_job {
                    job.stop.store(true, std::sync::atomic::Ordering::Relaxed);
                }
                self.quality_neural.camera_rife.engaged = false;
                if self.paired_engaged() || rife2x || setting == rpv::interp::Mode::All {
                    // Retain `shared_rife` for `Completa` when same size.
                    let has_pending =
                        self.quality_neural.slices.as_ref().is_some_and(|s| {
                            matches!(s.pending, Some((_, SliceOwner::CameraRife)))
                        });
                    if has_pending {
                        self.wait_slices();
                    }
                    let shared = self.quality_neural.shared_rife.as_mut();
                    self.quality_neural.camera_rife.reset_state(shared);
                } else {
                    self.camera_rife_reset();
                    self.replace_shared_rife(None);
                    self.quality_neural.camera_rife_size = None;
                }
            }
            return false;
        }

        if !camera_rife::camera_rife_supported(self.quality_int8) {
            return false;
        }

        let size = [frame.width(), frame.height()];
        if self.quality_neural.camera_rife_size != Some(size) {
            if let Some(job) = &self.quality_neural.camera_rife_job {
                job.stop.store(true, std::sync::atomic::Ordering::Relaxed);
            }
            self.camera_rife_reset();
            self.quality_neural.camera_rife_size = Some(size);
            self.quality_neural.camera_rife_failed = None;
            if self
                .quality_neural
                .shared_rife
                .as_ref()
                .is_some_and(|s| s.size != size)
            {
                self.replace_shared_rife(None);
            }
        }
        self.quality_neural.camera_rife.engaged = true;
        if self.quality_neural.camera_rife_failed.is_some() {
            return false;
        }
        if let Some(shared) = self.quality_neural.shared_rife.as_ref()
            && shared.size == size
        {
            return true;
        }
        if self.quality_neural.camera_rife_job.is_some()
            || self.quality_neural.paired_job.is_some()
            || self.quality_neural.job.is_some()
        {
            return true;
        }
        let Some(ctx) = self.decode_context.clone() else {
            return true;
        };
        let (Some(dir), Some(hash)) = (neural::models_dir(), neural::rife2x_hash()) else {
            self.quality_neural.camera_rife_failed = Some(rpv::stats::EngineReason::ModelMissing);
            return false;
        };
        let manifest = dir.join(neural::RIFE2X_MANIFEST);
        if !manifest.is_file() {
            self.quality_neural.camera_rife_failed = Some(rpv::stats::EngineReason::ModelMissing);
            return false;
        }
        let shared_bank = if self.quality_int8 {
            self.ensure_nn_bank().ok()
        } else {
            None
        };
        let (fma, int8, coop, coop_k_tile, coop_subgroup, storage16, has_memory_budget) = (
            self.quality_fma,
            self.quality_int8,
            self.quality_coop,
            self.quality_coop_k_tile,
            self.quality_coop_subgroup,
            self.quality_storage16,
            self.has_memory_budget,
        );
        let (tx, done) = std::sync::mpsc::channel();
        let stop = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let flag = stop.clone();
        match std::thread::Builder::new()
            .name("rpv-camera-rife-build".into())
            .spawn(move || {
                let owner: Arc<dyn DeviceOwner> = Arc::new(Owner {
                    ctx,
                    fma,
                    int8,
                    coop,
                    coop_k_tile,
                    coop_subgroup,
                    storage16,
                    has_memory_budget,
                });
                let _ = tx.send(camera_rife::build_shared_rife(
                    owner,
                    &manifest,
                    &hash,
                    size,
                    shared_bank,
                    &flag,
                ));
            }) {
            Ok(thread) => {
                self.quality_neural.camera_rife_job = Some(CameraRifeJob {
                    size,
                    done,
                    stop,
                    thread,
                });
            }
            Err(e) => {
                eprintln!("rpv: camera-rife off, no builder thread: {e}");
                self.quality_neural.camera_rife_failed =
                    Some(rpv::stats::EngineReason::classify(&e.to_string()));
                return false;
            }
        }
        true
    }

    /// Post-present arbiter for `Mode::Camera` (`RIFE-Canvas`): Priority 1 is `Restore`,
    /// Priority 2 is `CameraRife` (`PrimeA -> Detect -> FinishAnchor -> InstantHalf1`).
    /// Pumps pending `Restore2xAnime` slices on refreshes where `camera_rife` is engaged
    /// (so `draw_quality` deferred slice submission) but no distinct `(A, B)` pair exists
    /// in the lookahead queue (e.g., duplicate-frame runs or end-of-stream).
    pub fn camera_rife_pump_restore(&mut self) {
        let _new_picture = std::mem::take(&mut self.quality_neural.new_picture);
        let seq = self.present_id;
        self.poll_slices(seq, "post");
        if self
            .quality_neural
            .slices
            .as_ref()
            .is_some_and(|s| s.pending.is_some())
        {
            return;
        }
        let restoring = self
            .restore_quality()
            .and_then(|q| q.slicer.as_ref())
            .is_some();
        if restoring && self.quality_neural.camera_rife.engaged {
            self.start_ahead();
            if self
                .restore_quality()
                .and_then(|q| q.slicer.as_ref())
                .is_some_and(neural_slices::Scheduler::has_step)
            {
                unsafe { self.submit_slice_checked() };
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn camera_rife_submit(
        &mut self,
        frame_a: &Frame,
        frame_b: &Frame,
        b_ns: i64,
        t_ns: i64,
        interval_ns: u64,
        next_t: Option<f32>,
        stride: u8,
        built_ago: Option<u64>,
        nearest: bool,
        is_cut: bool,
        next_a: Option<&Frame>,
        next_b: Option<&Frame>,
        allow_gentle_cleanup: bool,
        next_b_ns: Option<i64>,
    ) {
        let new_picture = std::mem::take(&mut self.quality_neural.new_picture);
        let seq = self.present_id;
        self.poll_slices(seq, "post");
        if self
            .quality_neural
            .slices
            .as_ref()
            .is_some_and(|s| s.pending.is_some())
        {
            return;
        }
        let restoring = self
            .restore_quality()
            .and_then(|q| q.slicer.as_ref())
            .is_some();
        if restoring && self.quality_neural.camera_rife.engaged {
            self.start_ahead();
            if self
                .restore_quality()
                .and_then(|q| q.slicer.as_ref())
                .is_some_and(neural_slices::Scheduler::has_step)
            {
                unsafe { self.submit_slice_checked() };
                return;
            }
            if new_picture {
                return;
            }
        }
        let cur_pair = (frame_a.identity(), frame_b.identity());
        let next_pair_frames = next_a
            .zip(next_b)
            .filter(|(na, nb)| (na.identity(), nb.identity()) != cur_pair);
        if !new_picture && self.quality_neural.camera_rife.engaged {
            if self.try_submit_restore_finalize(
                frame_b,
                Some(b_ns),
                [cur_pair.0, cur_pair.1],
                allow_gentle_cleanup,
            ) {
                return;
            }
            let cur_decided = {
                let cr = &self.quality_neural.camera_rife;
                (cr.matches_active_pair(cur_pair) && cr.stage == camera_rife::PairStage::Ready)
                    || cr.checked_non_pan_b == Some(cur_pair.1)
            };
            let handover_urgent = next_pair_frames.is_some_and(|(na, nb)| {
                let np = (na.identity(), nb.identity());
                let cr = &self.quality_neural.camera_rife;
                cr.checked_non_pan_b != Some(np.1)
                    && !(cr.matches_active_pair(np) && cr.stage == camera_rife::PairStage::Ready)
                    && cr.matches_active_pair(cur_pair)
                    && camera_rife::should_handover(
                        cr.last_est.is_pan,
                        t_ns,
                        interval_ns,
                        b_ns,
                        stride,
                        built_ago,
                        nearest,
                    )
            });
            if cur_decided
                && !handover_urgent
                && let Some(nb) = next_b
                && self.try_submit_restore_finalize(
                    nb,
                    next_b_ns,
                    [cur_pair.0, cur_pair.1],
                    allow_gentle_cleanup,
                )
            {
                return;
            }
        }
        if !self.quality_neural.camera_rife.engaged || !self.camera_rife_ready() {
            return;
        }
        if is_cut {
            self.quality_neural.camera_rife.detector.reset();
            self.quality_neural.camera_rife.primed_id = None;
            self.quality_neural.camera_rife.checked_non_pan_b = None;
            self.quality_neural.camera_rife.stage = camera_rife::PairStage::Idle;
            self.quality_neural.camera_rife.half1_done = None;
            self.quality_neural.camera_rife.last_was_sliced = false;
            self.quality_neural.camera_rife.half1_gen =
                self.quality_neural.camera_rife.half1_gen.wrapping_add(1);
        }
        let already_handed_over = next_pair_frames.is_some_and(|(na, nb)| {
            self.quality_neural
                .camera_rife
                .matches_active_pair((na.identity(), nb.identity()))
        });
        let (target_a, target_b) = if already_handed_over {
            next_pair_frames.unwrap()
        } else if self
            .quality_neural
            .camera_rife
            .matches_active_pair(cur_pair)
            && camera_rife::should_handover(
                self.quality_neural.camera_rife.last_est.is_pan,
                t_ns,
                interval_ns,
                b_ns,
                stride,
                built_ago,
                nearest,
            )
            && let Some((na, nb)) = next_pair_frames
        {
            (na, nb)
        } else {
            (frame_a, frame_b)
        };
        let target_pair = (target_a.identity(), target_b.identity());
        let cr = &self.quality_neural.camera_rife;
        let matches_active = cr.matches_active_pair(target_pair);
        let active_or_target = cr
            .active_pair()
            .filter(|_| matches_active)
            .unwrap_or(target_pair);
        let already_non_pan = cr.checked_non_pan_b == Some(target_pair.1);
        let want_prime_or_detect = !already_non_pan
            && (!matches_active
                || (cr.stage == camera_rife::PairStage::Idle
                    && cr
                        .last_pan
                        .is_none_or(|r| r.pair.map(|p| p.1) != Some(target_pair.1))));
        let want_finish =
            !want_prime_or_detect && cr.stage == camera_rife::PairStage::NeedFinishAnchor;
        let want_half1 = !want_prime_or_detect
            && !want_finish
            && cr.stage == camera_rife::PairStage::Ready
            && stride >= 2
            && next_t.is_some_and(|t| {
                !cr.half1_done
                    .is_some_and(|(p, tp)| p == active_or_target && (tp - t).abs() <= 0.03)
            });

        if !want_prime_or_detect && !want_finish && !want_half1 {
            return;
        }

        // Check decode readiness for GPU frames before submitting the slice.
        let need_prime = want_prime_or_detect
            && self.quality_neural.camera_rife.primed_id != Some(target_a.identity());
        if need_prime {
            if let Frame::Gpu(g) = target_a {
                let done = unsafe { self.device.get_semaphore_counter_value(g.ready.0) }
                    .is_ok_and(|v| v >= g.ready.1);
                if !done {
                    return;
                }
            }
        } else {
            for f in [target_a, target_b] {
                if let Frame::Gpu(g) = f {
                    let done = unsafe { self.device.get_semaphore_counter_value(g.ready.0) }
                        .is_ok_and(|v| v >= g.ready.1);
                    if !done {
                        return;
                    }
                }
            }
        }

        let res: Res<Option<(camera_rife::PendingSliceKind, u64, bool)>> = (|| {
            let (slot, cb, fence) = unsafe { self.slice_begin() }?;
            let device = self.device.clone();
            let mem_props = unsafe {
                self.instance
                    .get_physical_device_memory_properties(self.pdev)
            };
            let mem_type = move |bits: u32, flags: vk::MemoryPropertyFlags| -> Res<u32> {
                mem_props
                    .memory_types
                    .iter()
                    .enumerate()
                    .take(mem_props.memory_type_count as usize)
                    .find(|(i, mt)| (bits & (1 << i)) != 0 && mt.property_flags.contains(flags))
                    .map(|(i, _)| i as u32)
                    .ok_or_else(|| "no matching memory type".into())
            };
            let mut waits = Vec::new();
            let (kind, generation, needs_confirm) = {
                let shared = self
                    .quality_neural
                    .shared_rife
                    .as_mut()
                    .ok_or("missing shared rife")?;
                let cr = &mut self.quality_neural.camera_rife;
                if want_prime_or_detect {
                    let protect = cr.protect_ids();
                    let ep_a = unsafe {
                        camera_rife::resolve_pair_ep(
                            &device,
                            cb,
                            &mut cr.planar,
                            protect,
                            target_a,
                            mem_type,
                        )?
                    };
                    let need_prime = cr.primed_id != Some(ep_a.id);
                    if need_prime {
                        if let Some(g) = &ep_a.gpu {
                            waits.push(decode_wait(g));
                            cr.retained_gpu.push(g.clone());
                        }
                        shared
                            .rife
                            .set_color(ep_a.spec.matrix, ep_a.spec.full_range);
                        camera_rife::bind_rife_frame_in(
                            &mut shared.rife,
                            ep_a.views,
                            ep_a.layout,
                            ep_a.spec,
                            ep_a.is_cpu,
                        )?;
                        let (run_gen, steps) = shared.rife.push(true);
                        let push_end = steps.start + shared.rife.pair_steps().start;
                        unsafe {
                            shared
                                .rife
                                .record(run_gen, cb, steps.start..push_end, None)?;
                        }
                        cr.generation = run_gen;
                        cr.pair_a = Some(ep_a.clone());
                        cr.pair_b = None;
                        cr.pair_a_ns = (target_pair != cur_pair).then_some(b_ns);
                        cr.stage = camera_rife::PairStage::Idle;
                        cr.half1_done = None;
                        cr.half1_gen = cr.half1_gen.wrapping_add(1);
                        (
                            camera_rife::PendingSliceKind::PrimeA { a_id: ep_a.id },
                            run_gen,
                            true,
                        )
                    } else {
                        let ep_b = unsafe {
                            camera_rife::resolve_pair_ep(
                                &device,
                                cb,
                                &mut cr.planar,
                                [Some(ep_a.id), Some(target_b.identity())],
                                target_b,
                                mem_type,
                            )?
                        };
                        if let Some(g) = &ep_b.gpu {
                            waits.push(decode_wait(g));
                            cr.retained_gpu.push(g.clone());
                        }
                        cr.ensure_coarse_buffer(&device, &shared.rife, mem_type)?;
                        cr.active_coarse_size = shared.rife.coarse_flow_size();
                        let src_size = self
                            .quality_neural
                            .camera_rife_size
                            .unwrap_or(ep_b.spec.extent);
                        cr.update_sizes(src_size, shared.rife.internal_size());
                        shared
                            .rife
                            .set_color(ep_b.spec.matrix, ep_b.spec.full_range);
                        camera_rife::bind_rife_frame_in(
                            &mut shared.rife,
                            ep_b.views,
                            ep_b.layout,
                            ep_b.spec,
                            ep_b.is_cpu,
                        )?;
                        let (run_gen, _) = shared.rife.push(false);
                        let switch_ns = if nearest {
                            b_ns.saturating_sub((interval_ns / 2) as i64)
                        } else {
                            b_ns
                        };
                        let last_before_switch = target_pair == cur_pair
                            || t_ns.saturating_add(interval_ns as i64) >= switch_ns;
                        let bundle = !camera_rife::no_coop_mode(self.quality_coop)
                            && cr.last_est.is_pan
                            && (stride == 1 || last_before_switch);
                        unsafe {
                            shared.rife.record_detect(run_gen, cb)?;
                            cr.record_coarse_copy(&device, cb, &shared.rife)?;
                            if bundle {
                                shared.rife.set_pan_params(rpv_nn::RifePanParams {
                                    h_cam: if cr.last_est.is_pan {
                                        cr.last_est.h_cam
                                    } else {
                                        [0.0; 6]
                                    },
                                    sigma_bg: if cr.last_est.is_pan && cr.last_est.sigma_bg > 0.0 {
                                        cr.last_est.sigma_bg
                                    } else {
                                        -1.0
                                    },
                                    var_b_grain: cr.var_b_grain,
                                });
                                shared.rife.set_timestep_f32(0.5)?;
                                shared.rife.record_finish_anchor(run_gen, cb)?;
                            }
                        }
                        cr.generation = run_gen;
                        cr.pair_a = Some(ep_a);
                        cr.pair_b = Some(ep_b);
                        if target_pair != cur_pair {
                            cr.pair_a_ns = Some(b_ns);
                        }
                        cr.stage = camera_rife::PairStage::Detecting;
                        cr.half1_done = None;
                        cr.half1_gen = cr.half1_gen.wrapping_add(1);
                        (
                            camera_rife::PendingSliceKind::Detect {
                                pair: target_pair,
                                bundled_anchor: bundle,
                            },
                            run_gen,
                            true,
                        )
                    }
                } else if want_finish {
                    let active = cr.active_pair().unwrap_or(target_pair);
                    let run_gen = cr.generation;
                    shared.rife.set_timestep_f32(0.5)?;
                    unsafe {
                        shared.rife.record_finish_anchor(run_gen, cb)?;
                    }
                    cr.stage = camera_rife::PairStage::FinishingAnchor;
                    (
                        camera_rife::PendingSliceKind::FinishAnchor { pair: active },
                        run_gen,
                        true,
                    )
                } else {
                    let active = cr.active_pair().unwrap_or(target_pair);
                    let t = next_t.unwrap();
                    let run_gen = cr.generation;
                    let (half1, _) = shared.rife.instant_flow_split_steps();
                    unsafe {
                        shared.rife.record_instant_range(run_gen, cb, t, half1)?;
                    }
                    // GPU intermediates now belong to `t`; drop any cached completion for a prior t.
                    cr.half1_done = None;
                    cr.half1_gen = cr.half1_gen.wrapping_add(1);
                    (
                        camera_rife::PendingSliceKind::InstantHalf1 {
                            pair: active,
                            t,
                            half1_gen: cr.half1_gen,
                        },
                        run_gen,
                        false,
                    )
                }
            };
            unsafe { self.slice_send(slot, cb, fence, &waits, SliceOwner::CameraRife)? };
            Ok(Some((kind, generation, needs_confirm)))
        })();

        match res {
            Ok(Some((kind, generation, needs_confirm))) => {
                if needs_confirm && let Some(shared) = self.quality_neural.shared_rife.as_mut() {
                    shared.rife.confirm(generation);
                }
                self.quality_neural.camera_rife.pending_slice = Some(kind);
            }
            Ok(None) => {}
            Err(e) => {
                if let Some(shared) = self.quality_neural.shared_rife.as_mut() {
                    shared.rife.abandon();
                }
                self.quality_neural.camera_rife.planar.invalidate_all();
                eprintln!("rpv: camera-rife slice failed: {e}");
                self.quality_neural.camera_rife_failed =
                    Some(rpv::stats::EngineReason::classify(&e.to_string()));
            }
        }
    }

    /// Synthesizes a `Target::Video` output frame for the classic/rotated `video.wgsl` path.
    pub(super) unsafe fn camera_rife_synth_target_video(
        &mut self,
        cb: vk::CommandBuffer,
        cs: &rpv::interp::CameraRifeSynth,
        frame_a: &Frame,
        frame_b: &Frame,
    ) -> Res<([vk::ImageView; 3], bool, camera_rife::RifeSrcSpec)> {
        let device = self.device.clone();
        let mem_props = unsafe {
            self.instance
                .get_physical_device_memory_properties(self.pdev)
        };
        let mem_type = move |bits: u32, flags: vk::MemoryPropertyFlags| -> Res<u32> {
            mem_props
                .memory_types
                .iter()
                .enumerate()
                .take(mem_props.memory_type_count as usize)
                .find(|(i, mt)| (bits & (1 << i)) != 0 && mt.property_flags.contains(flags))
                .map(|(i, _)| i as u32)
                .ok_or_else(|| "no matching memory type".into())
        };
        let shared = self
            .quality_neural
            .shared_rife
            .as_mut()
            .ok_or("missing shared rife")?;
        let cr = &mut self.quality_neural.camera_rife;
        if let Some((views, ten)) = cr.synth_yuv.cached_views(cs.id) {
            return Ok((views, ten, camera_rife::frame_spec(frame_a)));
        }
        let pair = (frame_a.identity(), frame_b.identity());
        if !cr.matches_active_pair(pair) {
            return Err("camera-rife pair mismatch".into());
        }
        let ep_a = cr.pair_a.as_ref().ok_or("missing pair_a")?.clone();
        let ep_b = cr.pair_b.as_ref().ok_or("missing pair_b")?.clone();
        let dst_ten = ep_a.spec.bit_depth >= 10;
        let spec = ep_a.spec;
        let run_gen = cr.generation;
        unsafe {
            if let Some((p, t_pred)) = cr.half1_done.take()
                && cr.matches_active_pair(p)
                && (t_pred - cs.t).abs() <= 0.03
            {
                let (_, half2) = shared.rife.instant_flow_split_steps();
                shared
                    .rife
                    .record_instant_range(run_gen, cb, t_pred, half2)?;
                cr.half1_gen = cr.half1_gen.wrapping_add(1);
                cr.last_was_sliced = true;
            } else {
                cr.half1_gen = cr.half1_gen.wrapping_add(1);
                shared.rife.record_instant(run_gen, cb, cs.t)?;
                cr.last_was_sliced = false;
            }
        }
        let out_buf = if camera_rife::can_use_final_yuv(shared.size) {
            let yuv_target = camera_rife::yuv_target_from_pair(&ep_a, Some(&ep_b), dst_ten);
            unsafe {
                shared.rife.record_final_yuv(run_gen, cb, &yuv_target)?;
            }
            shared.rife.output().0
        } else {
            unsafe {
                shared.rife.record_final_legacy(run_gen, cb)?;
            }
            if let Some(frame_out) = shared.frame_out.as_mut() {
                unsafe {
                    frame_out.record(cb, dst_ten)?;
                }
                frame_out.buffer().0
            } else {
                shared.rife.output().0
            }
        };
        let views = unsafe {
            cr.synth_yuv.record_copy_from_out(
                &device,
                cb,
                out_buf,
                shared.size,
                dst_ten,
                cs.id,
                mem_type,
            )?
        };
        cr.last_drawn_synth_id = Some(cs.id);
        Ok((views, dst_ten, spec))
    }
    /// Starts the network on the prepared next frame when the scheduler wants one: its planes go
    /// to the next frame's own upload (or its views are bound), once. A GPU frame whose decode
    /// has not completed waits for a later refresh; presentation never waits for it.
    pub(super) fn start_ahead(&mut self) {
        if self.quality_neural.slices.as_ref().is_some_and(|s| {
            s.pending.is_some_and(|(_, owner)| {
                matches!(owner, SliceOwner::Restore | SliceOwner::RestoreFinalize)
            })
        }) {
            return;
        }
        let warming_2x = self.pending_2x.is_some();
        let Some(q) = self.pending_2x.as_mut().or(self.quality.as_mut()) else {
            return;
        };
        let (Some(s), Some(n)) = (q.slicer.as_mut(), self.quality_neural.next.as_ref()) else {
            return;
        };
        // A warming `pending_2x` scheduler has never had `show()` called, so `wants()`/`wants_own()`
        // are false and `follow()` would drop completed output; start the first slice once idle.
        let wants = if warming_2x {
            s.tracked_id().is_none()
        } else {
            s.follow(n.id);
            if n.own {
                s.wants_own(n.id)
            } else {
                s.wants(n.id)
            }
        };
        if !wants {
            return;
        }
        let input = match (&n.cpu, &n.gpu) {
            (Some(bytes), _) => Input::Cpu(bytes),
            (_, Some(Frame::Gpu(g))) => {
                let done = unsafe { self.device.get_semaphore_counter_value(g.ready.0) }
                    .is_ok_and(|v| v >= g.ready.1);
                if !done {
                    return;
                }
                Input::Gpu(SourceViews {
                    views: [g.luma, g.chroma, g.chroma],
                    layout: vk::ImageLayout::GENERAL,
                })
            }
            _ => return,
        };
        let began = unsafe { q.pipeline.sliced_begin(input) };
        let n = self.quality_neural.next.take().unwrap();
        let Next {
            id,
            raw,
            cpu,
            gpu,
            own: _,
        } = n;
        self.quality_neural.recycle_next_cpu_scratch(cpu);
        match began {
            Ok(_) => {
                s.begin(id, rpv_core::clock::monotonic_ns());
                q.begun = match (&gpu, raw) {
                    (Some(Frame::Gpu(g)), Some(raw)) => Some((g.clone(), raw)),
                    _ => None,
                };
                q.lease = gpu;
                q.lease_armed = false;
            }
            // The picture is shown classic when its turn comes.
            Err(e) => neural::say_once(format!("a picture could not be restored ahead: {e}")),
        }
    }
    /// Draws each source frame gets at the current refresh, frame rate and pacing
    /// ([`neural_slices::frame_draws`]) and the time between presents
    /// ([`neural_slices::present_interval_ns`]). A change cuts the plan in use anew, with no
    /// rebuild and no measurement; when no cut fits, the next decision leaves it for the
    /// candidate that fits.
    pub fn set_frame_draws(&mut self, draws: Option<u32>, present_ns: Option<u64>) {
        let n = &mut self.quality_neural;
        if (n.frame_draws, n.present_ns) == (draws, present_ns) {
            return;
        }
        (n.frame_draws, n.present_ns) = (draws, present_ns);
        self.sync_unified_cuts();
    }
    /// Whether the file's background scan is over (answered, failed or never started).
    pub fn set_scan_over(&mut self, over: bool) {
        self.quality_neural.scan_over = over;
    }
    pub(super) fn release_paired_for_oom(&mut self) {
        eprintln!("rpv: VRAM OOM — releasing RIFE (Completa -> Câmera) to keep image restoration");
        self.wait_slices();
        self.paired_event(neural_slices::PairedEvent::QualityOff);
        if let Some(job) = self.quality_neural.paired_job.take() {
            job.stop.store(true, std::sync::atomic::Ordering::Relaxed);
            let _ = job.thread.join();
        }
        self.quality_neural.paired_refused = Some(rpv::stats::EngineReason::OutOfMemory);
        self.quality_neural.paired_co_refused = true;
    }

    pub(super) fn release_neural_for_oom(&mut self, wanted: Option<Net>, extent: [u32; 2], canvas: [u32; 2]) {
        eprintln!(
            "rpv: VRAM OOM — releasing neural restoration plan at {}x{}, keeping classic restoration",
            extent[0], extent[1]
        );
        self.wait_slices();
        self.pending_2x.take();
        self.quality_neural.cancel_plan();
        if let Some(job) = self.quality_neural.job.take() {
            job.stop.store(true, std::sync::atomic::Ordering::Relaxed);
            let _ = job.thread.join();
            drop(job.done);
        }
        for net in [
            wanted,
            self.quality_neural.plans.as_ref().map(|(n, ..)| *n),
            self.quality_neural.decided.map(|(n, _)| n),
        ]
        .into_iter()
        .flatten()
        {
            self.quality_neural.note_no_room(net, extent, canvas);
        }
        self.quality_neural.plans = None;
        self.quality_neural.prepared = None;
        self.quality_neural.costs.clear();
        self.quality_neural.cuts.clear();
        self.quality_neural.cost_entry = None;
        self.quality_neural.set_next(None);
        self.quality_neural.next_seen = None;
        self.quality_neural.decided = None;
        self.quality_neural.restoration = Some(false);
        self.quality_neural.restoration_net = None;
    }

    /// Pure read-only lookup of the active restoration network for `key` (zero side effects).
    pub(super) fn peek_neural_net(&self, key: &Key) -> Option<Net> {
        peek_active_net(
            self.quality_options.neural,
            self.quality_neural.plans.as_ref().map(|(n, e, _)| (*n, *e)),
            self.quality_neural.decided,
            key.settings.source.visible,
            key.settings.source.extent,
            key.settings.canvas,
            self.quality_edge_blocked,
            &self.quality_neural.no_room,
            &self.quality_neural.refused,
            &self.quality_neural.slow,
        )
    }
    pub(super) fn can_compile_quality_async(
        &self,
        settings: &Settings,
        has_live_quality: bool,
    ) -> bool {
        let cached_or_prepared = self
            .quality_neural
            .prepared
            .as_ref()
            .is_some_and(|s| s.settings() == settings)
            || self.quality_neural.has_cached_shaders(settings);
        let failed_same = self.quality_neural.quality_shader_failed.as_ref() == Some(settings);
        let output_hdr = self.output_hdr()
            || matches!(
                self.surface_state.config.target.transfer,
                rpv_image::OutputTransfer::H273(16 | 18)
            );
        should_compile_quality_async(
            self.decode_context.is_some(),
            output_hdr,
            has_live_quality,
            cached_or_prepared,
            failed_same,
            self.quality_sync_open || quality_sync_open_forced(),
        )
    }
    pub(super) fn start_quality_shader_job(&mut self, settings: Settings) {
        if self
            .quality_neural
            .quality_shader_job
            .as_ref()
            .is_some_and(|j| j.settings == settings)
        {
            return;
        }
        self.quality_neural.cancel_quality_shader_job();
        let Some(ctx) = self.decode_context.clone() else {
            return;
        };
        let owner: Arc<dyn DeviceOwner> = Arc::new(Owner {
            ctx,
            fma: self.quality_fma,
            int8: self.quality_int8,
            coop: self.quality_coop,
            coop_k_tile: self.quality_coop_k_tile,
            coop_subgroup: self.quality_coop_subgroup,
            storage16: self.quality_storage16,
            has_memory_budget: self.has_memory_budget,
        });
        let stop = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let worker_stop = Arc::clone(&stop);
        let worker_settings = settings.clone();
        let (tx, rx) = std::sync::mpsc::channel();
        let spawned = std::thread::Builder::new()
            .name("rpv-quality-shaders".to_string())
            .stack_size(8 << 20)
            .spawn(move || {
                let res =
                    PreparedShaders::new_cancellable(owner, &worker_settings, Some(&worker_stop))
                        .map(Arc::new);
                let _ = tx.send(res);
            });
        match spawned {
            Ok(thread) => {
                self.quality_neural.quality_shader_job = Some(QualityShaderJob {
                    settings,
                    done: rx,
                    stop,
                    thread,
                });
            }
            Err(e) => {
                eprintln!("rpv: quality shader thread spawn failed: {e}");
                self.quality_neural.quality_shader_failed = Some(settings);
            }
        }
    }
    pub(super) fn poll_quality_shader_job(&mut self) {
        self.quality_neural.reap_stale_shader_jobs();
        let result = match self
            .quality_neural
            .quality_shader_job
            .as_ref()
            .map(|j| j.done.try_recv())
        {
            Some(Ok(res)) => Some(Ok(res)),
            Some(Err(std::sync::mpsc::TryRecvError::Disconnected)) => Some(Err(())),
            Some(Err(std::sync::mpsc::TryRecvError::Empty)) | None => None,
        };
        let Some(result) = result else {
            return;
        };
        let job = self.quality_neural.quality_shader_job.take().unwrap();
        let _ = job.thread.join();
        match result {
            Ok(Ok(shaders)) => {
                self.quality_neural.cache_prepared_shaders(shaders);
                self.quality_neural.quality_shader_failed = None;
                self.must_present = true;
                self.overlay_dirty = true;
                self.subtitle_dirty = true;
            }
            Ok(Err(rpv_image_vk::Error::Cancelled)) => {}
            Ok(Err(_)) | Err(()) => {
                self.quality_neural.quality_shader_failed = Some(job.settings);
                self.must_present = true;
            }
        }
    }
    pub(super) unsafe fn submit_slice_checked(&mut self) {
        if let Err(e) = unsafe { self.submit_slice() } {
            let message = format!("network off, a slice could not be submitted: {e}");
            let why = NetOff::Failed(rpv::stats::EngineReason::classify(&message));
            neural::say_once(message);
            if let Some((n, x, _)) = &self.quality_neural.plans {
                self.quality_neural.slow.push((*n, *x, why));
            }
        }
    }
}

/// Drop the cost entry after a slow plan gives up so the next open measures again.
pub(super) fn forget_costs(entry: &mut Option<std::path::PathBuf>) {
    if let Some(path) = entry.take() {
        plan_cost::remove(&path);
    }
}

pub(super) fn paired_mode_unavailable_guard(interp_available: bool) -> Option<(rpv::interp::Mode, bool)> {
    (!interp_available).then_some((rpv::interp::Mode::Off, false))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum PairedSubmitGate {
    ReleaseMotionFailed,
    WaitPending,
    Proceed,
}

pub(super) fn paired_submit_gate(motion_failed: bool, pending: bool) -> PairedSubmitGate {
    if motion_failed {
        PairedSubmitGate::ReleaseMotionFailed
    } else if pending {
        PairedSubmitGate::WaitPending
    } else {
        PairedSubmitGate::Proceed
    }
}

pub(super) fn apply_pending_abandon(pending_abandon: &mut bool, abandon: impl FnOnce()) {
    if std::mem::take(pending_abandon) {
        abandon();
    }
}

pub(super) fn apply_neural_decision(key: &mut Key, wanted: Option<Net>, pipeline_selected: bool) {
    if !pipeline_selected {
        key.set_neural(wanted.is_some(), wanted.is_some_and(Net::is_2x));
    }
}

pub(super) fn plan_entry_matches_decided(
    plan: Option<(Net, [u32; 2])>,
    decided: Option<(Net, [u32; 2])>,
) -> bool {
    matches!((plan, decided), (Some(p), Some(d)) if p == d)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn peek_active_net(
    option: NeuralKey,
    plan: Option<(Net, [u32; 2])>,
    decided: Option<(Net, [u32; 2])>,
    visible: [u32; 2],
    extent: [u32; 2],
    canvas: [u32; 2],
    edge_blocked: Option<([u32; 2], [u32; 2])>,
    no_room: &[(Net, [u32; 2], [u32; 2])],
    refused: &[(Net, [u32; 2], NetOff)],
    slow: &[(Net, [u32; 2], NetOff)],
) -> Option<Net> {
    if option == NeuralKey::Off {
        return None;
    }
    let (net, plan_extent) = plan?;
    if plan_extent != extent || decided != Some((net, extent)) {
        return None;
    }
    if (net.is_2x() && edge_blocked == Some((visible, canvas)))
        || no_room.contains(&(net, extent, canvas))
        || refused.iter().any(|r| (r.0, r.1) == (net, extent))
        || slow.iter().any(|r| (r.0, r.1) == (net, extent))
    {
        return None;
    }
    Some(net)
}

/// Among `frames`, the run's frame `id` and the times of the frames `before` and `from`
/// (`[id, before, from]`).
pub(super) fn find_paired_frames<'a, T>(
    frames: impl Iterator<Item = &'a T>,
    [id, before, from]: [u64; 3],
    info: impl Fn(&'a T) -> (u64, i64),
) -> (Option<&'a T>, Option<i64>, Option<i64>) {
    let (mut run, mut before_pts, mut from_pts) = (None, None, None);
    for f in frames {
        let (fid, pts) = info(f);
        if fid == id {
            run = Some(f);
        }
        if fid == before {
            before_pts = Some(pts);
        }
        if fid == from {
            from_pts = Some(pts);
        }
        if run.is_some() && before_pts.is_some() && from_pts.is_some() {
            break;
        }
    }
    (run, before_pts, from_pts)
}

pub(super) fn tracing() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("RPV_RIFE2X_TRACE").is_some())
}
/// Proof trace (`RPV_RIFE2X_TRACE=1`): one stderr line per paired event, by refresh.
pub(super) fn trace(seq: u64, what: std::fmt::Arguments) {
    if tracing() {
        eprintln!("rpv: rife2x trace {seq} {what}");
    }
}
/// [`trace`] with the monotonic time in milliseconds appended (` at <ms>`); the clock is read
/// only while tracing.
pub(super) fn trace_at(seq: u64, what: std::fmt::Arguments) {
    if tracing() {
        let ms = rpv_core::clock::monotonic_ns() as f64 / 1e6;
        eprintln!("rpv: rife2x trace {seq} {what} at {ms:.3}");
    }
}

