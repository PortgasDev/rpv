//! File-local, cancellable software grain scans. Playback only polls a channel.
use rpv_core::{Codec, PixelFormat, SeekMode, StreamKind, VideoDecoder, VideoFrame};
use rpv_image::restore::grain::{self, Model};
use std::{
    fs::{self, File, OpenOptions},
    io::{Read, Write},
    path::{Path, PathBuf},
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, AtomicU64, Ordering},
        mpsc,
    },
    time::{Duration, Instant, SystemTime},
};

type ScanResult = Result<Report, String>;
/// A file whose median top-of-band energy (see `rpv_image::master`) lies below this many dB
/// was enlarged before it was encoded. Calibrated in `docs/solutions/restauro2-master-ampliado.md`.
pub const UPSCALED_BELOW_DB: f64 = -19.1;
use crate::neural::Content;
use rpv_image::content as kind;
/// Entries live in `<md5>.grain5`; the older builds' `<md5>.grain` through `.grain4` files are
/// neither read nor touched, so switching builds never rescans or overwrites.
/// Magic of the cache entries. The last byte is the format version: entries of an older
/// version fail the magic check and are measured and written again. A change of the
/// anime-or-film rule is a change of the version too: the entry holds the outcome, not the measures.
const MAGIC: &[u8; 5] = b"RPVC\x05";
#[derive(Debug)]
pub struct Report {
    pub model: Model,
    /// Median top-of-band energy over the keyframes that could be measured.
    pub high_db: Option<f64>,
    /// `high_db` is below `UPSCALED_BELOW_DB`; no measurable frame means not marked.
    pub upscaled: bool,
    pub elapsed: Duration,
    pub cached: bool,
    /// Actual decoded keyframe timestamps, in seconds.
    pub timestamps: Vec<f64>,
    /// Anime, film or unknown, from the keyframes (see `rpv_image::content`).
    pub content: Content,
    /// The measures behind `content`, per keyframe that could be measured.
    pub content_frames: Vec<kind::Frame>,
    /// The file's own flat-area texture per brightness bin, eight-bit codes (see `grain::floor`);
    /// all zeros when none could be measured. Stored in 1/32 code steps.
    pub floor: [f64; 8],
}
pub fn is_upscaled(high_db: Option<f64>) -> bool {
    high_db.is_some_and(|v| v < UPSCALED_BELOW_DB)
}
impl Report {
    fn empty() -> Self {
        Self {
            model: grain::empty(),
            high_db: None,
            upscaled: false,
            elapsed: Duration::ZERO,
            cached: false,
            timestamps: vec![],
            content: Content::Unknown,
            content_frames: vec![],
            floor: [0.0; 8],
        }
    }
}
/// Only the application chooses the personal cache. Tests pass a temporary path.
pub fn cache_dir() -> Option<PathBuf> {
    #[cfg(windows)]
    let base = std::env::var_os("LOCALAPPDATA")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
        .or_else(|| {
            std::env::var_os("USERPROFILE")
                .filter(|v| !v.is_empty())
                .map(|p| PathBuf::from(p).join(r"AppData\Local"))
        })
        .or_else(|| {
            std::env::var_os("XDG_CACHE_HOME")
                .filter(|v| !v.is_empty())
                .map(PathBuf::from)
        })
        .or_else(|| {
            std::env::var_os("HOME")
                .filter(|v| !v.is_empty())
                .map(|h| PathBuf::from(h).join(".cache"))
        });
    #[cfg(not(windows))]
    let base = std::env::var_os("XDG_CACHE_HOME")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
        .or_else(|| {
            std::env::var_os("HOME")
                .filter(|v| !v.is_empty())
                .map(|h| PathBuf::from(h).join(".cache"))
        });
    base.map(|p| p.join("rpv/grao"))
}
pub(crate) fn identity(path: &Path) -> std::io::Result<[u8; 16]> {
    let path = fs::canonicalize(path)?;
    let metadata = fs::metadata(&path)?;
    if !metadata.is_file() {
        return Err(std::io::Error::other("grain input is not a file"));
    }
    let mut key = path.as_os_str().as_encoded_bytes().to_vec();
    key.push(0);
    key.extend(metadata.len().to_le_bytes());
    key.extend(
        metadata
            .modified()?
            .duration_since(SystemTime::UNIX_EPOCH)
            .map_err(std::io::Error::other)?
            .as_nanos()
            .to_le_bytes(),
    );
    Ok(rpv_core::md5::md5(&key))
}
struct Cache {
    root: PathBuf,
}
impl Cache {
    fn new(root: PathBuf) -> Self {
        Self { root }
    }
    fn path(&self, key: &[u8; 16]) -> PathBuf {
        self.root.join(format!(
            "{}.grain5",
            key.iter().map(|b| format!("{b:02x}")).collect::<String>()
        ))
    }
    fn load(&self, key: &[u8; 16]) -> Option<(Model, Option<f64>, Content, [f64; 8])> {
        let mut bytes = Vec::new();
        File::open(self.path(key))
            .ok()?
            .take(4097)
            .read_to_end(&mut bytes)
            .ok()?;
        if bytes.len() > 4096 || bytes.get(..5)? != MAGIC || bytes.get(5..21)? != key {
            return None;
        }
        let payload = bytes.get(37..)?;
        if bytes.get(21..37)? != rpv_core::md5::md5(payload) {
            return None;
        }
        // Payload: one flag byte, the median as a little-endian f64, one content byte
        // (0 unknown, 1 anime, 2 film), the eight floor bytes (sigma * 32), then the grain model.
        let value = f64::from_le_bytes(payload.get(1..9)?.try_into().ok()?);
        let high_db = match payload.first()? {
            0 => None,
            1 if value.is_finite() => Some(value),
            _ => return None,
        };
        let content = match payload.get(9)? {
            0 => Content::Unknown,
            1 => Content::Anime,
            2 => Content::Film,
            _ => return None,
        };
        let bytes = payload.get(10..18)?;
        let floor = std::array::from_fn(|i| f64::from(bytes[i]) / 32.0);
        Some((grain::decode(payload.get(18..)?)?, high_db, content, floor))
    }
    fn save(
        &self,
        key: &[u8; 16],
        model: &Model,
        high_db: Option<f64>,
        content: Content,
        floor: &[f64; 8],
    ) -> std::io::Result<()> {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        fs::create_dir_all(&self.root)?;
        let path = self.path(key);
        let temporary = path.with_extension(format!(
            "tmp-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        let mut payload = vec![u8::from(high_db.is_some())];
        payload.extend(high_db.unwrap_or(0.0).to_le_bytes());
        payload.push(match content {
            Content::Unknown => 0,
            Content::Anime => 1,
            Content::Film => 2,
        });
        payload.extend(floor.map(|v| (v * 32.0).round().clamp(0.0, 255.0) as u8));
        payload.extend(grain::encode(model));
        let result = (|| {
            let mut file = OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&temporary)?;
            file.write_all(MAGIC)?;
            file.write_all(key)?;
            file.write_all(&rpv_core::md5::md5(&payload))?;
            file.write_all(&payload)?;
            file.sync_all()?;
            drop(file);
            crate::settings::atomic_rename(&temporary, &path)?;
            Ok(())
        })();
        if result.is_err() {
            let _ = fs::remove_file(&temporary);
        }
        result
    }
}

/// The cached result for `path`, if any: one stat and one read of a file under 4 KiB, for the
/// open path, so a cached mark is known before the first picture is built.
pub fn cached(path: &Path, cache: PathBuf) -> Option<Report> {
    let key = identity(path).ok()?;
    let (model, high_db, content, floor) = Cache::new(cache).load(&key)?;
    Some(Report {
        model,
        high_db,
        upscaled: is_upscaled(high_db),
        content,
        floor,
        cached: true,
        ..Report::empty()
    })
}
pub struct Scan {
    cancel: Arc<AtomicBool>,
    receive: mpsc::Receiver<ScanResult>,
}
impl Drop for Scan {
    fn drop(&mut self) {
        self.cancel.store(true, Ordering::Release);
    }
}
impl Scan {
    pub fn spawn(path: PathBuf, cache: PathBuf) -> std::io::Result<Self> {
        Self::spawn_with(path, cache, scan)
    }
    fn spawn_with(
        path: PathBuf,
        cache: PathBuf,
        run: impl FnOnce(&Path, &AtomicBool) -> ScanResult + Send + 'static,
    ) -> std::io::Result<Self> {
        let cancel = Arc::new(AtomicBool::new(false));
        let stopped = cancel.clone();
        let (send, receive) = mpsc::channel();
        std::thread::Builder::new()
            .name("rpv-grain".into())
            .spawn(move || {
                low_priority();
                let start = Instant::now();
                let result = (|| {
                    check(&stopped)?;
                    let key = identity(&path).map_err(|e| e.to_string())?;
                    let cache = Cache::new(cache);
                    if let Some((model, high_db, content, floor)) = cache.load(&key) {
                        return Ok(Report {
                            model,
                            high_db,
                            upscaled: is_upscaled(high_db),
                            content,
                            floor,
                            cached: true,
                            ..Report::empty()
                        });
                    }
                    let report = run(&path, &stopped)?;
                    check(&stopped)?;
                    // Never publish a model under an identity changed during the scan.
                    if identity(&path).ok() != Some(key) {
                        return Err("grain file changed during scan".into());
                    }
                    // A read-only/full cache cannot affect playback or discard the measurement.
                    let _ = cache.save(
                        &key,
                        &report.model,
                        report.high_db,
                        report.content,
                        &report.floor,
                    );
                    Ok(report)
                })()
                .map(|mut r: Report| {
                    r.elapsed = start.elapsed();
                    r
                });
                if !stopped.load(Ordering::Acquire) {
                    let _ = send.send(result);
                }
            })?;
        Ok(Self { cancel, receive })
    }
    pub fn poll(&self) -> Option<ScanResult> {
        self.receive.try_recv().ok()
    }
}
pub(crate) fn check(cancel: &AtomicBool) -> Result<(), String> {
    if cancel.load(Ordering::Acquire) {
        Err("grain scan cancelled".into())
    } else {
        Ok(())
    }
}
pub(crate) fn low_priority() {
    #[cfg(target_os = "linux")]
    // SAFETY: these calls lower only this worker's own CPU/I/O priority.
    unsafe {
        let tid = libc::gettid();
        libc::setpriority(libc::PRIO_PROCESS, tid as libc::id_t, 19);
        let params = libc::sched_param { sched_priority: 0 };
        libc::sched_setscheduler(0, libc::SCHED_IDLE, &params);
        libc::syscall(libc::SYS_ioprio_set, 1, tid, 3 << 13);
    }
    #[cfg(windows)]
    {
        const THREAD_MODE_BACKGROUND_BEGIN: i32 = 0x0001_0000;
        const THREAD_PRIORITY_IDLE: i32 = -15;
        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn GetCurrentThread() -> isize;
            fn SetThreadPriority(thread: isize, priority: i32) -> i32;
        }
        // SAFETY: only lowers the calling worker thread's CPU/I/O scheduling priority.
        unsafe {
            let thread = GetCurrentThread();
            if SetThreadPriority(thread, THREAD_MODE_BACKGROUND_BEGIN) == 0 {
                let _ = SetThreadPriority(thread, THREAD_PRIORITY_IDLE);
            }
        }
    }
}
pub(crate) struct Software {
    inner: SoftwareInner,
    init: Option<rpv_core::Packet>,
}
enum SoftwareInner {
    H264(Box<rpv_h264sw::Decoder>),
    Hevc(Box<rpv_hevcsw::Decoder>),
    Av1(Box<rpv_av1sw::Decoder>),
    Vp9(Box<rpv_vp9sw::Decoder>),
    Mpeg2(Box<rpv_mpeg2v::Decoder>),
    Mpeg4(Box<rpv_mpeg4v::Decoder>),
    Vc1(Box<rpv_vc1::Decoder>),
    Vp8(Box<rpv_vp8::Decoder>),
}
impl Software {
    pub(crate) fn new(info: &rpv_core::StreamInfo) -> rpv_core::Result<Self> {
        Self::with_threads(info, 1)
    }
    /// `threads` frame or tile threads; 1 is the grain scan's single core.
    pub(crate) fn with_threads(
        info: &rpv_core::StreamInfo,
        threads: usize,
    ) -> rpv_core::Result<Self> {
        let inner = match &info.codec {
            Codec::H264 => {
                let mut d = rpv_h264sw::Decoder::new(info)?;
                if threads > 1 {
                    d.set_threads(threads)?;
                }
                SoftwareInner::H264(Box::new(d))
            }
            Codec::Hevc => {
                SoftwareInner::Hevc(Box::new(rpv_hevcsw::Decoder::with_threads(info, threads)?))
            }
            Codec::Av1 => {
                let mut d = rpv_av1sw::Decoder::new(info)?;
                if threads > 1 {
                    d.set_threads(threads);
                }
                SoftwareInner::Av1(Box::new(d))
            }
            Codec::Vp9 => {
                let mut d = rpv_vp9sw::Decoder::new();
                d.set_threads(threads);
                SoftwareInner::Vp9(Box::new(d))
            }
            Codec::Mpeg1 | Codec::Mpeg2 => SoftwareInner::Mpeg2(Box::new(
                rpv_mpeg2v::Decoder::with_time_base(info.time_base),
            )),
            Codec::Mpeg4Asp => SoftwareInner::Mpeg4(Box::new(rpv_mpeg4v::Decoder::new())),
            Codec::Vc1 => SoftwareInner::Vc1(Box::new(rpv_vc1::Decoder::new(info)?)),
            Codec::Other(name) if name == "wmv3" => {
                SoftwareInner::Vc1(Box::new(rpv_vc1::Decoder::new(info)?))
            }
            Codec::Vp8 => SoftwareInner::Vp8(Box::new(rpv_vp8::Decoder::new())),
            _ => return Err(rpv_core::Error::Unsupported("grain scan codec".into())),
        };
        let init = (!info.extradata.is_empty()
            && matches!(info.codec, Codec::Mpeg1 | Codec::Mpeg2 | Codec::Mpeg4Asp))
        .then(|| rpv_core::Packet {
            stream: info.index,
            pts: None,
            dts: None,
            duration: None,
            keyframe: false,
            data: info.extradata.clone(),
        });
        Ok(Self { inner, init })
    }
    /// The codecs [`Software::new`] takes.
    pub(crate) fn supports(codec: &Codec) -> bool {
        matches!(
            codec,
            Codec::H264
                | Codec::Hevc
                | Codec::Av1
                | Codec::Vp9
                | Codec::Mpeg1
                | Codec::Mpeg2
                | Codec::Mpeg4Asp
                | Codec::Vc1
                | Codec::Vp8
        ) || matches!(codec, Codec::Other(n) if n == "wmv3")
    }
    pub(crate) fn decoder(&mut self) -> &mut dyn VideoDecoder {
        match &mut self.inner {
            SoftwareInner::H264(d) => d.as_mut(),
            SoftwareInner::Hevc(d) => d.as_mut(),
            SoftwareInner::Av1(d) => d.as_mut(),
            SoftwareInner::Vp9(d) => d.as_mut(),
            SoftwareInner::Mpeg2(d) => d.as_mut(),
            SoftwareInner::Mpeg4(d) => d.as_mut(),
            SoftwareInner::Vc1(d) => d.as_mut(),
            SoftwareInner::Vp8(d) => d.as_mut(),
        }
    }
    pub(crate) fn send(&mut self, packet: &rpv_core::Packet) -> rpv_core::Result<()> {
        if let Some(init) = self.init.take() {
            self.decoder().send(&init)?;
        }
        self.decoder().send(packet)
    }
    pub(crate) fn receive(&mut self) -> rpv_core::Result<Option<VideoFrame>> {
        self.decoder().receive()
    }
    pub(crate) fn finish(&mut self) -> rpv_core::Result<()> {
        match &mut self.inner {
            SoftwareInner::H264(d) => d.finish(),
            SoftwareInner::Hevc(d) => d.drain(),
            SoftwareInner::Av1(d) => d.drain(),
            SoftwareInner::Vp9(d) => d.drain(),
            SoftwareInner::Mpeg2(d) => d.drain(),
            SoftwareInner::Mpeg4(d) => d.drain(),
            SoftwareInner::Vc1(d) => d.drain(),
            SoftwareInner::Vp8(_) => Ok(()),
        }
    }
}
struct Owned {
    planes: [Vec<f64>; 3],
    width: usize,
    height: usize,
    depth: u8,
    step: Option<f64>,
}
fn read_sample(row: &[u8], x: usize, bytes: usize, shift: u32) -> f64 {
    if bytes == 1 {
        f64::from(row[x])
    } else {
        f64::from(u16::from_le_bytes([row[x * 2], row[x * 2 + 1]]) >> shift)
    }
}
impl Owned {
    fn from_video(f: VideoFrame) -> Result<Self, String> {
        let (sx, sy, depth, packed, top_aligned, gbr) = match f.format {
            PixelFormat::Yuv420p => (2, 2, 8u8, false, false, false),
            PixelFormat::Yuv420p10 => (2, 2, 10, false, false, false),
            PixelFormat::Yuv420p12 => (2, 2, 12, false, false, false),
            PixelFormat::Yuv422p => (2, 1, 8, false, false, false),
            PixelFormat::Yuv422p10 => (2, 1, 10, false, false, false),
            PixelFormat::Yuv422p12 => (2, 1, 12, false, false, false),
            PixelFormat::Yuv440p => (1, 2, 8, false, false, false),
            PixelFormat::Yuv440p10 => (1, 2, 10, false, false, false),
            PixelFormat::Yuv440p12 => (1, 2, 12, false, false, false),
            PixelFormat::Yuv444p => (1, 1, 8, false, false, false),
            PixelFormat::Yuv444p10 => (1, 1, 10, false, false, false),
            PixelFormat::Yuv444p12 => (1, 1, 12, false, false, false),
            PixelFormat::Nv12 => (2, 2, 8, true, false, false),
            PixelFormat::P010 => (2, 2, 10, true, true, false),
            PixelFormat::Gbrp10 => (1, 1, 10, false, false, true),
            PixelFormat::Gbrp12 => (1, 1, 12, false, false, true),
        };
        let w = f.width as usize;
        let h = f.height as usize;
        let expected_planes = if packed { 2 } else { 3 };
        if w == 0
            || h == 0
            || w > 8192
            || h > 8192
            || w * h > 16_777_216
            || f.planes.len() != expected_planes
        {
            return Err("grain scan frame bounds".into());
        }
        let cw = w.div_ceil(2);
        let ch = h.div_ceil(2);
        let bytes = if depth == 8 { 1 } else { 2 };
        let shift = if top_aligned { 6 } else { 0 };
        let max = f64::from((1_u32 << depth) - 1);
        let mut planes: [Vec<f64>; 3] = std::array::from_fn(|_| Vec::new());

        if packed {
            let py = &f.planes[0];
            let puv = &f.planes[1];
            if py.stride < w * bytes
                || py.data.len() < py.stride * h
                || puv.stride < cw * 2 * bytes
                || puv.data.len() < puv.stride * ch
            {
                return Err("grain scan plane bounds".into());
            }
            planes[0].reserve(w * h);
            for row in py.data.chunks(py.stride).take(h) {
                for x in 0..w {
                    planes[0].push(read_sample(row, x, bytes, shift).clamp(0.0, max));
                }
            }
            planes[1].reserve(cw * ch);
            planes[2].reserve(cw * ch);
            for row in puv.data.chunks(puv.stride).take(ch) {
                for x in 0..cw {
                    planes[1].push(read_sample(row, x * 2, bytes, shift).clamp(0.0, max));
                    planes[2].push(read_sample(row, x * 2 + 1, bytes, shift).clamp(0.0, max));
                }
            }
        } else if gbr {
            // Plane order in rpv_core for Gbrp10/Gbrp12 is [G, B, R].
            for plane in &f.planes {
                if plane.stride < w * bytes || plane.data.len() < plane.stride * h {
                    return Err("grain scan plane bounds".into());
                }
            }
            let scale = f64::from(1_u32 << (depth - 8));
            planes[0].reserve(w * h);
            let mut cb_full = Vec::with_capacity(w * h);
            let mut cr_full = Vec::with_capacity(w * h);
            for y in 0..h {
                let rg = &f.planes[0].data[y * f.planes[0].stride..];
                let rb = &f.planes[1].data[y * f.planes[1].stride..];
                let rr = &f.planes[2].data[y * f.planes[2].stride..];
                for x in 0..w {
                    let g_n = (read_sample(rg, x, bytes, 0) / max).clamp(0.0, 1.0);
                    let b_n = (read_sample(rb, x, bytes, 0) / max).clamp(0.0, 1.0);
                    let r_n = (read_sample(rr, x, bytes, 0) / max).clamp(0.0, 1.0);
                    let y_l = 0.2126 * r_n + 0.7152 * g_n + 0.0722 * b_n;
                    planes[0].push(((16.0 + 219.0 * y_l) * scale).clamp(0.0, max));
                    cb_full.push(((128.0 + 224.0 * (b_n - y_l) / 1.8556) * scale).clamp(0.0, max));
                    cr_full.push(((128.0 + 224.0 * (r_n - y_l) / 1.5748) * scale).clamp(0.0, max));
                }
            }
            let [_, cb_out, cr_out] = &mut planes;
            for (dst, src) in [(cb_out, &cb_full), (cr_out, &cr_full)] {
                dst.reserve(cw * ch);
                for cy in 0..ch {
                    let y0 = cy * 2;
                    let y1 = (y0 + 1).min(h - 1);
                    for cx in 0..cw {
                        let x0 = cx * 2;
                        let x1 = (x0 + 1).min(w - 1);
                        let avg = (src[y0 * w + x0]
                            + src[y0 * w + x1]
                            + src[y1 * w + x0]
                            + src[y1 * w + x1])
                            * 0.25;
                        dst.push(avg.clamp(0.0, max));
                    }
                }
            }
        } else {
            let src_cw = w.div_ceil(sx);
            let src_ch = h.div_ceil(sy);
            for (p, plane) in f.planes.iter().enumerate() {
                let (pw, ph) = if p == 0 { (w, h) } else { (src_cw, src_ch) };
                if plane.stride < pw * bytes || plane.data.len() < plane.stride * ph {
                    return Err("grain scan plane bounds".into());
                }
            }
            planes[0].reserve(w * h);
            for row in f.planes[0].data.chunks(f.planes[0].stride).take(h) {
                for x in 0..w {
                    planes[0].push(read_sample(row, x, bytes, 0).clamp(0.0, max));
                }
            }
            let kx = 2 / sx;
            let ky = 2 / sy;
            for (dst, plane) in planes.iter_mut().zip(&f.planes).skip(1) {
                dst.reserve(cw * ch);
                if kx == 1 && ky == 1 {
                    for row in plane.data.chunks(plane.stride).take(ch) {
                        for x in 0..cw {
                            dst.push(read_sample(row, x, bytes, 0).clamp(0.0, max));
                        }
                    }
                } else {
                    let mut tmp = Vec::with_capacity(src_cw * src_ch);
                    for row in plane.data.chunks(plane.stride).take(src_ch) {
                        for x in 0..src_cw {
                            tmp.push(read_sample(row, x, bytes, 0).clamp(0.0, max));
                        }
                    }
                    let norm = (kx * ky) as f64;
                    for cy in 0..ch {
                        for cx in 0..cw {
                            let mut sum = 0.0;
                            for dy in 0..ky {
                                let sy_i = (cy * ky + dy).min(src_ch - 1);
                                for dx in 0..kx {
                                    let sx_i = (cx * kx + dx).min(src_cw - 1);
                                    sum += tmp[sy_i * src_cw + sx_i];
                                }
                            }
                            dst.push((sum / norm).clamp(0.0, max));
                        }
                    }
                }
            }
        }
        Ok(Self {
            planes,
            width: w,
            height: h,
            depth,
            step: f.metadata().quantizer.map(|q| q.step),
        })
    }
    /// The keyframe's top-of-band energy in dB; `None` when the frame has no texture to judge.
    fn high_band_db(&self) -> Option<f64> {
        let scale = f64::from(1u32 << (self.depth - 8));
        let luma: Vec<f64> = self.planes[0].iter().map(|v| v / scale).collect();
        rpv_image::master::high_band_db(&luma, self.width, self.height)
            .ok()
            .flatten()
    }
    /// The keyframe's anime-or-film measures; `None` when it has too few lit samples to judge.
    fn content(&self) -> Option<kind::Frame> {
        kind::measure_yuv(
            &self.planes[0],
            &self.planes[1],
            &self.planes[2],
            self.width,
            self.height,
            f64::from(1u32 << (self.depth - 8)),
        )
    }
    fn borrowed(&self) -> grain::Frame<'_> {
        grain::Frame {
            planes: std::array::from_fn(|p| grain::Plane {
                data: &self.planes[p],
                width: if p == 0 {
                    self.width
                } else {
                    self.width.div_ceil(2)
                },
                height: if p == 0 {
                    self.height
                } else {
                    self.height.div_ceil(2)
                },
            }),
            depth: self.depth,
            quantizer_step: self.step,
        }
    }
}
fn median(mut values: Vec<f64>) -> Option<f64> {
    values.sort_by(f64::total_cmp);
    let n = values.len();
    (n > 0).then(|| (values[(n - 1) / 2] + values[n / 2]) / 2.0)
}
/// Decodes the keyframe a keyframe seek to each fraction of the duration lands on, on the
/// native demux and software decoder, skipping repeats, and hands each one to
/// `take` with its time in seconds; `take` returns `false` to stop.
fn keyframes(
    path: &Path,
    fractions: &[f64],
    cancel: &AtomicBool,
    mut take: impl FnMut(f64, VideoFrame) -> Result<bool, String>,
) -> Result<(), String> {
    let source = crate::playback_source::open(path).map_err(|e| e.to_string())?;
    let mut demux = crate::playback_source::rebase(source.demux);
    let info = demux
        .streams()
        .iter()
        .find(|s| s.kind == StreamKind::Video && demux.attached_picture(s.index).is_none())
        .ok_or("grain scan has no video")?
        .clone();
    let duration = demux
        .duration()
        .ok_or("grain scan has no duration")?
        .as_secs_f64();
    let mut seen = Vec::new();
    for &fraction in fractions {
        check(cancel)?;
        demux
            .seek(
                Duration::from_secs_f64(duration * fraction),
                SeekMode::Keyframe,
            )
            .map_err(|e| e.to_string())?;
        let mut decoder = Software::new(&info).map_err(|e| e.to_string())?;
        let mut key = None;
        let mut accepted = None;
        let mut first_frame = None;
        let mut finished = false;
        for _ in 0..2048 {
            check(cancel)?;
            let Some(packet) = demux.read_packet().map_err(|e| e.to_string())? else {
                let _ = decoder.finish();
                finished = true;
                break;
            };
            if packet.stream != info.index {
                continue;
            }
            if key.is_none() {
                if !packet.keyframe {
                    continue;
                }
                key = Some(packet.pts);
            }
            decoder.send(&packet).map_err(|e| e.to_string())?;
            while let Some(frame) = decoder.receive().map_err(|e| e.to_string())? {
                if key.flatten().is_none_or(|pts| frame.pts == pts) {
                    accepted = Some(frame);
                    break;
                }
                if first_frame.is_none() {
                    first_frame = Some(frame);
                }
            }
            if accepted.is_some() {
                break;
            }
        }
        if accepted.is_none() {
            if !finished {
                let _ = decoder.finish();
            }
            while let Some(frame) = decoder.receive().map_err(|e| e.to_string())? {
                if key.flatten().is_none_or(|pts| frame.pts == pts) {
                    accepted = Some(frame);
                    break;
                }
                if first_frame.is_none() {
                    first_frame = Some(frame);
                }
            }
        }
        let Some(frame) = accepted.or(first_frame) else {
            continue;
        };
        let time = crate::playback::seconds(frame.pts, info.time_base);
        if seen.contains(&time) {
            continue;
        }
        seen.push(time);
        if !take(time, frame)? {
            break;
        }
    }
    Ok(())
}
/// One keyframe's luma plane in native code units, from the same path as `scan`.
pub struct Luma {
    pub time: f64,
    pub plane: Vec<f64>,
    pub width: usize,
    pub height: usize,
    pub depth: u8,
    pub quantizer: Option<rpv_image::restore::level::Quantizer>,
}
/// The scan's frame source for out-of-player measures (the descale probe):
/// keyframes at `fractions` of the duration, luma only, one at a time.
pub fn luma_keyframes(
    path: &Path,
    fractions: &[f64],
    cancel: &AtomicBool,
    mut take: impl FnMut(Luma) -> Result<bool, String>,
) -> Result<(), String> {
    keyframes(path, fractions, cancel, |time, frame| {
        let quantizer = frame.metadata().quantizer;
        let mut owned = Owned::from_video(frame)?;
        take(Luma {
            time,
            plane: std::mem::take(&mut owned.planes[0]),
            width: owned.width,
            height: owned.height,
            depth: owned.depth,
            quantizer,
        })
    })
}
/// Same native demux/software path as the home thumbnail, but only keyframes
/// spread over the file, one decoder thread, with cancellation between packets.
pub fn scan(path: &Path, cancel: &AtomicBool) -> ScanResult {
    static ACTIVE: Mutex<()> = Mutex::new(());
    let _lease = loop {
        check(cancel)?;
        if let Ok(lease) = ACTIVE.try_lock() {
            break lease;
        }
        std::thread::sleep(Duration::from_millis(10));
    };
    let started = Instant::now();
    let mut frames = Vec::new();
    let mut timestamps = Vec::new();
    let mut pixels = 0;
    keyframes(
        path,
        &[0.10, 0.26, 0.42, 0.58, 0.74, 0.90],
        cancel,
        |time, frame| {
            pixels += frame.width as usize * frame.height as usize * 3 / 2;
            if pixels > 32_000_000 {
                return Ok(false);
            }
            timestamps.push(time);
            frames.push(Owned::from_video(frame)?);
            Ok(true)
        },
    )?;
    check(cancel)?;
    if frames.is_empty() {
        return Err("grain scan decoded no keyframes".into());
    }
    let borrowed = frames.iter().map(Owned::borrowed).collect::<Vec<_>>();
    let (model, floor) = grain::measure_with_floor(&borrowed).map_err(|e| e.to_string())?;
    check(cancel)?;
    let high_db = median(frames.iter().filter_map(Owned::high_band_db).collect());
    let content_frames: Vec<kind::Frame> = frames.iter().filter_map(Owned::content).collect();
    Ok(Report {
        model,
        high_db,
        upscaled: is_upscaled(high_db),
        elapsed: started.elapsed(),
        cached: false,
        timestamps,
        content: kind::classify(&content_frames),
        content_frames,
        floor,
    })
}
#[cfg(test)]
#[path = "grain_scan_tests.rs"]
mod tests;
