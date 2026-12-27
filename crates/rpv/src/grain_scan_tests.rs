use super::*;
use std::sync::atomic::AtomicUsize;

fn folder() -> PathBuf {
    static NEXT: AtomicUsize = AtomicUsize::new(0);
    let path = std::env::temp_dir().join(format!(
        "rpv-grain-test-{}-{}",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    ));
    fs::create_dir_all(&path).unwrap();
    path
}
#[test]
fn cache_recovers_from_truncation_corruption_old_versions_and_changed_files() {
    let root = folder();
    let file = root.join("video");
    fs::write(&file, b"video").unwrap();
    let cache = Cache::new(root.join("cache"));
    let key = identity(&file).unwrap();
    let model = grain::empty();
    assert!(cache.load(&key).is_none());
    cache
        .save(&key, &model, None, Content::Unknown, &[0.0; 8])
        .unwrap();
    assert_eq!(
        grain::encode(&cache.load(&key).unwrap().0),
        grain::encode(&model)
    );
    let good = fs::read(cache.path(&key)).unwrap();
    for bad in [
        b"broken".to_vec(),
        good[..good.len() - 1].to_vec(),
        {
            let mut b = good.clone();
            b[4] ^= 1;
            b
        },
        {
            let mut b = good.clone();
            b[30] ^= 1;
            b
        },
    ] {
        fs::write(cache.path(&key), bad).unwrap();
        assert!(cache.load(&key).is_none());
        cache
            .save(&key, &model, None, Content::Unknown, &[0.0; 8])
            .unwrap();
        assert!(cache.load(&key).is_some());
    }
    let other = root.join("other");
    fs::write(&other, b"video").unwrap();
    assert_ne!(identity(&other).unwrap(), key);
    let times =
        fs::FileTimes::new().set_modified(SystemTime::UNIX_EPOCH + Duration::from_secs(123));
    File::options()
        .write(true)
        .open(&file)
        .unwrap()
        .set_times(times)
        .unwrap();
    assert_ne!(identity(&file).unwrap(), key);
    fs::write(&file, b"changed size").unwrap();
    assert_ne!(identity(&file).unwrap(), key);
    assert!(cache.load(&identity(&file).unwrap()).is_none());
    fs::remove_dir_all(root).unwrap();
}
#[test]
fn cache_round_trips_the_master_measurement_and_ignores_old_or_truncated_entries() {
    let root = folder();
    let cache = Cache::new(root.clone());
    let key = [5; 16];
    for high_db in [None, Some(-20.1), Some(-11.3)] {
        cache
            .save(&key, &grain::empty(), high_db, Content::Unknown, &[0.0; 8])
            .unwrap();
        let (model, loaded, _, _) = cache.load(&key).unwrap();
        assert_eq!(loaded, high_db);
        assert_eq!(grain::encode(&model), grain::encode(&grain::empty()));
    }
    assert!(is_upscaled(Some(-20.1)) && is_upscaled(Some(-19.5)));
    assert!(!is_upscaled(Some(-13.7)) && !is_upscaled(Some(-11.5)) && !is_upscaled(None));
    let good = fs::read(cache.path(&key)).unwrap();
    // Truncated at every length: never a panic, never a value.
    for len in 0..good.len() {
        fs::write(cache.path(&key), &good[..len]).unwrap();
        assert!(cache.load(&key).is_none(), "length {len}");
    }
    // An entry of the previous format: magic version 1, grain model payload only.
    let payload = grain::encode(&grain::empty());
    let mut old = b"RPVC\x01".to_vec();
    old.extend(key);
    old.extend(rpv_core::md5::md5(&payload));
    old.extend(&payload);
    fs::write(cache.path(&key), &old).unwrap();
    assert!(cache.load(&key).is_none());
    // The scan measures again and rewrites it in the new format.
    let path = root.join("video");
    fs::write(&path, b"video").unwrap();
    let id = identity(&path).unwrap();
    fs::write(cache.path(&id), &old).unwrap();
    let job = Scan::spawn_with(path, root.clone(), |_, _| {
        Ok(Report {
            high_db: Some(-19.0),
            upscaled: true,
            ..Report::empty()
        })
    })
    .unwrap();
    let report = job
        .receive
        .recv_timeout(Duration::from_secs(10))
        .unwrap()
        .unwrap();
    assert!(!report.cached && report.upscaled);
    assert_eq!(cache.load(&id).unwrap().1, Some(-19.0));
    fs::remove_dir_all(root).unwrap();
}
#[test]
fn cache_publication_is_atomic_and_concurrent_writers_leave_no_temporary_files() {
    let root = folder();
    let cache = Arc::new(Cache::new(root.clone()));
    let key = [9; 16];
    cache
        .save(&key, &grain::empty(), None, Content::Unknown, &[0.0; 8])
        .unwrap();
    std::thread::scope(|scope| {
        for _ in 0..2 {
            let cache = cache.clone();
            scope.spawn(move || {
                for _ in 0..20 {
                    cache
                        .save(&key, &grain::empty(), None, Content::Unknown, &[0.0; 8])
                        .unwrap();
                }
            });
        }
        for _ in 0..100 {
            assert!(cache.load(&key).is_some());
        }
    });
    assert_eq!(fs::read_dir(&root).unwrap().count(), 1);
    fs::remove_dir_all(root).unwrap();
}
#[test]
fn worker_returns_immediately_and_drop_cancels_without_waiting_or_publishing() {
    let root = folder();
    let path = root.join("video");
    fs::write(&path, b"video").unwrap();
    let (started, ready) = mpsc::channel();
    let (done, finished) = mpsc::channel();
    let job = Scan::spawn_with(path, root.join("cache"), move |_, cancel| {
        #[cfg(target_os = "linux")]
        // SAFETY: inspect the current test worker, without changing scheduling.
        unsafe {
            assert_eq!(libc::getpriority(libc::PRIO_PROCESS, 0), 19);
            assert_eq!(libc::sched_getscheduler(0), libc::SCHED_IDLE);
        }
        started.send(()).unwrap();
        while !cancel.load(Ordering::Acquire) {
            std::thread::yield_now();
        }
        done.send(()).unwrap();
        Err("cancelled".into())
    })
    .unwrap();
    ready.recv_timeout(Duration::from_secs(10)).unwrap();
    assert!(job.poll().is_none());
    drop(job);
    finished.recv_timeout(Duration::from_secs(10)).unwrap();
    assert!(!root.join("cache").exists());
    fs::remove_dir_all(root).unwrap();
}
#[test]
fn cached_worker_never_decodes_and_invalid_cache_is_remeasured() {
    let root = folder();
    let path = root.join("video");
    fs::write(&path, b"video").unwrap();
    let cache = root.join("cache");
    let key = identity(&path).unwrap();
    Cache::new(cache.clone())
        .save(&key, &grain::empty(), None, Content::Unknown, &[0.0; 8])
        .unwrap();
    let job = Scan::spawn_with(path.clone(), cache.clone(), |_, _| {
        panic!("cache hit decoded")
    })
    .unwrap();
    assert!(
        job.receive
            .recv_timeout(Duration::from_secs(10))
            .unwrap()
            .unwrap()
            .cached
    );
    fs::write(Cache::new(cache.clone()).path(&key), b"corrupt").unwrap();
    let job = Scan::spawn_with(path, cache.clone(), |_, _| Ok(Report::empty())).unwrap();
    assert!(
        !job.receive
            .recv_timeout(Duration::from_secs(10))
            .unwrap()
            .unwrap()
            .cached
    );
    assert!(Cache::new(cache).load(&key).is_some());
    fs::remove_dir_all(root).unwrap();
}

#[test]
fn native_scanner_uses_software_keyframes_and_honors_pre_cancel() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let path = root.join("test-data/matrix-h264-aac.mkv");
    let cancel = AtomicBool::new(true);
    assert!(scan(&path, &cancel).is_err());
    cancel.store(false, Ordering::Release);
    for relative in [
        "test-data/matrix-h264-aac.mkv",
        "test-data/hevc.mkv",
        "test-data/av1.mkv",
        "crates/rpv-vp9sw/tests/data/tiny.webm",
        "test-data/ts-mpeg2-mp2.ts",
        "crates/rpv-ps/tests/data/tiny.vob",
        "test-data/mp4-mpeg4.mp4",
        "test-data/gen-mpeg4-mp3.avi",
        "test-data/vfw-xvid.mkv",
        "crates/rpv-vc1/tests/data/field-480i.mkv",
    ] {
        let report =
            scan(&root.join(relative), &cancel).unwrap_or_else(|e| panic!("{relative}: {e}"));
        assert!(!report.timestamps.is_empty(), "{relative}");
        assert!(report.timestamps.windows(2).all(|w| w[0] < w[1]));
        assert!(grain::decode(&grain::encode(&report.model)).is_some());
    }
    // VP8 IVF fixture is a raw elementary container not routed through playback_source;
    // parse its IVF frame headers directly to verify Software::new + decode + Owned::from_video.
    let raw = fs::read(root.join("crates/rpv-vp8/tests/data/tiny.ivf")).unwrap();
    let info = rpv_core::StreamInfo {
        index: 0,
        kind: StreamKind::Video,
        codec: Codec::Vp8,
        time_base: rpv_core::Rational { num: 1, den: 30 },
        language: None,
        title: None,
        default: true,
        forced: false,
        extradata: Vec::new(),
        width: u32::from(u16::from_le_bytes([raw[12], raw[13]])),
        height: u32::from(u16::from_le_bytes([raw[14], raw[15]])),
        sample_rate: 0,
        channels: 0,
    };
    assert!(Software::supports(&info.codec));
    let mut dec = Software::new(&info).unwrap();
    let mut got_vp8 = false;
    let mut at = 32usize;
    while at + 12 <= raw.len() {
        let len = u32::from_le_bytes(raw[at..at + 4].try_into().unwrap()) as usize;
        let pts = i64::from_le_bytes(raw[at + 4..at + 12].try_into().unwrap());
        at += 12;
        let pkt = rpv_core::Packet {
            stream: 0,
            pts: Some(pts),
            dts: Some(pts),
            duration: None,
            keyframe: at == 44,
            data: raw[at..at + len].to_vec(),
        };
        at += len;
        dec.send(&pkt).unwrap();
        if let Some(frame) = dec.receive().unwrap() {
            let owned = Owned::from_video(frame).unwrap();
            assert!(grain::measure_with_floor(&[owned.borrowed()]).is_ok());
            got_vp8 = true;
            break;
        }
    }
    assert!(got_vp8, "vp8 tiny.ivf decoded no frame");
}

#[test]
fn owned_from_video_handles_all_planar_semi_planar_and_gbr_formats() {
    use rpv_core::{ColorInfo, Plane, VideoFrameParts};
    let (w, h) = (128u32, 128u32);
    let (cw, ch) = (w as usize / 2, h as usize / 2);
    let mk = |format: PixelFormat, planes: Vec<Plane>| {
        VideoFrame::new(VideoFrameParts {
            pts: 0,
            width: w,
            height: h,
            format,
            color: ColorInfo {
                matrix: 1,
                primaries: 1,
                transfer: 1,
                full_range: false,
            },
            planes,
        })
    };
    let u16_plane = |vals: &[u16]| -> Vec<u8> {
        let mut out = Vec::with_capacity(vals.len() * 2);
        for &v in vals {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out
    };
    let make_planar = |format: PixelFormat, sx: usize, sy: usize, depth: u8| {
        let scale = 1u16 << (depth - 8);
        let y_vals: Vec<u16> = (0..(w * h) as usize)
            .map(|i| ((80 + (i % 17) * 5) as u16) * scale)
            .collect();
        let (pw, ph) = ((w as usize).div_ceil(sx), (h as usize).div_ceil(sy));
        let cb_vals = vec![140u16 * scale; pw * ph];
        let cr_vals = vec![116u16 * scale; pw * ph];
        let (p0, p1, p2, stride0, stride1) = if depth == 8 {
            (
                y_vals.iter().map(|&v| v as u8).collect(),
                cb_vals.iter().map(|&v| v as u8).collect(),
                cr_vals.iter().map(|&v| v as u8).collect(),
                w as usize,
                pw,
            )
        } else {
            (
                u16_plane(&y_vals),
                u16_plane(&cb_vals),
                u16_plane(&cr_vals),
                w as usize * 2,
                pw * 2,
            )
        };
        mk(
            format,
            vec![
                Plane {
                    data: p0,
                    stride: stride0,
                },
                Plane {
                    data: p1,
                    stride: stride1,
                },
                Plane {
                    data: p2,
                    stride: stride1,
                },
            ],
        )
    };

    for (fmt, sx, sy, depth) in [
        (PixelFormat::Yuv422p, 2, 1, 8),
        (PixelFormat::Yuv422p10, 2, 1, 10),
        (PixelFormat::Yuv422p12, 2, 1, 12),
        (PixelFormat::Yuv440p, 1, 2, 8),
        (PixelFormat::Yuv440p10, 1, 2, 10),
        (PixelFormat::Yuv440p12, 1, 2, 12),
        (PixelFormat::Yuv444p, 1, 1, 8),
        (PixelFormat::Yuv444p10, 1, 1, 10),
        (PixelFormat::Yuv444p12, 1, 1, 12),
        (PixelFormat::Yuv420p12, 2, 2, 12),
    ] {
        let owned = Owned::from_video(make_planar(fmt, sx, sy, depth))
            .unwrap_or_else(|e| panic!("{fmt:?}: {e}"));
        assert_eq!(owned.depth, depth, "{fmt:?}");
        assert_eq!(owned.planes[1].len(), cw * ch, "{fmt:?}");
        let scale = f64::from(1u32 << (depth - 8));
        assert!((owned.planes[1][0] - 140.0 * scale).abs() < 1e-9, "{fmt:?}");
        assert!((owned.planes[2][0] - 116.0 * scale).abs() < 1e-9, "{fmt:?}");
        assert!(
            grain::measure_with_floor(&[owned.borrowed()]).is_ok(),
            "{fmt:?}"
        );
        let _ = owned.content();
    }

    // NV12
    let y8: Vec<u8> = (0..(w * h) as usize)
        .map(|i| (90 + (i % 13)) as u8)
        .collect();
    let mut uv8 = Vec::with_capacity(cw * ch * 2);
    for _ in 0..cw * ch {
        uv8.push(135);
        uv8.push(121);
    }
    let nv12 = Owned::from_video(mk(
        PixelFormat::Nv12,
        vec![
            Plane {
                data: y8,
                stride: w as usize,
            },
            Plane {
                data: uv8,
                stride: cw * 2,
            },
        ],
    ))
    .unwrap();
    assert_eq!(nv12.depth, 8);
    assert_eq!(nv12.planes[1][0], 135.0);
    assert_eq!(nv12.planes[2][0], 121.0);
    assert!(grain::measure_with_floor(&[nv12.borrowed()]).is_ok());

    // P010 shifts >> 6 to match Yuv420p10 code units exactly.
    let y10_vals: Vec<u16> = (0..(w * h) as usize)
        .map(|i| 320 + (i % 23) as u16)
        .collect();
    let p010_y: Vec<u16> = y10_vals.iter().map(|&v| v << 6).collect();
    let mut p010_uv = Vec::with_capacity(cw * ch * 2);
    for _ in 0..cw * ch {
        p010_uv.push(560u16 << 6);
        p010_uv.push(464u16 << 6);
    }
    let p010 = Owned::from_video(mk(
        PixelFormat::P010,
        vec![
            Plane {
                data: u16_plane(&p010_y),
                stride: w as usize * 2,
            },
            Plane {
                data: u16_plane(&p010_uv),
                stride: cw * 4,
            },
        ],
    ))
    .unwrap();
    let yuv420p10 = Owned::from_video(mk(
        PixelFormat::Yuv420p10,
        vec![
            Plane {
                data: u16_plane(&y10_vals),
                stride: w as usize * 2,
            },
            Plane {
                data: u16_plane(&vec![560u16; cw * ch]),
                stride: cw * 2,
            },
            Plane {
                data: u16_plane(&vec![464u16; cw * ch]),
                stride: cw * 2,
            },
        ],
    ))
    .unwrap();
    assert_eq!(p010.planes, yuv420p10.planes);
    assert!(grain::measure_with_floor(&[p010.borrowed()]).is_ok());

    // Gbrp10 & Gbrp12: plane order is [G, B, R]. Pure red -> Cr near peak, Cb below neutral.
    for (fmt, depth) in [(PixelFormat::Gbrp10, 10u8), (PixelFormat::Gbrp12, 12u8)] {
        let max = (1u16 << depth) - 1;
        let g = u16_plane(&vec![0u16; (w * h) as usize]);
        let b = u16_plane(&vec![0u16; (w * h) as usize]);
        let r = u16_plane(&vec![max; (w * h) as usize]);
        let owned = Owned::from_video(mk(
            fmt,
            vec![
                Plane {
                    data: g,
                    stride: w as usize * 2,
                },
                Plane {
                    data: b,
                    stride: w as usize * 2,
                },
                Plane {
                    data: r,
                    stride: w as usize * 2,
                },
            ],
        ))
        .unwrap();
        let scale = f64::from(1u32 << (depth - 8));
        assert!((owned.planes[0][0] - (16.0 + 219.0 * 0.2126) * scale).abs() < 1e-6);
        assert!(owned.planes[1][0] < 128.0 * scale);
        assert!(owned.planes[2][0] > 200.0 * scale);
        assert!(grain::measure_with_floor(&[owned.borrowed()]).is_ok());
    }
}

#[test]
fn changed_source_is_not_published_and_failed_cache_writes_keep_the_model() {
    let root = folder();
    let path = root.join("video");
    fs::write(&path, b"video").unwrap();
    let cache = root.join("cache");
    let job = Scan::spawn_with(path.clone(), cache.clone(), |path, _| {
        fs::write(path, b"changed video").unwrap();
        Ok(Report::empty())
    })
    .unwrap();
    assert!(
        job.receive
            .recv_timeout(Duration::from_secs(10))
            .unwrap()
            .is_err()
    );
    assert!(!cache.exists());
    fs::write(&cache, b"not a directory").unwrap();
    let job = Scan::spawn_with(path, cache, |_, _| Ok(Report::empty())).unwrap();
    assert!(
        job.receive
            .recv_timeout(Duration::from_secs(10))
            .unwrap()
            .is_ok()
    );
    fs::remove_dir_all(root).unwrap();
}
#[test]
fn playback_polls_a_cached_model_with_an_injected_directory() {
    let root = folder();
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../test-data/matrix-h264-aac.mkv");
    let cache = root.join("cache");
    Cache::new(cache.clone())
        .save(
            &identity(&path).unwrap(),
            &grain::empty(),
            None,
            Content::Unknown,
            &[0.0; 8],
        )
        .unwrap();
    let mut playback = crate::playback::Playback::open(&path).unwrap();
    playback.start_grain_scan(&path, cache);
    let deadline = Instant::now() + Duration::from_secs(10);
    loop {
        if let Some(model) = playback.grain_model() {
            assert_eq!(model.num_y_points, 0);
            break;
        }
        assert!(Instant::now() < deadline, "cached result was not delivered");
        std::thread::yield_now();
    }
    drop(playback);
    fs::remove_dir_all(root).unwrap();
}
#[test]
fn a_cached_mark_is_known_right_after_open_before_any_poll() {
    let root = folder();
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../test-data/matrix-h264-aac.mkv");
    let cache = root.join("cache");
    Cache::new(cache.clone())
        .save(
            &identity(&path).unwrap(),
            &grain::empty(),
            Some(-20.1),
            Content::Unknown,
            &[0.0; 8],
        )
        .unwrap();
    let mut playback = crate::playback::Playback::open(&path).unwrap();
    assert!(!playback.upscaled_master());
    playback.start_grain_scan(&path, cache);
    // No poll, no waiting: the first picture already sees the mark and the model.
    assert!(playback.upscaled_master());
    assert!(playback.grain_model().is_some());
    drop(playback);
    // Uncached: nothing is known until the worker reports.
    let cache = root.join("empty-cache");
    let mut playback = crate::playback::Playback::open(&path).unwrap();
    playback.start_grain_scan(&path, cache);
    assert!(!playback.upscaled_master());
    drop(playback);
    fs::remove_dir_all(root).unwrap();
}
#[test]
fn the_new_cache_uses_its_own_extension_and_leaves_old_files_alone() {
    let root = folder();
    let file = root.join("video");
    fs::write(&file, b"video").unwrap();
    let cache = Cache::new(root.join("cache"));
    let key = identity(&file).unwrap();
    assert_eq!(cache.path(&key).extension().unwrap(), "grain5");
    // Entries of the older builds under the same hash: never read, never overwritten.
    fs::create_dir_all(&cache.root).unwrap();
    let olds = ["grain", "grain2", "grain3", "grain4"].map(|e| cache.path(&key).with_extension(e));
    for old in &olds {
        fs::write(old, b"older build").unwrap();
    }
    assert!(cache.load(&key).is_none() && cached(&file, root.join("cache")).is_none());
    cache
        .save(&key, &grain::empty(), None, Content::Unknown, &[0.0; 8])
        .unwrap();
    assert!(cache.load(&key).is_some());
    for old in &olds {
        assert_eq!(fs::read(old).unwrap(), b"older build");
    }
    fs::remove_dir_all(root).unwrap();
}
#[test]
fn cache_round_trips_the_floor_and_refuses_a_truncated_or_flipped_entry() {
    let root = folder();
    let cache = Cache::new(root.clone());
    let key = [7; 16];
    let floor = [0.0, 0.5, 1.03125, 1.5, 2.0, 3.25, 7.96875, 20.0];
    cache
        .save(&key, &grain::empty(), None, Content::Anime, &floor)
        .unwrap();
    let (_, _, _, loaded) = cache.load(&key).unwrap();
    // Stored in 1/32 steps and clamped at 255/32.
    assert_eq!(
        loaded,
        [0.0, 0.5, 1.03125, 1.5, 2.0, 3.25, 7.96875, 255.0 / 32.0]
    );
    let good = fs::read(cache.path(&key)).unwrap();
    for len in 0..good.len() {
        fs::write(cache.path(&key), &good[..len]).unwrap();
        assert!(cache.load(&key).is_none(), "length {len}");
    }
    // Every bit of the floor bytes is covered by the checksum.
    for byte in 37 + 10..37 + 18 {
        let mut flipped = good.clone();
        flipped[byte] ^= 0x10;
        fs::write(cache.path(&key), &flipped).unwrap();
        assert!(cache.load(&key).is_none(), "byte {byte}");
    }
    // A file of the previous format (version 3, no floor bytes) sits under another name and is ignored.
    let old = cache.path(&key).with_extension("grain3");
    fs::write(&old, b"RPVC\x03older").unwrap();
    fs::write(cache.path(&key), &good).unwrap();
    assert!(cache.load(&key).is_some());
    assert_eq!(fs::read(&old).unwrap(), b"RPVC\x03older");
    fs::remove_dir_all(root).unwrap();
}
#[test]
fn cache_round_trips_the_content_outcome_and_treats_a_bad_entry_as_a_miss() {
    let root = folder();
    let cache = Cache::new(root.clone());
    let key = [6; 16];
    for content in [Content::Unknown, Content::Anime, Content::Film] {
        cache
            .save(&key, &grain::empty(), Some(-12.0), content, &[0.0; 8])
            .unwrap();
        let (_, high_db, loaded, _) = cache.load(&key).unwrap();
        assert_eq!((high_db, loaded), (Some(-12.0), content));
    }
    cache
        .save(&key, &grain::empty(), None, Content::Anime, &[0.0; 8])
        .unwrap();
    let good = fs::read(cache.path(&key)).unwrap();
    // Truncated at every length: never a panic, never an outcome.
    for len in 0..good.len() {
        fs::write(cache.path(&key), &good[..len]).unwrap();
        assert!(cache.load(&key).is_none(), "length {len}");
    }
    // An outcome byte nobody wrote (with a valid checksum) is a miss too.
    let mut payload = good[37..].to_vec();
    payload[9] = 7;
    let mut bad = good[..21].to_vec();
    bad.extend(rpv_core::md5::md5(&payload));
    bad.extend(&payload);
    fs::write(cache.path(&key), &bad).unwrap();
    assert!(cache.load(&key).is_none());
    // An entry of the previous format (version 2, no outcome byte) is a miss, measured again.
    let mut old = good[..5].to_vec();
    old[4] = 2;
    let mut payload = good[37..46].to_vec();
    payload.extend(grain::encode(&grain::empty()));
    old.extend(key);
    old.extend(rpv_core::md5::md5(&payload));
    old.extend(&payload);
    fs::write(cache.path(&key), &old).unwrap();
    assert!(cache.load(&key).is_none());
    fs::remove_dir_all(root).unwrap();
}
#[test]
fn a_cached_outcome_is_known_right_after_open_and_a_fresh_scan_delivers_it() {
    let root = folder();
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../test-data/matrix-h264-aac.mkv");
    let cache = root.join("cache");
    Cache::new(cache.clone())
        .save(
            &identity(&path).unwrap(),
            &grain::empty(),
            None,
            Content::Anime,
            &[0.0; 8],
        )
        .unwrap();
    let mut playback = crate::playback::Playback::open(&path).unwrap();
    assert_eq!(playback.content(), Content::Unknown);
    playback.start_grain_scan(&path, cache);
    // No poll, no waiting: the first picture already sees the outcome.
    assert_eq!(playback.content(), Content::Anime);
    drop(playback);
    // Uncached: unknown until the worker reports, then the worker's outcome.
    let cache = root.join("empty-cache");
    let mut playback = crate::playback::Playback::open(&path).unwrap();
    playback.start_grain_scan(&path, cache);
    assert_eq!(playback.content(), Content::Unknown);
    drop(playback);
    // The worker's outcome is stored and read back.
    let file = root.join("video");
    fs::write(&file, b"video").unwrap();
    let job = Scan::spawn_with(file.clone(), root.join("c2"), |_, _| {
        Ok(Report {
            content: Content::Film,
            ..Report::empty()
        })
    })
    .unwrap();
    let report = job
        .receive
        .recv_timeout(Duration::from_secs(10))
        .unwrap()
        .unwrap();
    assert_eq!(report.content, Content::Film);
    assert_eq!(
        cached(&file, root.join("c2")).unwrap().content,
        Content::Film
    );
    fs::remove_dir_all(root).unwrap();
}
