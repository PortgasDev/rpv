use rpv_core::{Demuxer, SeekMode};
use rpv_mp4::Mp4Demuxer;
use std::{
    path::Path,
    time::{Duration, Instant},
};
#[test]
fn truncation_and_seek_are_bounded() {
    let bytes =
        std::fs::read(Path::new(env!("CARGO_MANIFEST_DIR")).join("../../test-data/hevc.mp4"))
            .unwrap();
    for len in [0, 1, 7, 80, bytes.len() / 2, bytes.len() - 1] {
        if let Ok(mut demux) = Mp4Demuxer::from_bytes(bytes[..len].to_vec()) {
            for _ in 0..10000 {
                if !matches!(demux.read_packet(), Ok(Some(_))) {
                    break;
                }
            }
        }
    }
    let mut demux = Mp4Demuxer::from_bytes(bytes).unwrap();
    demux.seek(Duration::from_secs(1), SeekMode::Exact).unwrap();
    assert!(demux.read_packet().unwrap().is_some());
}
#[test]
fn mutation_smoke() {
    let seconds = std::env::var("RPV_FUZZ_SECS")
        .or_else(|_| std::env::var("RPV_FUZZ_SECONDS"))
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(2);
    run_campaign(seconds);
}

#[test]
#[ignore = "600-second deterministic mutation campaign"]
fn mutation_campaign() {
    let seconds = std::env::var("RPV_FUZZ_SECS")
        .or_else(|_| std::env::var("RPV_FUZZ_SECONDS"))
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(600);
    run_campaign(seconds);
}

fn run_campaign(seconds: u64) {
    const SEED: u64 = 0x5250564d50343031;
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../test-data");
    let mut corpus: Vec<Vec<u8>> = [
        "h264.mp4",
        "hevc.mp4",
        "av1.mp4",
        "h264-fragmented.mp4",
        "hevc-fragmented.mp4",
        "av1-fragmented.mp4",
        "h264-multifragment.mp4",
        "h264-explicit-base.mp4",
        "h264-offset.mp4",
        "h264-wide.mp4",
        "h264-faststart.mp4",
        "mp4-ac3.mp4",
        "mp4-eac3.mp4",
        "mp4-libopus.mp4",
        "mp4-flac.mp4",
        "mp4-vp9.mp4",
        "mp4-mpeg4.mp4",
        "mp4-mp3.mp4",
    ]
    .iter()
    .map(|p| std::fs::read(root.join(p)).unwrap())
    .collect();
    corpus.push(Vec::new());
    let mut state = SEED;
    fn next(state: &mut u64) -> u64 {
        *state ^= *state << 13;
        *state ^= *state >> 7;
        *state ^= *state << 17;
        *state
    }
    let started = Instant::now();
    let mut count = 0;
    while started.elapsed() < Duration::from_secs(seconds) {
        let mut data = match next(&mut state) % 10 {
            0 => {
                let len = (next(&mut state) % 4096) as usize;
                (0..len).map(|_| next(&mut state) as u8).collect()
            }
            _ => corpus[(next(&mut state) % corpus.len() as u64) as usize].clone(),
        };
        if !data.is_empty() {
            for _ in 0..1 + next(&mut state) % 16 {
                let at = (next(&mut state) % data.len() as u64) as usize;
                data[at] ^= next(&mut state) as u8;
            }
            match next(&mut state) % 8 {
                0 | 1 => {
                    let len = next(&mut state) % (data.len() as u64 + 1);
                    data.truncate(len as usize);
                }
                2 => {
                    let extra = 1 + (next(&mut state) % 256) as usize;
                    for _ in 0..extra {
                        data.push(next(&mut state) as u8);
                    }
                }
                _ => {}
            }
        }
        let result = std::panic::catch_unwind(|| {
            if let Ok(mut demux) = Mp4Demuxer::from_bytes(data) {
                for _ in 0..10000 {
                    if !matches!(demux.read_packet(), Ok(Some(_))) {
                        break;
                    }
                }
                let _ = demux.seek(Duration::from_millis(500), SeekMode::Exact);
                let _ = demux.read_packet();
            }
        });
        assert!(result.is_ok(), "seed={SEED:#x} iteration={count}");
        count += 1;
    }
    println!(
        "seed={SEED:#x}; {count} mutations in {:.3} seconds; 0 panics",
        started.elapsed().as_secs_f64()
    );
}
