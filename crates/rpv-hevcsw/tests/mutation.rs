use rpv_core::{Codec, Packet, Rational, StreamInfo, StreamKind, VideoDecoder};
use std::time::{Duration, Instant};

fn info() -> StreamInfo {
    StreamInfo {
        index: 0,
        kind: StreamKind::Video,
        codec: Codec::Hevc,
        time_base: Rational { num: 1, den: 25 },
        language: None,
        title: None,
        default: true,
        forced: false,
        extradata: Vec::new(),
        width: 0,
        height: 0,
        sample_rate: 0,
        channels: 0,
    }
}

fn xorshift(state: &mut u64) -> u64 {
    *state ^= *state << 13;
    *state ^= *state >> 7;
    *state ^= *state << 17;
    *state
}

#[test]
fn mutation_smoke() {
    let base = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data");
    let seeds = vec![
        std::fs::read(base.join("tiny.hevc")).expect("tiny.hevc fixture"),
        Vec::new(),
    ];
    let secs = std::env::var("RPV_FUZZ_SECS")
        .or_else(|_| std::env::var("RPV_FUZZ_SECONDS"))
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(2u64);
    run_fuzz(&seeds, secs, 0x5250_5648_4556_4331);
}

#[test]
#[ignore = "external HEVC FATE seed; RPV_FUZZ_SECS=600 for a full run"]
fn mutated_streams_never_panic() {
    let base = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../test-data/conformance/hevc/fate");
    let mut seeds = Vec::new();
    for name in [
        "ipcm_A_NEC_2.bit",
        "DBLK_A_MAIN10_VIXS_2.bit",
        "IPCM_A_RExt_NEC.bit",
        "IPCM_B_RExt_NEC.bit",
    ] {
        seeds.push(std::fs::read(base.join(name)).expect("required HEVC fuzz seed unavailable"));
    }
    let secs = std::env::var("RPV_FUZZ_SECS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(2u64);
    run_fuzz(&seeds, secs, 0x9E37_79B9_7F4A_7C15u64);
}

fn run_fuzz(seeds: &[Vec<u8>], secs: u64, seed: u64) {
    let deadline = Instant::now() + Duration::from_secs(secs);
    let mut rng = seed;
    let mut runs = 0u64;
    while Instant::now() < deadline {
        runs += 1;
        let mut data = match xorshift(&mut rng) % 10 {
            0 => {
                let len = (xorshift(&mut rng) % 2048) as usize;
                (0..len).map(|_| xorshift(&mut rng) as u8).collect()
            }
            _ => seeds[(runs as usize) % seeds.len()].clone(),
        };
        if !data.is_empty() {
            let flips = 1 + (xorshift(&mut rng) % 8) as usize;
            for _ in 0..flips {
                let i = (xorshift(&mut rng) as usize) % data.len();
                data[i] ^= 1 << (xorshift(&mut rng) % 8);
            }
            match xorshift(&mut rng) % 4 {
                0 => {
                    let trunc = (xorshift(&mut rng) as usize) % (data.len() + 1);
                    data.truncate(trunc);
                }
                1 => {
                    let extra = 1 + (xorshift(&mut rng) % 128) as usize;
                    for _ in 0..extra {
                        data.push(xorshift(&mut rng) as u8);
                    }
                }
                _ => {}
            }
        }
        let mut dec = rpv_hevcsw::Decoder::new(&info()).unwrap();
        let _ = dec.send(&Packet {
            stream: 0,
            pts: Some(0),
            dts: Some(0),
            duration: None,
            keyframe: false,
            data,
        });
        while let Ok(Some(_)) = dec.receive() {}
    }
    eprintln!("seed={seed:#x}; fuzz runs: {runs}; 0 panics");
}
