# Moving-object wobble in unified Camera mode (`RIFE-Canvas`)

Date: 2026-12-24
Branch: `fix/camera-rife-wobble` (worktree `/home/pedro/dev/worktrees/rpv-camera-wobble`, based on `origin/main` `3134d2fc`)
Commits: `05bac383` (Wave 1), `05e6a8ef` (Wave 2), `dc668020` (Wave 3), `828f8028` (`proof_dump` clock pause)

## Symptom

Objects moving inside pans (and near duplicate/hold transitions) exhibited visible micro-wobble and stepping in unified `Mode::Camera` (`RIFE-Canvas` / `v0.5.0` `ee6032de`).

## Root causes (7 across 3 waves)

1. **Wave 1 (`05bac383` — scheduling and pacing):** duplicate hold handling, `pacing=nearest` phase alignment, frozen `holds_near`, handover starvation, and `Stride-1 <-> Stride-2` oscillation disrupted uniform frame cadence on moving shots.
2. **Wave 2 (`05e6a8ef` — pan detector and hold guards):** unstable pan detection caused false drops and false pans on moving-foreground scenes (`orb_wall_hand`, `gnosia_677`), while divergent `sigma_bg` and unguarded `bad_fit`/`wg` thresholds held moving objects prematurely.
3. **Wave 3 (`dc668020` — INT8 quantization noise across `block0..4`):** running RIFE 4.26 `block0..4` in INT8 injected multi-`t` optical-flow jitter (`t = 1/7..6/7`), causing visible sub-pixel wobble on moving hands and contours. Switching `block0..4` to FP16 `VK_KHR_cooperative_matrix` (`16x16x16`) with `RPV_NN_RIFE_INT8=1` preserved as an A/B toggle and automatic fallback removes that jitter while keeping 100% in-house Rust + Vulkan + SPIR-V/WGSL.

## Key implementation gotcha: NVIDIA `k_chunks=12` warp-reconvergence corruption

The initial FP16 cooperative-matrix `block0` shader produced severe corruption on RTX 3080 Ti (`corr=0.5523`, ~67% exact zeros). Root cause was driver warp-reconvergence behavior under the looped cooperative load path across `k_chunks=12` combined with tight shared-memory stride.

Fix in `crates/rpv-nn/src/coop_spv.rs`:
- Statically unroll cooperative loads with `k_step=2`.
- Route residual accumulation through `res_from_smem`.
- Add `+1 vec4` shared-memory padding to prevent bank/aliasing corruption.
- Keep pre-FP16 `emit_conv` and `emit_conv2_fused` paths byte-identical to `HEAD`.

Verified `exact_zero = 0.000000` and `finite = true` across all 5 blocks (`block0..4_k2`) and all 3 benchmark scenes (`hack_hand`, `touch_evil_crane_112`, `orb_opening_credits`).

## Proof-dump clock bug and legacy `camflow-pairs.json` gap

Two harness issues surfaced while running `scripts/camflow-regression.py check --tier quick`:

1. **Pre-existing `v0.5.0` bug (`36e2bc30`, fixed in `828f8028`):** unlike legacy CamFlow (`crates/rpv/src/interp.rs:1049`), the unified `CameraRife` dump block in `crates/rpv/src/main.rs` did not wrap its synchronous readbacks (`frame_to_yuv420_bytes` + `camera_rife_dump_pair`) in `media.audio.proof_dump(...)`. Under `RPV_TEST_AUDIO_CLOCK=1`, the simulated audio clock kept advancing ~334 ms per dumped pair, skipping 60–95% of `RPV_INTERP_DUMP_PTS` pairs. Exposing `AudioControl::proof_dump` as `pub` in `crates/rpv/src/audio.rs` and wrapping `do_dump` in `main.rs` fixes it with zero runtime effect outside dump mode (verified `7/7` `must` pairs on `hack_hand` and `5/5` on `orb_opening_credits`).
2. **Legacy `camflow-pairs.json` incompatibility with unified `CameraRife`:** `scripts/camflow-pairs.json` was frozen against retired `CamFlow v1` (`85f76a78`) and lists false-positive pan pairs on still scenes (for example `orb_wall_hand`, where `CamFlow v1` mistakenly interpolated while `CameraRife` correctly outputs `Hold`). Because `camflow-regression.py` rejects any `dumps` pass missing >10% of listed pairs, `v0.5.0` and newer `CameraRife` builds cannot pass the retired `CamFlow v1` manifest directly; live regression is verified via `CameraRife` plain/dump comparisons (`scripts/camera-rife-eval.py` metrics).

## Verification results

- **Wave 2 `pan_eval` (66 scenes / 1,253 pairs):** `FP=0/12`, `TP=45/49`, `max_run 684 -> 751`, `pair_hits 787 -> 791/924`, 1080p p50 `20.87 -> 29.0 us`, max `57.56 -> 43.86 us`.
- **Multi-`t` optical flow benchmark (`t = 1/7..6/7`, FP16 vs INT8 vs PyTorch FP32):**
  - `hack_hand`: `mae_blocks` `0.24982 -> 0.00261 px` (95.7x cleaner), `mae_all` `0.27626 -> 0.10267 px`, `max|step_dy|` `0.1183 -> 0.0299 px` (-74.7% wobble).
  - `touch_evil_crane_112`: `mae_blocks` `0.34462 -> 0.01345 px` (25.6x), `mae_all` `0.42017 -> 0.25783 px`.
  - `orb_opening_credits`: `mae_blocks` `0.24139 -> 0.00309 px` (78.1x), `mae_all` `0.25648 -> 0.10095 px`.
- **Offscreen GPU (`RPV_NN_VALIDATE=1 rpv-nn-check rife-canvas-check`, exit `0`):** `validation findings: 0`, parity `0.0014-0.0016/255` (vs INT8 `0.0949/255`), `b0_zero=0.0000%`, `record_instant=2.131 ms` (gate `<= 2.25 ms` FP16 / `<= 1.70 ms` INT8), `steps_total=2.717 ms`, `block0..4_steps=2.150 ms`, `final_canvas 1440p fp16=0.671 ms`, `3840x2160 fp16=1.499 ms`, `4K VRAM=377.7 MiB <= 420 MiB`, 12/12 formats, 3/3 `final_yuv`, `bad_fit pan` (`legacy=100.00%`, `explicit=0.00%`, `auto=0.00%`, `cut_auto=100.00%`), `phases+letterbox` pass.
- **CPU CI:** full workspace `fmt`, `clippy --workspace --all-targets -- -D warnings`, and tests passed (`rpv` lib `777`, `rpv` bin `100`, `rpv-nn` `65`); `dist` ELF confirmed free of FFmpeg (`NO_FFMPEG_OK`).
- **1440p@165 Hz `hypr-isolado` (`NO_XID`):**
  - `camflow-regression.py timing`: exit `0` (`timing_hand` 871 intervals, `>9 ms=0`, `p99=6.374 ms`; `timing_pan` 732 intervals, `>9 ms=0`, `p99=6.19 ms`).
  - Targeted 5-run matrix (Pedro's exact `rpv.conf` flags): 5/5 exit `0`, `gt_9ms=0`, `gt_15ms=0`, `pace_late=0` (`orb_fp16` `p99=6.052`, `orb_int8` `6.054`, `touch_fp16` `6.062`, `touch_int8` `6.058`, `orb_completa_fp16` `6.060 ms`).
  - Live 11-scene comparison vs `v0.5.0` (`07e5ecb4620e`, warm pipeline cache): 11/11 exit `0`, `gt_9ms=0`, `pace_late=0`, `vk_err=0`, `0` false pans on all 4 static controls (`orb_wall_hand` `pan 25 -> 0`, `gnosia_677` `pan 29 -> 0`, `gnosia_920=0`, `hikaru_1010=0`, `solo_173=0`).
  - Proof dumps (`RPV_TEST_AUDIO_CLOCK=1`): `hack_hand` `7/7` (`blank=0`, `grain_ratio_med=1.1047`), `orb_opening_credits` `5/5` (`blank=0`, `grain_ratio_med=1.0851`, `credit_err_stroke_med=1.6919`, `credit_err_ring_med=3.0677`, `credit_bg_step_med=0.9807`, `credit_gt20_pct_med=0.1367`).
  - `Completa` 480p (`hack_hand --interp all`): `exit_ok=true`, `p50=6.031 ms`, `p99=6.078 ms`, `max=6.106 ms`, `gt_9ms=0`, `pace_late=0`, `abandoned_err=0`, `vk_err=0`, `rife2x_seen=true`.
- **Note on `tim.csv` sentinel rows:** cold launches can emit a sentinel row with `actual_ns=0` before presentation stabilizes; pacing analyzers must ignore `actual_ns <= 0` when computing frame-to-frame intervals.
- **Local install:** `~/.local/bin/rpv` from `828f80289fa4cee239b140374b5493497fea9c3a` (SHA-256 `c87cc1f24532a62571640a74c96d3c55da9588d7e3950f15a16622a207fbd832`), 9/9 models verified, rollback `v0.5.0` at `/home/pedro/dev/active/rpv/target/installed-before-camera-wobble/`, `warm-shader-cache.sh` exit `0` (12 video kinds, `/home/pedro/.cache/nv_GLCache`). No push or PR.
