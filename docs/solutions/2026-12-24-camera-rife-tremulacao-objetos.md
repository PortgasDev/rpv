# Moving-object wobble in unified Camera mode (`RIFE-Canvas`)

Date: 2026-12-24 (updated 2026-12-25)
Branch: `fix/camera-rife-wobble` (worktree `/home/pedro/dev/worktrees/rpv-camera-wobble`, based on `origin/main` `3134d2fc`)
Commits: `05bac383` (Wave 1), `05e6a8ef` (Wave 2), `dc668020` (Wave 3), `828f8028` (`proof_dump` clock pause), `d31ae692` (`strong_pan_static_wall`, `half1_est_ns` fix, real `Interp` test, cold-GPU check)

## Symptom

Objects moving inside pans (and near duplicate/hold transitions) exhibited visible micro-wobble and stepping in unified `Mode::Camera` (`RIFE-Canvas` / `v0.5.0` `ee6032de`).

## Root causes (7 across 3 waves + FP16 pan recovery)

1. **Wave 1 (`05bac383` — scheduling and pacing):** duplicate hold handling, `pacing=nearest` phase alignment, frozen `holds_near`, handover starvation, and `Stride-1 <-> Stride-2` oscillation disrupted uniform frame cadence on moving shots.
2. **Wave 2 (`05e6a8ef` — pan detector and hold guards):** unstable pan detection caused false drops and false pans on moving-foreground scenes (`orb_wall_hand`), while divergent `sigma_bg` and unguarded `bad_fit`/`wg` thresholds held moving objects prematurely.
3. **Wave 3 (`dc668020` — INT8 quantization noise across `block0..4`):** running RIFE 4.26 `block0..4` in INT8 injected multi-`t` optical-flow jitter (`t = 1/7..6/7`), causing visible sub-pixel wobble on moving hands and contours. Switching `block0..4` to FP16 `VK_KHR_cooperative_matrix` (`16x16x16`) with `RPV_NN_RIFE_INT8=1` preserved as an A/B toggle and automatic fallback removes that jitter while keeping 100% in-house Rust + Vulkan + SPIR-V/WGSL.
4. **FP16 static-wall zero-flow regression on `gnosia_677` (`d31ae692`):** switching `block0..4` to FP16 sharpened zero-flow separation on the smooth glowing wall behind the vertical ~18 px/frame pan in `gnosia_677`, raising `a_still_bg` from `0.090` (INT8) to `0.218` (FP16) and `a_still_bg_lowtex` from `0.159` to `0.286`, which tripped the old static-wall rejection and dropped `gnosia_677` from `pan=29` (`v0.5.0`) to `pan=0`. An earlier revision mistakenly recorded `gnosia_677` as a static control; it is a real `anime_2d_pan` scene (`expected_pan=1`).
   - **Why global threshold loosening failed:** loosening `still_bg_max` globally triggered a false positive on `orb_wall_hand`, which contains a real `+2..+3 px/frame` pan at `111.40..111.65 s` right before the cut at `111.675 s` to the static wall+hand shot.
   - **Fix (`crates/rpv-vkvideo/src/pan_detect.rs`):** added `strong_pan_static_wall` (`primary_ok && m_cam >= 6.0 && mad >= 5.0 && inlier_frac_25 >= 0.45 && quad_ok_25 >= 3 && a_still_bg <= 0.30 && a_still_bg_lowtex <= 0.36`), covered by 2 new unit tests (`strong_vertical_pan_with_static_wall_detects_in_fp16_distribution`, `static_camera_with_half_zero_flow_backdrop_is_rejected`; `17/17` `pan_detect` tests pass).
5. **Code-review fixes (`43020ad8` -> `d31ae692`):**
   - Removed bogus CPU wall-clock EMA `half1_submitted_at` from `crates/rpv/src/camera_rife.rs` and `crates/rpv/src/gpu_quality.rs` (it measured vsync/sleep/dump wall time of 6–16.7+ ms instead of GPU execution time ~0.9 ms); kept conservative fixed `half1_est_ns: 900_000`.
   - Fixed `cold_pass` in `crates/rpv-nn/src/bin/rpv-nn-check.rs` to respect `no_coop ||` when cooperative matrix is disabled.
   - Replaced the local-arithmetic test in `crates/rpv/src/interp.rs` with a real `Interp::new(Mode::Camera)` state-machine test (`camera_rife_dup_hold`, 75 refreshes @ 166.35 Hz / 24 fps).

## Key implementation gotcha: NVIDIA `k_chunks=12` warp-reconvergence corruption

The initial FP16 cooperative-matrix `block0` shader produced severe corruption on RTX 3080 Ti (`corr=0.5523`, ~67% exact zeros). Root cause was driver warp-reconvergence behavior under the looped cooperative load path across `k_chunks=12` combined with tight shared-memory stride.

Fix in `crates/rpv-nn/src/coop_spv.rs`:
- Statically unroll cooperative loads with `k_step=2`.
- Route residual accumulation through `res_from_smem`.
- Add `+1 vec4` shared-memory padding to prevent bank/aliasing corruption.
- Keep pre-FP16 `emit_conv` and `emit_conv2_fused` paths byte-identical to `HEAD`.

Verified `exact_zero = 0.000000` and `finite = true` across all 5 blocks (`block0..4_k2`) and all 3 benchmark scenes (`hack_hand`, `touch_evil_crane_112`, `orb_opening_credits`).

## Proof-dump clock, symlink `posicoes.tsv`, and legacy `camflow-pairs.json` gotchas

1. **Pre-existing `v0.5.0` bug (`36e2bc30`, fixed in `828f8028`):** unlike legacy CamFlow (`crates/rpv/src/interp.rs:1049`), the unified `CameraRife` dump block in `crates/rpv/src/main.rs` did not wrap synchronous readbacks (`frame_to_yuv420_bytes` + `camera_rife_dump_pair`) in `media.audio.proof_dump(...)`. Under `RPV_TEST_AUDIO_CLOCK=1`, the simulated audio clock kept advancing ~334 ms per dumped pair, skipping 60–95% of `RPV_INTERP_DUMP_PTS` pairs. Exposing `AudioControl::proof_dump` as `pub` in `crates/rpv/src/audio.rs` and wrapping `do_dump` in `main.rs` fixes it with zero runtime effect outside dump mode.
2. **Symlink path mismatch in `posicoes.tsv`:** `rpv` canonicalizes the opened video path before looking it up in `posicoes.tsv`. Passing the symlink `/media/SSD/Filmes/Touch.of.Evil...mkv` started playback at `0.167 s` instead of `110.0 s`; passing `os.path.realpath(...)` (`/media/Backup HD/Filmes/Touch of Evil (1958)/...mkv`) sought cleanly to `110.167 s`.
3. **Legacy `camflow-pairs.json` incompatibility with unified `CameraRife`:** `scripts/camflow-pairs.json` was frozen against retired `CamFlow v1` (`85f76a78`) and lists false-positive pan pairs on still scenes (for example `orb_wall_hand`). Because `camflow-regression.py` rejects any `dumps` pass missing >10% of listed pairs, `v0.5.0` and newer `CameraRife` builds cannot pass the retired `CamFlow v1` manifest directly; live regression is verified via `CameraRife` plain/dump comparisons (`scripts/camera-rife-eval.py` metrics) and `camflow-regression.py timing`.

## Verification results (`d31ae692`)

- **66-scene / 1,254-pair pan-detector matrices (`/media/SSD/rpv-camera-rife-wave3-fp16/`):**
  - **FP16 (`final_fp16_eval.json`):** standard non-credit `TP=45/50 (90.0%)`, `FP=0/12`, holdout (`general+general2+general3`) `27/29 (93.1%)` (`FN`: `gnosia_1136`, `haibane_fall`, `deadman_phone`, `madness_grain_pan_903`, `kubo_push_in_128`), `gnosia_677` `pred=True` (`14/18`, `max_run=11`, `m_cam=17.30`, `inl25=0.563`, `still=0.218`, `st_lt=0.286`), `credits_roll_on_black` `FP=2/4` (`orb_end_credits_roll`, `orb_ending_part2`), 1080p `p50=27.51 us`, `p95=35.24 us`, `p99=41.61 us`, `max=75.32 us`.
  - **INT8 (`final_int8_eval.json`):** standard non-credit `TP=46/50 (92.0%)`, `FP=0/12`, holdout `28/29 (96.6%)` (`FN`: `gnosia_1136`, `haibane_fall`, `touch_evil_border_206`, `kubo_push_in_128`), `gnosia_677` `pred=True` (`17/19`, `max_run=16`, `m_cam=17.50`), `credits_roll_on_black` `FP=3/4` (`orb_end_credits_roll`, `orb_ending_part1`, `orb_ending_part2`), 1080p `p50=28.03 us`, `max=53.72 us`.
- **Multi-`t` optical flow benchmark (`t = 1/7..6/7`, FP16 `block0..4` + INT8 `head` vs INT8 vs PyTorch FP32):**
  - `hack_hand`: `mae_blocks` `0.24982 -> 0.00261 px` (95.7x cleaner), `mae_all` `0.27626 -> 0.10267 px`, `max|step_dy|` `0.1183 -> 0.0299 px` (3.96x / -74.7%, `sign_flips_y=3`).
  - `touch_evil_crane_112`: `mae_blocks` `0.34462 -> 0.01345 px` (25.6x), `mae_all` `0.42017 -> 0.25783 px`.
  - `orb_opening_credits`: `mae_blocks` `0.24139 -> 0.00309 px` (78.1x), `mae_all` `0.25648 -> 0.10095 px`.
  - Residual `mae_all` (`0.101-0.258 px`) comes from the INT8 `head` fixed offset.
- **Offscreen GPU (`RPV_NN_VALIDATE=1 rpv-nn-check rife-canvas-check`, exit `0`, `NO_XID`):**
  - `validation findings: 0`, `all pass`.
  - Parity: `854x480=0.0016/255`, `1280x720=0.0014/255`, `1920x1080=0.0014/255`, `hold=0.00%`, `b0_zero=0.0000%`.
  - Warm 1080p (`coop=true, fp16=true`): `record_instant=2.149 ms` (gate `<= 2.25 ms`), `steps_total=2.719 ms`, `block0..4_steps=2.150 ms`, `alloc=377 MiB`.
  - Cold 1080p (after 2 s idle): `after_2s_idle=7.307 ms` (gate `<= 12.00 ms`), 15-frame ramp `first=10.803 max=16.522 last=6.440 ms` (`cold_pass=true`).
  - `final_canvas`: `2560x1440 fp16=0.671 ms / fp32=0.769 ms`, `3840x2160 fp16=1.500 ms / fp32=1.589 ms`.
  - `4K VRAM`: `scale=2 allocated=377.7 MiB <= 420 MiB`, 12/12 formats, 3/3 `final_yuv`, `bad_fit pan` (`legacy=100.00%`, `explicit=0.00%`, `auto=0.00%`, `cut_auto=100.00%`), `phases+letterbox` pass.
- **CPU CI:** `cargo fmt --all --check`, `cargo clippy --workspace --all-targets -- -D warnings`, `cargo test --locked --workspace` (`777` `rpv` lib; 1 parallel thread-count flake in untouched `rpv-vp9sw::threads` passed isolated `--exact --test-threads=1` in `0.32 s`), Python unit tests `50/50 OK`, `dist` ELF free of FFmpeg (`NO_FFMPEG_OK`).
- **1440p@165 Hz `hypr-isolado` (`NO_XID`, exact `rpv.conf` flags):**
  - `camflow-regression.py timing`: exit `0` (`timing_hand` 878 intervals, `>9 ms=0`, `>15 ms=0`, `p99=6.063 ms`; `timing_pan` 736 intervals, `>9 ms=0`, `>15 ms=0`, `p99=6.061 ms`).
  - **All 16/16 `quick` scenes:** `gnosia_677` `pan=33/81` (`gt9=0, late=0`); `0` false pans on all static controls (`orb_wall_hand`, `orb_end_credits_entry`, `orb_end_credits_card`, `gnosia_920`, `hikaru_1010`, `solo_173`). 15/16 had `gt9=0, gt15=0, late=0, aband=0, vk=0` (`p99=6.064..6.085 ms`). `gnosia_1136` had a startup sentinel row (`seq=1, source_pts_us=-1, +537.351 ms`) and one first-frame settle (`+12.033 ms`); after 0.5 s from the first real video frame: `n=496, max=6.532 ms, gt9=0, gt15=0, p99=6.080 ms`.
  - **`touch_evil_crane_112` (resolved `realpath` seek):** `exit=True, pairs=165, pan=36, dup=0, b_ns=[110167000000, 117000000000], p99=6.069 ms, gt9=0, gt15=0, late=0, aband=0, vk=0`. Alternating `Hold`/`Motion` bursts with safe `stride=1 <-> 2` protection and zero late frames.
  - **Warm-cache A/B `orb_opening_credits` FP16 vs INT8:** `fp16` `pan=181, src=51, interp=1099, dup=0, p99=6.069 ms, gt9=0, late=0` vs `int8` `pan=181, src=47, interp=1096, dup=0, p99=6.066 ms, gt9=0, late=0` (both steady `stride=1`).
  - **`Completa` (`--interp all`):** `hack_hand` (480p) `unified plan Restore2xAnime+rife2x 720x480 total_ms=0.56+0.81`, `all->all (rife2x) stride=1`, `p99=6.067 ms, gt9=0, late=0`; `orb_opening_credits` (1080p) `unified plan Restore2xAnime+rife2x 1920x1088 total_ms=2.62+2.92`, `all->all (rife2x) stride=1`, `p99=6.073 ms, gt9=0, late=0`.
  - **Matched `v0.5.0` vs candidate engine dumps (`RPV_INTERP_DUMP_PTS`):**
    - `hack_hand`: `10/10` matched, `pan 47 -> 48`, `grain 1.0608 -> 1.1087`, `inv 1533.0 -> 1546.5`, `lost 414.0 -> 415.0`.
    - `gnosia_677`: `4/4` matched (`cand=10, base=4` because `v0.5.0` lacked the `proof_dump` clock pause), `grain 1.2709 -> 1.2765`, `inv 32283.0 -> 32813.5`, `lost 6308.0 -> 6279.0`.
    - `orb_opening_credits`: `8/8` matched (`cand=10, base=8`), `grain 1.1089 -> 1.1012`; first 3 pairs improved in stroke/ring error (`gt20` `0.503 -> 0.302%` and `0.237 -> 0.118%`), next 5 trailed by `0.16-0.30/255` luma (median stroke `1.3735 -> 1.6062`, ring `2.4132 -> 2.6260`).
    - `touch_evil_crane_112`: `6/6` matched (`cand=10, base=6`), `grain 1.084 -> 1.087`, `inv 460.5 -> 469.0`, `lost 288.5 -> 294.0`.
- **2-gate visual verification (`.preview/camera-wobble/index.html`, 4 scenes, 12 PNGs inspected directly + independent `revisor-visual` `2f8104d0`):**
  - Zero visible regressions on `hack_hand` (`Gate 2 PSNR=43.14 dB`, `MAE=0.00286`, `lap_std 0.01317 -> 0.01364`), `gnosia_677` (`PSNR=43.71 dB`, `MAE=0.00251`, `lap_std 0.07831 -> 0.07908`), `orb_opening_credits` (`PSNR=45.35 dB`, `MAE=0.00293`, `Gate 1 PSNR=44.78 dB`), and `touch_evil_crane_112` (`PSNR=45.62 dB`, `MAE=0.00291`, `lap_std 0.03217 -> 0.03224`). No halos, ghosting, contour duplication, broken lines, text aliasing, or grain loss. `720p` class was checked offscreen only (`0.0014/255`).
- **Note on `tim.csv` sentinel rows:** cold launches can emit a row with `source_pts_us=-1` or `actual_ns=0` before the first real video frame; pacing analyzers must anchor `t0` at the first video frame (`source_pts_us >= 0 && actual_ns > 0`).
- **Local install:** `~/.local/bin/rpv` from `d31ae692d4222bf9933317528b9f6081fabc130c` (SHA-256 `29c065395b1df4164c1029b012f9bb879a49ceb4bcae6a823406c7ad2502b3cd`; `rpv-timing-check` `19356d6fdc993c966e91d5c3822ad16c4e8c1a8437576610ef2256c76bd3702d`), 9/9 models verified, rollback `v0.5.0` (`07e5ecb4620e…`) untouched at `/home/pedro/dev/active/rpv/target/installed-before-camera-wobble/`, `warm-shader-cache.sh` exit `0` (12 kinds of video, `/home/pedro/.cache/nv_GLCache`), `NO_XID`. No push or PR.
