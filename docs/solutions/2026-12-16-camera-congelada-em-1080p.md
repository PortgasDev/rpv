# Camera froze every 1080p H.264 pan (16/12/2026)

From 11/12 (db0d7059, hw-sampled classify) to 16/12, Camera showed picture a for every in-between of a 1080p H.264 pan, and CamFlow (added 14/12) never ran on one.

- **Normalised sampling divides by the texture, never by the picture.** A 1080p H.264 picture decodes into 1920x1088 storage (`GpuFrame::extent()`); `pc.w`/`pc.h` are 1920x1080. The classify's `bilinear()` and the chroma `far` sample divided by the picture size, so b was stretched 0.7% (8 px at the bottom). The camera then never explained a pan, the hold measure passed 1.8 on all of them, and `HOLD_CARRY` latched it to the cut. Integer `textureLoad` and anything dividing by `textureDimensions` were right.
- **Exact-extent uploads hide it.** `Motion::upload` makes pictures of the exact size, so every synthetic proof passed. `a_clean_pan_in_padded_storage_is_not_held` decodes real 1080p H.264 (Orb S01E01 at 49.9 s): 18 of 18 pan pairs over the limit before (worst 2.11), 0 after (worst 1.10).
- **Reading it in the player:** `RPV_CAMFLOW_STATS=1` prints `skip_held`; in the Orb opening it was 372 of 372 before, 0 after. An engine dump (`RPV_INTERP_DUMP_ENCODED`) at a pair midpoint that matches source a at shift (0,0) is a held pair.
## Big credits over a pan tore once CamFlow ran

The legacy camera bends around still text and keeps every credit clean; CamFlow kept only part of each letter still, and the rest rode the pan. Three causes, each measured by `big_credits_over_a_pan_stay_whole` (Orb 49.9 s, 18 pan pairs, mean |mid - a| over the credits):

- **The camera gate took `min(e_fwd, e_bwd)`.** Inside a stroke wider than the camera step, one direction lands on the same stroke and the gate dropped the lock: 78% locked, error 16-27. With `max`: 94-97%, error 5.1.
- **Stillness had an absolute 7-level ramp.** Compressed white credits shimmer 6-10 levels between frames, while the pan misses them by 150 and more. Stillness now also counts relative to the camera error (`still_rel`): 99-100% locked, error 1.05.
- **The gaps between strokes took the moving picture.** The flow next to still text is torn, so counters and rims dragged stroke pieces (ghost 6.2 against legacy 0.05). Synthesis now widens the lock 2 px (`stroke_halo`, since the band below read only inside it) and gives a side's weight to the other side when its sample lands on a stroke (`behind_stroke`): ghost 0.30, error 0.42 (legacy 0.05 and 0.10). Horizontal strokes under a horizontal pan cannot be told apart from scenery by motion alone, so a speck can remain there.
- **The wider lock does not freeze moving pictures.** On three other shows the new lock adds locks only where a and b agree (median 3 levels), but its 2 px halo reaches lines that move (character hair and eyes in GNOSIA 1136). Measured against the skipped frame (middle of f0..f2 against f1, 28 CamFlow pan pairs of GNOSIA 677 and 1136 and Orb 49.9), the halo build beat both the installed one and the same build without the halo on every pair: error within 3 px of a lock 12.8 against 16.3 and 19.5 on GNOSIA 1136, 2.3 against 5.8 and 20.3 on Orb.

## Whole credits still flickered at 24 Hz over a CamFlow pan

With the letters locked, the scenery around them still dragged pieces of them (white stroke, dark shadow, soft rim) into each in-between, each back in place at the next real frame. They escaped through the gaps of the lock and just past the 2 px halo; the legacy camera holds a band around still text. `big_credits_over_a_pan_stay_whole` now also counts pieces: pixels within 8 px of a credit stroke where the in-between passes max(a, b) by more than 50, worst of α 0.25, 0.5 and 0.75.

- **A per-pair band, read in one tap.** `camflow_zone` writes a half-res r8 texture once per pair: the most stroke lock within 6 px@1080, read as bilinear 2x2 means in steps of 2 meta texels. Synthesis reads it in one tap (`stroke_zone`, normalised by its own storage) and shows a there. Reading the 25 taps per shown frame instead would have broken the 0.40 ms player ceiling. Pieces per in-between 97 to 5 (legacy 36), ghost 0.30 to 0.01, stroke error worst 0.47 (legacy 0.46); player-path synthesis 0.383 to 0.388 ms warm p50 at 1440p. In the player (engine dumps at 2560x1440, Orb 49.4-56.5 s), pieces per in-between went from median 675 (worst 4435) to 3 (worst 532, where one credit fades into the next).
- **Band first, lock on top.** Weighting the band by (1 - lock) after the lock left rim pixels a share of moving scenery: ghost back to 0.31. The band mixes a at full weight, then the lock and its halo keep the still mean of a and b. The halo is only read where the band is non-zero, since the band always covers it.
- **The halo stays.** Dropping it for the band alone raised the error near GNOSIA 1136's false locks (hair and face lines) from 13.5 to 16.7 against the skipped frame.
- **A density gate does not separate letters from hair.** Requiring 3 locked reads in the window, or 75% of a wider one, brought the pieces back (37 and 52) and made GNOSIA worse: a letter's edge is as sparse in the window as a strand of hair.
- **The cost.** Against the skipped frame (middle of f0..f2 against f1), GNOSIA 1136 near-lock error 12.5 to 13.5 and whole frame 4.18 to 4.24; Orb 49.9 near-lock 2.3 to 2.7 and whole 1.22 to 1.28, because the scenery right by the letters now moves at video rate, as with the legacy camera; GNOSIA 677 improves, 5.8 to 3.6. GNOSIA 920, Hikaru 1271 and 1010 and Solo Leveling 173 have no CamFlow pan pair.
- **Limit: a fixed radius.** In pans faster than about 6 px a frame a piece can land past the band; widen it with the camera step if credits flicker on a fast pan. A 10 px band would hold the bars of `camflow_straight_scenery_lines_near_fixed_object`.

## The band held the scenery by the credits at 24 Hz

Holding a over the whole 6 px band stopped the pieces (6928 to 2 on the Orb credits, 19 pairs) but
froze the scenery right by the letters: 13.99% of the pixels there showed a while the camera moved
the rest at 165 Hz ("ta tudo tremendo", 16/12). `big_credits_over_a_pan_stay_whole` now also counts
stuck scenery (within 8 px of a stroke, aligned by the camera, synthesis within 5 levels of a where
the camera would move it 15 or more) on a slow pan (49.9 s, g about 2.7 px) and a fast one (53.0 s,
g about 8 px).

- **Stillness per pixel of the sample is not enough.** Yielding a camera sample wherever its own
  pixel stood still between a and b left the fast pan at 37 pieces and 8.8% stuck: smooth scenery
  looks still, and a letter's compressed edge shimmers up to ~20 levels.
- **Yield only where the two samples disagree, and read the 2x2 footprint.** A sample yields to the
  other side when a at qa and b at qb differ by 16-32 levels (bilinear) and one of its four pixels
  stands still across a and b: fast pan 9 pieces, 0.29% stuck; slow pan 3 and 0.09%. Where the two
  agree the other picture is never read (`textureGather`, only when torn), which keeps the cost.
- **The gate must grow with the camera step, but half is enough.** A fixed 12 px gate missed a
  credit's tip on the fast pan; 12 px plus the full step cost 0.010 ms on the 1440p canvas (0.402,
  over the 0.40 ceiling); plus half the step gave the same pieces at 0.394-0.395.
- **A growing gate needs a separable max.** The per-pair band pass read (2r+1)^2 locks per texel, up
  to 841 at the 28 px cap; a workgroup tile with a row max then a column max reads a few per texel
  whatever the step.
- **The band pass has no stats buffer bound:** it reads the camera step from the push constants;
  calling `camera_step()` there tripped "Binding 8 never updated" under validation.
- **In the player (isolated Hyprland, 165 Hz, Orb 50.4-54.7 s, 10 pairs from encoder dumps):** stuck
  scenery 15.83% to 0.0%, error against frames outside the pair 21.47 to 12.77 (better in 10 of 10),
  presentation pacing unchanged (913 presents, none over 9 ms). Letter pieces rose from a median of
  1.5 to 17 px per pair (worst 238 to 215); the ones the camera does not explain, 0 to 7.5. They sit
  3-8 px from the letters, on the soft rim where the still stroke blends with the moving scenery, so
  neither side stands still there. Letting a torn sample within 3 px of a lock yield too made the
  offscreen fast pan worse (worst 9 to 11): a wider rim needs another test than stillness.

## A moving outline could borrow a nearby caption lock

In the .hack hand pan, the camera advances roughly 10.5 source pixels at 480p. A lock
near the fingertip in the previous pair was enough to pin a different piece of the drawing.
Compare the displacement plus both 1.5 px rims with the continuous width of the protected
band. Outside that width, require evidence at the same position and stronger contrast.
Round only the texture footprint. Rounding the decision itself made the lock flip twice
as the pan sped up.

Compressed fixed lines have a different failure. Alternating values on a narrow stroke
can lose the stationary mark on the first pair or during a redraw. Check the background
in both camera directions and require a run of three supported positions. Reuse the
pack pass's luminance storage after a barrier. The zone checks a varying line only with
three full marks and contrast across the line. The synthesis pass is unchanged.

## Matching source frames across replays

In both seasons of Kaiji, the asynchronous cadence scan switched deduplication on
after playback started. The anchor could move by 8 or 17 ms between passes.
Reject such passes, including cached ones. Replay with the verdict the player
saved in that build's isolated cache before freezing source times. Check both
endpoints of all three fractions and compare the two decoded sources byte for
byte. A wider time tolerance can pair different pictures.

For display decisions, use half-open source intervals at the precision of the
timing log. Moving both boundaries 1 ms earlier counted the last interpolation
of the previous pair as activity in a held pair. Hikaru at 1009.174343 s
reproduced this against the very same binary. When a blend rounds up to
`alpha_q12=4096`, its logged time matches the next source PTS. Assign that
sample to the ending pair and phase zero to the starting one.

## Regression scenes

Every Camera, CamFlow or Completa change runs all of these with `python3 scripts/camflow-regression.py check` (scenes in `scripts/camflow-scenes.toml`; engine dumps in the isolated Hyprland at 165 Hz, compared pair by pair with a copy of the installed build) before install. A new complaint adds its row here and its scene to the manifest.

| Episode | Time | What breaks there | Scene in the manifest |
|---|---|---|---|
| Orb S01E01 (1080p H.264, path in `motion_gpu.rs`) | 0:46.2-0:53.6 | Opening credits over a slow pan (46.25-49.8 s, ~2.7 px a frame, up to the cut at 49.8 s), the fast diagonal pan right after the cut (credits fading in from 50.63 s) and a fast one (53.0 s, ~8 px): letters flicker, or the scenery by them sticks at 24 Hz (16/12) | `orb_opening_slow_pan` (46.2-49.75 s) and `orb_opening_after_cut` (49.78-51.4 s), judged like the Codex's `credits_hold`; `orb_opening_credits` (50.34-53.55 s) |
| Orb S01E01 | 1:52 | Hand and face over a still wall: CamFlow takes the character for the camera and cuts hand and collar (17/12) | `orb_wall_hand` |
| Orb S01E01 | 23:32.4-25:02.0 | End credits rolling at (0, -6), card at 24:55.95: letters blink (18/12) | `orb_end_credits_entry`, `orb_end_credits_roll`, `orb_end_credits_card`; whole ending in `full` |
| .hack//SIGN EP1 (DVD) | 1:42-1:46 | The protection repeats frames (66 of 70 pairs): judder (18/12) | `hack_dunes` |
| .hack//SIGN EP1 | 2:03.290 | A nearby stationary mark pins the moving fingertip during a pan. All seven required pairs must run CamFlow in plain playback and all three dumped phases. | `hack_hand` and its `full_profiles` in the full suite |
| .hack//SIGN EP1 | 2:03.478 | Finger contours break (18/12; the build before had it too) | `hack_hand` |
| .hack//SIGN EP1 | 1007.5-1009.05 s | Dark strip across the top and broken digits, three pairs in a row (28/12, seen only while checking the `mend` repair, never installed). The share of misfitting cells sat inside the 0.30-0.38 ramp, so the whole picture was half held. Holding the whole picture is now all or nothing at 0.30. The digits near the top were then cut where the repair handed over to the network, 24 px from the edge: a slide under 32 px a pair now comes to rest at the edge instead. It widened the Sonny Boy pillar below, so it fades out by 36 px and needs repaired cells for three times the slide inside; the pillar has under 100 px of them (29/12) | `redrawn_hack` |
| .hack//SIGN EP1 | 1:25.75 | Noise band already in the DVD: control, not a defect | `hack_noise_band` |
| GNOSIA S01E01 | 677 s, 1136 s | Hair and face lines by false locks; error against the skipped frame (16/12) | `gnosia_677`, `gnosia_1136` |
| GNOSIA 920 s, Hikaru 1010 s and 1271 s, Hyouge Mono 55 s | - | Control, nothing may change. CamFlow runs on about half of Hikaru 1271's pairs since 18/12: once dumps mark CamFlow pairs, those are judged by the motion metrics | `gnosia_920`, `hikaru_1010`, `hikaru_1271`, `hyouge_held` |
| .hack//SIGN EP1 (2:03), Kurozuka EP1 (1:05, 720p), Orb S01E01 (0:50), GNOSIA S01E01 (677 s), Touch of Evil (1:50) | 123 s, 68.9 s, 50 s, 677 s, 110 s | Moving-object wobble from INT8 multi-`t` jitter in `block0..4`, cadence/pacing jitter, stale `half1_done` overwrite on `InstantHalf1` (`dee3eeaa`), and FP16 static-wall zero-flow rejection dropping the vertical pan on `gnosia_677` (`pan 0 -> 51/128` fixed by `strong_pan_static_wall`, 25/12) | `hack_hand`, `kuro_shards` (720p, `general3`), `orb_opening_credits`, `gnosia_677` (`scripts/camflow-scenes.toml`); `touch_evil_crane_112` (`scripts/camera-rife-scenes-extra.toml`, outside `camflow-scenes.toml` because `test_camflow_regression.py` asserts exact tier counts) |
| Mushoku Tensei S01E02 and S01E03, Hyouge Mono, .hack//SIGN EP1, Texhnolyze EP1 (all played with the desktop's own settings) | 1027.4 and 1032.9 s, 674.2 and 675.1 s, 73.2 and 75.9 s, 1008.2 s, 482.1 s | The drawing itself changes inside a pan (mouth, hand, cloak, panel): the network bends lines or ghosts the next drawing. The pan also jumped back once per source frame (27/12) | `redrawn_mushoku2`, `redrawn_mushoku3`, `redrawn_hyouge`, `redrawn_hack`, `redrawn_texh` |
| Chrome Shelled Regios EP1 (480p) | 874.3-878.5 s | A character drawn on twos is taken for a pan (27/12) | `twos_regios1` |
| Sonny Boy S01E01 (1080p) | 62.35 s | A pillar slides over a still floor: the strip it uncovers is in one picture only, so the `mend` repair took it for a redrawn part and bulged the pillar's edge. A misfit now counts as explained where the carried motion bends and the strip matches the other picture within the noise (28/12) | no player scene: the file left the library on 28/12. The two source pairs are in `/media/SSD/rpv-camflow-regression/pairs/sonny1-pillar/`; run them with `rife-pairs --batch batch.tsv` |
| Any 1080p anime once the 2x network gives up (a hiccup of the machine is enough) or on a card that starts on the 1x one | whole file | Camera stays at 24 fps for good and the video is uploaded again at every refresh: since `d5fd3cc8` the 1x network was declared to make its first picture whole, but only the 2x path recorded it, so nothing was ever held (28/12) | GPU test `the_first_1x_picture_is_made_whole_and_held`; in the player, a models folder without the 2x network: `pairs.csv` keeps growing |
| Any video whose width is not a multiple of 4 (.hack//SIGN EP1 DVD, 710x480) | whole file | With the picture quality off, and in every engine dump, the in-between picture came from the old `final` pass, which has neither the `mend` repair nor the split ramp: 595 of 595 dumped pictures were byte-identical before and after the repairs (28/12). `final_yuv` now pads its rows and serves every width; the old pass left the player | `rpv-nn-check rife-canvas-check` (`final_yuv` at 128, 126 and 125 wide); `hack_hand` |
| Any software-decoded video without a scan flag, 1080p at 165 Hz (Hyouge Mono, H.264 10-bit) | whole file | Skipped refreshes at every new source picture (29/12): the CPU comb metric read luma sample by sample on the presenting thread, 10 ms a picture against a 6 ms refresh. It scans whole rows now (1.2 ms, same score). Three alternated rounds: 145 and 122 late refreshes in the installed build (one more round disturbed) against 4, 4 and 3. Another program on the GPU or the CPU still makes both builds late: compare them alternated, never one alone. | `redrawn_hyouge` under `timing` |
| Any video opened, or resized, while other programs fill the card (Hyouge Mono S01E01, 1080p) | whole file | "graphics engine error" under Picture and Motion, and Camera and the network stay off after the memory is back (29/12). Not a drawing defect: see `placa-cheia-nao-voltava.md`. | none: a dump has nothing to compare; `a_full_card_*`, `what_a_full_card_refused_*` and `room_brings_back_*` tests, and `scripts/fake-full-vram.c` in the player |

## Replaced by unified `RIFE-Canvas` (`CameraRife`, 22/12/2026)

`CamFlow v1` and its 6 model files (`camflow-v1.json`, `cam_head.rpvnn`, `cam_block0..3.rpvnn`) were retired in `feat/camera-rife-unificado` (installed locally from `59d47c4f`, SHA-256 `d3287119678b59a8ab4a7b7b2e7bd3cf766acea9ec5bfc594aab32055a451c69`). `Mode::Camera` now runs the shipped MIT RIFE 4.26 weights in Rust + Vulkan directly on `SavedCanvas` (post-restoration) with a 4-DOF/6-DOF flow-space pan detector and an adaptive 165 Hz integer-stride ladder.

- **Critical regression caught and fixed (`59d47c4f`):** After unifying `Camera` and `Completa` on `SharedRife`, `Paired::pick()` set `pending_abandon = true`, and `main.rs` immediately invoked `paired_start_at()` -> `shared.rife.push()` without draining `pending_abandon`. The subsequent `paired_after_draw()` / `paired_submit()` then abandoned the brand-new push with `Invalid("the steps of an abandoned or reset push")`, permanently disabling `rife2x` for the file. Fix: drain `pending_abandon` via `Gpu::paired_drain_abandon()` at all 5 boundaries (`paired_event`, `paired_source`, `paired_after_draw`, `paired_start_at` before `push()`, and `paired_submit`), guarded by `paired_pending_abandon_drains_before_next_push`.
- **Verification on `59d47c4f` (plus unchanged detector/shader sweep on `0bd388bc`):**
  - Full 68/68 `--interp camera` suite: `tp=49/51 (96.08%)`, expected `fn=["kubo_push_in_128", "madness_grain_pan_903"]`, `fn_unexpected=[]`, `fp=0/12`, `runtime_errors=[]`, `0/68` scenes with `pace_late > 0`.
  - `Completa` (`Mode::All`): 4/4 pass (`val_710x480`, `val_1080p`, `timed_710x480`, `timed_1080p`), `val_errors=0`, `pace_late=0`, zero `"abandoned or reset push"` errors, `rife2x` stayed active throughout.
  - `camera-val` 2/2 (`gridman_hand_pan`, `taktop_ink_tilt`), `smoke` 5/5 (`orb_wall_hand pan=0/11`), `ref-dumps` 5/5 (`abandoned_err=0`), `warm-shader-cache.sh` exit `0` (13 video kinds, `XID_COUNT=0`).
- **Accepted trade-off from Wave 5.4 blind vote (18 pairs, `Gemini Carbon (High)`):** `candidate` had `0` losses vs RIFE 4.26 reference (`orb_opening_credits` won on both gates by eliminating blocky halos) and `0` `severe` defects anywhere. On `orb_ending_part1` (white credits scrolling over solid black), 3x zoom showed moderate optical-flow softening on 1-px kanji strokes (`浦`/`郁`) compared to the retired rigid-shift baseline. Parked as an accepted trade-off rather than adding a heuristic patch.
