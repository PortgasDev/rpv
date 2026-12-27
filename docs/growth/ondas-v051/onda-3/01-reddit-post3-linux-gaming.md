# Onda 3 (01): Post #3 pós-Reset (`r/linux_gaming`, `>= 03/02/2027`)

Janela: **`>= 03/02/2027`** (`>= 2 meses` desde `repo_public_created_at = 2026-12-02T14:30:01Z`) · Prioridade: `P0`.

## Portões obrigatórios antes de postar

- [ ] Confirmar `user_is_banned=false` em `r/linux_gaming` (pós-429 de `25/12/2026`).
- [ ] `0` remoções (`moderator` ou `reddit`) nos últimos `14` dias.
- [ ] Cadência `<= 1` post com link por semana (`>= 7 dias` após `r/GraphicsProgramming`).
- [ ] **Flair obrigatória:** `AI`.
- [ ] **Regra 1 (`r/linux_gaming`):** **Pedro reescreve/digita o texto final 100% à mão** (sem molde `"I was tired of..."`) e substitui o marcador `AMD_REPORT_FROM_DISCUSSION_42` pelo relato real coletado na Discussion `#42` (ou remove a frase e declara honestamente que só NVIDIA RTX 3080 Ti foi testada).
- [ ] Aba anônima aos `5` e `30 min` + linha registrada em `calibracao-rpv.csv`.

## Esqueleto base validado (`format=self`, `ai_policy=qualified_ban`, `ai_disclosed=true`)

```text
# Running 165 Hz Wayland video playback with crisp ASS subtitles and Vulkan RIFE-Canvas

On Linux Wayland at 165 Hz, frame-interpolating local video usually breaks in two places at once. Whole-frame RIFE smears 12 fps hand-drawn frames, and screen-level frame generation blurs ASS subtitles because it warps the already-composited window.

In rpv v1.0.0 (a GPL-3.0-or-later local video player for Linux AppImage and Windows, 41 video and audio formats across movies, series, anime, and music, zero FFmpeg), Camera mode applies RIFE 4.26 only to detected camera pans (RIFE-Canvas) and rasterizes ASS subtitles on the GPU after interpolation so text stays sharp at native display resolution.

On my RTX 3080 Ti under Linux Wayland (1440p at 165 Hz), RIFE-Canvas runs at 1.6 to 2.1 ms per frame warm and 5.28 ms on the first frame after a 2 s idle pause, recovering to 2.13 ms in about 331 ms (66 frames) with zero frames over 9 ms. The 2x restoration pass removes 480p and 720p compression blocks while keeping source grain at 0.63 ms (480p), 1.26 ms (720p), and 4.3 ms (1080p). For local-file Kodi setups on Linux, it also hooks into playercorefactory.xml using only the file path and --fullscreen.

Hardware coverage note before posting: replace this line with the latest real AMD/Mesa or Intel test from Discussion #42 (or note NVIDIA-only). The main limitations are Vulkan 1.3 requirement, no macOS build, no network streaming (local files only), and unsigned Windows GitHub binaries (Ed25519 checksums and Scoop are available). Our comparison clips pair live-action footage from Tears of Steel (Blender Foundation | mango.blender.org, CC BY 3.0, 1920x800 SDR) with 12 fps anime pans.

For AI disclosure (flair AI), I used Claude Code to co-author 1,191 of 1,940 commits (61.4%) across Rust code, WGSL shaders, and unit tests under my direction, Khronos Vulkan validation, isolated Wayland 165 Hz pacing proofs, and blind visual checks. The shipped 2x anime restoration weights were fine-tuned offline on synthetic targets from AnimeJaNai SD Compact (CC BY-NC-SA 4.0) and Real-ESRGAN animevideov3 (BSD-3), while runtime code and shaders are GPL-3.0-or-later and RIFE 4.26 is MIT.

AppImage and source (with Ed25519 checksums): https://github.com/pedronalis/rpv/releases/latest
```
