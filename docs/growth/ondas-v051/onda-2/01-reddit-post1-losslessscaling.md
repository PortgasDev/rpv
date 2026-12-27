# Onda 2 (01): Post #1 pós-Reset no Reddit (`r/losslessscaling`, `17/01/2027`)

Janela: `17/01/2027` · Prioridade: `P0` · **Sujeito a OK explícito do Pedro para repetir sub 27 dias depois.**

- **Fallback travado:** se Pedro mantiver a trava de não repetir sub já usado, publicar direto `onda-2/02-reddit-post2-graphicsprogramming.md` em `17/01/2027` e deixar `24/01/2027` só com comentários.
- **Portão obrigatório:** 6/6 critérios do Reset (`onda-1/03-reset-reddit-d10-d21-posts.md`) verdes em `16/01/2027`, `Post Guidance` limpo e zero URL compartilhada fora do Reddit nos primeiros `60 min`.
- **Mídia:** vídeo nativo mudo `1080p30` `< 10 MB` (`v.redd.it`) mostrando *Tears of Steel* (`1920x800` SDR `CC BY 3.0`) + pan 12 fps anime (`RIFE-Canvas`).
- **Acompanhamento:** Pedro on-line `6 h`, checar em aba anônima aos `5` e `30 min` (nunca apagar para repostar; se cair em `automod_filtered`/`reddit`, Modmail curto de `<= 4` linhas) e registrar linha em `calibracao-rpv.csv`.

## Post (`format=video`, flair `Comparison / Benchmark`, `r/losslessscaling`)

```text
# rpv v1.0.0 local video player fixes camera-pan wobble across live-action and anime

Follow-up after last month's thread here. This silent 1080p30 capture is from v1.0.0 of rpv, a free GPL-3.0 local video player for Windows and Linux (41 video and audio formats, zero FFmpeg) running on Vulkan 1.3.

Whole-frame RIFE smears 12 fps hand-drawn frames and on-screen text. Camera mode runs RIFE 4.26 only on detected camera pans (RIFE-Canvas), and v1.0.0 fixes the object wobble that still showed up on v0.5.0. The clip puts a 1080p SDR scene from Tears of Steel (CC BY 3.0, Blender Foundation) next to a 12 fps anime pan and a 480p compression cleanup pass that keeps source grain.

Full GPU numbers, limitations, AI disclosure, and the release link are in the first comment.
```

## 1º Comentário blindado (`>= 25` palavras antes do link, contra queda de `-37.4%`)

```text
Setup and numbers for v1.0.0: I ran every benchmark on Linux Wayland with an RTX 3080 Ti. RIFE-Canvas (Camera mode on RIFE 4.26) takes 1.6 to 2.1 ms per frame when warm and 5.28 ms on the first frame after a 2 s idle pause, recovering to 2.13 ms in about 331 ms (66 frames). The 2x restoration pass runs at 0.63 ms on 480p, 1.26 ms on 720p, and 4.3 ms on 1080p. The player opens 41 local video and audio extensions (movies, series, anime, music) with native Rust demuxers and Vulkan 1.3.

The main limitation right now is that every timing above comes from one NVIDIA RTX 3080 Ti, and I have not tested AMD or Intel GPUs yet (hardware reports in Discussion #42 help a lot). There is no macOS build. The Windows GitHub installer is unsigned so SmartScreen warns on first launch, though Ed25519 checksums are included in every release and Scoop works out of the box (an MSIX Store package is planned). The live-action footage is from Tears of Steel (Blender Foundation | mango.blender.org, CC BY 3.0, 1920x800 SDR).

On authorship and model weights, I used Claude Code to co-author 1,191 of 1,940 commits (61.4%) across Rust code, WGSL shaders, and tests under my direction and visual review. The shipped 2x anime restoration weights were fine-tuned offline on synthetic targets from AnimeJaNai SD Compact (CC BY-NC-SA 4.0) and Real-ESRGAN animevideov3 (BSD-3), while runtime code and shaders are GPL-3.0-or-later and RIFE 4.26 is MIT.

Release and source: https://github.com/pedronalis/rpv/releases/latest
```
