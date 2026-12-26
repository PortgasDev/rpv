# Onda 1 (04): Kit YouTube EN 16:9 (`60 a 75 s`, `60 fps`, zero TTS)

Janela: `04/01/2027` a `07/01/2027` · Prioridade: `P0` · Canal: `@pedronalis`.

> Zero upload sem aprovação explícita (`"publica agora"`) do Pedro. Sem Shorts/TikTok em janeiro (`C1`).

## Estado da mídia local (atualizado em `25/12/2026`)

- Clipes limpos prontos em `.preview/ondas-v051-revisadas/media/`:
  - `tears-of-steel-1920x800-sdr-25s.mp4` (`1920x800`, SDR `yuv420p`, 24 fps, `CC BY 3.0`, início verificado sem artefato verde Theora).
  - `clip-a-motion-1080p60-16x9-clean.mp4` (`1920x1080`, 60 fps, `7.9 s`, abertura escura removida, começa direto no pan diagonal).
  - `clip-a-motion-1080p30-slowmo-reddit-clean.mp4` (`1920x1080`, 30 fps, `< 10 MB`, abertura escura removida).
  - `clip-b-restore-1080p60-16x9.mp4` e `clip-b-restore-1080p30-reddit.mp4` (cópias reais horizontais).
- Captura nativa `rpv` (`capture-v051-media.sh`): consultar `.preview/ondas-v051-revisadas/media/CAPTURE-STATUS.md` para o status real do último run via `phase3-screen-guard.py` (nunca simular `rpv` com filtro FFmpeg).

## Opções de título (factual, sem hype, zero anime-only)

1. `rpv v0.5.1: local Vulkan video player (live-action grain + pan-only 60 fps)` (recomendado)
2. `Cleaning compressed video without losing grain, and pan-only RIFE-Canvas (Vulkan)`

## Storyboard (0:00 a 1:15, zero TTS, texto em tela `<= 6` palavras)

| Janela | Fonte visual | Texto em tela (`<= 6` palavras) | O que prova |
| :--- | :--- | :--- | :--- |
| `0:00-0:03` | Wipe vertical ativo com zoom 3x em *Tears of Steel* (`1920x800` SDR `CC BY 3.0`): `Original` vs `rpv Restored` (sem fade preto). | `Clean blocks, keep the grain` | Abertura como player geral antes do anime; limpa compressão sem aspecto plástico. |
| `0:03-0:15` | Full-frame + crop 2.5x em pan live-action de *Tears of Steel* (`24 fps` vs `rpv Camera` `60 fps` em `0.36x` slow-mo com guia X tracejada). | `24 fps pan vs 60 fps Camera` | `RIFE-Canvas` suaviza pans em vídeo real sem tremer (`41` formatos `PLAYABLE`). |
| `0:15-0:32` | `clip-b` horizontal: anime 480p/720p `Original` vs `rpv Redrawn 2x` (`0.63 ms` 480p, `1.26 ms` 720p quente RTX 3080 Ti). | `480p DVD 2x redraw, grain kept` | Antes/depois forte em baixa resolução com grão preservado (`image-denoise=off`). |
| `0:32-0:50` | `clip-a` limpo (sem rosto parado escuro; direto no pan `8.0 px/frame` com guia tracejada): `Original` vs `Full RIFE 4.26` vs `rpv Camera`. | `RIFE on pans only, crisp 12 fps art` | RIFE no quadro inteiro borra desenho 12 fps; `RIFE-Canvas` atua só no pan (`1.6-2.1 ms` quente / `5.3 ms` frio). |
| `0:50-1:03` | Captura real `rpv` com legenda ASS sobre pan rápido (`2.5x` zoom no glifo) + diagrama simples `Decode -> Restore/RIFE-Canvas -> GPU ASS Overlay`. | `Subtitles drawn after frame gen` | Mostra arquitetura nativa (`gpu_subtitle.rs`) sem simular software de terceiro. |
| `1:03-1:15` | Painel `I` real (`Decoding`, `Restoration`, `Interpolation`, `Display 165 Hz`) + card final com limites e link. | `GPL-3.0, Win & Linux, zero FFmpeg` | Software real, telemetria visível, requisito Vulkan 1.3 e aviso NVIDIA-only. |

## Descrição do vídeo (EN, pronta para colar)

```text
rpv v0.5.1 is a free, GPL-3.0-or-later local video player for movies, series, anime, and music (41 file extensions: 17 video, 24 audio), built in Rust and Vulkan 1.3 with zero FFmpeg.

Download (Windows & Linux, Ed25519 SHA256SUMS.txt): https://github.com/pedronalis/rpv/releases/latest
Interactive 1440p slider: https://pedronalis.github.io/rpv/
Kodi local-file guide: https://pedronalis.github.io/rpv/guide/kodi-external-player.html
Compare vs Lossless Scaling, SVP, madVR, and Anime4K: https://pedronalis.github.io/rpv/vs/lossless-scaling.html

Benchmarks (Linux Wayland, RTX 3080 Ti, 1440p 165 Hz):
- RIFE-Canvas Camera mode: 1.63 to 2.13 ms warm, 5.28 ms after a 2 s idle pause (recovers in 330.5 ms / 66 frames).
- Redrawn 2x (INT8): 0.63 ms at 480p, 1.26 ms at 720p, 4.30 ms at 1080p.
- Restored non-neural shaders: 1.77 ms warm, 9.23 ms after a 2 s idle pause.

Limits: tested only on one NVIDIA RTX 3080 Ti (Linux Wayland). AMD and Intel GPU reports welcome in Discussions #42. No macOS build. Standalone Windows setup is unsigned (SmartScreen warns; Scoop is available).

Live-action footage: Tears of Steel (1920x800 SDR H.264), Blender Foundation | mango.blender.org, CC BY 3.0.
```

## Comentário fixado (EN, pronto para colar)

```text
rpv v0.5.1 (GPL-3.0-or-later, Rust + Vulkan 1.3, zero FFmpeg) plays local movies, series, anime, and music across 41 file extensions.

Download (Windows & Linux, Ed25519 verified SHA256SUMS.txt): https://github.com/pedronalis/rpv/releases/latest
Interactive 1440p slider: https://pedronalis.github.io/rpv/
Compare vs Lossless Scaling, SVP, madVR, and Anime4K: https://pedronalis.github.io/rpv/vs/lossless-scaling.html

Measured on RTX 3080 Ti (Linux Wayland) at 0.63 ms (480p), 1.26 ms (720p), and 4.30 ms (1080p) for Redrawn 2x, plus 1.6 to 2.1 ms warm (5.3 ms cold after 2 s idle) for RIFE-Canvas Camera mode. AMD and Intel GPU testers are welcome in Discussions #42.

Current limits on Windows and Linux. The Windows standalone installer is currently unsigned (SmartScreen warns unless installed via Microsoft Store MSIX once live), there is no macOS build, and neural 2x redraw targets anime while shader cleanup runs on all video. The 2x anime model was tuned offline against AnimeJaNai SD Compact (CC BY-NC-SA 4.0) and Real-ESRGAN animevideov3 (BSD-3) targets, bundled RIFE 4.26 weights are MIT, and 1,191 of 1,940 commits on origin/main include Claude co-authorship under human architectural direction and visual/Vulkan validation gates.

Footage comes from Tears of Steel (1920x800 SDR H.264) by Blender Foundation (CC BY 3.0, mango.blender.org).
```
