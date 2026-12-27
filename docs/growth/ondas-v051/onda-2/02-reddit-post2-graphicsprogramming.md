# Onda 2 (02): Post #2 (`r/GraphicsProgramming`, `24/01/2027`) e Respostas Modelo

Janela: `24/01/2027` (`>= 7 dias` após o Post #1; ou `17/01/2027` se for o fallback) · Prioridade: `P0`.

- **Portão:** Post #1 vivo sem remoção; disclosure obrigatório de IA pela Regra 5 do subreddit (`1,193 / 2,009`, `59.4%`); self-post técnico em texto (sem formato showcase).
- **Acompanhamento:** aba anônima aos `5` e `30 min`, `<= 2` trocas em comentários hostis, começar tréplicas por `I/We` (nunca `you/your`) e registrar linha em `calibracao-rpv.csv`.

## Post (`format=self`, `ai_policy=disclosure_required`, `r/GraphicsProgramming`)

```text
# Why warm-only GPU benchmarks hid a 5.3 ms Vulkan frame-pacing stall

While profiling a local Vulkan 1.3 video player written in Rust (zero FFmpeg, 41 video and audio formats), our warm frame-time numbers looked safe for 165 Hz playback. RIFE-Canvas (a camera-pan interpolation stage built on RIFE 4.26 FP16 cooperative-matrix compute shaders) averaged 2.13 ms per frame on an RTX 3080 Ti under Linux Wayland, well inside a 6.06 ms refresh budget.

In real playback, though, the first second after a static scene or seek kept dropping frames. Pausing the compute queue for just 2 seconds let the GPU drop into a low-power P-state. On the next camera pan, the exact same dispatch jumped from 2.13 ms to 5.28 ms, roughly 2.5x slower, and stayed elevated for about 331 ms (66 frames) before clocks climbed back and tail median settled at 2.13 ms again.

Warm microbenchmarks missed this completely because steady-state loops keep clocks pinned high. Our first fix tried gating solely on a single warm pass time, which failed right at pan onset whenever the card woke from idle.

What worked in the end was adding a time-bounded cold-GPU recovery test (2 s idle wait followed by a 750 ms minimum ramp check in our validation harness) and separating static-scene hold from pan onset so we budget against the 0.3 to 0.45 s clock ramp instead of warm averages. Moving RIFE blocks 0 to 4 onto FP16 cooperative matrices also gave enough headroom that even the cold spike stayed under our 9 ms frame drop threshold on 1440p at 165 Hz.

The main limitation is that every measurement above comes from one NVIDIA RTX 3080 Ti on Linux Wayland. I have not measured how RADV on AMD or ANV on Intel ramp clocks after a 2 s compute pause, and I am curious whether Mesa drivers show a sharper or shorter P-state tail on bursty compute queues.

For Rule 5 AI disclosure, I wrote this post myself, and I used Claude Code for 1,193 of 2,009 commits (59.4%) in the player repository across Rust code, WGSL shaders, and tests under my direction, Khronos validation checks, and isolated Wayland pacing captures. The shipped 2x restoration weights also used offline synthetic targets from AnimeJaNai SD Compact (CC BY-NC-SA 4.0) and Real-ESRGAN animevideov3 (BSD-3), while runtime code and shaders are GPL-3.0-or-later and RIFE 4.26 is MIT.

Write-up and harness code (GPL-3.0-or-later): https://github.com/pedronalis/rpv/releases/latest
```

---

## Banco de respostas modelo (uso sob demanda, `I/We`, `<= 2` trocas)

### 04a. Tréplica `"AI slop"` / `"vibe-coded"`

Parent exemplo: `Looks like vibe-coded AI slop to me. Who actually wrote the Vulkan code here?`

```text
It is actually 59.4% (1,193 of 2,009 commits) with Claude Code co-authorship across Rust modules, WGSL shaders, and tests, and I keep the whole history public on purpose.

I do not ship unverified agent output. Every build goes through Khronos Vulkan validation with zero errors, 777 unit tests, an isolated Wayland 165 Hz timing harness, and two-gate visual comparisons at 1440p where I reject regressions myself. Known limitation: I have only measured NVIDIA RTX 3080 Ti on Linux so far, so AMD and Intel hardware tests are still missing.
```

### 04b. Tréplica `"why not mpv + Anime4K / Lossless Scaling?"`

Parent exemplo: `Why use this instead of mpv with Anime4K shaders or just Lossless Scaling?`

```text
If your current setup does what you need, keep it. mpv is still the better choice on macOS, for Lua scripting, or for network streams, and Lossless Scaling covers games and full-screen capture across Windows apps.

I built rpv for a narrower local-file use case across movies, series, anime, and music (41 extensions) with zero shader config. Unlike whole-frame interpolation, Camera mode applies RIFE 4.26 only to detected camera pans and draws ASS subtitles after interpolation so text stays crisp, while the restoration pass removes compression blocks without stripping film grain. Known limitation: it requires a Vulkan 1.3 GPU, has no macOS build, and has only been benchmarked on an RTX 3080 Ti so far.
```
