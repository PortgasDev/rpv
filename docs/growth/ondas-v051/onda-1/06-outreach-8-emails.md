# Onda 1 (06): Outreach Cirúrgico (Teto de `8` E-mails)

Janela: `06/01/2027` a `10/01/2027` · Prioridade: `P0` · **Só enviar após `v0.5.1` pública e Windows 11 validado na Discussion `#42`.**

Regras:
- Máximo `1` follow-up nos 5 criadores de `24/12` (`<= 70` palavras cada no corpo).
- `3` pitches novos na tribo comprovada de frame-gen (`<= 90` palavras cada no corpo).
- Zero envio adicional se não houver resposta em 21 dias (`0/8` dispara encerramento de cold outreach).
- Todos os links apontam para `/releases/latest` e `https://pedronalis.github.io/rpv/`.

---

## Parte A. 5 Follow-ups curtos (`<= 70` palavras no corpo)

### 1. Deck Wizard (follow-up do e-mail de `24/12/2026`)
**Subject:** `Re: rpv v0.5.1 (camera-pan wobble fixed)`

```text
Hi Deck Wizard,

Quick update to my note from Dec 24. rpv v0.5.1 is now out, fixing the Camera-mode pan wobble and adding Windows startup checks for Vulkan 1.3.

It is a free GPL-3.0 local player (41 video and audio formats, Rust + Vulkan, zero FFmpeg), still measured only on RTX 3080 Ti. No rush if it is not a fit.

Latest: https://github.com/pedronalis/rpv/releases/latest
Pedro
```

### 2. bycloud (follow-up do e-mail de `24/12/2026`)
**Subject:** `Re: rpv v0.5.1 (fixed Camera pan wobble)`

```text
Hi bycloud,

Short follow-up on my Dec 24 email. I just shipped rpv v0.5.1 with the Camera-mode object wobble fixed (RIFE-Canvas on RIFE 4.26 FP16) and a clean CLI `--version` check.

It runs locally on Windows and Linux (GPL-3.0, zero FFmpeg), with warm and cold GPU numbers published openly. Feel free to ignore if covered already.

Latest: https://github.com/pedronalis/rpv/releases/latest
Pedro
```

### 3. DistroTube (follow-up do e-mail de `24/12/2026`)
**Subject:** `Re: rpv v0.5.1 (Linux AppImage + Kodi local guide)`

```text
Hi Derek,

One quick update to my Dec 24 note. rpv v0.5.1 is live with the pan-wobble fix, `--help`/`--version` exiting 0 before Vulkan, and a local-file Kodi `playercorefactory.xml` guide.

GPL-3.0-or-later Rust + Vulkan 1.3 player with zero FFmpeg (AppImage + Ed25519 checksums). No need to reply if it is not on your radar.

Latest: https://github.com/pedronalis/rpv/releases/latest
Pedro
```

### 4. TechHut (follow-up do e-mail de `24/12/2026`)
**Subject:** `Re: rpv v0.5.1 (pan fix + 1440p slider)`

```text
Hi Brandon,

Following up once on my Dec 24 note. rpv v0.5.1 is out now, fixing Camera-mode wobble on pans and adding proper `--version` output plus a missing-Vulkan dialog on Windows.

It plays 41 local formats on Linux and Windows (GPL-3.0, zero FFmpeg). Happy to share a short test clip if you ever cover it.

Latest: https://github.com/pedronalis/rpv/releases/latest
Pedro
```

### 5. Graphics Programming Weekly (follow-up do e-mail de `24/12/2026`)
**Subject:** `Re: rpv v0.5.1 write-up (cold-GPU Vulkan clock ramps)`

```text
Hi Jendrik,

One quick update to my Dec 24 submission. The v0.5.1 write-up is updated with the RIFE-Canvas wobble fix, INT8 1080p numbers (4.30 ms), and the 2 s idle cold-GPU tail (2.13 to 5.28 ms, 330.5 ms recovery).

Sharing the link once in case it fits a future issue.

Write-up: https://pedronalis.github.io/rpv/blog/psnr-and-gpu-clocks.html
Pedro
```

---

## Parte B. 3 Pitches novos na tribo frame-gen (`<= 90` palavras no corpo)

### 6. Ancient Gameplays (ângulo AMD, validado em `r4-pilotos/06b`)
**Subject:** `Free GPL-3.0 Vulkan video player (pan-only frame gen, needs AMD test)`

```text
Hi Ancient Gameplays,

I built rpv, a free GPL-3.0 Windows and Linux video player in Rust and Vulkan 1.3 (zero FFmpeg) for local movies, series, and anime.

Unlike window capture, Camera mode applies RIFE 4.26 only to camera pans (1.6 to 2.1 ms warm at 1080p on RTX 3080 Ti) while leaving 12 fps art and subtitles untouched, and shaders clean blocks without wiping grain.

Everything is measured on NVIDIA so far, so I would value real AMD testing.

Builds: https://github.com/pedronalis/rpv/releases/latest
1440p slider: https://pedronalis.github.io/rpv/

Pedro
```

### 7. Daniel Owen (ângulo performance GPU / frame-gen vs qualidade real)
**Subject:** `Open-source Vulkan video player with pan-only RIFE-Canvas`

```text
Hi Daniel,

I built rpv, a free GPL-3.0 Windows and Linux video player in Rust and Vulkan 1.3 (zero FFmpeg) for 41 local movie, series, and anime formats.

Camera mode runs RIFE 4.26 only on camera pans (1.6 to 2.1 ms warm, 5.28 ms cold after 2 s idle on RTX 3080 Ti), draws ASS subtitles after interpolation, and keeps native film grain during restoration.

I only have NVIDIA measurements so far, so a quick AMD or Intel check would mean a lot.

Builds: https://github.com/pedronalis/rpv/releases/latest
Slider: https://pedronalis.github.io/rpv/

Pedro
```

### 8. The Phawx (ângulo frame pacing Vulkan / handheld Linux e Windows)
**Subject:** `Vulkan 1.3 pan-only frame gen for local video (Linux/Win)`

```text
Hi The Phawx,

I built rpv, a free GPL-3.0 video player in Rust and Vulkan 1.3 (zero FFmpeg) for local movies, series, and anime on Linux and Windows.

Instead of whole-frame interpolation, Camera mode gates RIFE 4.26 to camera pans only (1.6 to 2.1 ms warm, 5.28 ms cold spike after 2 s idle on RTX 3080 Ti) and keeps subtitles crisp after frame gen.

All timing is NVIDIA Linux Wayland so far, and I would love AMD RADV or handheld frame-pacing feedback.

Builds: https://github.com/pedronalis/rpv/releases/latest
Slider: https://pedronalis.github.io/rpv/

Pedro
```
