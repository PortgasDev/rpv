# Onda 0B (03): Checklist e Notas da Release `v1.0.0`

Janela: `27/12/2026` a `03/01/2027` · Prioridade: `P0` · Portão único que libera Onda 1, MSIX, Winget, YouTube 16:9, outreach e HN.

> Nada acima pode ser publicado (`git push`, PR, GitHub Release ou Scoop) sem aprovação explícita (`"publica agora"`) do Pedro.

## Checklist local antes do tag `v1.0.0`

- [ ] Merge limpo de `fix/camera-rife-wobble` + `feat/onda0-internacional` (sem `packaging/linux/flatpak/io.github.pedronalis.rpv.yml`, removido para manter Flathub 100% manual).
- [ ] `rpv --help`, `-h`, `--version`, `-V` retornando `exit 0` antes da inicialização Vulkan (`crates/rpv/src/main.rs`).
- [ ] `MessageBoxW` no Windows quando faltar Vulkan 1.3 (política Microsoft Store `10.4.1`).
- [ ] Licença `CC BY-NC-SA 4.0` (AnimeJaNai SD Compact) + `BSD-3` (Real-ESRGAN) + `MIT` (RIFE 4.26) unificada nos 4 READMEs, `site/` e notas de release.
- [ ] `site/` livre de posicionamento anime-only, `vs-motion-camera` atualizado com guias tracejadas, `og-preview.png` geral, slider `2.4x`, fix CTA mobile, bloco *"When NOT to use rpv"*, guia Kodi `"{1}" --fullscreen`, TL;DR GEO nas 5 `/vs/` e `psnr-and-gpu-clocks.html` corrigido.
- [ ] `python3 scripts/check-release-metadata.py` exit `0`.
- [ ] `python3 scripts/release-bump.py 1.0.0 --date 2026-12-31` aplicado antes do build final (atualiza `Cargo.toml`, `site/` JSON-LD e `sitemap.xml` em conjunto).
- [ ] Assets anexados na release: `rpv-setup.exe`, `rpv-inno.exe`, `rpv-windows-x86_64.zip`, `rpv-x86_64.AppImage`, `rpv-x86_64.AppImage.zsync`, `SHA256SUMS.txt` e `SHA256SUMS.txt.sig` (Ed25519 `73c371e2…16e0`).
- [ ] `openssl pkeyutl -verify` verde sobre `SHA256SUMS.txt.sig`.
- [ ] `smoke-appimage.py` verde e teste real de auto-update `v0.5.0 -> v1.0.0` sem reinstalação manual (`update.rs`).
- [ ] Atualizar Scoop bucket para `1.0.0` com o SHA-256 exato do ZIP.

## Rascunho de notas de release (`v1.0.0`, EN, pronto para colar)

```markdown
rpv v1.0.0 is a free, GPL-3.0-or-later local video player for movies, series, anime, and music across 43 file extensions (17 video, 24 audio), built in Rust and Vulkan 1.3 with zero FFmpeg.

## What changed in v1.0.0
- Fixed object wobble in Camera mode (RIFE-Canvas on RIFE 4.26 FP16 cooperative matrices).
- Added `-h`, `--help`, `-V`, and `--version`, exiting 0 before Vulkan initialization so package managers and scripts can probe the binary without a GPU driver.
- Added a Windows startup dialog (`MessageBoxW`) when Vulkan 1.3 is unavailable instead of exiting silently.
- Unified license and teacher notes across all four READMEs, the site, and release docs.
- Updated the site comparison pages, Kodi local-file guide (`playercorefactory.xml`), mobile download CTA, and general-player preview assets.

## Benchmarks (Linux Wayland, RTX 3080 Ti, 1440p at 165 Hz)
- RIFE-Canvas Camera mode: 1.63 to 2.13 ms warm, 5.28 ms on the first frame after a 2 s idle pause, recovering to 2.13 ms in 330.5 ms (66 frames), zero frames over 9 ms.
- Redrawn 2x neural pass (INT8 cooperative matrices): 0.63 ms at 480p, 1.26 ms at 720p, and 4.30 ms at 1080p.
- Restored non-neural shader path: 1.77 ms warm, 9.23 ms right after a 2 s idle pause.

## Limits and provenance
- Every timing above comes from one NVIDIA RTX 3080 Ti on Linux Wayland. AMD and Intel GPU reports are still needed in Discussion #42.
- No macOS build and no network streaming yet (local files only).
- The standalone Windows installer is unsigned, so SmartScreen warns on first launch. Verify checksums with Ed25519 (`SHA256SUMS.txt` and `SHA256SUMS.txt.sig`) or install via Scoop.
- Code and WGSL shaders are GPL-3.0-or-later. Bundled RIFE 4.26 weights are MIT. The shipped 2x anime restoration weights were tuned offline against AnimeJaNai SD Compact (CC BY-NC-SA 4.0) and Real-ESRGAN animevideov3 (BSD-3) targets.
- Claude Code co-authored 1,191 of 1,940 commits (61.4%) on origin/main under human direction, Khronos Vulkan validation, isolated Wayland 165 Hz pacing captures, and side-by-side visual review.

## Verify downloads
```bash
sha256sum -c SHA256SUMS.txt
openssl pkeyutl -verify -pubin -inkey rpv-release.pub -rawin -in SHA256SUMS.txt -sigfile SHA256SUMS.txt.sig
```

Demo footage used in docs and video comparisons: Tears of Steel (1920x800 SDR H.264), Blender Foundation | mango.blender.org, CC BY 3.0.
```
