# Onda 1 (07): Ensaio HN (`psnr-and-gpu-clocks.html`), 4 Portões e Brief

Piso mínimo: `>= 12 a 14/01/2027` (por condição, não por data cega) · Prioridade: `P0`.

## Os 4 portões obrigatórios antes de submeter (todos verdes)

- [ ] `v1.0.0` publicada no GitHub (`releases/latest` com fix de tremulação, `--version` e `MessageBoxW`).
- [ ] Windows 11 validado por usuário real na Discussion `#42` (`OS + GPU + driver` + print `I`).
- [ ] MS Store MSIX aprovada **OU** Plano B (Scoop + Winget `#497153` + Ed25519) confirmado.
- [ ] Conta HN fora do status verde após o aquecimento (`onda-0b/04-hn-warmup-d0-d9.md`).

## Regras anti-flag do HN

- **Reescrever o texto final do post/abertura 100% à mão pelo Pedro** antes de publicar o link.
- **Não** usar `Show HN:` (é ensaio técnico sobre medição real, não anúncio de produto).
- **Não** usar a palavra `"vibecoded"`.
- **Não** compartilhar a URL `news.ycombinator.com/item?id=...` em redes sociais, Discord ou WhatsApp durante a subida (detector de *voting ring*).
- Reservar `4 a 6 h` livres para responder dúvidas técnicas com transparência (`1,193 / 2,009` commits `59.4%` com Claude Code, se perguntado).

## Metadados da submissão

- **URL:** `https://pedronalis.github.io/rpv/blog/psnr-and-gpu-clocks.html`
- **Título sugerido:** `Why PSNR lied on GPU video restoration, and cold-clock bugs at 165 Hz`

## Abertura base validada (referência para reescrita manual do Pedro)

```text
I started building rpv, a GPL-3.0 local video player in Rust and Vulkan 1.3 with zero FFmpeg for movies, series, and anime, because watching compressed 480p and 720p files on a 1440p 165 Hz Wayland monitor forced an ugly trade. Standard scalers enlarge MPEG macroblocks and banding, while most real-time upscalers scrub native film grain along with the noise. On anime, my 2x restoration checkpoint (R2T2) passed automated PSNR checks and looked sharper in 3x zoomed line crops, yet watching full episodes exposed an obvious flaw: painted backgrounds had turned into smooth oil paint at normal viewing distance.

Measuring real playback inside an isolated Wayland compositor caught timing bugs that warm GPU microbenchmarks missed too. On an RTX 3080 Ti at 1080p, the full neural pass ran in 7.25 ms when warm (in the Dec 12 build, before INT8 cooperative matrices cut the 1080p 2x stage to 4.30 ms), but jumped to 28.59 ms right after an idle pause while the card ramped out of low-power clocks (and the shader-only Restored path went from 1.77 ms to 9.23 ms after two seconds idle). Another bug hid for days because a batched vkGetQueryPoolResults call read unwritten timer slots without VK_QUERY_RESULT_WAIT_BIT, causing VK_NOT_READY to abort pacing telemetry silently every frame.
```

## Checagem de fatos no post do blog

- [x] `site/blog/psnr-and-gpu-clocks.html` sem título/lead anime-only.
- [x] L133 atualizada de `CamFlow v1` no presente para `RIFE-Canvas`.
- [x] Seção 3 explicita `7.25 ms` (build de 12/12 pré-INT8) vs `4.30 ms` atual (INT8) + `RIFE-Canvas` (`1.63–2.13 ms` quente / `5.28 ms` frio / `330.5 ms` em 66 quadros / `0 > 9 ms`).
- [x] Box final atualizado com `1,193/2,009 (59.4%)` e créditos `CC BY-NC-SA 4.0` / `BSD-3`.
