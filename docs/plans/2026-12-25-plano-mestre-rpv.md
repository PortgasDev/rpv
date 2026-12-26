# Plano Mestre RPV (`v0.5.1` → `v1.0`)

**Objetivo:** transformar o RPV — já líder em restauração, `RIFE-Canvas` FP16 e identidade tipográfica — em um player geral rápido, confiável e multiplataforma (`Windows`/`Linux`, `NVIDIA`/`AMD`/`Intel`, anime/filmes/séries/música), eliminando bloqueios de 1.ª impressão e abertura/saída frias.
**Base:** unificação de `fix/camera-rife-wobble` (`529a47e7`) + `feat/onda0-internacional` (`89e4ff5f`) sobre `origin/main` (`3134d2fc`). Aprovado em 2026-12-25.

## Contratos

### Decisões fechadas (nunca violar)
- Alvo de imagem é redesenho/upscale, **nunca** nitidez (CAS/unsharp/troca de filtro de escala).
- Preservar grão nativo; `image-denoise` segue desligado por padrão e fora de `auto`.
- Todo ganho real de qualidade conta; trade-off vira toggle opt-in; redes de restauração exigem voto cego 2-gates (recorte 3× + quadro inteiro 1440p).
- Qualidade vence interpolação quando falta orçamento de GPU (`Completa` cai para `Câmera`).
- Runtime 100% Rust/WGSL próprio (zero código/shader/peso/dependência de terceiros para restauração; teachers offline em `lab/` permitidos; pesos RIFE 4.26 MIT permitidos).
- Cor/ponto branco/gamut de monitor está fechado.
- Player geral (filmes, séries, anime, música), nunca anime-only.
- Texto mínimo na tela (título + máx. 1 frase curta), zero barra lateral colorida em cards/blocos, recursos dentro da tela do player e 100% localizados em `en`/`pt`/`zh`/`ja`.
- Atualizador nunca força reinstalação manual nem downgrade em versões antigas.
- Provas 80/20: CPU via `python3 scripts/cpu-proof-guard.py --heavy -- <cmd>`; gráfico apenas em `hypr-isolado` sobre cópia byte-exata fora de `~/.local/bin/rpv`; proibido `gamescope`; parar em qualquer `XID-ALERT`; sem push/PR sem `"publica agora"`.

### Restrições obrigatórias de ordem (H1–H10)
- **H1:** Corrigir HDR/gamut em `video.wgsl` antes da abertura progressiva `VideoGpu → Quality` e da cortina A/B.
- **H2:** Atualizar `fuses_peak_histogram()` (`graph.rs:624`) junto com `rgba16float` em HDR `SavedCanvas` (canvas linear já armazena nits `0..10000` em `production.wgsl:1744`).
- **H3:** Em `end_step()`, checar `automated() => Close` e `autoplay && has_next() => Start` antes de `keep-open => Stop`.
- **H4:** Live A/B alterna apenas restauração/redesenho mantendo a mesma conversão HDR/gamut; suspender interpolação enquanto `ab_mode != Off`.
- **H5:** Para `block0..4.rpvnn` em `f16`, implementar loader `"f16"` em `rpv-nn/src/lib.rs:385`, provar paridade INT8 e versionar nomes (`block*-f16.rpvnn`).
- **H6:** Atualizar `scripts/camflow-pairs.json` / `camflow-regression.py` para baseline `RIFE-Canvas` FP16 antes de alterar `pan_detect.rs`, `final_canvas_wgsl` ou `Mode::All`.
- **H7:** Corrigir layout MSIX (`bin/rpv.exe` + `share/rpv/`), `managed_package()`, `MessageBoxW` e `--help`/`--version` antes de submeter MS Store / revalidar WinGet `#497153`.
- **H8:** Unificar `529a47e7` + `89e4ff5f` (excluindo o manifesto Flatpak da `v0.5.1`) antes de abrir frentes da Onda 1.
- **H9:** Corrigir overflow de Configurações em `1280×720` / `1080p@150%` (`B1`) e adicionar scrollbar antes de incluir novos controles no painel.
- **H10:** Provar `measure_peak` contra pumping em cenas HDR escuras/cortes no `hypr-isolado` antes de ligar por padrão.

## Já implementado (não repropor)
- Seekbar com cortes de capítulo e tooltip no hover (`ui/layout.rs:1744-1827`).
- Inibição de tela no Wayland (`zwp_idle_inhibit_manager_v1`, `content_type.rs:17-158`).
- Restauração já desacoplada de Vulkan Video (`Requirements::compute_only`, `gpu.rs:366-374`).
- Preview assíncrono de busca (`Output::Preview`) e fade de áudio de 5 ms (`ramp_frames`).
- Códigos de saída `100..=104` no `rpv-setup`.
- Hash determinístico SHA-256 no `plan_cost.rs` e guarda de OOM no `Completa`.

---

## Onda 0 — Unificação, Correções P0 e Prontidão de Loja (`v0.5.1`)

- [x] **0.1 Unificação, flake `rpv-vp9sw` e baseline `RIFE-Canvas`:** merge `529a47e7` + `89e4ff5f` em `feat/v051-p0` (sem Flatpak); tornar `rpv-vp9sw/tests/threads.rs:347` determinístico com `AtomicUsize`; atualizar `camflow-regression.py` / baseline `RIFE-Canvas` FP16; checar Rust `1.100.1`.
  - Prova: `python3 scripts/cpu-proof-guard.py --heavy -- cargo test -p rpv-vp9sw --test threads` (3×) e `python3 -m unittest scripts/test_camflow_regression.py`. Custo: ~2–5 min CPU.
  - Risco: divergência de cenas disponíveis para regenerar pares de regressão.
- [x] **0.2 Pacote Windows, MSIX, `managed_package()`, CLI `--help`/`--version`, `pick_device()` e transparência de licença:** layout `bin/rpv.exe` + `share/rpv/{models,rpv.conf}` (`auto-update=no`) + 41 extensões + assets `Newsreader` no MSIX; `managed_package()` travando auto-update via `GetCurrentPackageFullName` / `FLATPAK_ID`; `--help`/`-h`/`--version`/`-V` exit `0` + `MessageBoxW` sem Vulkan 1.3; `pick_device()` validando features 1.3 + `--gpu`/`RPV_GPU` + rejeição de `llvmpipe` implícito; `sub-style=default` em `packaging/rpv.conf` e `PKGBUILD`; otimizar `disc.png` (`3,05 MiB → ~280 KiB`); alinhar `README.md` + `THIRD_PARTY_NOTICES.md`.
  - Prova: `cpu-proof-guard.py --heavy -- cargo test -p rpv`, `--help`/`--version` exit `0`, inspeção visual dos assets MSIX e `disc.png`. Custo: ~3–6 min CPU.
  - Risco: APIs Win32 isoladas em `#[cfg(windows)]` não compiladas no Linux (manter assinatura conferida).
- [x] **0.3 Áudio WASAPI pós-sleep, DAC 24/32-bit, rampa de ganho e seek VOB/M2TS:** flag `stream_invalidated` tratada antes de `is_paused`; suporte `I24`/`I32` + `supported_output_configs()`; rampa 5 ms em mudo/volume/pausa rápida sem zerar em `resume_after`; liberar `need_audio` em `landing` e elevar teto de pacotes `read_ahead` de `256 → 4096`.
  - Prova: `cpu-proof-guard.py --heavy -- cargo test -p rpv -- audio playback`. Custo: ~2–3 min CPU.
  - Risco: regressão em reabertura de stream durante troca de dispositivo.
- [x] **0.4 Correções P0 de imagem, movimento, HDR `video.wgsl`, FP16 coop, 4K `NoRoom` e `Gpu::drop`:** `Completa` em filmes/séries cai para `Camera` (`neural.rs:354`); eliminar flash de 1–3 quadros sem restauração em abertura/seek `1×` + `Câmera` (`production.rs:2962`); desacoplar FP16 de SINT8 em `coop_spv.rs` e `gpu_quality.rs:64`; corrigir `Gpu::drop` em `VK_ERROR_DEVICE_LOST` (`prepared`, `shared_rife`, `camera_rife`, `slices`, `profile`); adicionar EOTF PQ/HLG + tone-map + gamut BT.2020→709 em `video.wgsl`; ajustar `budget_for()` em `720p → 4K` + auto-recuperação de `no_room`.
  - Prova: `cpu-proof-guard.py --heavy -- cargo test -p rpv-image-vk -p rpv-nn -p rpv` + captura `hypr-isolado` open/seek 1× + `phase7-offscreen-guard.py`. Custo: ~5–10 min CPU/GPU.
  - Risco: regressão sutil no caminho `Original`/rotacionado ou em `sliced_makes_whole` 1×.
- [x] **0.5 Vitórias rápidas de saída fria, bugs visuais críticos (`B1–B7`, `B9`, `B10`) e marca no site/instalador:** `MotionPipelines` filtrando `diff_only` (5 shaders em vez de 33) e pulando `est_*` com NVOF; dropar `app.interp` antes de `app.gpu`; remover `f.sync_all()` do `pipeline_cache.rs:207`; vinhetas `SMOOTH_CURVE`/`RADIAL_CORNER` + dither IGN + sombra de glifo (`B2`/`B7`) em `osd.wgsl`; rebalancear 3 colunas de Configurações + `tight_wide` + scrollbar em `Rows::show` (`B1`); hover + `CursorIcon::Pointer` (`B5`); `Tab` vazio (`B3`); métricas/riscado/oblique CJK (`B4`); `‹ Subtitles` + `Black box` + swatch (`B6`); PT-BR `Desligado/Completo` sob `Movimento` + localizar `file_picker.rs`/`playback_source.rs` (`B9`); barra 2 linhas `800×600` + divisor `⚙` na Home (`B10`); SVG canônico + wordmark `Newsreader` no site; hover no `×` do `rpv-setup`.
  - Prova: capturas reais em `hypr-isolado` em `1440p`, `720p`, `1080p@1.5×`, `800×600`, quadro branco e `ja`/`zh`/`pt`/`en`, todas inspecionadas. Custo: ~5–10 min.
  - Risco: colisão de bits em `osd.wgsl` `word 5`/`word 7`.
- [x] **0.6 Verificação completa da Onda 0 e instalação local atômica:** `cargo test --workspace`, build release (`dist`, `RPV_VERSION=0.5.1`), capturas `hypr-isolado`, cópia em `.preview/v051-p0/` aberta no Visor, `camflow-regression.py check` (16/16 `pass`) + `timing` (`0` >9 ms), backup `target/installed-before-v051/`, instalação atômica + `build-info.txt` + `warm-shader-cache.sh` (12 tipos em 46 s) + atualização de `handoff.md`.

---

## Onda 1 — "Switch & Stay": Abertura `< 1 s`, Craft Fluido e Uso Diário (`v0.6`)

- [x] **1.1 Abertura fria `< 1,0 s` e saída fria `< 150 ms` (incl. Windows paralelo):** abertura progressiva `VideoGpu` → swap silencioso para `Quality` (e troca de preset sem trava); `&AtomicBool stop` em `compile_compute_pipelines_cached`/RIFE/Plan/Motion; agrupar 7 compilações seriais de `rife.rs`; compilação paralela lock-free (incl. Windows); saída segura com orçamento 80 ms (`libc::_exit(0)` / `TerminateProcess` só se driver preso em `vkCreateComputePipelines`).
- [x] **1.2 Comparação A/B ao vivo (`B` segurar + `Shift+B` cortina) e Screenshot (`Shift+S` / `Ctrl+Shift+S`):** `split_x_px` no passe final pré-transferência (alinhamento subpixel exato em 2× e HDR, suspende interpolação), `mods.shift_key()` antes de `"s" => Settings`.
- [x] **1.3 HUD fluido GPU, Home inteligente, Modo Áudio, `?` atalhos e chips âmbar clicáveis:** push-constant `Screen` `48 B` (`LAYER_HUD`/`PANEL`/`NOTICE`, 140/240 ms, 0 repacks); seekbar com bolinha e detent de capítulo; volume `0–150%` com zona âmbar + soft-limiter persistido; `keep-open=yes` (respeitando H3); lembrar tamanho/posição da janela; `O` tocando; Home limpa mortos, ignora `< 10 s`, promove `Ep N+1` em `≥ 95%`; capa emoldurada no modo áudio sem `"No subtitles"`; folha `?` de tabela única `SHORTCUTS`; extrair `PlaybackSession`; debounce 30 ms em `seek_drag`; `T`, `L`, `A`, `Ctrl+R`.
- [x] **1.4 WSOLA puro em Rust, Modo Noite, Fila/Instância Única e SO (MPRIS2 / SMTC):** `rpv-resample/src/wsola.rs` (`#![forbid(unsafe_code)]`); compressor RMS no `Tab`; IPC Unix socket / Win32 pipe + `--new-window` + `.m3u`/`.m3u8` local; MPRIS2 reusando encoder D-Bus de `file_picker.rs`; SMTC Win32; `KeepAwakeLevel::System` via D-Bus ScreenSaver/Portal.
- [x] **1.5 Legendas (`YCbCr Matrix`, multi-sidecar, `.sup`, MKV linkado), I/O Stall Guard, OOM fora de `draw_quality` e Fuzzing Tier 1:** `stalled` em `audio.rs`/`playback_buffered.rs`; `shed_optional_vram()` em `recreate`/`gpu_video` + frame-skip OOM em `gpu_osd`/`gpu_subtitle`; harnesses determinísticos em `rpv-mkv`, `rpv-mp4`, `rpv-ass`, `rpv-still`, `rpv-h264sw`, `rpv-hevcsw`; remover `.expect` em `mpeg4v` GMC e `rich_subtitle`.

---

## Onda 2 — Player Geral Completo (`v0.7`)

- [x] **2.1 Vulkan Video `OutputMode::Distinct` + mudança de resolução + `RIFE-Canvas` sem wobble em AMD/GTX/Arc:** `Distinct` unificado (removendo trava de `unified_image_layouts_video`); drenar/recriar sessão em `Event::Params`; kernel FP16 non-coop para `block0..4`. *Notas:* RTX 3080 Ti anuncia `coincide true, distinct false` (`Distinct` coberto por testes unitários + `Error::Unsupported` limpo quando forçado); paridade `ConvFp16NonCoop` vs coop FP16 verificada em `block0..4`; `tile 2×2` em `wgsl_px` revertido após medir regressão de `+7,1%..+62,0%` em `RPV_NN_NO_COOP=1`.
- [x] **2.2 Desentrelaçamento GPU (`BWDIF` WGSL) + H.264 MBAFF/PAFF SW:** `ScanMode` + `comb_metric` + `deinterlace.wgsl` 1×/2× bob + toggle `Auto/Off` em Col 2; MBAFF/PAFF em `rpv-h264sw`. *Notas:* Batch 2A (`38821703`) entregou MBAFF/PAFF SW; Batch 2B adicionou `ScanMode` + folga DPB em 11 crates, `deinterlace.wgsl` BWDIF + `CombTracker`, `--deinterlace <auto|off>` + toggle Col 2 (`en`/`pt`/`zh`/`ja`), correção de `in_flight_mask` no pool CPU e barreiras `FRAGMENT_SHADER`/`cancel_pending_comb`. Redução de combing ROI `88,33%–97,80%` nos 7 pares (`95,26%` Orig e `91,59%` CPU após rebuild); bob 2× atingiu `49,55Hz`/`49,72Hz` (`med_step 16,68ms`) vs `29,97Hz` 1×; `camflow-regression check` (16/16) e `timing` (`p99 6,09ms`, `0` acima de 9ms) passaram.
- [x] **2.3 HDR na UI + `measure_peak=auto` + Soft-Gamut + 4K HDR FP16 + Detecção de Conteúdo Real:** toggle `Saída HDR (Auto/Off)` em Col 1 (destravando janela e `VK_EXT_hdr_metadata` obrigatória); `measure_peak=auto` após prova anti-pumping (H10); `linear_fp16` com `fuses_peak_histogram` atualizado (H2); compressão suave de croma só HDR→SDR; `grain_scan.rs` cobrindo MPEG-2/MPEG-4/VC-1/VP8 e 4:2:2/4:4:4/12-bit + sinais de croma em `content.rs` (`recall anime ≥ 80%`, `0% FP filme`) + ação 1 clique `"Lembrar para esta pasta"`. *Notas:* Batch 3A (`34823b29`) concluiu trilha HDR; Batch 3B entregou resampling canônico 540p, 5 features (`line, mid, mid_s, chroma_step, chroma_flat`), regra 5 cláusulas Anime + 2 Filme (`.grain5`), 16 `PixelFormat` + codecs MPEG-2/4/VC-1/VP8 em `grain_scan.rs`, fix de deadlock de reordenação no `rpv-mpeg4v` (`vop_time_increment` constante) e ação `"Lembrar para esta pasta"` (`en`/`pt`/`zh`/`ja`). Provas: `207/207` arquivos reais (`80,0%` cal / `86,0%` val anime, `0/116` FP live-action/doc/séries, `0/85` Anime→Filme, `0/207` erros), 8 capturas `hypr-isolado` conferidas e `camflow-regression check` 16/16 `pass`.
- [x] **2.4 VRR Universal + Multi-Monitor + Pacing 480p/4K/60–75 Hz + `RIFE-Canvas` Pan/Créditos:** DRM `VRR_ENABLED` + Sway/KWin + DXGI + `VK_EXT_present_timing` padrão no Windows; `WindowEvent::Moved` + `domains_counter` + reset `aim_bias_ns`/`vrr_seen`; piso VRR 50 Hz; Opção B residual em `final_canvas_wgsl` + ajustes de `pan_detect.rs` (zoom/grão/créditos); `last_heavy_gpu_at` e limiar 300 ms no `Stride`; escalar `slice_ns`/`half1_est_ns`. *(Feito em `7293ce5f` + Batch 4B: `rife-canvas-check` `RPV_NN_VALIDATE=1` `all pass` / `validation findings: 0` / `final_canvas 2560x1440 fp16=0.693 ms` / `option_b_snap` `stroke+grain+static_fg ok`; `pan_eval` FP16 `std 59/61` `TP=47/49` `FP=0/12` `1080p p99=45.59 us`, recuperando `haibane_fall`/`deadman_phone`/`madness_grain_pan_903` sem alterar nenhuma das 16 cenas `quick`; `clippy -D warnings` + Windows `check` + `cargo test --workspace` `2749/0/409`; `camflow-regression check` `16/16 pass`; `camflow-regression timing` `timing_hand` `879/0/0 p99=6.068 ms` e `timing_pan` `737/0/0 p99=6.085 ms`.)*
- [ ] **2.5 Rede Neural de Filmes/Séries (`rpv-restore1x-film`) + Refinamento 480p Anime (`lab/nn`):** corrigir receita `lab/nn` (`amp_bf16`, `grad_clip`, `ycc_to_rgb` no D, Hinge/R3GAN, MPEG-2 em `degrade.py`, perda HF + consistência temporal); split just-in-time `gpu_neural_jobs.rs`; `BlockQpMap` em MPEG-2/MPEG-4/AV1/VP9; restauração em 4:2:2/4:4:4/12-bit; modo 21 (`neural_upscale.wgsl:64`) usando `scale_group_range`. Exige 2-gate blind vote. *(Batch 5A `8d78781a` e Batch 5B de código, receita, `prep_film.py`, `gates.py`, 6 configs e testes concluídos e verificados; pendente apenas treino GPU noturno com monitores apagados via `prep_film.py` + `phase9-lab.py` e voto cego 2-gates do Pedro antes de promover pesos.)*
- [x] **2.6 Formatos, busca e legendas avançadas:** `f4v`/`3g2`, arquivos crescendo, MP4 `elst` rate e `tref/chap`, `keyframe_times()` em AVI/FLV/ASF, WavPack/TTA/DSD multicanal, `rpv-vp8` AVX2, legenda dupla `Alt+J`, BiDi RTL `UAX #9` puro, `rpv-assrender` paralelo. *(Feito em Batches 6A `778d8777`, 6B `50e907f7`, 6C-A `c021400e` e 6C-B: legenda dupla `Alt+J`, borda oposta automática, seletor secundário no painel Faixas com pílula `"2"` corrigida após captura real, localização `pt`/`en`/`zh`/`ja`, `cargo test --workspace` `2791/0/413`, `clippy -D warnings`, check Windows e 5 capturas `hypr-isolado` em `.preview/v07-wave2-6cb/`.)*

---

## Onda 3 — `v1.0` Padrão Aberto, `Completa` Universal e Enxugamento

- [ ] **3.1 `Completa` unificada em `SavedCanvas` + aposentadoria de `motion.rs`/`motion.wgsl` (9.189 LOC):** filmes + HDR + `hold-lock` dinâmico + `CLOSE_R` escalado + `ahead` 3→4 + `co_cut` `draws >= 3` + portar `Leve` para `SharedRife`.
- [x] **3.2 Modelos RIFE `block0..4` em `f16` (`−10,8 MiB` em disco):** loader `"f16"` em `rpv-nn/src/lib.rs:385` + nomes versionados `block*-f16.rpvnn` + limpeza de antigos. *(Total `22,655,808 B → 11,463,488 B` / `−10,674 MiB`, mantendo `conv0.0.w` e `*.b` em `f32`; `rpv-nn` `67/0/7`, `test_partb.py` `30/30`, `listed_network_files_run_every_convolution_in_a_variant` `1/0`; `rife-pair` FP16 `0,0` ULP / `psnr_db=inf`; INT8 em quadros reais `controls.mkv` `mean_abs=0,2063/255` / `45,83 dB`; `rife-canvas-check --quick` `RPV_NN_VALIDATE=1` `all pass` / `0` achados; limpeza em `install.sh` staging OK; `camflow-regression` `quick-b2020daeace1` com métricas de pixel idênticas em 16/16 cenas e 2 alertas de borda de seek confirmados idênticos nos pares comuns — rodada completa de regressão + timing roda novamente após 3.1.)*
- [ ] **3.3 Retreino `rpv-restore2x-anime-v3` 100% livre de `CC BY-NC-SA 4.0`:** paralelo em `lab/`; só promove se igualar/vencer `v2` no voto cego 2-gates; desbloqueia Flathub FOSS e SignPath.
- [x] **3.4 Acabamento de ecossistema:** crash sentinel/safe-mode Linux, SHA pinning em GitHub Actions, retry/resume no `update.rs` (após split de `discover_latest_from_url`), backup `.prev` + timeout 30 s no `rpv-setup`, `--warm-cache` apenas se necessário após `1.1`. *(Sentinel + `last-crash.txt` async-signal-safe em Linux; todos os `uses:` de `.github/workflows/` fixados por SHA de 40 caracteres + check #8 em `check-release-metadata.py`; `update.rs` com retry transitório + retomada `Range` `206`/`416` em `curl` e WinHTTP, `wget` limpo do byte 0; `rpv-setup` com backup `.prev` e espera de 30 s/`EXIT_WAIT_TIMEOUT=105`; `--warm-cache` dispensado após abertura fria de `583,81–652,13 ms` na Onda 1.1; `clippy -D warnings`, `rpv-setup` `14/14`, `crash_win32::` + `update::` `31/0/1`, `release_signing` `2/2`, `SETUP_FRAMES_OK=11`, check Windows `x86_64-pc-windows-gnu`, `check-release-metadata.py` e `test_release_links.py` verdes.)*

## Decisões tomadas e itens descartados/adiados
- **Cortado:** `RPV_NN_FUSE2` ligado por padrão (regrediu RTX 3080 Ti `1,474` vs `1,420 ms`); backdrop blur Kawase `U2` (`LoadOp::LOAD` direto na swapchain); codecs/containers de nicho (`FFV1`, `UtVideo`, `VP6`, `DV`, `CineForm`, `VVC`, `AC-4`, `xHE-AAC`, `MXF`, `CAF`, `VIDEO_TS/.ifo`, `BDMV/.mpls`, `CEA-608/708`); crate externo D-Bus para MPRIS2; webfont Newsreader completa no site; nitidez, plugins, transcodificação, EQ, OpenSubtitles, biblioteca Plex/Kodi, calibração de monitor; tile `2×2` em `wgsl_px` (regrediu `+7,1%..+62,0%` em `RPV_NN_NO_COOP=1` por register spilling).
- **Adiado (`v1.0+`):** streaming `HTTP(S)+Range`, Dolby Vision Profile 5, IVTC 3:2 por field-matching, miniaturas no hover da seekbar, áudio externo sidecar, Intel Arc `8×8` XMX, NEON/SSE4.1 amplo.
