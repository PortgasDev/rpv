# Eliminação de tremulação em objetos em movimento no modo Câmera (`RIFE-Canvas`)

Objetivo: eliminar as 7 causas verificadas de tremulação (cadência de duplicadas, fase `pacing=nearest`, `holds_near` congelado, fome de handover / oscilação `Stride-1↔2`, instabilidade do detector de pan, `bad_fit`/`wg` em objetos móveis e ruído multi-`t` INT8 em `block0..4`) preservando `FP == 0/12`, `NO_XID` e qualidade neural intacta.
Base: `origin/main` (`3134d2fc`, descendente de `v0.5.0` `ee6032de` instalado com SHA-256 `07e5ecb4620e3e8e6737a30472fe909827de7b7d84ccc74cb596437daec3cb04`). Branch: `fix/camera-rife-wobble` em `/home/pedro/dev/worktrees/rpv-camera-wobble`.

## Contratos

- 100% Rust + Vulkan + WGSL/SPIR-V próprios, zero dependências novas e zero download de pesos (reaproveita `rife426.json`, `head.rpvnn` e `block0..4.rpvnn`).
- Detector de pan: `FP == 0/12` obrigatório em todas as cenas negativas de `/media/SSD/rpv-camera-rife-wave2/scenes.tsv`.
- GPU e apresentação: `NO_XID`, `gt_9ms == 0`, qualidade acima de interpolação (`Restore2xAnime` 1×/quadro real).
- Perfil real de teste (`rpv.conf`): `--interp=camera --image-neural=anime --image-quality=yes --image-deband=yes --image-clean=yes --image-grain=yes --image-chroma-guided=yes --image-dering=yes --image-denoise=yes --image-grain-guard=yes --image-edge-upscale=no --cadence-dedup=off --pacing=nearest --still-lock=yes --hwdec=auto` em 2560×1440@165 Hz.
- Sem `git push` ou PR até Pedro dizer `"publica agora"`.

## Etapas

- [x] 1. Onda 1 — Agendamento, cadência 2s/3s, fase `pacing=nearest`, `holds_near`, handover e `Stride-1↔2` (`05bac383`).
  - Prova: `cargo test --workspace` e `clippy --workspace --all-targets -- -D warnings` verdes; integrado e validado no gate de 165 Hz em `hypr-isolado` (`gt_9ms=0`, `pace_late=0`, `NO_XID`).
- [x] 2. Onda 2 — Estabilidade do detector de pan (`pan_detect.rs`), `sigma_bg` unificado e proteção `Fr`/`wg` para objetos móveis (`05e6a8ef`).
  - Prova: `pan_eval` nas 66 cenas / 1.253 pares (`FP=0/12`, `TP=45/49`, `max_run 684→751`, `pair_hits 787→791/924`, 1080p p50 `20,87→29,0 µs`, max `57,56→43,86 µs`); `bad_fit pan` (`legacy=100,00%`, `explicit=0,00%`, `auto=0,00%`, `cut_auto=100,00%`).
- [x] 3. Onda 3 — Núcleo FP16 `VK_KHR_cooperative_matrix` `16×16×16` em `block0..4` (`dc668020`) + correção de `proof_dump` (`828f8028`).
  - Prova: `RPV_NN_VALIDATE=1 rife-canvas-check` saída `0` (`all pass`, `validation findings: 0`, paridade `0,0014–0,0016/255` vs INT8 `0,0949/255`, `b0_zero=0,0000%`, `record_instant=2,131 ms <= 2,25 ms`, `4K VRAM=377,7 MiB <= 420 MiB`); `wobble_bench` multi-`t` (`hack_hand` `mae_blocks 0,24982→0,00261 px` **95,7×**, `max|step_dy| 0,1183→0,0299 px` **−74,7%**; `touch_evil_crane_112` `0,34462→0,01345 px` **25,6×**; `orb_opening_credits` `0,24139→0,00309 px` **78,1×**); `hypr-isolado` 1440p@165 Hz (`timing`, 5 rodadas direcionadas e 11 cenas ao vivo comparadas com `v0.5.0`: `gt_9ms=0`, `pace_late=0`, `orb_wall_hand pan 25→0`, `gnosia_677 pan 29→0`, `hack_hand dumps 7/7`, `orb_opening_credits dumps 5/5`, `Completa` 480p `rife2x_seen=true` e `abandoned_err=0`).
- [x] 4. Verificação final, instalação atômica local com rollback, aquecimento de cache de shaders e documentação (`docs/solutions/` + `handoff.md`).
  - Prova: `fmt`, `clippy -D warnings`, `rpv`/`rpv-nn` (`777` lib, `100` bin, `65` `rpv-nn`), ELF sem FFmpeg, instalação atômica de `828f8028` em `~/.local/bin/rpv` (SHA-256 `c87cc1f24532a62571640a74c96d3c55da9588d7e3950f15a16622a207fbd832`), 9/9 modelos conferidos, rollback `v0.5.0` (`07e5ecb4620e…`) em `/home/pedro/dev/active/rpv/target/installed-before-camera-wobble/`, `warm-shader-cache.sh` saída `0` (`12` tipos em `/home/pedro/.cache/nv_GLCache`), `NO_XID`. Sem push nem PR.

## Decisões tomadas e descartadas

- Descartado: recalibração INT8 multi-`t` e FP16 apenas em `conv0.0` (simulação CPU provou `ddx 2.21 → 2.19`, ineficaz).
- Descartado: suavizar a máscara `m` do RIFE (piora `+28 px` de `0.73 → 1.34` com fantasma duplo).
- Descartado: projeção ingênua de Lagrange a partir de `t=0.5` (contornos duplos em desoclusão).
- Mantido: `RPV_NN_RIFE_INT8=1` como chave de comparação A/B e fallback automático para GPUs sem FP16 cooperative matrix.
