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

- [ ] 1. Onda 1 — Agendamento, cadência 2s/3s, fase `pacing=nearest`, `holds_near`, handover e `Stride-1↔2`.
  - Prova: `python3 scripts/cpu-proof-guard.py --heavy -- cargo test --workspace` + `clippy --workspace --all-targets -- -D warnings`; `hypr-isolado` via `phase3-screen-guard.py` (custo: ~5 min; risco: telas em DPMS geram yield 75).
- [ ] 2. Onda 2 — Estabilidade do detector de pan (`pan_detect.rs`), `sigma_bg` unificado e proteção `Fr`/`wg` para objetos móveis.
  - Prova: `pan_eval` nas 66 cenas / 1.253 pares (`< 1 s`, `FP == 0/12`, redução de quedas nas 19 cenas oscilantes) e `RPV_NN_VALIDATE=1 rpv-nn-check rife-canvas-check --quick` via `phase7-offscreen-guard.py` (`cut_auto == 100%`, `NO_XID`).
- [ ] 3. Onda 3 — Núcleo FP16 `VK_KHR_cooperative_matrix` `16×16×16` em `block0..4` + benchmark multi-`t` (`t = 1/7..6/7`).
  - Prova: validação Vulkan zero avisos, erro FP16 vs FP32 `<= 0.02 px`, queda `>= 4×` em `max(|step_dy|)` na cena `hack_hand`, medição 1080p quente/fria e VRAM 4K (`<= 420 MiB`), e gate de `Stride-1` em 1440p@165 Hz com `Restore2xAnime`.
- [ ] 4. Verificação final, instalação atômica local com rollback, aquecimento de cache de shaders e documentação (`docs/solutions/` + `handoff.md`).
  - Prova: CI CPU completa, `ldd` sem FFmpeg, suíte `hypr-isolado` 165 Hz e `Completa` sem regressão, `warm-shader-cache.sh` exit 0, `NO_XID`.

## Decisões tomadas e descartadas

- Descartado: recalibração INT8 multi-`t` e FP16 apenas em `conv0.0` (simulação CPU provou `ddx 2.21 → 2.19`, ineficaz).
- Descartado: suavizar a máscara `m` do RIFE (piora `+28 px` de `0.73 → 1.34` com fantasma duplo).
- Descartado: projeção ingênua de Lagrange a partir de `t=0.5` (contornos duplos em desoclusão).
- Mantido: `RPV_NN_RIFE_INT8=1` como chave de comparação A/B e fallback automático para GPUs sem FP16 cooperative matrix.
