# Onda 0B (02): Sessão Windows 11 Real e Discussion `#42`

Janela: `26/12/2026` a `30/12/2026` · Prioridade: `P0` · Portão obrigatório para `v1.0.0`, MSIX, Winget, outreach e ensaio HN.

Referência técnica completa no repositório: [docs/windows-validation.md](../../../windows-validation.md) (incluindo a Seção 8 com o template da comunidade).

## Roteiro rápido da sessão (~60 a 90 min, João ou Cleitim)

1. Baixar o candidato `v1.0.0` (`rpv-setup.exe` ou `rpv-windows-x86_64.zip`) e conferir o SHA-256 em `SHA256SUMS.txt`.
2. Abrir um terminal PowerShell e validar `rpv.exe --version` e `rpv.exe --help` (devem sair com código `0` sem exigir driver Vulkan).
3. Testar abertura em máquina sem Vulkan 1.3 (ou com ICD desativado, se seguro em VM): confirmar que o alerta `MessageBoxW` aparece em vez de fechar em silêncio (Microsoft Store Policy `10.4.1`).
4. Abrir MKV H.264/HEVC 1080p com legenda ASS, deixar rodar por 3 min, alternar episódio e confirmar áudio WASAPI + legenda nítida.
5. Suspender e acordar o Windows 11 durante a reprodução (regressão `db9dea6`): confirmar retomada limpa de áudio e vídeo.
6. Testar `Camera` (`RIFE-Canvas`) e `Restored`, pressionar `I` e salvar 1 captura legível do painel diagnóstico.
7. Preencher e publicar o comentário na Discussion `#42` com `OS + GPU + driver` digitados (não depender só da imagem do painel `I`).

## Texto pronto para fixar/atualizar na Discussion `#42` (`[Aguarda OK]`)

```text
Hardware validation thread for rpv (Windows & Linux, Vulkan 1.3).

Every timing in the README comes from one NVIDIA RTX 3080 Ti on Linux Wayland. Real reports from Windows 11, AMD, and Intel GPUs are what unblock multi-GPU notes and packaging updates.

Please reply with these typed fields plus a screenshot of the I overlay while playing a local file:
- OS and version (example: Windows 11 24H2 or Fedora 41 Wayland):
- GPU model:
- Driver version (NVIDIA / AMD Adrenalin / Mesa RADV / Intel ANV):
- rpv version and install method (Setup / Zip / Scoop / AppImage):
- Container, codec, and resolution (example: MKV H.264 1080p):
- Audio backend result (WASAPI / PipeWire, sleep/wake check):
- Modes tested (Restored / Redrawn 2x / Camera):
- Anything broken or frame-time numbers from the I overlay:
```

## Critério de pronto

- Pelo menos 1 relatório Windows 11 real publicado na Discussion `#42` com `OS + GPU + driver` digitados e captura do painel `I`.
- Zero crash crítico, zero perda de som WASAPI e zero regressão após suspensão/retomada (`db9dea6`).
