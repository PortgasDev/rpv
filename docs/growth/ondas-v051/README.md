# Kits de Lançamento e Operação: Ondas `v1.0.0` (`25/12/2026` a `23/02/2027`)

Base estratégica: [2026-12-25-plano-viral-divulgacao.md](../../plans/2026-12-25-plano-viral-divulgacao.md) (`D0 = 25/12/2026`, orçamento `R$ 0`, zero ação externa sem `"publica agora"`).

Este diretório reúne todos os textos, checklists, playbooks e arquivos de medição prontos para revisão local nas quatro ondas do plano. Nenhuma publicação, e-mail, PR, release ou post foi disparado automaticamente.

## Invariantes usados em todos os textos

- Produto: player de vídeo local geral (filmes, séries, anime e música) com **43 extensões** (`17` vídeo + `24` áudio em `crates/rpv/src/controls.rs:251-256`), Rust + Vulkan 1.3, zero FFmpeg, `GPL-3.0-or-later`.
- Proveniência de IA: **`1,193 / 2,009` commits (`59.4%`)** em `origin/main` com coautoria do Claude Code, sob direção arquitetural humana, validação Khronos Vulkan, capturas Wayland 165 Hz e revisão visual lado a lado.
- Pesos e licenças: restauração 2x (modelo `v3`, desde a `v1.0.1`) treinada offline com *Real-ESRGAN animevideov3* (`BSD-3`) e degradações sintéticas; código e shaders em `GPL-3.0-or-later`; `RIFE 4.26` em `MIT`.
- Números de GPU: sempre rotulados como **`RTX 3080 Ti (Linux Wayland, 1440p 165 Hz)`** (`RIFE-Canvas` na v1.0.1 `2.12 ms` quente / `8.53 ms` após 2 s ociosa / `293.3 ms` em 45 quadros; os kits que ainda citam 1,63 e 5,28 ms trazem números antigos e mudam na hora de usar; `Redrawn 2x` `0.63 ms` 480p / `1.26 ms` 720p / `4.30 ms` 1080p INT8; `Restored` não-neural `1.77 → 9.23 ms` após 2 s ociosa).
- Vídeo livre para demos: *Tears of Steel* (`1920x800` SDR H.264, `CC BY 3.0`, `Blender Foundation | mango.blender.org`). Proibido usar versão 4K, HDR fora do Hyprland, VOB convertido ou simulação de defeito de concorrente.
- Links externos: posts e e-mails usam `https://github.com/pedronalis/rpv/releases/latest`; `site/` e `README*.md` mantêm `releases/tag/vX.Y.Z` sincronizados por `scripts/release-bump.py` e exigidos por `scripts/check-release-metadata.py`.
- Reset do Reddit: **21 dias estritos (`26/12/2026` a `16/01/2027`)**, zero links e zero `Edit:` no Reddit até `17/01/2027`.
- Flathub: manifesto `io.github.pedronalis.rpv.yml` continua ausente até Pedro escrevê-lo 100% à mão (`>= 24/01/2027`).

## Mapa de arquivos por onda

| Onda | Janela | Prioridade | Arquivos |
| :--- | :--- | :---: | :--- |
| **Onda 0B** | `25/12/2026` a `03/01/2027` | `P0` | [01-reddit-hyprland-e-cqs-status.md](onda-0b/01-reddit-hyprland-e-cqs-status.md) · [02-windows-11-session-e-discussion-42.md](onda-0b/02-windows-11-session-e-discussion-42.md) · [03-v051-release-checklist-e-notas.md](onda-0b/03-v051-release-checklist-e-notas.md) · [04-hn-warmup-d0-d9.md](onda-0b/04-hn-warmup-d0-d9.md) |
| **Onda 1** | `04/01/2027` a `16/01/2027` | `P0` / `P1` | [01-ms-store-msix-submission.md](onda-1/01-ms-store-msix-submission.md) · [02-winget-pr-497153-update.md](onda-1/02-winget-pr-497153-update.md) · [03-reset-reddit-d10-d21-posts.md](onda-1/03-reset-reddit-d10-d21-posts.md) · [04-youtube-16x9-kit.md](onda-1/04-youtube-16x9-kit.md) · [05-edit-updates-externos.md](onda-1/05-edit-updates-externos.md) · [06-outreach-8-emails.md](onda-1/06-outreach-8-emails.md) · [07-hn-essay-gate-e-brief.md](onda-1/07-hn-essay-gate-e-brief.md) · [08-p1-x-en-jp-e-issues-cn.md](onda-1/08-p1-x-en-jp-e-issues-cn.md) |
| **Onda 2** | `17/01/2027` a `02/02/2027` | `P0` / `P1` | [01-reddit-post1-losslessscaling.md](onda-2/01-reddit-post1-losslessscaling.md) · [02-reddit-post2-graphicsprogramming.md](onda-2/02-reddit-post2-graphicsprogramming.md) · [03-auditoria-d30-playbook.md](onda-2/03-auditoria-d30-playbook.md) · [04-flathub-manual-p1.md](onda-2/04-flathub-manual-p1.md) |
| **Onda 3** | `03/02/2027` a `23/02/2027` | `P0` / `P1` / `P2` | [01-reddit-post3-linux-gaming.md](onda-3/01-reddit-post3-linux-gaming.md) · [02-reddit-post4-brdev-ptbr.md](onda-3/02-reddit-post4-brdev-ptbr.md) · [03-p2-condicionais-fev2027.md](onda-3/03-p2-condicionais-fev2027.md) · [04-fechamento-d60-geo-spearman.md](onda-3/04-fechamento-d60-geo-spearman.md) |
| **Medição** | `21/12/2026` a `23/02/2027` | `P0` | [calibracao-rpv.csv](calibracao-rpv.csv) (25 colunas, 4 linhas reais de `21` a `24/12`) |

## Carga solo-founder (primeiros 30 dias) e portões externos

| Faixa | Tempo estimado | Conteúdo | Portão de disparo |
| :---: | :---: | :--- | :--- |
| `P0` | `14 a 18 h` | Reset 21d, conta MS Store, Win11 real, release `v1.0.0`, MSIX + Winget `#497153`, YT 16:9, 8 e-mails, HN condicionado, Post #1 (`17/01`) | Cada ação externa exige `"publica agora"` do Pedro. |
| `P1` | `~3,5 a 4,5 h` | Reuso MP4 em X EN + X JP zero-URL, comentários `ruanyf#14290`/`HelloGitHub#4947` (`<= 20 min`) e Flathub 100% manual (`>= 24/01`) | Só inicia quando o `P0` da semana fechar. |
| `P2` | `Fev/2027+` | `v0.5.2`, Bilibili UP主, 窓の杜, criadores Steam Deck, FMHY | Condicionado aos gatilhos da auditoria `D+30` (`24/01`). |

## Portões externos pendentes (`publica agora`)

1. Login e verificação de identidade na conta gratuita da Microsoft Store (`https://storedeveloper.microsoft.com/`).
2. Sessão guiada em Windows 11 real (João ou Cleitim) registrada na Discussion `#42`.
3. Merge local + release pública `v1.0.0` (`git push`, PR, GitHub Release, Scoop bucket).
4. Submissão MSIX na MS Store e atualização do PR `microsoft/winget-pkgs#497153`.
5. Upload do vídeo YouTube EN 16:9 (60 fps, sem TTS) e `Edit:` em TabNews/Qiita/Zenn/YT (zero Reddit).
6. Envio manual dos 8 e-mails (5 follow-ups + 3 novos) após `v1.0.0` + Win11 validado.
7. Reescrita à mão + submissão do ensaio HN após os 4 portões (`>= 12 a 14/01`).
8. Confirmação de Pedro para repetir `r/losslessscaling` em `17/01` (ou usar fallback `r/GraphicsProgramming`), `r/linux_gaming` (`>= 03/02`), `rpvplayer.com` opcional (~US$ 10–12/ano) e FMHY.
