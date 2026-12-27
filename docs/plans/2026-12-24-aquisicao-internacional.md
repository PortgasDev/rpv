# Plano de Aquisição Internacional do `rpv` (Ondas 0, 1 e 2)

Objetivo: sair de `62` estrelas externas e `~200–350` usuários humanos (presos em tática linear de baixo teto) para distribuição internacional sustentável em Windows, Linux e Steam Deck nos mercados EN, JP e ZH.
Decisão central: parar divulgação linear em micro-subs Linux, fechar fricção de confiança no Windows e atacar 4 alavancas assimétricas com criativos limpos na `v0.5.0+`.

## Contratos

- **Sem gasto e sem publicação automática:** nada de `git push`, PR, post, e-mail, compra de domínio ou submissão de loja sem ação ou autorização explícita do Pedro (`"publica agora"`).
- **Licença real (`GPL-3.0-or-later`):** elegível para Microsoft Store (MSIX gratuito, `auto-update=no`), Flathub (`auto-update=no`, manifesto/PR escritos à mão com divulgação transparente de IA), listas OSI e SignPath Foundation (reaplicar após tração pública `>= 300` estrelas).
- **Métrica honesta:** medir conversão com `github_reach_audit.py` (já corrigido em `24/12` para excluir `.zsync` e `.safetensors` e classificar `GPL-3.0` como `osi-open-source`), separando `ext_stars`, `bin_downloads` (descontando bots) e usuários ativos no Discord.
- **Voz e prova visual:** todo texto externo segue `/home/pedro/MYVOICE.md`, `my-voice` e `anti-ai-writing`, validado em `copy-check.py --mode dev-en`. Zero overlay `v0.3.0`/`CamFlow v1` em novos materiais. Zero `border-left`/`border-right` colorida em cards/site.

## Onda 0 — Fundação (24/12 a 04/01 · sem posts novos)

- [x] 1. Corrigir bugs do auditor de métricas (`.zsync`/`.safetensors` + falso positivo `source-available` em `GPL-3.0`) e gravar baseline `onda0-reset-2026-12-24` em `.preview/divulgacao-gpl3/pedronalis-rpv.jsonl`.
  - Prova: `audit pedronalis/rpv` retorna `osi-open-source` (`GPL-3.0`) e `739` binários reais. Custo: $0.
- [x] 2. Pausar fila do Reddit até `2027-01-05`, cortar 15 subreddits mortos/banidos/micro-Linux (`r/Windows11` banido incluído) e reduzir para 6 tiros de teto alto em janeiro.
  - Prova: `VIRAL-PLAYBOOK.md` atualizado + 6 rascunhos revisados e validados em `copy-check.py` e `preflight_check.py`. Custo: $0.
- [ ] 3. Produzir criativos limpos `v0.5.0` (Clipe B restauração/grão 16:9 + Reddit 30 fps + vertical 9:16; Clipe A movimento `RIFE-Canvas` quando GPU livre; novo `og-preview.png` `1280x640`).
  - Prova: `ffprobe` (`>= 10 Mbps`, 0 áudio) + inspeção visual de frames e `og-preview.png`. Custo: $0.
- [ ] 4. Reformar vitrine (4 READMEs sincronizados, `ROADMAP.md`, detecção de SO no site, `privacy.html`, remoção de aviso de IA em guias de usuário final, `/releases/latest` nos links de página) e preparar 2 ensaios de engenharia para HN/Lobsters.
  - Prova: `python3 scripts/check-release-metadata.py` exit 0 + capturas Playwright `1440x900` e `390x844` revisadas. Custo: $0.
- [ ] 5. Preparar empacotamento Microsoft Store MSIX (`packaging/windows/msix/`) e Flathub (`packaging/linux/flatpak/`) + corrigir `packaging/linux/rpv.appdata.xml` com capturas reais da UI.
  - Prova: `appstreamcli validate --no-net`, XML/YAML válidos. Custo: $0.
- [ ] 6. Ações do Pedro para destravar escala:
  - Validar `docs/windows-validation.md` em Windows 11 real (incluindo GPU AMD/Intel se disponível).
  - Criar conta grátis individual em `storedeveloper.microsoft.com` (Brasil elegível, US$ 0) e publicar MSIX assinado pela Microsoft (elimina SmartScreen e libera `winget --source msstore`).
  - Decidir domínio próprio (`rpvplayer.com`, ~US$ 10–12/ano) e criar servidor Discord enxuto (5 canais, blueprint em `.preview/onda0-internacional/discord-blueprint.md`).
  - Revisar e abrir PR manual no Flathub (`flathub/flathub`, sem texto gerado por IA no manifesto/PR).

## Onda 1 — 4 Apostas Assimétricas (a partir de 2027-01-05)

- [ ] 7. **Ensaios técnicos no Hacker News + Lobsters** (conta aquecida, terça/quarta 10h–12h BRT):
  - Ensaio 1: `site/blog/psnr-and-gpu-clocks.html` (PSNR enganando percepção + armadilha do clock ocioso da GPU).
  - Ensaio 2: `site/blog/zero-ffmpeg-rust-vulkan-anime-pans.html` (player Rust+Vulkan sem FFmpeg + por que frame-gen 60 fps dobra dedos em anime 12 fps).
  - Alvo: `500–3.000` estrelas em 48h, destravando Scoop Extras (`>= 100`★), reaplicação SignPath Foundation e atenção editorial. Custo: $0.
- [ ] 8. **Motor visual curto EN + JP + ZH:** YouTube Shorts, TikTok, X EN e X JP (`#個人開発`, `#フリーソフト`, `#アニメ`, `#LosslessScaling`) usando os Clipes A e B nativos 60 fps. No Japão, viral no X JP alimenta pauta na 窓の杜 e GIGAZINE (reenviar press release somente após tração). Custo: $0.
- [ ] 9. **Outreach cirúrgico + Bilibili UP主 + FMHY:** contatar 10–15 criadores de Lossless Scaling/handhelds/OLED/anime upscale e 10–15 UP主 chineses de restauração 4K60fps (com mirror CN no `README.zh-CN.md`). Retomar thread ativa no Discord do FMHY (`1583575100622512138`) e enviar PR no `fmhy/FMHY` após validação Windows/MS Store/Flathub. Custo: $0.
- [ ] 10. **6 tiros no Reddit** (espaçados 3–5 dias a partir de `05/01`): `r/ClaudeCode`, `r/ClaudeAI`, `r/SideProject`, `r/TopazLabs`, `r/pcmasterrace`, `r/GraphicsProgramming` (`r/MachineLearning` apenas acompanhando o ensaio PSNR). Custo: $0.

## Onda 2 — Produto como Motor de Distribuição

- [ ] 11. **External Player via HTTP(S) / `.m3u8` na CLI:** transformar o `rpv` em player externo drop-in de Stremio, Jellyfin, Plex, Seanime e `ani-cli`.
- [ ] 12. **Loop viral no app:** atalho de captura PNG antes×depois + botão para copiar GPU/ms no painel `I` + link do Discord em Ajuda/Configurações + aquecimento automático de shaders no 1º uso.
- [ ] 13. **Higiene de licença do modelo 2x:** substituir o teacher `CC BY-NC-SA 4.0` (AnimeJaNai SD Compact) por pipeline de treino 100% permissivo (BSD-3 + degradações sintéticas) para blindar GPL-3.0, Flathub e SignPath.

## Decisões descartadas

- **Steam como player genérico (US$ 100):** descartado. A Valve restringe software não-jogo a 8 categorias fechadas e rejeita players comuns (VLC/mpv/PotPlayer). Para Steam Deck hoje, usar Flathub ($0).
- **GigaFREE (JP):** não aceita submissões externas.
- **Vídeos pt-BR, Product Hunt sem mutirão, diretórios zumbis (DevHunt Dez/2027, Peerlist US$ 19, SourceForge), outreach Linux genérico e comentários com link em micro-canais:** cortados por ROI ~0 comprovado nos dados de `24/12`.
- **SignPath Foundation agora:** recusado em `15/12` por baixa tração; reaplicar somente após pico `>= 300` estrelas.
- **Azure Trusted Signing (PF):** indisponível no Brasil.
