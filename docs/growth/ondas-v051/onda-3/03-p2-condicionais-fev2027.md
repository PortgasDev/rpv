# Onda 3 (03): Blocos `P2` Condicionais (`04/02` a `20/02/2027`)

Janela: `04/02/2027` a `20/02/2027` · Prioridade: **`P2`** · **Executar somente o que passar no gatilho próprio pós-auditoria `D+30` (`24/01/2027`).**

---

## (a) Escopo `v0.5.2` (pós-`D+30`, zero item inventado antes de fechar `v0.5.1`)

- Captura PNG antes/depois em 1 tecla (evidência rápida para comunidade e bug reports).
- Exibir GPU/OS/driver no painel `I` + card de benchmark padronizado (elimina erro de relato na Discussion `#42`).
- CLI `v1.5` (flags comuns estilo `mpv` sem crate novo: `--fs`, `--no-terminal`, `--really-quiet`, `--force-media-title=...`) e avaliação separada de `HTTP(S)+Range` para `ani-cli`/Stremio (**decisão explícita do Pedro** antes de adicionar dependência HTTP/TLS).

## (b) Bilibili UP主 (`CN`, 5 a 8 DMs manuais)

- **Gatilho:** `v0.5.1` estável + vídeo-fonte livre *Tears of Steel* (`1920x800` SDR `CC BY 3.0`) para edição autoral **`自制`** (sem reupload de anime protegido).
- **Compliance China (`01/09/2025`):** incluir frase explícita de **`创作者声明`** sobre uso assistido de IA no repositório (`1,191 / 1,940`, `61.4%`) e crédito *Blender Foundation | mango.blender.org*.
- **Template de DM manual (ZH):**

```text
你好，我做了一个免费开源的本地视频播放器 rpv（GPL-3.0-or-later，Rust + Vulkan 1.3，零 FFmpeg），支持电影、剧集、动画和音乐共 41 种格式。

Camera 模式只在镜头平移时运行 RIFE 4.26 补帧（RIFE-Canvas），不会弄糊 12fps 手绘和 ASS 字幕，同时尽量保留原本的胶片/画面颗粒。目前实测基于 RTX 3080 Ti（Linux Wayland），非常欢迎实测反馈（Windows / AMD / Intel）。

项目支持自制评测素材（可直接使用 Tears of Steel 1920x800 SDR，CC BY 3.0，来源：Blender Foundation | mango.blender.org）。
创作者声明：仓库 origin/main 中 1,191 / 1,940 个提交（61.4%）含 Claude Code 协同开发记录，代码、Vulkan 校验和画面对比均由我人工审核。

中文说明：https://github.com/pedronalis/rpv/blob/main/README.zh-CN.md
最新版下载：https://github.com/pedronalis/rpv/releases/latest
```

## (c) 窓の杜 (`Madonomori`, JP)

- **Gatilho triplo:** Windows 11 validado na Discussion `#42` + Microsoft Store MSIX aprovada + tração prévia no X JP (`> 15k` imp. ou `>= 30` únicos) ou HN (`>= 100` pts).
- **Rascunho curto (JA):**

```text
件名：無料・GPL-3.0 のローカル動画プレイヤー「rpv」v0.5.1（Rust + Vulkan 1.3、FFmpeg不要）

窓の杜 編集部 ご担当者様

個人開発している Windows / Linux 向け無料動画プレイヤー「rpv」v0.5.1 のご紹介です。
映画・ドラマ・アニメ・音楽の41拡張子に対応し、元の粒子感を残した圧縮ノイズ除去と、カメラパンだけを RIFE 4.26（RIFE-Canvas）で補間する機能、補間後に描く鮮明な ASS 字幕描画を特徴としています（Microsoft Store 版も対応済み）。

最新版：https://github.com/pedronalis/rpv/releases/latest
日本語 README：https://github.com/pedronalis/rpv/blob/main/README.ja.md
```

## (d) Criadores Steam Deck (`Retro Game Corps`, `Steam Deck HQ`, `NerdNest`)

- **Gatilho único:** **Flathub aprovado** (`onda-2/04-flathub-manual-p1.md`) e teste real em AMD/RADV ou Steam Deck.
- **Template curto (EN, `<= 80` palavras):**

```text
Hi [Name],

I built rpv, a free GPL-3.0 local video player in Rust and Vulkan 1.3 (zero FFmpeg, 41 formats) now on Flathub.

Camera mode applies RIFE 4.26 only on camera pans and renders ASS subtitles after interpolation, keeping native grain intact during restoration. Windows and desktop Linux builds are already out, and I would love real Steam Deck / RADV frame-pacing feedback if it fits a roundup.

Releases: https://github.com/pedronalis/rpv/releases/latest
Pedro
```

## (e) Follow-up seco na thread FMHY (`1583575100622512138`)

- **Gatilho único:** OK explícito do Pedro sobre associação de marca com o FMHY.
- **Rascunho (EN):**

```text
Quick update for the Video Tools list: rpv v0.5.1 is out (GPL-3.0-or-later, Rust + Vulkan 1.3, zero FFmpeg, 41 local video and audio formats). Fixes Camera-mode pan wobble (RIFE-Canvas), adds `--help`/`--version` without Vulkan, and shows a Windows dialog when Vulkan 1.3 is missing. Release and Ed25519 checksums: https://github.com/pedronalis/rpv/releases/latest
```
