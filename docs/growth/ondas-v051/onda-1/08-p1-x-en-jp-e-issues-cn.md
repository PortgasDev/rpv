# Onda 1 (08): `P1` Marginal (`<= 20 min`): X EN/JP e Issues CN

Janela: `07/01/2027` a `11/01/2027` · Prioridade: **`P1`** (executar somente após fechar o `P0` da semana).

Regras:
- Reusar exatamente o mesmo MP4 16:9 do YouTube (zero edição extra).
- **Zero URL no corpo principal do post do X** (links sempre na 1ª autorresposta).
- Comentar nas issues já abertas `ruanyf/weekly#14290` e `521xueweihan/HelloGitHub#4947` (nunca abrir issue duplicada).

---

## 1. X EN (`<= 280` weighted chars, zero URL no corpo)

### Main tweet (`259/280`)
```text
I built a free GPL-3.0 video player in Rust and Vulkan 1.3 (no FFmpeg) for local movies, series, and anime.

In this 1080p clip, it cleans blocks without wiping grain on Tears of Steel (CC BY 3.0) and smooths 24 fps pans while holding 12 fps anime art steady.
```

### 1st self-reply (`251/280`)
```text
Downloads (Win/Linux, Ed25519 SHA256SUMS): https://github.com/pedronalis/rpv/releases/latest
1440p slider: https://pedronalis.github.io/rpv/
RTX 3080 Ti (Linux Wayland); Windows setup is unsigned (Scoop available). Clip: Tears of Steel, Blender Foundation (CC BY 3.0, mango.blender.org).
```

## 2. X JP (`<= 280` weighted chars, zero URL no corpo)

### Main tweet (`243/280`)
```text
映画・ドラマ・アニメ用の無料動画プレイヤー rpv（Rust + Vulkan 1.3、FFmpeg不要、GPL-3.0）を作りました。

粒子を残して圧縮ノイズを除去（Tears of Steel 実写 CC BY 3.0）し、12fps作画を崩さずカメラパンだけを60fps補間します。 #個人開発 #フリーソフト
```

### 1st self-reply (`208/280`)
```text
日本語README: https://github.com/pedronalis/rpv/blob/main/README.ja.md
最新版 (Windows / Linux): https://github.com/pedronalis/rpv/releases/latest
1440p比較スライダー: https://pedronalis.github.io/rpv/
映像出典: Tears of Steel (Blender Foundation, CC BY 3.0, mango.blender.org)
```

## 3. Comentário curto `v1.0.0` em `ruanyf/weekly#14290` (já aberta)

```text
更新至 v1.0.0（GPL-3.0-or-later，Rust + Vulkan 1.3，无 FFmpeg）：

- 修复 Camera 模式（基于 RIFE 4.26 的 RIFE-Canvas）镜头平移时的局部抖动。
- 新增 `--help`/`--version`（无 Vulkan 驱动时也能返回 0），并在 Windows 缺少 Vulkan 1.3 时弹出提示窗口。
- 支持 43 种本地视频/音频格式（电影、剧集、动画、音乐），并补充 Kodi 本地播放器配置指南。

最新下载：https://github.com/pedronalis/rpv/releases/latest
中文说明：https://github.com/pedronalis/rpv/blob/main/README.zh-CN.md
```

## 4. Comentário curto `v1.0.0` em `521xueweihan/HelloGitHub#4947` (já aberta)

```text
补充 v1.0.0 更新（GPL-3.0-or-later，Rust + Vulkan 1.3，零 FFmpeg）：

修复了 Camera 模式下（RIFE-Canvas，基于 RIFE 4.26）的画面抖动，增加了无需 Vulkan 即可返回 0 的 `--help`/`--version` 参数，以及 Windows 缺少 Vulkan 1.3 时的弹窗提示。支持 43 种本地音视频格式（电影、剧集、动画、音乐），目前实测硬件仍限于 RTX 3080 Ti（Linux Wayland）。

最新版：https://github.com/pedronalis/rpv/releases/latest
中文 README：https://github.com/pedronalis/rpv/blob/main/README.zh-CN.md
```
