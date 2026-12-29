# Third-Party Notices and Model Provenance

This document tracks the licensing and provenance of third-party assets,
model weights, and offline training teachers associated with `rpv`.

## Shipped Application Code and Shaders

- **`rpv` Rust engine and WGSL shaders:** Licensed under the GNU General Public
  License v3.0 or later (`GPL-3.0-or-later`). See [LICENSE](LICENSE).

## Shipped Model Weights

- **RIFE 4.26 (`rife426`):** Derived from
  [hzwer/Practical-RIFE](https://github.com/hzwer/Practical-RIFE), licensed
  under the **MIT License**. Executed on `rpv`'s own Vulkan/WGSL compute code.
- **Anime restoration (`rpv-restore2x-anime-v2`):** In-house architecture and
  weights trained offline by `rpv`. Offline distillation used outputs from:
  - [AnimeJaNai](https://github.com/the-database/mpv-upscale-2x_animejanai)
    (**CC BY-NC-SA 4.0** — non-commercial attribution/share-alike notice).
  - [Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN)
    (**BSD-3-Clause**).
  Neither teacher's runtime code, shaders, nor weight files are bundled with
  `rpv`. Because distillation involved a CC BY-NC-SA 4.0 teacher, users and
  redistributors should treat `rpv-restore2x-anime-v2` weights separately from
  the GPL-3.0-or-later source code when evaluating commercial redistribution.

## Bundled Fonts and Build Tooling

- **Newsreader (`Newsreader-VF.ttf`, `Newsreader-Italic-VF.ttf`):** Copyright
  Production Type, licensed under the **SIL Open Font License 1.1**.
- **Geist (`site/assets/fonts/geist.woff2`, website only):** Copyright 2024 The
  Geist Project Authors, licensed under the **SIL Open Font License 1.1**.
- **Inno Setup** (Windows installer compiler, build-time only): Inno Setup
  License (`https://jrsoftware.org/isinfo.php`).
