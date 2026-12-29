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
- **Anime restoration (`rpv-restore2x-anime-v3`):** In-house architecture and
  weights trained offline by `rpv` using synthetic degradations and
  [Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN)
  (`realesr-animevideov3.pth`, **BSD-3-Clause**) as the sole offline teacher.
  Neither the teacher's runtime code, shaders, nor weight files are bundled with
  `rpv`. `rpv-restore2x-anime-v3` contains no `CC BY-NC-SA 4.0` or
  non-commercial dependencies, making the shipped weights fully FOSS-compatible
  alongside the GPL-3.0-or-later source code. See
  [packaging/models/rpv-restore2x-anime-v3.provenance.json](packaging/models/rpv-restore2x-anime-v3.provenance.json).

## Bundled Fonts and Build Tooling

- **Newsreader (`Newsreader-VF.ttf`, `Newsreader-Italic-VF.ttf`):** Copyright
  Production Type, licensed under the **SIL Open Font License 1.1**.
- **Geist (`site/assets/fonts/geist.woff2`, website only):** Copyright 2024 The
  Geist Project Authors, licensed under the **SIL Open Font License 1.1**.
- **Inno Setup** (Windows installer compiler, build-time only): Inno Setup
  License (`https://jrsoftware.org/isinfo.php`).
