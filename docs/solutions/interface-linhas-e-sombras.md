# Interface: rows that scroll, packaged builds and shades in the picture (28/12)

## A row that takes no click still has click areas

- `Rows::end` notes how many items and click areas the page holds when a row closes, and
  `Rows::show` slices by those numbers. Shortening `p.items` or `p.hits` after it makes the
  slice run past the end and the player goes down while drawing the panel.
- The locked update row did that: opening the settings closed the player in every build its
  package manager updates. A locked row now draws areas with `Action::Inside`, which do nothing.
- `update::managed_package()` is read once per process. On Linux, `FLATPAK_ID=x rpv` draws what
  Flatpak, Microsoft Store and AUR builds draw, with no package to build. The test
  `every_screen_draws_in_a_build_its_package_manager_updates` runs the other one again that way.

## `--lib` does not build the engine

- `main.rs`, `gpu.rs` and `gpu_*.rs` belong to the binary: their tests only run with
  `cargo test -p rpv --bin rpv` (2 s). A wrong test stayed in the branch for hours because only
  `--lib` was run.

## Shades under the subtitles are part of the encoded picture

- The bar's shades go on the linear canvas so the subtitles stay on top of them. Whatever reads
  the encoded picture (screenshot, the start screen's card) has them too: call
  `Gpu::clean_encoded` first.
- It starts from the clean canvas kept of the picture on screen. With none kept (A/B curtain,
  deinterlacing, a full card), `Gpu::lift_shades` puts the shades over the picture on the next
  draw and the screenshot waits for it, up to 500 ms.

## Small windows

- Under 760 px of height the text is at its floor while the columns keep shrinking: check the
  widest language (Portuguese) at 1280x720, 640x360 and 480x270, not only the design's size.
- Two click areas that overlap go to the last one pushed: each choice takes half of the gap to
  its neighbour, no more.
