# Flathub Submission Notes (Human-Only Track)

## Why `io.github.pedronalis.rpv.yml` is intentionally absent

Flathub's official policy strictly forbids AI-generated or AI-assisted Flatpak manifests, PR bodies, commit messages, review comments, and linter-exception replies (`docs.flathub.org/docs/for-app-authors/requirements`). Disclosure does **not** exempt the manifest itself.

Because an earlier local draft manifest was created with AI assistance, it was intentionally deleted before release. Any future Flathub submission must be authored, committed, submitted, and discussed **100% by hand by Pedro** after `v0.5.1` and the `D+30` audit (`>= 2027-01-24`).

## Upstream AI & license disclosure requirements

- **Upstream AI extent:** Disclose accurately that `1,191 / 1,940` commits (`61.4%`) on `origin/main` include `Co-Authored-By: Claude` trailers under human specification, Khronos Vulkan validation, isolated 165 Hz pacing captures, and manual visual checks. Note that acceptance remains discretionary.
- **No self-updating or unnecessary network permission:** Rewrite `rpv.conf` to `auto-update=no` during the Flatpak build so Flathub manages updates (runtime `managed_package()` also detects `FLATPAK_ID`), allowing `--share=network` to be omitted from `finish-args`.
- **License clarity:** Engine code and WGSL shaders are `GPL-3.0-or-later`; bundled `RIFE 4.26` weights are MIT; `rpv-restore2x-anime-v2` was trained offline with `AnimeJaNai SD Compact` (`CC BY-NC-SA 4.0`) and `Real-ESRGAN` (`BSD-3-Clause`) teacher outputs (neither teacher shipped). See `THIRD_PARTY_NOTICES.md`.

## Generating offline Cargo sources (human-run)

Flathub builds run without internet access. Before opening the PR against `flathub/flathub`:

```bash
python3 flatpak-cargo-generator.py ../../Cargo.lock -o cargo-sources.json
```

Place `cargo-sources.json` alongside your hand-written `io.github.pedronalis.rpv.yml` (pinned to the exact release tag and commit) in the Flathub submission repository.

## Local verification checklist

1. `appstreamcli validate --no-net packaging/linux/rpv.appdata.xml`
2. Build locally: `flatpak-builder --force-clean --user --install-deps-from=flathub build-dir io.github.pedronalis.rpv.yml`
3. Run `flatpak-builder-lint` on the manifest and built repo.
4. Test launching a local file via the XDG Desktop Portal file chooser (with `--filesystem=xdg-videos:ro` and host files picked through the portal).
5. Test on **Steam Deck (Gaming Mode + Desktop Discover)** to verify Vulkan 1.3 driver selection, controller/mouse controls, and audio via PulseAudio/PipeWire socket.
