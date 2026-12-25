# Flathub Submission Notes

## Policy compliance (including September 2026 GenAI rule)

- **Human-authored submission:** Flathub's GenAI submission policy allows upstream applications that used AI coding assistants (with clear disclosure), but the Flathub manifest, metadata edits, and submission PR conversation must be written and reviewed directly by a human maintainer.
- **No self-updating or unnecessary network permission:** `rpv.conf` is rewritten to `auto-update=no` during the Flatpak build so Flathub manages updates, allowing `--share=network` to be omitted from `finish-args`.
- **License clarity:** Main repository code is `GPL-3.0-or-later`; bundled RIFE 4.26 weights are MIT-licensed.

## Generating offline Cargo sources

Flathub builds run without internet access. Before opening the PR against `flathub/flathub`:

```bash
python3 flatpak-cargo-generator.py ../../Cargo.lock -o cargo-sources.json
```

Place `cargo-sources.json` alongside `io.github.pedronalis.rpv.yml` (pinned to the exact release tag and commit) in the Flathub submission repository.

## Local verification checklist

1. `appstreamcli validate --no-net packaging/linux/rpv.appdata.xml`
2. Build locally: `flatpak-builder --force-clean --user --install-deps-from=flathub build-dir io.github.pedronalis.rpv.yml`
3. Run `flatpak-builder-lint` on the manifest and built repo.
4. Test launching a local file via the XDG Desktop Portal file chooser (with `--filesystem=xdg-videos:ro` and host files picked through the portal).
5. Test on **Steam Deck (Gaming Mode + Desktop Discover)** to verify Vulkan 1.3 driver selection, controller/mouse controls, and audio via PulseAudio/PipeWire socket.
