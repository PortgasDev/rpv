# Code signing policy

The Windows files (`rpv-setup.exe`, `rpv-inno.exe` and the `rpv.exe` inside `rpv-windows-x86_64.zip`) are built by the [Windows release workflow](../.github/workflows/windows-release.yml) on GitHub Actions, from this repository only: the Rust source, the network weights in `packaging/models`, and Inno Setup from a container image pinned by digest.

Team roles:

- Committers and reviewers: [Pedro Guina Saltareli](https://github.com/pedronalis)
- Approvers: [Pedro Guina Saltareli](https://github.com/pedronalis)

Every release is approved by hand before its files are published.

Privacy: rpv has no telemetry and no account. Its only network connection is the update check, which asks `api.github.com` for this repository's latest release when the player opens (at most once an hour) and when the Settings panel opens. A new version is downloaded only when you choose to install it. Turn off Auto-update in Settings, or set `auto-update=no` in `rpv.conf`, and rpv makes no network connection.

Third-party parts shipped in the Windows files: the [RIFE 4.26](https://github.com/hzwer/Practical-RIFE) weights (MIT) and the [Inno Setup](https://jrsoftware.org/isinfo.php) installer engine (Inno Setup License).
