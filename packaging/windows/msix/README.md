# Microsoft Store MSIX Packaging

This folder holds the MSIX manifest, Store visual assets, and staging script for publishing `rpv` on the Microsoft Store.

## Why Microsoft Store

- **Free individual registration:** Microsoft Partner Center offers free individual developer accounts (no registration fee, Brazil eligible since 2025).
- **Zero SmartScreen warning:** Microsoft signs submitted MSIX packages directly, removing the unsigned-installer warning users hit with standalone `rpv-setup.exe`.
- **Automatic `winget` distribution:** Store apps are discoverable via `winget install --source msstore` without waiting on manual community PR merges.

## Required Partner Center setup

1. Create an individual account at https://partner.microsoft.com/dashboard and reserve the app name `rpv`.
2. Copy your exact **Package/Identity/Name** and **Package/Identity/Publisher** (`CN=...`) from *Product management → Product identity*.
3. Set the Store **Privacy policy URL** to: `https://pedronalis.github.io/rpv/privacy.html`.
4. Note the `runFullTrust` restricted capability justification: `rpv` is a native desktop Rust + Vulkan 1.3 video player packaged from an existing Win32 binary.

## Building the package

```bash
MSIX_NAME="your-identity-name" \
MSIX_PUBLISHER="CN=your-partner-center-cn" \
MSIX_VERSION="0.5.0.0" \
./build-msix.sh /path/to/rpv.exe rpv-0.5.0.msix
```

- On Windows, install the Windows SDK (`makeappx.exe` is included).
- On Linux, use `makemsix` from Microsoft's `msix-packaging` toolset.
- `build-msix.sh` automatically rewrites `rpv.conf` to `auto-update=no` so updates come exclusively from Microsoft Store (Policy 10.2.2).

## Assets

All Store icons in `Assets/` are generated on `#0b0b0c` from `assets/icon/rpv-512.png`:

- `Square44x44Logo.png` (44×44)
- `StoreLogo.png` (50×50)
- `Square150x150Logo.png` (150×150)
- `Wide310x150Logo.png` (310×150)
- `SplashScreen.png` (620×300)
