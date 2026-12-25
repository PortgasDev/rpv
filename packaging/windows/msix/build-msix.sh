#!/usr/bin/env bash
set -euo pipefail

# Stage and package an MSIX bundle for Microsoft Store submission.
# Usage:
#   MSIX_PUBLISHER="CN=..." MSIX_VERSION="0.5.0.0" ./build-msix.sh /path/to/rpv.exe [out.msix]
#
# In Microsoft Store packages, auto-update is forced to "no" because Store
# owns app updates (Microsoft Store Policy 10.2.2).

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"

RPV_EXE="${1:-}"
OUT_MSIX="${2:-$SCRIPT_DIR/rpv.msix}"
MSIX_PUBLISHER="${MSIX_PUBLISHER:-CN=PLACEHOLDER-PARTNER-CENTER-PUBLISHER}"
MSIX_NAME="${MSIX_NAME:-pedronalis.rpv}"
MSIX_VERSION="${MSIX_VERSION:-0.5.0.0}"

if [ -z "$RPV_EXE" ] || [ ! -f "$RPV_EXE" ]; then
  echo "Usage: $0 /path/to/rpv.exe [output.msix]" >&2
  exit 2
fi

if [ "${ALLOW_PLACEHOLDER_PUBLISHER:-0}" != "1" ] && [[ "$MSIX_PUBLISHER" == *PLACEHOLDER* ]]; then
  echo "ERROR: Set MSIX_PUBLISHER to your Microsoft Partner Center CN=... value (or ALLOW_PLACEHOLDER_PUBLISHER=1 for dry-run staging)." >&2
  exit 1
fi

STAGE="$(mktemp -d "${TMPDIR:-/tmp}/rpv-msix-stage.XXXXXX")"
trap 'rm -rf "$STAGE"' EXIT

mkdir -p "$STAGE/bin" "$STAGE/Assets" "$STAGE/share/rpv/models"
cp -f "$RPV_EXE" "$STAGE/bin/rpv.exe"
cp -f "$SCRIPT_DIR/Assets/"*.png "$STAGE/Assets/"
cp -f "$REPO_ROOT/packaging/models/"* "$STAGE/share/rpv/models/"

# Copy default config and disable self-updates for Microsoft Store compliance.
sed 's/^auto-update=.*/auto-update=no/' "$REPO_ROOT/packaging/rpv.conf" >"$STAGE/share/rpv/rpv.conf"
if ! grep -q '^auto-update=no$' "$STAGE/share/rpv/rpv.conf"; then
  printf '\nauto-update=no\n' >>"$STAGE/share/rpv/rpv.conf"
fi
printf 'msix\n' >"$STAGE/share/rpv/managed-package"

# Render AppxManifest.xml with caller-supplied identity fields.
python3 - "$SCRIPT_DIR/AppxManifest.xml" "$STAGE/AppxManifest.xml" "$MSIX_NAME" "$MSIX_PUBLISHER" "$MSIX_VERSION" <<'PY'
import sys, xml.etree.ElementTree as ET
src, dst, name, pub, ver = sys.argv[1:]
text = open(src, 'r', encoding='utf-8').read()
text = text.replace('Name="pedronalis.rpv"', f'Name="{name}"', 1)
text = text.replace('Publisher="CN=PLACEHOLDER-PARTNER-CENTER-PUBLISHER"', f'Publisher="{pub}"', 1)
text = text.replace('Version="0.5.0.0"', f'Version="{ver}"', 1)
ET.fromstring(text)
open(dst, 'w', encoding='utf-8').write(text)
PY

if command -v makeappx.exe >/dev/null 2>&1; then
  makeappx.exe pack /d "$STAGE" /p "$OUT_MSIX" /o
  echo "Built $OUT_MSIX with makeappx.exe"
elif command -v makemsix >/dev/null 2>&1; then
  makemsix pack -d "$STAGE" -p "$OUT_MSIX"
  echo "Built $OUT_MSIX with makemsix"
else
  echo "Staged successfully at $STAGE (no makeappx.exe or makemsix found in PATH)." >&2
  echo "On Windows SDK: makeappx.exe pack /d <stage> /p $OUT_MSIX /o" >&2
  echo "On Linux (msix-packaging): makemsix pack -d <stage> -p $OUT_MSIX" >&2
  exit 1
fi
