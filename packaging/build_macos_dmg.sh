#!/usr/bin/env bash
set -euo pipefail

# Build Retype.app and a drag-to-Applications .dmg on macOS for the native Rust binary.
# Optional signing/notarization env vars:
#   MACOS_SIGN_IDENTITY   - Developer ID Application identity (falls back to ad-hoc "-")
#   APPLE_ID, APPLE_APP_PASSWORD, APPLE_TEAM_ID - for xcrun notarytool submit + staple

log() {
  printf '[%s] ==> %s\n' "$(date -u '+%Y-%m-%dT%H:%M:%SZ')" "$*"
}

run_with_timeout() {
  local timeout_secs="$1"
  shift
  python3 - "$timeout_secs" "$@" <<'PY'
import os
import signal
import subprocess
import sys

timeout = float(sys.argv[1])
cmd = sys.argv[2:]
proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, start_new_session=True)
try:
    sys.exit(proc.wait(timeout=timeout))
except subprocess.TimeoutExpired:
    sys.stderr.write(f"Error: command timed out after {timeout:.0f}s: {' '.join(cmd)}\n")
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    sys.exit(124)
PY
}

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

VERSION="${RETYPE_VERSION:-$(awk -F'"' '/^version[[:space:]]*=[[:space:]]*"/ { print $2; exit }' Cargo.toml)}"
VERSION="${VERSION#v}"
if [[ -z "$VERSION" ]]; then
  echo "Error: could not determine version from Cargo.toml" >&2
  exit 1
fi

ARCH="${1:-$(uname -m)}"
case "$ARCH" in
  arm64|aarch64|aarch64-apple-darwin)
    ARCH_LABEL="arm64"
    RUST_TARGET="aarch64-apple-darwin"
    CLANG_ARCH="arm64"
    ;;
  x86_64|amd64|x64|x86_64-apple-darwin)
    ARCH_LABEL="x64"
    RUST_TARGET="x86_64-apple-darwin"
    CLANG_ARCH="x86_64"
    ;;
  *)
    echo "Error: unsupported macOS architecture '$ARCH'" >&2
    exit 1
    ;;
esac

if [[ -n "${RETYPE_BIN:-}" ]]; then
  BIN_SRC="$RETYPE_BIN"
elif [[ -x "$REPO_ROOT/target/${RUST_TARGET}/release/retype" ]]; then
  BIN_SRC="$REPO_ROOT/target/${RUST_TARGET}/release/retype"
elif [[ -x "$REPO_ROOT/target/release/retype" && "$(uname -m)" == "$CLANG_ARCH" ]]; then
  BIN_SRC="$REPO_ROOT/target/release/retype"
else
  log "Building native Rust binary for ${RUST_TARGET}..."
  cargo build --release --target "$RUST_TARGET" --manifest-path "$REPO_ROOT/Cargo.toml"
  BIN_SRC="$REPO_ROOT/target/${RUST_TARGET}/release/retype"
fi

if [[ ! -x "$BIN_SRC" ]]; then
  echo "Error: compiled binary not found at $BIN_SRC" >&2
  exit 1
fi

if [[ ! -f "$REPO_ROOT/models/char_lm_en.npz" ]]; then
  echo "Error: models/ directory is missing required model files" >&2
  exit 1
fi

ICON_DIR="${RETYPE_ICON_DIR:-$REPO_ROOT/build/icons}"
log "Generating Retype icons..."
python3 "$REPO_ROOT/packaging/make_icons.py" "$ICON_DIR"

log "Assembling Retype.app bundle (${ARCH_LABEL}, v${VERSION})..."
APP_BUNDLE="$REPO_ROOT/dist/Retype.app"
APP_EXE="$APP_BUNDLE/Contents/MacOS/Retype"
rm -rf "$APP_BUNDLE"
mkdir -p \
  "$APP_BUNDLE/Contents/MacOS" \
  "$APP_BUNDLE/Contents/Resources/models"

# Install the native Rust binary directly as CFBundleExecutable ("Retype").
# src/main.rs handles Finder/LaunchServices no-arg & -psn_* launches directly,
# and src/config.rs resolves ../Resources/models relative to Contents/MacOS/Retype.
# Keeping a single executable also avoids case-insensitive APFS collisions between
# "Retype" and "retype".
install -m 0755 "$BIN_SRC" "$APP_EXE"
cp -a "$REPO_ROOT/models/." "$APP_BUNDLE/Contents/Resources/models/"
install -m 0644 "$ICON_DIR/retype.icns" "$APP_BUNDLE/Contents/Resources/retype.icns"

cat > "$APP_BUNDLE/Contents/Info.plist" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>CFBundleDevelopmentRegion</key>
  <string>en</string>
  <key>CFBundleDisplayName</key>
  <string>Retype</string>
  <key>CFBundleExecutable</key>
  <string>Retype</string>
  <key>CFBundleIconFile</key>
  <string>retype</string>
  <key>CFBundleIdentifier</key>
  <string>me.uriv.retype</string>
  <key>CFBundleInfoDictionaryVersion</key>
  <string>6.0</string>
  <key>CFBundleName</key>
  <string>Retype</string>
  <key>CFBundlePackageType</key>
  <string>APPL</string>
  <key>CFBundleShortVersionString</key>
  <string>${VERSION}</string>
  <key>CFBundleVersion</key>
  <string>${VERSION}</string>
  <key>LSMinimumSystemVersion</key>
  <string>12.0</string>
  <key>LSUIElement</key>
  <true/>
  <key>NSHighResolutionCapable</key>
  <true/>
</dict>
</plist>
EOF

log "Verifying bundle structure, binary integrity, and architecture..."
FILE_OUT="$(file "$APP_EXE")"
echo "$FILE_OUT"
case "$FILE_OUT" in
  *"$CLANG_ARCH"*) ;;
  *)
    echo "Error: expected $CLANG_ARCH Mach-O executable at $APP_EXE" >&2
    exit 1
    ;;
esac
SRC_SIZE="$(wc -c < "$BIN_SRC" | tr -d ' ')"
APP_SIZE="$(wc -c < "$APP_EXE" | tr -d ' ')"
if [[ "$SRC_SIZE" != "$APP_SIZE" ]]; then
  echo "Error: bundled binary size mismatch (src=${SRC_SIZE}, app=${APP_SIZE})" >&2
  exit 1
fi
test -f "$APP_BUNDLE/Contents/Resources/models/char_lm_en.npz"

if [[ -n "${MACOS_SIGN_IDENTITY:-}" ]]; then
  log "Code-signing Retype.app with Developer ID..."
  run_with_timeout 120 codesign --force --options runtime --timestamp \
    --entitlements "$REPO_ROOT/packaging/macos_entitlements.plist" \
    --sign "$MACOS_SIGN_IDENTITY" "$APP_BUNDLE"
else
  log "Ad-hoc signing Retype.app (set MACOS_SIGN_IDENTITY for Developer ID signing)..."
  run_with_timeout 120 codesign --force --sign - "$APP_BUNDLE"
fi

log "Verifying code signature..."
run_with_timeout 60 codesign --verify --deep --strict --verbose=2 "$APP_BUNDLE"

if [[ "$(uname -m)" == "$CLANG_ARCH" ]]; then
  log "Smoke-testing signed Retype.app binary..."
  # Run outside REPO_ROOT with RETYPE_MODELS_DIR unset so bundle-relative model lookup is exercised.
  SMOKE_VER="$(cd /tmp && unset RETYPE_MODELS_DIR && run_with_timeout 30 "$APP_EXE" --version)"
  echo "$SMOKE_VER"
  [[ "$SMOKE_VER" == *"$VERSION"* ]] || { echo "Smoke test failed (expected $VERSION): $SMOKE_VER" >&2; exit 1; }
  SMOKE_HE="$(cd /tmp && unset RETYPE_MODELS_DIR && run_with_timeout 30 "$APP_EXE" test "akuo gkho")"
  [[ "$SMOKE_HE" == *"שלום"* ]] || { echo "Smoke test failed (expected שלום): $SMOKE_HE" >&2; exit 1; }
  SMOKE_EN="$(cd /tmp && unset RETYPE_MODELS_DIR && run_with_timeout 30 "$APP_EXE" test "יקךךם")"
  [[ "$SMOKE_EN" == *"hello"* ]] || { echo "Smoke test failed (expected hello): $SMOKE_EN" >&2; exit 1; }
else
  log "Skipping runtime smoke test (cross-built $CLANG_ARCH on $(uname -m) host)"
fi

DMG_NAME="Retype-v${VERSION}-macos-${ARCH_LABEL}.dmg"
DMG_PATH="$REPO_ROOT/dist/${DMG_NAME}"
DMG_WORK="$(mktemp -d "${TMPDIR:-/tmp}/retype-dmg.XXXXXX")"
RW_DMG="$DMG_WORK/Retype-rw.dmg"
MOUNT_DIR="$DMG_WORK/mnt"
MOUNTED=0

detach_mount() {
  local mnt="$1"
  if [[ "$MOUNTED" -ne 1 ]]; then
    return 0
  fi
  local attempt
  for attempt in 1 2 3; do
    if run_with_timeout 60 hdiutil detach "$mnt" >/dev/null 2>&1; then
      MOUNTED=0
      return 0
    fi
    sleep 2
  done
  if run_with_timeout 60 hdiutil detach -force "$mnt" >/dev/null 2>&1; then
    MOUNTED=0
    return 0
  fi
  return 1
}

cleanup() {
  set +e
  if [[ "$MOUNTED" -eq 1 ]]; then
    detach_mount "$MOUNT_DIR" || true
  fi
  rm -rf "$DMG_WORK"
}
trap cleanup EXIT INT TERM

rm -f "$DMG_PATH"
mkdir -p "$MOUNT_DIR"

APP_MB="$(du -sm "$APP_BUNDLE" | awk '{print $1}')"
DMG_SIZE_MB="$(( APP_MB + 32 ))"
if (( DMG_SIZE_MB < 48 )); then
  DMG_SIZE_MB=48
fi

log "Creating RW disk image (${DMG_SIZE_MB}MB HFS+)..."
run_with_timeout 180 hdiutil create \
  -size "${DMG_SIZE_MB}m" \
  -fs HFS+ \
  -volname "Retype" \
  -ov \
  "$RW_DMG"

log "Mounting RW disk image at $MOUNT_DIR..."
run_with_timeout 120 hdiutil attach \
  -readwrite \
  -nobrowse \
  -noverify \
  -noautoopen \
  -mountpoint "$MOUNT_DIR" \
  "$RW_DMG"
MOUNTED=1

log "Copying Retype.app and /Applications symlink into mounted volume..."
touch "$MOUNT_DIR/.metadata_never_index"
ditto "$APP_BUNDLE" "$MOUNT_DIR/Retype.app"
ln -s /Applications "$MOUNT_DIR/Applications"
sync

log "Detaching RW disk image..."
if ! detach_mount "$MOUNT_DIR"; then
  echo "Error: failed to detach $MOUNT_DIR" >&2
  exit 1
fi

log "Converting RW image to compressed UDZO DMG ($DMG_PATH)..."
run_with_timeout 180 hdiutil convert \
  "$RW_DMG" \
  -format UDZO \
  -imagekey zlib-level=9 \
  -ov \
  -o "$DMG_PATH"

if [[ -n "${MACOS_SIGN_IDENTITY:-}" ]]; then
  log "Code-signing $DMG_NAME..."
  run_with_timeout 120 codesign --force --timestamp --sign "$MACOS_SIGN_IDENTITY" "$DMG_PATH"
fi

if [[ -n "${APPLE_ID:-}" && -n "${APPLE_APP_PASSWORD:-}" && -n "${APPLE_TEAM_ID:-}" && -n "${MACOS_SIGN_IDENTITY:-}" ]]; then
  log "Submitting $DMG_NAME for Apple notarization (timeout 15m)..."
  run_with_timeout 960 xcrun notarytool submit "$DMG_PATH" \
    --apple-id "$APPLE_ID" \
    --password "$APPLE_APP_PASSWORD" \
    --team-id "$APPLE_TEAM_ID" \
    --timeout 15m \
    --wait
  log "Stapling notarization ticket to $DMG_NAME..."
  run_with_timeout 120 xcrun stapler staple "$DMG_PATH"
fi

ls -lh "$DMG_PATH"
log "Done: $DMG_PATH"
