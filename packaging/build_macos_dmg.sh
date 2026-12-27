#!/usr/bin/env bash
set -euo pipefail

# Build Retype.app and a drag-to-Applications .dmg on macOS for the native Rust binary.
# Optional signing/notarization env vars:
#   MACOS_SIGN_IDENTITY   - Developer ID Application identity (falls back to ad-hoc "-")
#   APPLE_ID, APPLE_APP_PASSWORD, APPLE_TEAM_ID - for xcrun notarytool submit + staple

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
  echo "==> Building native Rust binary for ${RUST_TARGET}..."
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
echo "==> Generating Retype icons..."
python3 "$REPO_ROOT/packaging/make_icons.py" "$ICON_DIR"

APP_BUNDLE="$REPO_ROOT/dist/Retype.app"
rm -rf "$APP_BUNDLE"
mkdir -p \
  "$APP_BUNDLE/Contents/MacOS" \
  "$APP_BUNDLE/Contents/Resources/models"

# Copy native Rust binary and bundled models into the app bundle.
install -m 0755 "$BIN_SRC" "$APP_BUNDLE/Contents/MacOS/retype"
cp -a "$REPO_ROOT/models/." "$APP_BUNDLE/Contents/Resources/models/"
install -m 0644 "$ICON_DIR/retype.icns" "$APP_BUNDLE/Contents/Resources/retype.icns"

# Compile a tiny native Mach-O launcher as CFBundleExecutable so double-clicking
# Retype.app sets RETYPE_MODELS_DIR=../Resources/models and execs `retype run`
# cleanly without opening Terminal or tripping codesign/notarization on scripts.
LAUNCHER_SRC="$REPO_ROOT/build/macos_launcher.c"
mkdir -p "$REPO_ROOT/build"
cat > "$LAUNCHER_SRC" <<'EOF'
#include <limits.h>
#include <mach-o/dyld.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

int main(int argc, char *argv[]) {
    char exe[PATH_MAX];
    uint32_t size = (uint32_t)sizeof(exe);
    if (_NSGetExecutablePath(exe, &size) != 0) {
        fprintf(stderr, "retype: failed to resolve executable path\n");
        return 1;
    }

    char resolved[PATH_MAX];
    const char *base = realpath(exe, resolved) ? resolved : exe;
    char dir[PATH_MAX];
    if (snprintf(dir, sizeof(dir), "%s", base) >= (int)sizeof(dir)) {
        fprintf(stderr, "retype: executable path too long\n");
        return 1;
    }

    char *slash = strrchr(dir, '/');
    if (slash) {
        *slash = '\0';
    }

    char models[PATH_MAX];
    if (snprintf(models, sizeof(models), "%s/../Resources/models", dir) < (int)sizeof(models)) {
        setenv("RETYPE_MODELS_DIR", models, 0);
    }

    char bin[PATH_MAX];
    if (snprintf(bin, sizeof(bin), "%s/retype", dir) >= (int)sizeof(bin)) {
        fprintf(stderr, "retype: binary path too long\n");
        return 1;
    }

    /* Finder / LaunchServices passes no args (or legacy -psn_*). */
    if (argc <= 1 || strncmp(argv[1], "-psn_", 5) == 0) {
        char *run_argv[] = { bin, "run", NULL };
        execv(bin, run_argv);
    } else {
        char **fwd = calloc((size_t)argc + 1, sizeof(char *));
        if (!fwd) {
            return 1;
        }
        fwd[0] = bin;
        for (int i = 1; i < argc; i++) {
            fwd[i] = argv[i];
        }
        fwd[argc] = NULL;
        execv(bin, fwd);
    }

    perror("retype: execv");
    return 127;
}
EOF

echo "==> Compiling native macOS launcher ($CLANG_ARCH)..."
cc -O2 -Wall -Wextra -arch "$CLANG_ARCH" "$LAUNCHER_SRC" -o "$APP_BUNDLE/Contents/MacOS/Retype"
chmod 0755 "$APP_BUNDLE/Contents/MacOS/Retype"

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

echo "==> Verifying bundle structure and architectures..."
file "$APP_BUNDLE/Contents/MacOS/Retype" "$APP_BUNDLE/Contents/MacOS/retype"
test -f "$APP_BUNDLE/Contents/Resources/models/char_lm_en.npz"

if [[ "$(uname -m)" == "$CLANG_ARCH" ]]; then
  echo "==> Smoke-testing bundled Retype.app launcher..."
  "$APP_BUNDLE/Contents/MacOS/Retype" --version
  SMOKE_HE="$("$APP_BUNDLE/Contents/MacOS/Retype" test "akuo gkho")"
  [[ "$SMOKE_HE" == *"שלום"* ]] || { echo "Smoke test failed (expected שלום): $SMOKE_HE" >&2; exit 1; }
  SMOKE_EN="$("$APP_BUNDLE/Contents/MacOS/Retype" test "יקךךם")"
  [[ "$SMOKE_EN" == *"hello"* ]] || { echo "Smoke test failed (expected hello): $SMOKE_EN" >&2; exit 1; }
else
  echo "==> Skipping runtime smoke test (cross-built $CLANG_ARCH on $(uname -m) host)"
fi

if [[ -n "${MACOS_SIGN_IDENTITY:-}" ]]; then
  echo "==> Code-signing Retype.app with Developer ID..."
  codesign --force --options runtime --timestamp \
    --entitlements "$REPO_ROOT/packaging/macos_entitlements.plist" \
    --sign "$MACOS_SIGN_IDENTITY" "$APP_BUNDLE/Contents/MacOS/retype"
  codesign --force --options runtime --timestamp \
    --entitlements "$REPO_ROOT/packaging/macos_entitlements.plist" \
    --sign "$MACOS_SIGN_IDENTITY" "$APP_BUNDLE"
else
  echo "==> Ad-hoc signing Retype.app (set MACOS_SIGN_IDENTITY for Developer ID signing)..."
  codesign --force --sign - "$APP_BUNDLE/Contents/MacOS/retype"
  codesign --force --sign - "$APP_BUNDLE"
fi

codesign --verify --deep --strict --verbose=2 "$APP_BUNDLE"

DMG_NAME="Retype-v${VERSION}-macos-${ARCH_LABEL}.dmg"
DMG_PATH="$REPO_ROOT/dist/${DMG_NAME}"
STAGE_DIR="$REPO_ROOT/build/dmg-stage"
rm -rf "$STAGE_DIR" "$DMG_PATH"
mkdir -p "$STAGE_DIR"

cp -R "$APP_BUNDLE" "$STAGE_DIR/Retype.app"
ln -s /Applications "$STAGE_DIR/Applications"

echo "==> Creating $DMG_PATH..."
hdiutil create \
  -volname "Retype" \
  -srcfolder "$STAGE_DIR" \
  -ov \
  -format UDZO \
  "$DMG_PATH"

if [[ -n "${MACOS_SIGN_IDENTITY:-}" ]]; then
  codesign --force --timestamp --sign "$MACOS_SIGN_IDENTITY" "$DMG_PATH"
fi

if [[ -n "${APPLE_ID:-}" && -n "${APPLE_APP_PASSWORD:-}" && -n "${APPLE_TEAM_ID:-}" && -n "${MACOS_SIGN_IDENTITY:-}" ]]; then
  echo "==> Submitting $DMG_NAME for Apple notarization..."
  xcrun notarytool submit "$DMG_PATH" \
    --apple-id "$APPLE_ID" \
    --password "$APPLE_APP_PASSWORD" \
    --team-id "$APPLE_TEAM_ID" \
    --wait
  xcrun stapler staple "$DMG_PATH"
fi

ls -lh "$DMG_PATH"
echo "==> Done: $DMG_PATH"
