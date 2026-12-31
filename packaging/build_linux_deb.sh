#!/usr/bin/env bash
set -euo pipefail

# Build Debian/Ubuntu .deb package for the native Rust `retype` binary
# (no-terminal install via Software Center / apt, plus udev + systemd user service).

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

VERSION="${RETYPE_VERSION:-$(awk -F'"' '/^version[[:space:]]*=[[:space:]]*"/ { print $2; exit }' Cargo.toml)}"
VERSION="${VERSION#v}"
if [[ -z "$VERSION" ]]; then
  echo "Error: could not determine version from Cargo.toml" >&2
  exit 1
fi

ARCH="${1:-$(dpkg --print-architecture 2>/dev/null || uname -m)}"
case "$ARCH" in
  x86_64|amd64) DEB_ARCH="amd64" ;;
  aarch64|arm64) DEB_ARCH="arm64" ;;
  *) DEB_ARCH="$ARCH" ;;
esac

RETYPE_BIN="${RETYPE_BIN:-target/release/retype}"
if [[ ! -x "$RETYPE_BIN" ]]; then
  echo "==> Building release binary ($RETYPE_BIN)..."
  cargo build --release --manifest-path "$REPO_ROOT/Cargo.toml"
fi

if [[ ! -x "$RETYPE_BIN" ]]; then
  echo "Error: compiled binary not found at $RETYPE_BIN" >&2
  exit 1
fi

if [[ ! -f "$REPO_ROOT/models/char_lm_en.npz" ]]; then
  echo "Error: models/ directory is missing required model files" >&2
  exit 1
fi

echo "==> Smoke-testing native Rust binary ($VERSION, $DEB_ARCH)..."
"$RETYPE_BIN" --version
SMOKE_HE="$(RETYPE_MODELS_DIR="$REPO_ROOT/models" "$RETYPE_BIN" test "akuo gkho")"
[[ "$SMOKE_HE" == *"שלום"* ]] || { echo "Smoke test failed (expected שלום): $SMOKE_HE" >&2; exit 1; }
SMOKE_EN="$(RETYPE_MODELS_DIR="$REPO_ROOT/models" "$RETYPE_BIN" test "יקךךם")"
[[ "$SMOKE_EN" == *"hello"* ]] || { echo "Smoke test failed (expected hello): $SMOKE_EN" >&2; exit 1; }

ICON_DIR="${RETYPE_ICON_DIR:-$REPO_ROOT/build/icons}"
if command -v python3 >/dev/null 2>&1 && [[ -f "$REPO_ROOT/packaging/make_icons.py" ]]; then
  echo "==> Generating Retype icons..."
  python3 "$REPO_ROOT/packaging/make_icons.py" "$ICON_DIR"
fi

PKG_ROOT="$REPO_ROOT/build/deb-pkg"
rm -rf "$PKG_ROOT"
mkdir -p \
  "$PKG_ROOT/DEBIAN" \
  "$PKG_ROOT/usr/bin" \
  "$PKG_ROOT/usr/lib/retype" \
  "$PKG_ROOT/usr/share/retype/models" \
  "$PKG_ROOT/usr/lib/udev/rules.d" \
  "$PKG_ROOT/usr/lib/systemd/user" \
  "$PKG_ROOT/usr/share/applications"

# Install binary in /usr/lib/retype/retype with symlink at /usr/bin/retype and
# /usr/lib/retype/models -> /usr/share/retype/models so models_dir() resolves
# /usr/share/retype/models automatically from any working directory or launcher.
install -m 0755 "$RETYPE_BIN" "$PKG_ROOT/usr/lib/retype/retype"
ln -s /usr/lib/retype/retype "$PKG_ROOT/usr/bin/retype"
ln -s /usr/share/retype/models "$PKG_ROOT/usr/lib/retype/models"

cp -a "$REPO_ROOT/models/." "$PKG_ROOT/usr/share/retype/models/"
chmod 0644 "$PKG_ROOT/usr/share/retype/models/"*

for sz in 128 256 512; do
  if [[ -f "$ICON_DIR/retype-${sz}.png" ]]; then
    mkdir -p "$PKG_ROOT/usr/share/icons/hicolor/${sz}x${sz}/apps"
    install -m 0644 "$ICON_DIR/retype-${sz}.png" \
      "$PKG_ROOT/usr/share/icons/hicolor/${sz}x${sz}/apps/retype.png"
  fi
done

cat > "$PKG_ROOT/usr/lib/udev/rules.d/70-retype.rules" <<'EOF'
# Allow the active local desktop user to read keyboards/mice and create virtual uinput devices for retype
KERNEL=="uinput", SUBSYSTEM=="misc", MODE="0660", TAG+="uaccess"
SUBSYSTEM=="input", KERNEL=="event*", ENV{ID_INPUT_KEYBOARD}=="1", MODE="0660", TAG+="uaccess"
SUBSYSTEM=="input", KERNEL=="event*", ENV{ID_INPUT_MOUSE}=="1", MODE="0660", TAG+="uaccess"
SUBSYSTEM=="input", KERNEL=="event*", ENV{ID_INPUT_TOUCHPAD}=="1", MODE="0660", TAG+="uaccess"
EOF

cat > "$PKG_ROOT/usr/lib/systemd/user/retype.service" <<'EOF'
[Unit]
Description=Automatic keyboard layout switcher & local typing correction (retype)
After=graphical-session.target
PartOf=graphical-session.target

[Service]
Type=simple
Environment=RETYPE_MODELS_DIR=/usr/share/retype/models
MemorySwapMax=0
ExecStart=/usr/bin/retype run
Restart=on-failure
RestartSec=2

[Install]
WantedBy=graphical-session.target
EOF

cat > "$PKG_ROOT/usr/share/applications/retype.desktop" <<'EOF'
[Desktop Entry]
Type=Application
Name=Retype
Comment=100% local desktop autocorrect and automatic keyboard language switching
Exec=/usr/bin/retype run
Icon=retype
Terminal=false
Categories=Utility;
StartupNotify=false
EOF

INSTALLED_KB="$(du -sk "$PKG_ROOT/usr" | awk '{sum += $1} END {print sum}')"

cat > "$PKG_ROOT/DEBIAN/control" <<EOF
Package: retype
Version: ${VERSION}
Section: utils
Priority: optional
Architecture: ${DEB_ARCH}
Installed-Size: ${INSTALLED_KB}
Depends: libc6, libgcc-s1
Recommends: ibus, gnome-shell-extension-appindicator
Maintainer: Uri Valevski <uri@uriv.me>
Homepage: https://retype.uriv.me
Description: 100% local desktop autocorrect and automatic keyboard language switching
 Retype is a native Rust background daemon that runs 100% locally with
 sub-millisecond neural models. It fixes typing errors and automatically
 switches between English, Hebrew, and Russian keyboard layouts without
 sending keystrokes anywhere.
EOF

cat > "$PKG_ROOT/DEBIAN/postinst" <<'EOF'
#!/bin/sh
set -e

if [ "$1" = "configure" ]; then
    # Activate udev permissions immediately (no reboot or logout needed)
    if command -v udevadm >/dev/null 2>&1; then
        udevadm control --reload-rules >/dev/null 2>&1 || true
        udevadm trigger --subsystem-match=input --action=change >/dev/null 2>&1 || true
        udevadm trigger --subsystem-match=misc --sysname-match=uinput --action=change >/dev/null 2>&1 || true
    fi

    # Enable user service for desktop sessions
    if command -v systemctl >/dev/null 2>&1; then
        systemctl --global enable retype.service >/dev/null 2>&1 || true

        # Start immediately for the invoking desktop user if a session bus is active
        TARGET_USER="${SUDO_USER:-}"
        if [ -z "$TARGET_USER" ] && command -v loginctl >/dev/null 2>&1; then
            TARGET_USER="$(loginctl list-sessions --no-legend 2>/dev/null | awk 'NR==1 {print $3}')"
        fi
        if [ -n "$TARGET_USER" ] && [ "$TARGET_USER" != "root" ]; then
            TARGET_UID="$(id -u "$TARGET_USER" 2>/dev/null || true)"
            if [ -n "$TARGET_UID" ] && [ -d "/run/user/$TARGET_UID" ]; then
                su -s /bin/sh "$TARGET_USER" -c \
                    "XDG_RUNTIME_DIR=/run/user/$TARGET_UID DBUS_SESSION_BUS_ADDRESS=unix:path=/run/user/$TARGET_UID/bus systemctl --user daemon-reload && XDG_RUNTIME_DIR=/run/user/$TARGET_UID DBUS_SESSION_BUS_ADDRESS=unix:path=/run/user/$TARGET_UID/bus systemctl --user restart retype.service" \
                    >/dev/null 2>&1 || true
            fi
        fi
    fi

    if command -v gtk-update-icon-cache >/dev/null 2>&1 && [ -d /usr/share/icons/hicolor ]; then
        gtk-update-icon-cache -q /usr/share/icons/hicolor >/dev/null 2>&1 || true
    fi
fi
exit 0
EOF
chmod 0755 "$PKG_ROOT/DEBIAN/postinst"

cat > "$PKG_ROOT/DEBIAN/prerm" <<'EOF'
#!/bin/sh
set -e

if [ "$1" = "remove" ] || [ "$1" = "upgrade" ]; then
    if command -v systemctl >/dev/null 2>&1; then
        TARGET_USER="${SUDO_USER:-}"
        if [ -z "$TARGET_USER" ] && command -v loginctl >/dev/null 2>&1; then
            TARGET_USER="$(loginctl list-sessions --no-legend 2>/dev/null | awk 'NR==1 {print $3}')"
        fi
        if [ -n "$TARGET_USER" ] && [ "$TARGET_USER" != "root" ]; then
            TARGET_UID="$(id -u "$TARGET_USER" 2>/dev/null || true)"
            if [ -n "$TARGET_UID" ] && [ -d "/run/user/$TARGET_UID" ]; then
                su -s /bin/sh "$TARGET_USER" -c \
                    "XDG_RUNTIME_DIR=/run/user/$TARGET_UID DBUS_SESSION_BUS_ADDRESS=unix:path=/run/user/$TARGET_UID/bus systemctl --user stop retype.service" \
                    >/dev/null 2>&1 || true
            fi
        fi
    fi
fi
exit 0
EOF
chmod 0755 "$PKG_ROOT/DEBIAN/prerm"

cat > "$PKG_ROOT/DEBIAN/postrm" <<'EOF'
#!/bin/sh
set -e

if [ "$1" = "remove" ] || [ "$1" = "purge" ]; then
    if command -v systemctl >/dev/null 2>&1; then
        systemctl --global disable retype.service >/dev/null 2>&1 || true
    fi
    if command -v udevadm >/dev/null 2>&1; then
        udevadm control --reload-rules >/dev/null 2>&1 || true
    fi
fi
exit 0
EOF
chmod 0755 "$PKG_ROOT/DEBIAN/postrm"

mkdir -p "$REPO_ROOT/dist"
DEB_PATH="$REPO_ROOT/dist/retype_${VERSION}_${DEB_ARCH}.deb"
rm -f "$DEB_PATH"

echo "==> Building $DEB_PATH..."
if command -v fakeroot >/dev/null 2>&1; then
  fakeroot dpkg-deb --build --root-owner-group "$PKG_ROOT" "$DEB_PATH"
else
  dpkg-deb --build --root-owner-group "$PKG_ROOT" "$DEB_PATH"
fi

ls -lh "$DEB_PATH"
echo "==> Done: $DEB_PATH"
