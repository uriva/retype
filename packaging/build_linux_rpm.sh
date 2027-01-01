#!/usr/bin/env bash
set -euo pipefail

# Build Fedora/RHEL/Nobara/openSUSE .rpm package for the native Rust `retype` binary
# (includes bundled neural models, udev rules, systemd user service, desktop entry, and icons).

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

usage() {
  cat <<'EOF'
Usage: build_linux_rpm.sh [--check-spec] [x86_64|aarch64]

Options:
  --check-spec   Generate and validate retype.spec without requiring rpmbuild or a compiled binary
  -h, --help     Show this help message

Environment variables:
  RETYPE_VERSION   Override package version (defaults to Cargo.toml)
  RETYPE_BIN       Path to compiled retype binary (defaults to target/release/retype)
  RETYPE_ICON_DIR  Directory for generated icons (defaults to build/icons)
EOF
}

CHECK_SPEC=0
ARCH=""
while [[ $# -gt 0 ]]; do
  case "$1" in
    --check-spec)
      CHECK_SPEC=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    -*)
      echo "Error: unknown option: $1" >&2
      usage >&2
      exit 1
      ;;
    *)
      if [[ -n "$ARCH" ]]; then
        echo "Error: unexpected positional argument: $1" >&2
        usage >&2
        exit 1
      fi
      ARCH="$1"
      shift
      ;;
  esac
done

VERSION="${RETYPE_VERSION:-$(awk -F'"' '/^version[[:space:]]*=[[:space:]]*"/ { print $2; exit }' Cargo.toml)}"
VERSION="${VERSION#v}"
if [[ -z "$VERSION" ]]; then
  echo "Error: could not determine version from Cargo.toml" >&2
  exit 1
fi
if [[ "$VERSION" == *-* ]]; then
  echo "Error: RPM Version cannot contain hyphens: $VERSION" >&2
  exit 1
fi

ARCH="${ARCH:-$(uname -m)}"
case "$ARCH" in
  x86_64|amd64) RPM_ARCH="x86_64" ;;
  aarch64|arm64) RPM_ARCH="aarch64" ;;
  *) RPM_ARCH="$ARCH" ;;
esac

RPM_TOPDIR="$REPO_ROOT/build/rpm-pkg"
STAGE_DIR="$RPM_TOPDIR/SOURCES/stage"
SPEC_PATH="$RPM_TOPDIR/SPECS/retype.spec"

write_spec() {
  local spec_file="$1"
  shift
  local extra_files=("$@")

  mkdir -p "$(dirname "$spec_file")"
  cat > "$spec_file" <<EOF
%global debug_package %{nil}
%global _build_id_links none
%global __strip /bin/true
%global __brp_strip %{nil}
%global __brp_strip_comment_note %{nil}
%global __brp_strip_static_archive %{nil}

Name:           retype
Version:        ${VERSION}
Release:        1
Summary:        100% local desktop autocorrect and automatic keyboard language switching
License:        MIT
URL:            https://retype.uriv.me
AutoReqProv:    no
Requires:       glibc
Recommends:     ibus
Suggests:       libnotify

%description
Retype is a native Rust background daemon that runs 100% locally with
sub-millisecond neural models. It fixes typing errors and automatically
switches between English, Hebrew, and Russian keyboard layouts without
sending keystrokes anywhere.

%install
rm -rf %{buildroot}
mkdir -p %{buildroot}
cp -a "%{_sourcedir}/stage/." %{buildroot}/

%files
%defattr(-,root,root,-)
%dir /usr/lib/retype
%dir /usr/share/retype
%dir /usr/share/retype/models
/usr/bin/retype
/usr/lib/retype/retype
/usr/lib/retype/models
/usr/share/retype/models/*
/usr/lib/udev/rules.d/70-retype.rules
/usr/lib/systemd/user/retype.service
/usr/share/applications/retype.desktop
EOF

  local entry
  for entry in "${extra_files[@]}"; do
    printf '%s\n' "$entry" >> "$spec_file"
  done

  cat >> "$spec_file" <<'EOF'

%post
if [ "$1" -ge 1 ]; then
    # Activate udev permissions immediately (no reboot or logout needed)
    if command -v udevadm >/dev/null 2>&1; then
        udevadm control --reload-rules >/dev/null 2>&1 || true
        udevadm trigger --subsystem-match=input --action=change >/dev/null 2>&1 || true
        udevadm trigger --subsystem-match=misc --sysname-match=uinput --action=change >/dev/null 2>&1 || true
    fi

    # Enable user service for desktop sessions
    if command -v systemctl >/dev/null 2>&1; then
        systemctl --global enable retype.service >/dev/null 2>&1 || true

        # Start or restart immediately for the invoking desktop user if a session bus is active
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
    if command -v update-desktop-database >/dev/null 2>&1 && [ -d /usr/share/applications ]; then
        update-desktop-database -q /usr/share/applications >/dev/null 2>&1 || true
    fi
fi

%preun
if [ "$1" -eq 0 ]; then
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
        systemctl --global disable retype.service >/dev/null 2>&1 || true
    fi
fi

%postun
if [ "$1" -eq 0 ]; then
    if command -v systemctl >/dev/null 2>&1; then
        systemctl --global disable retype.service >/dev/null 2>&1 || true
    fi
    if command -v udevadm >/dev/null 2>&1; then
        udevadm control --reload-rules >/dev/null 2>&1 || true
    fi
    if command -v gtk-update-icon-cache >/dev/null 2>&1 && [ -d /usr/share/icons/hicolor ]; then
        gtk-update-icon-cache -q /usr/share/icons/hicolor >/dev/null 2>&1 || true
    fi
    if command -v update-desktop-database >/dev/null 2>&1 && [ -d /usr/share/applications ]; then
        update-desktop-database -q /usr/share/applications >/dev/null 2>&1 || true
    fi
fi
EOF
}

validate_spec() {
  local spec_file="$1"

  local required_patterns=(
    '^%global debug_package %\{nil\}$'
    '^Name:[[:space:]]+retype$'
    "^Version:[[:space:]]+${VERSION//./\\.}$"
    '^Release:[[:space:]]+1$'
    '^License:[[:space:]]+MIT$'
    '^URL:[[:space:]]+https://retype\.uriv\.me$'
    '^Summary:[[:space:]]+.+$'
    '^AutoReqProv:[[:space:]]+no$'
    '^%description$'
    '^%install$'
    '^%files$'
    '^/usr/bin/retype$'
    '^/usr/lib/retype/retype$'
    '^/usr/lib/retype/models$'
    '^/usr/share/retype/models/\*$'
    '^/usr/lib/udev/rules\.d/70-retype\.rules$'
    '^/usr/lib/systemd/user/retype\.service$'
    '^/usr/share/applications/retype\.desktop$'
    '^%post$'
    '^%preun$'
    '^%postun$'
  )

  local pat
  for pat in "${required_patterns[@]}"; do
    if ! grep -Eq "$pat" "$spec_file"; then
      echo "Error: RPM spec missing expected line matching: $pat" >&2
      exit 1
    fi
  done

  # Never claim ownership of shared system directories in %files
  local forbidden_dir
  for forbidden_dir in \
    /usr/bin \
    /usr/lib \
    /usr/lib/udev \
    /usr/lib/udev/rules.d \
    /usr/lib/systemd \
    /usr/lib/systemd/user \
    /usr/share/applications \
    /usr/share/icons \
    /usr/share/icons/hicolor; do
    if grep -Eq "^(%dir[[:space:]]+)?${forbidden_dir}$" "$spec_file"; then
      echo "Error: RPM spec must not own shared system directory: $forbidden_dir" >&2
      exit 1
    fi
  done

  # Verify %post, %preun, %postun scriptlet bodies are valid POSIX sh
  local section script_body
  for section in post preun postun; do
    script_body="$(awk -v sec="%${section}" '
      $0 == sec { in_sec = 1; next }
      in_sec && /^%[a-z]+/ { in_sec = 0 }
      in_sec { print }
    ' "$spec_file")"
    if [[ -z "${script_body//[$' \t\r\n']/}" ]]; then
      echo "Error: RPM spec %${section} section is empty" >&2
      exit 1
    fi
    if ! printf '%s\n' "$script_body" | sh -n; then
      echo "Error: RPM spec %${section} scriptlet failed sh -n syntax check" >&2
      exit 1
    fi
  done

  if command -v rpmspec >/dev/null 2>&1; then
    rpmspec -P "$spec_file" >/dev/null
  fi
}

if [[ "$CHECK_SPEC" -eq 1 ]]; then
  EXTRA_FILES=(
    "/usr/share/icons/hicolor/128x128/apps/retype.png"
    "/usr/share/icons/hicolor/256x256/apps/retype.png"
    "/usr/share/icons/hicolor/512x512/apps/retype.png"
  )
  if [[ -f "$REPO_ROOT/site/favicon.svg" ]]; then
    EXTRA_FILES+=("/usr/share/icons/hicolor/scalable/apps/retype.svg")
  fi
  if [[ -f "$REPO_ROOT/LICENSE" ]]; then
    EXTRA_FILES+=("%dir /usr/share/licenses/retype" "/usr/share/licenses/retype/LICENSE")
  fi
  write_spec "$SPEC_PATH" "${EXTRA_FILES[@]}"
  validate_spec "$SPEC_PATH"
  echo "OK: RPM spec validated ($SPEC_PATH, version=${VERSION}, arch=${RPM_ARCH})"
  exit 0
fi

if ! command -v rpmbuild >/dev/null 2>&1; then
  echo "Error: rpmbuild not found. Install 'rpm' (Debian/Ubuntu) or 'rpm-build' (Fedora/RHEL/openSUSE)." >&2
  exit 1
fi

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

echo "==> Smoke-testing native Rust binary ($VERSION, $RPM_ARCH)..."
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

rm -rf "$RPM_TOPDIR"
mkdir -p \
  "$RPM_TOPDIR/BUILD" \
  "$RPM_TOPDIR/BUILDROOT" \
  "$RPM_TOPDIR/RPMS" \
  "$RPM_TOPDIR/SOURCES" \
  "$RPM_TOPDIR/SPECS" \
  "$RPM_TOPDIR/SRPMS" \
  "$STAGE_DIR/usr/bin" \
  "$STAGE_DIR/usr/lib/retype" \
  "$STAGE_DIR/usr/share/retype/models" \
  "$STAGE_DIR/usr/lib/udev/rules.d" \
  "$STAGE_DIR/usr/lib/systemd/user" \
  "$STAGE_DIR/usr/share/applications"

# Install binary in /usr/lib/retype/retype with symlink at /usr/bin/retype and
# /usr/lib/retype/models -> /usr/share/retype/models so models_dir() resolves
# /usr/share/retype/models automatically from any working directory or launcher.
install -m 0755 "$RETYPE_BIN" "$STAGE_DIR/usr/lib/retype/retype"
ln -s /usr/lib/retype/retype "$STAGE_DIR/usr/bin/retype"
ln -s /usr/share/retype/models "$STAGE_DIR/usr/lib/retype/models"

cp -a "$REPO_ROOT/models/." "$STAGE_DIR/usr/share/retype/models/"
chmod 0644 "$STAGE_DIR/usr/share/retype/models/"*

EXTRA_FILES=()
for sz in 128 256 512; do
  if [[ -f "$ICON_DIR/retype-${sz}.png" ]]; then
    mkdir -p "$STAGE_DIR/usr/share/icons/hicolor/${sz}x${sz}/apps"
    install -m 0644 "$ICON_DIR/retype-${sz}.png" \
      "$STAGE_DIR/usr/share/icons/hicolor/${sz}x${sz}/apps/retype.png"
    EXTRA_FILES+=("/usr/share/icons/hicolor/${sz}x${sz}/apps/retype.png")
  fi
done

if [[ -f "$REPO_ROOT/site/favicon.svg" ]]; then
  mkdir -p "$STAGE_DIR/usr/share/icons/hicolor/scalable/apps"
  install -m 0644 "$REPO_ROOT/site/favicon.svg" \
    "$STAGE_DIR/usr/share/icons/hicolor/scalable/apps/retype.svg"
  EXTRA_FILES+=("/usr/share/icons/hicolor/scalable/apps/retype.svg")
fi

if [[ -f "$REPO_ROOT/LICENSE" ]]; then
  mkdir -p "$STAGE_DIR/usr/share/licenses/retype"
  install -m 0644 "$REPO_ROOT/LICENSE" \
    "$STAGE_DIR/usr/share/licenses/retype/LICENSE"
  EXTRA_FILES+=("%dir /usr/share/licenses/retype" "/usr/share/licenses/retype/LICENSE")
fi

cat > "$STAGE_DIR/usr/lib/udev/rules.d/70-retype.rules" <<'EOF'
# Allow the active local desktop user to read keyboards/mice and create virtual uinput devices for retype
KERNEL=="uinput", SUBSYSTEM=="misc", MODE="0660", TAG+="uaccess"
SUBSYSTEM=="input", KERNEL=="event*", ENV{ID_INPUT_KEYBOARD}=="1", MODE="0660", TAG+="uaccess"
SUBSYSTEM=="input", KERNEL=="event*", ENV{ID_INPUT_MOUSE}=="1", MODE="0660", TAG+="uaccess"
SUBSYSTEM=="input", KERNEL=="event*", ENV{ID_INPUT_TOUCHPAD}=="1", MODE="0660", TAG+="uaccess"
EOF
chmod 0644 "$STAGE_DIR/usr/lib/udev/rules.d/70-retype.rules"

cat > "$STAGE_DIR/usr/lib/systemd/user/retype.service" <<'EOF'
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
chmod 0644 "$STAGE_DIR/usr/lib/systemd/user/retype.service"

cat > "$STAGE_DIR/usr/share/applications/retype.desktop" <<'EOF'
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
chmod 0644 "$STAGE_DIR/usr/share/applications/retype.desktop"

write_spec "$SPEC_PATH" "${EXTRA_FILES[@]}"
validate_spec "$SPEC_PATH"

mkdir -p "$REPO_ROOT/dist"
RPM_PATH="$REPO_ROOT/dist/retype-${VERSION}-1.${RPM_ARCH}.rpm"
rm -f "$RPM_PATH"

echo "==> Building $RPM_PATH..."
rpmbuild -bb \
  --define "_topdir $RPM_TOPDIR" \
  --define "_rpmdir $RPM_TOPDIR/RPMS" \
  --define "_builddir $RPM_TOPDIR/BUILD" \
  --define "_buildrootdir $RPM_TOPDIR/BUILDROOT" \
  --define "_sourcedir $RPM_TOPDIR/SOURCES" \
  --define "_specdir $RPM_TOPDIR/SPECS" \
  --target "$RPM_ARCH" \
  "$SPEC_PATH"

BUILT_RPM="$RPM_TOPDIR/RPMS/${RPM_ARCH}/retype-${VERSION}-1.${RPM_ARCH}.rpm"
if [[ ! -f "$BUILT_RPM" ]]; then
  echo "Error: expected RPM output not found at $BUILT_RPM" >&2
  exit 1
fi

cp -f "$BUILT_RPM" "$RPM_PATH"
ls -lh "$RPM_PATH"
echo "==> Done: $RPM_PATH"
