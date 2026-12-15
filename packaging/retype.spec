# -*- mode: python ; coding: utf-8 -*-
"""Cross-platform PyInstaller spec for Retype (macOS .app, Windows .exe, Linux binary).

Trims wordfreq language packs down to English + Hebrew only (~4.8 MB instead of ~60 MB)
and on Linux excludes host GLib/GIO/IBus shared libraries so PyGObject binds cleanly
to the desktop's native dconf/IBus stack without ABI clashes.
"""

import os
import sys
from pathlib import Path

import langcodes
import wordfreq

REPO_ROOT = Path(SPECPATH).resolve().parent
sys.path.insert(0, str(REPO_ROOT))
from retype import __version__ as PACKAGE_VERSION

APP_VERSION = os.environ.get("RETYPE_VERSION", PACKAGE_VERSION).lstrip("v") or PACKAGE_VERSION
ICON_DIR = Path(os.environ.get("RETYPE_ICON_DIR", str(REPO_ROOT / "build" / "icons")))

is_mac = sys.platform == "darwin"
is_win = sys.platform == "win32"
is_linux = sys.platform.startswith("linux")

# 1. Data files: neural models + ONLY English/Hebrew wordfreq packs + langcodes registry
datas = []
models_dir = REPO_ROOT / "models"
for npz in sorted(models_dir.glob("*.npz")):
    datas.append((str(npz), "models"))

wf_data_dir = Path(wordfreq.__file__).resolve().parent / "data"
for fname in (
    "large_en.msgpack.gz",
    "small_en.msgpack.gz",
    "large_he.msgpack.gz",
    "small_he.msgpack.gz",
):
    fpath = wf_data_dir / fname
    if fpath.is_file():
        datas.append((str(fpath), "wordfreq/data"))

lc_data_dir = Path(langcodes.__file__).resolve().parent / "data"
registry = lc_data_dir / "language-subtag-registry.txt"
if registry.is_file():
    datas.append((str(registry), "langcodes/data"))

# 2. Hidden imports (platform-specific modules loaded dynamically via platform_factory/tray)
hiddenimports = [
    "retype.cli",
    "retype.app",
    "retype.daemon",
    "retype.detector",
    "retype.input_io",
    "retype.neural_lm",
    "retype.autostart",
    "retype.paths",
    "retype.tray",
    "retype.platform_factory",
]
if is_mac:
    hiddenimports.append("retype.platform_mac")
elif is_win:
    hiddenimports.append("retype.platform_win")
elif is_linux:
    hiddenimports.extend(["retype.gnome_layout", "gi", "gi.repository.GLib", "gi.repository.Gio", "gi.repository.IBus"])

# 3. Excludes to keep bundles lean and fast to start
excludes = [
    "torch",
    "tkinter",
    "matplotlib",
    "scipy",
    "PIL",
    "unittest",
    "pytest",
    "IPython",
    "pydoc",
    "lib2to3",
]
if not is_linux:
    excludes.extend(["gi", "retype.gnome_layout"])
if not is_mac:
    excludes.append("retype.platform_mac")
if not is_win:
    excludes.append("retype.platform_win")

a = Analysis(
    [str(REPO_ROOT / "packaging" / "entry.py")],
    pathex=[str(REPO_ROOT)],
    binaries=[],
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=excludes,
    noarchive=False,
)

# On Linux, let the host OS provide GLib/GIO/GObject/IBus/girepository shared libraries
# so Gio.Settings loads the system's libdconfsettings.so without ABI mismatches.
if is_linux:
    _HOST_LIB_PREFIXES = (
        "libglib-2.0.so",
        "libgio-2.0.so",
        "libgobject-2.0.so",
        "libgmodule-2.0.so",
        "libgthread-2.0.so",
        "libgirepository-",
        "libibus-1.0.so",
        "libmount.so",
        "libblkid.so",
        "libselinux.so",
        "libpcre2-",
    )
    a.binaries = [
        b for b in a.binaries
        if not os.path.basename(b[0]).startswith(_HOST_LIB_PREFIXES)
    ]

pyz = PYZ(a.pure)

icon_path = None
if is_mac and (ICON_DIR / "retype.icns").is_file():
    icon_path = str(ICON_DIR / "retype.icns")
elif is_win and (ICON_DIR / "retype.ico").is_file():
    icon_path = str(ICON_DIR / "retype.ico")

exe_name = "Retype" if (is_mac or is_win) else "retype"

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name=exe_name,
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=is_linux,
    disable_windowed_traceback=True,
    argv_emulation=False,
    icon=icon_path,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name=exe_name,
)

if is_mac:
    app = BUNDLE(
        coll,
        name="Retype.app",
        icon=icon_path,
        bundle_identifier="me.uriv.retype",
        info_plist={
            "CFBundleName": "Retype",
            "CFBundleDisplayName": "Retype",
            "CFBundleIdentifier": "me.uriv.retype",
            "CFBundleShortVersionString": APP_VERSION,
            "CFBundleVersion": APP_VERSION,
            "LSUIElement": True,
            "LSMinimumSystemVersion": "13.0",
            "NSHighResolutionCapable": True,
            "NSAccessibilityUsageDescription": (
                "Retype needs Accessibility permission to detect wrong-layout typing "
                "locally on your Mac and replace it automatically. Keystrokes never leave your computer."
            ),
        },
    )
