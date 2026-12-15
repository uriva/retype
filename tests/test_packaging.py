"""Unit tests for no-terminal packaging, frozen path resolution, autostart, and app launcher."""

from __future__ import annotations

import os
import plistlib
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from retype import app, autostart, config, paths
from retype.tray import TrayController


class TestFrozenPaths(unittest.TestCase):
    def test_source_checkout_paths(self) -> None:
        self.assertFalse(paths.is_frozen())
        models = paths.default_models_dir()
        self.assertTrue(models.is_dir())
        self.assertTrue((models / "char_lm_en.npz").is_file())
        self.assertTrue((models / "char_lm_he.npz").is_file())

    def test_frozen_meipass_models_resolution(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            bundle = Path(td)
            bundled_models = bundle / "models"
            bundled_models.mkdir()
            (bundled_models / "char_lm_en.npz").write_bytes(b"stub")

            with mock.patch.object(sys, "frozen", True, create=True), mock.patch.object(
                sys, "_MEIPASS", str(bundle), create=True
            ):
                self.assertTrue(paths.is_frozen())
                self.assertEqual(paths.bundle_root(), bundle)
                self.assertEqual(paths.default_models_dir(), bundled_models)


class TestAutostart(unittest.TestCase):
    def test_macos_launch_agent_toggle_and_dmg_guard(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            home = Path(td)
            plist_file = autostart.mac_launch_agent_path(home=home)
            with mock.patch.object(autostart, "mac_launch_agent_path", return_value=plist_file):
                self.assertFalse(autostart.is_autostart_enabled(platform="darwin"))
                self.assertTrue(autostart.set_autostart(True, platform="darwin"))
                self.assertTrue(plist_file.is_file())
                data = plistlib.loads(plist_file.read_bytes())
                self.assertEqual(data["Label"], autostart.MAC_LAUNCH_AGENT_LABEL)
                self.assertTrue(data["RunAtLoad"])
                self.assertTrue(autostart.is_autostart_enabled(platform="darwin"))
                self.assertTrue(autostart.set_autostart(False, platform="darwin"))
                self.assertFalse(plist_file.exists())

            # Refuse autostart when launched directly from a mounted DMG (/Volumes/...)
            with mock.patch.object(autostart, "is_frozen", return_value=True), mock.patch.object(
                sys, "executable", "/Volumes/Retype/Retype.app/Contents/MacOS/Retype"
            ):
                self.assertFalse(autostart.is_autostart_supported(platform="darwin"))

    def test_linux_xdg_autostart_desktop_toggle(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cfg_home = Path(td)
            desktop_file = autostart.linux_autostart_desktop_path(config_home=cfg_home)
            with mock.patch.object(autostart, "_has_linux_systemd_unit", return_value=False), mock.patch.object(
                autostart, "linux_autostart_desktop_path", return_value=desktop_file
            ):
                self.assertFalse(autostart.is_autostart_enabled(platform="linux"))
                self.assertTrue(autostart.set_autostart(True, platform="linux"))
                self.assertTrue(desktop_file.is_file())
                content = desktop_file.read_text(encoding="utf-8")
                self.assertIn("Name=Retype", content)
                self.assertIn("Terminal=false", content)
                self.assertTrue(autostart.is_autostart_enabled(platform="linux"))
                self.assertTrue(autostart.set_autostart(False, platform="linux"))
                self.assertFalse(desktop_file.exists())


class TestAppEntrypoint(unittest.TestCase):
    def test_strip_macos_psn_args(self) -> None:
        self.assertEqual(app._strip_launcher_args(["-psn_0_123456"]), [])
        self.assertEqual(
            app._strip_launcher_args(["-psn_0_123456", "test", "akuo"]),
            ["test", "akuo"],
        )

    def test_cli_passthrough_when_args_present(self) -> None:
        with mock.patch("retype.cli.main", return_value=42) as m_cli:
            rc = app.main(["test", "akuo"])
            self.assertEqual(rc, 42)
            m_cli.assert_called_once_with(["test", "akuo"])

    def test_desktop_launch_when_only_psn_arg_present(self) -> None:
        with mock.patch.object(app, "_run_desktop", return_value=0) as m_desk:
            rc = app.main(["-psn_0_98765"])
            self.assertEqual(rc, 0)
            m_desk.assert_called_once_with()

    def test_single_instance_lock_posix(self) -> None:
        if sys.platform == "win32":
            self.skipTest("POSIX flock test")
        with tempfile.TemporaryDirectory() as td:
            with mock.patch.object(app, "runtime_dir", return_value=Path(td)):
                lock1 = app.SingleInstanceLock()
                lock2 = app.SingleInstanceLock()
                self.assertTrue(lock1.acquire())
                self.assertFalse(lock2.acquire())
                lock1.release()
                self.assertTrue(lock2.acquire())
                lock2.release()


class TestConfigCrossPlatform(unittest.TestCase):
    def test_windows_config_and_runtime_dirs_without_getuid(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            env = {"APPDATA": os.path.join(td, "roaming"), "LOCALAPPDATA": os.path.join(td, "local")}
            with mock.patch.object(sys, "platform", "win32"), mock.patch.dict(os.environ, env, clear=False):
                cdir = config.config_dir()
                rdir = config.runtime_dir()
                self.assertEqual(cdir, Path(env["APPDATA"]) / "retype")
                self.assertEqual(rdir, Path(env["LOCALAPPDATA"]) / "retype" / "run")
                self.assertTrue(cdir.is_dir())
                self.assertTrue(rdir.is_dir())


class TestTrayControllerCompatibility(unittest.TestCase):
    def test_five_positional_args_backwards_compatible(self) -> None:
        ctrl = TrayController(
            lambda: {"enabled": True},
            lambda _v: None,
            lambda _v: None,
            lambda _h: None,
            lambda: None,
        )
        self.assertIsNone(ctrl.set_autostart)
        self.assertIsNone(ctrl.open_accessibility_settings)


class TestIconGenerator(unittest.TestCase):
    def test_generates_valid_png_ico_icns(self) -> None:
        sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "packaging"))
        import make_icons

        with tempfile.TemporaryDirectory() as td:
            outputs = make_icons.generate_icons(Path(td))
            self.assertTrue(outputs["png_256"].read_bytes().startswith(b"\x89PNG\r\n\x1a\n"))
            self.assertTrue(outputs["ico"].read_bytes().startswith(b"\x00\x00\x01\x00"))
            self.assertTrue(outputs["icns"].read_bytes().startswith(b"icns"))


class TestPyInstallerSpec(unittest.TestCase):
    def test_spec_does_not_exclude_shared_input_io_on_any_platform(self) -> None:
        import ast

        repo_root = Path(__file__).resolve().parent.parent
        spec_src = (repo_root / "packaging" / "retype.spec").read_text(encoding="utf-8")

        def _retype_imports(mod_path: Path) -> set[str]:
            tree = ast.parse(mod_path.read_text(encoding="utf-8"))
            mods: set[str] = set()
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom) and node.level == 1 and node.module:
                    mods.add(f"retype.{node.module}")
            return mods

        shared_deps = _retype_imports(repo_root / "retype" / "daemon.py")
        platform_deps = {
            "darwin": shared_deps | _retype_imports(repo_root / "retype" / "platform_mac.py"),
            "win32": shared_deps | _retype_imports(repo_root / "retype" / "platform_win.py"),
            "linux": shared_deps | _retype_imports(repo_root / "retype" / "gnome_layout.py"),
        }

        for plat, deps in platform_deps.items():
            captured: dict[str, list[str]] = {}

            def _fake_analysis(_scripts, **kwargs):
                captured["hiddenimports"] = list(kwargs.get("hiddenimports", []))
                captured["excludes"] = list(kwargs.get("excludes", []))
                return mock.MagicMock(pure=[], scripts=[], binaries=[], datas=[])

            ns = {
                "SPECPATH": str(repo_root / "packaging"),
                "Analysis": _fake_analysis,
                "PYZ": lambda *a, **kw: mock.MagicMock(),
                "EXE": lambda *a, **kw: mock.MagicMock(),
                "COLLECT": lambda *a, **kw: mock.MagicMock(),
                "BUNDLE": lambda *a, **kw: mock.MagicMock(),
            }
            with mock.patch.object(sys, "platform", plat):
                exec(compile(spec_src, "retype.spec", "exec"), ns)

            excludes = set(captured["excludes"])
            hidden = set(captured["hiddenimports"])
            self.assertIn("retype.input_io", hidden, f"retype.input_io missing from hiddenimports on {plat}")
            conflict = deps & excludes
            self.assertFalse(conflict, f"Spec excludes required runtime modules on {plat}: {sorted(conflict)}")


if __name__ == "__main__":
    unittest.main()
