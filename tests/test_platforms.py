"""Cross-platform keycode mapping and layout ID parsing tests (macOS & Windows)."""

import unittest

from retype.keycodes import (
    KEY_BACKSPACE,
    KEY_CAPSLOCK,
    KEY_ENTER,
    KEY_LEFTALT,
    KEY_LEFTCTRL,
    KEY_LEFTMETA,
    KEY_LEFTSHIFT,
    KEY_RIGHTALT,
    KEY_RIGHTCTRL,
    KEY_RIGHTMETA,
    KEY_RIGHTSHIFT,
    KEY_SPACE,
    LAYOUT_IL,
    LAYOUT_US,
)
from retype.platform_mac import EVDEV_TO_MAC, MAC_TO_EVDEV, parse_mac_input_source_id
from retype.platform_win import EVDEV_TO_VK, VK_TO_EVDEV, WIN_PRIMARY_LANG_TO_LAYOUT

REQUIRED_KEYS = (
    set(LAYOUT_US.keys())
    | set(LAYOUT_IL.keys())
    | {
        KEY_BACKSPACE,
        KEY_SPACE,
        KEY_ENTER,
        KEY_LEFTSHIFT,
        KEY_RIGHTSHIFT,
        KEY_LEFTCTRL,
        KEY_RIGHTCTRL,
        KEY_LEFTALT,
        KEY_RIGHTALT,
        KEY_LEFTMETA,
        KEY_RIGHTMETA,
        KEY_CAPSLOCK,
    }
)


class TestCrossPlatformMappings(unittest.TestCase):
    def test_windows_vk_mapping_complete_and_bijective(self) -> None:
        for code in REQUIRED_KEYS:
            self.assertIn(code, EVDEV_TO_VK, f"Missing Windows VK for evdev {code}")
            vk = EVDEV_TO_VK[code]
            self.assertEqual(VK_TO_EVDEV[vk], code, f"Non-bijective VK {hex(vk)} for evdev {code}")
        self.assertEqual(WIN_PRIMARY_LANG_TO_LAYOUT[0x09], "us")
        self.assertEqual(WIN_PRIMARY_LANG_TO_LAYOUT[0x0D], "il")

    def test_macos_cgkeycode_mapping_complete_and_bijective(self) -> None:
        for code in REQUIRED_KEYS:
            self.assertIn(code, EVDEV_TO_MAC, f"Missing macOS CGKeyCode for evdev {code}")
            mac = EVDEV_TO_MAC[code]
            self.assertEqual(MAC_TO_EVDEV[mac], code, f"Non-bijective macOS key {hex(mac)} for evdev {code}")

    def test_macos_input_source_id_parsing(self) -> None:
        self.assertEqual(parse_mac_input_source_id("com.apple.keylayout.US"), "us")
        self.assertEqual(parse_mac_input_source_id("com.apple.keylayout.ABC"), "us")
        self.assertIsNone(parse_mac_input_source_id("com.apple.keylayout.ABC-AZERTY"))
        self.assertIsNone(parse_mac_input_source_id("com.apple.keylayout.ABC-QWERTZ"))
        self.assertEqual(parse_mac_input_source_id("com.apple.keylayout.Hebrew"), "il")
        self.assertEqual(parse_mac_input_source_id("com.apple.keylayout.Hebrew-PC"), "il")
        self.assertIsNone(parse_mac_input_source_id("com.apple.keylayout.Hebrew-QWERTY"))
        self.assertIsNone(parse_mac_input_source_id("com.apple.keylayout.Russian"))

    def test_tray_icon_pixmap_rendering(self) -> None:
        from retype.tray import _LINUX_ICON_SIZES, _render_icon_rgba, _rgba_to_argb_network

        for size in _LINUX_ICON_SIZES:
            active = _render_icon_rgba(True, size)
            paused = _render_icon_rgba(False, size)
            self.assertEqual(len(active), size * size * 4)
            self.assertEqual(len(paused), size * size * 4)
            self.assertNotEqual(active, paused)
            # Strictly white/black monochrome (R == G == B for every pixel) with visible foreground
            for buf in (active, paused):
                has_visible = False
                for i in range(0, len(buf), 4):
                    r, g, b, a = buf[i], buf[i + 1], buf[i + 2], buf[i + 3]
                    self.assertEqual(r, g)
                    self.assertEqual(g, b)
                    if a > 200:
                        has_visible = True
                self.assertTrue(has_visible)
            argb = _rgba_to_argb_network(active)
            self.assertEqual(len(argb), size * size * 4)

    def test_evdev_atomic_grab_never_sticks_held_keys(self) -> None:
        """_try_grab_device_atomically must refuse to grab while keys are held AND
        immediately ungrab if a key goes down in the TOCTOU window during EVIOCGRAB."""
        import sys
        from unittest import mock

        if sys.platform != "linux":
            return

        from retype import input_io

        mon = input_io.EvdevMonitor(passthrough=True)
        dev = input_io.InputDevice(path="/dev/input/fake", fd=99, name="Fake Kbd", is_keyboard=True, is_pointer=False)

        # Case 1: key already held before grab -> must not call EVIOCGRAB at all
        with mock.patch.object(input_io, "_any_key_held", return_value=True), \
             mock.patch.object(input_io.fcntl, "ioctl") as m_ioctl:
            self.assertFalse(mon._try_grab_device_atomically(dev))
            self.assertFalse(dev.grabbed)
            m_ioctl.assert_not_called()

        # Case 2: TOCTOU race — clear before EVIOCGRAB, key pressed right as EVIOCGRAB runs -> must IMMEDIATELY ungrab!
        with mock.patch.object(input_io, "_any_key_held", side_effect=[False, True]), \
             mock.patch.object(input_io.fcntl, "ioctl") as m_ioctl:
            self.assertFalse(mon._try_grab_device_atomically(dev))
            self.assertFalse(dev.grabbed)
            self.assertEqual(
                m_ioctl.call_args_list,
                [mock.call(99, input_io.EVIOCGRAB, 1), mock.call(99, input_io.EVIOCGRAB, 0)],
            )

        # Case 3: clear both before and after EVIOCGRAB -> succeeds and drains stale bytes
        with mock.patch.object(input_io, "_any_key_held", side_effect=[False, False]), \
             mock.patch.object(input_io.fcntl, "ioctl") as m_ioctl, \
             mock.patch.object(input_io.EvdevMonitor, "_drain_fd") as m_drain:
            self.assertTrue(mon._try_grab_device_atomically(dev))
            self.assertTrue(dev.grabbed)
            m_ioctl.assert_called_once_with(99, input_io.EVIOCGRAB, 1)
            m_drain.assert_called_once_with(99)

    def test_evdev_keyd_coexistence_vendor_ebusy_backoff_and_deadlock_guard(self) -> None:
        """1) VirtualKeyboard uses keyd's virtual vendor (0x0FAC) with a distinct product ID
        so keyd ignores it under `[ids] *`.
        2) Keyboards already grabbed by another remapper (EBUSY) back off cleanly instead
        of spinning at 15ms intervals or stalling startup.
        3) If another remapper still grabs retype-virtual-keyboard, daemon refuses to
        grab keyboards and cleans up instead of deadlocking user input."""
        import errno
        import sys
        from unittest import mock

        if sys.platform != "linux":
            return

        from retype import input_io
        from retype.config import Config
        from retype.daemon import RetypeDaemon

        # 1) Vendor ID avoids keyd grabbing retype-virtual-keyboard; product ID distinct from keyd
        self.assertEqual(input_io.VIRTUAL_KBD_VENDOR, 0x0FAC)
        self.assertNotIn(input_io.VIRTUAL_KBD_PRODUCT, (0x0ADE, 0x1ADE))

        # 2) EBUSY backoff in _grab_device_cleanly and poll()
        mon = input_io.EvdevMonitor(rescan_interval=2.5, passthrough=True)
        busy_dev = input_io.InputDevice(
            path="/dev/input/event2",
            fd=101,
            name="AT Translated Set 2 keyboard",
            is_keyboard=True,
            is_pointer=False,
        )
        grabbed_dev = input_io.InputDevice(
            path="/dev/input/event10",
            fd=102,
            name="keyd virtual keyboard",
            is_keyboard=True,
            is_pointer=False,
            grabbed=True,
        )
        mon._devices = {busy_dev.path: busy_dev, grabbed_dev.path: grabbed_dev}

        ebusy_err = OSError(errno.EBUSY, "Device or resource busy")
        with mock.patch.object(input_io, "_any_key_held", return_value=False), \
             mock.patch.object(input_io.fcntl, "ioctl", side_effect=ebusy_err) as m_ioctl, \
             mock.patch.object(input_io.time, "sleep") as m_sleep:
            mon._grab_device_cleanly(busy_dev)
            self.assertFalse(busy_dev.grabbed)
            self.assertGreater(busy_dev.grab_busy_until, 0.0)
            # Must abort immediately on EBUSY instead of sleeping/spinning for 250ms
            m_ioctl.assert_called_once_with(101, input_io.EVIOCGRAB, 1)
            m_sleep.assert_not_called()

        # poll() skips EBUSY device during backoff and keeps full timeout (not 15ms busy-poll)
        with mock.patch.object(mon, "scan"), \
             mock.patch.object(input_io.fcntl, "ioctl") as m_ioctl, \
             mock.patch.object(input_io.select, "select", return_value=([], [], [])) as m_select:
            mon.poll(timeout=0.25)
            m_ioctl.assert_not_called()
            m_select.assert_called_once_with([102], [], [], 0.25)

        # Once backoff expires (e.g. keyd stops), poll() retries and grabs cleanly
        busy_dev.grab_busy_until = 0.0
        with mock.patch.object(mon, "scan"), \
             mock.patch.object(input_io, "_any_key_held", side_effect=[False, False]), \
             mock.patch.object(input_io.fcntl, "ioctl") as m_ioctl, \
             mock.patch.object(input_io.EvdevMonitor, "_drain_fd"), \
             mock.patch.object(input_io.select, "select", return_value=([], [], [])):
            mon.poll(timeout=0.25)
            self.assertTrue(busy_dev.grabbed)
            self.assertEqual(busy_dev.grab_busy_until, 0.0)
            m_ioctl.assert_called_once_with(101, input_io.EVIOCGRAB, 1)

        # 3) _is_device_grabbed_by_other detects EBUSY and immediately releases free devices
        with mock.patch.object(input_io, "_any_key_held", return_value=False), \
             mock.patch.object(input_io.fcntl, "ioctl", side_effect=ebusy_err):
            self.assertTrue(input_io._is_device_grabbed_by_other(103))
        with mock.patch.object(input_io, "_any_key_held", return_value=False), \
             mock.patch.object(input_io.fcntl, "ioctl") as m_ioctl:
            self.assertFalse(input_io._is_device_grabbed_by_other(103))
            self.assertEqual(
                m_ioctl.call_args_list,
                [mock.call(103, input_io.EVIOCGRAB, 1), mock.call(103, input_io.EVIOCGRAB, 0)],
            )

        # 4) Daemon startup guard aborts & cleans up without grabbing keyboards if vkbd is grabbed
        fake_mon = mock.MagicMock()
        fake_mon.is_passthrough = True
        fake_mon.is_virtual_keyboard_grabbed.return_value = True
        fake_vkbd = mock.MagicMock()
        fake_layout = mock.MagicMock()
        daemon = RetypeDaemon(
            Config(),
            layout_mgr=fake_layout,
            detector=mock.MagicMock(),
            monitor=fake_mon,
            vkbd=fake_vkbd,
        )
        daemon._owns_vkbd = True
        with self.assertRaises(RuntimeError):
            daemon.run()
        fake_mon.scan.assert_not_called()
        fake_vkbd.close.assert_called_once()


class TestEventGrabGate(unittest.TestCase):
    """Unit tests for the thread-safe per-event grab gate used by passive event taps (macOS)."""

    def test_partitions_pre_grab_swallowed_and_post_ungrab_events(self) -> None:
        from retype.input_io import EventGrabGate, RawKeyEvent
        from retype.keycodes import KEY_A, KEY_B, KEY_C, KEY_D

        delivered: list[RawKeyEvent] = []

        def drain() -> list[RawKeyEvent]:
            out = list(delivered)
            delivered.clear()
            return out

        gate = EventGrabGate(failsafe_s=1.0)
        ev_a = RawKeyEvent(KEY_A, 1, False, "MacKeyboard", 1.00)
        ev_b = RawKeyEvent(KEY_B, 1, False, "MacKeyboard", 1.01)
        ev_c = RawKeyEvent(KEY_C, 1, False, "MacKeyboard", 1.02)
        ev_d = RawKeyEvent(KEY_D, 1, False, "MacKeyboard", 1.05)

        # Before grab: delivered to OS, queued in delivered
        self.assertFalse(gate.on_key_down(0, ev_a, False, 1.00, delivered.append))
        self.assertEqual(delivered, [ev_a])

        # begin_grab atomically returns pre-grab delivered events and empties delivered queue
        pre_grab = gate.begin_grab(drain, now=1.005)
        self.assertEqual(pre_grab, [ev_a])
        self.assertEqual(delivered, [])

        # During grab: swallowed (returns True), never added to delivered
        self.assertTrue(gate.on_key_down(11, ev_b, False, 1.01, delivered.append))
        self.assertEqual(gate.drain_swallowed(), [ev_b])
        self.assertEqual(gate.drain_swallowed(), [])
        # Still grabbed after drain_swallowed!
        self.assertTrue(gate.on_key_down(8, ev_c, False, 1.02, delivered.append))
        self.assertEqual(delivered, [])

        # end_grab atomically returns remaining swallowed events
        swallowed = gate.end_grab()
        self.assertEqual(swallowed, [ev_c])

        # After end_grab: delivered to OS again, never enters a later end_grab
        self.assertFalse(gate.on_key_down(2, ev_d, False, 1.05, delivered.append))
        self.assertEqual(delivered, [ev_d])
        self.assertEqual(gate.end_grab(), [])

    def test_keyup_matching_for_pre_grab_and_post_ungrab_releases(self) -> None:
        from retype.input_io import EventGrabGate, RawKeyEvent
        from retype.keycodes import KEY_A, KEY_B

        delivered: list[RawKeyEvent] = []

        def drain() -> list[RawKeyEvent]:
            out = list(delivered)
            delivered.clear()
            return out

        gate = EventGrabGate(failsafe_s=1.0)
        ev_a_down = RawKeyEvent(KEY_A, 1, False, "MacKeyboard", 1.00)
        ev_a_up = RawKeyEvent(KEY_A, 0, False, "MacKeyboard", 1.02)
        ev_b_down = RawKeyEvent(KEY_B, 1, False, "MacKeyboard", 1.03)
        ev_b_up = RawKeyEvent(KEY_B, 0, False, "MacKeyboard", 1.08)

        # 'a' pressed BEFORE grab -> goes to OS
        self.assertFalse(gate.on_key_down(0, ev_a_down, False, 1.00, delivered.append))
        pre_grab = gate.begin_grab(drain, now=1.01)
        self.assertEqual(pre_grab, [ev_a_down])

        # 'a' released DURING grab -> NOT swallowed (OS must see release!), still recorded for daemon state
        self.assertFalse(gate.on_key_up(0, ev_a_up, 1.02, delivered.append))
        # 'b' pressed DURING grab -> swallowed
        self.assertTrue(gate.on_key_down(11, ev_b_down, False, 1.03, delivered.append))

        swallowed = gate.end_grab()
        self.assertEqual(swallowed, [ev_a_up, ev_b_down])
        self.assertEqual(delivered, [])

        # 'b' released AFTER end_grab -> STILL swallowed from OS (no orphan key-up!),
        # AND forwarded to delivered queue so daemon clears _held_keys
        self.assertTrue(gate.on_key_up(11, ev_b_up, 1.08, delivered.append))
        self.assertEqual(delivered, [ev_b_up])

        # Subsequent normal press+release of 'b' after ungrab both pass through to OS
        delivered.clear()
        ev_b_down2 = RawKeyEvent(KEY_B, 1, False, "MacKeyboard", 1.10)
        ev_b_up2 = RawKeyEvent(KEY_B, 0, False, "MacKeyboard", 1.11)
        self.assertFalse(gate.on_key_down(11, ev_b_down2, False, 1.10, delivered.append))
        self.assertFalse(gate.on_key_up(11, ev_b_up2, 1.11, delivered.append))
        self.assertEqual(delivered, [ev_b_down2, ev_b_up2])

        # Stale swallowed-down protection: if a key-up was dropped by the OS and a fresh
        # non-grabbed press arrives for the same hw_code, its subsequent key-up passes through
        delivered.clear()
        gate.begin_grab(drain, now=2.00)
        self.assertTrue(gate.on_key_down(11, ev_b_down, False, 2.01, delivered.append))
        gate.end_grab()
        self.assertFalse(gate.on_key_down(11, ev_b_down2, False, 2.50, delivered.append))
        self.assertFalse(gate.on_key_up(11, ev_b_up2, 2.51, delivered.append))

    def test_shortcuts_modifiers_and_mouse_during_grab(self) -> None:
        from retype.input_io import EventGrabGate, RawKeyEvent
        from retype.keycodes import BTN_LEFT, KEY_C, KEY_H, KEY_LEFTMETA, KEY_LEFTSHIFT

        delivered: list[RawKeyEvent] = []

        def drain() -> list[RawKeyEvent]:
            out = list(delivered)
            delivered.clear()
            return out

        gate = EventGrabGate(failsafe_s=1.0)
        # Pre-grab mouse click is captured by begin_grab
        ev_click = RawKeyEvent(BTN_LEFT, 1, True, "MacMouse", 0.99)
        gate.on_passthrough_event(ev_click, delivered.append)
        self.assertEqual(gate.begin_grab(drain, now=1.00), [ev_click])

        # Shift + H during grab: Shift passes through OS but is recorded in order before H
        ev_sh_dn = RawKeyEvent(KEY_LEFTSHIFT, 1, False, "MacKeyboard", 1.01)
        ev_h_dn = RawKeyEvent(KEY_H, 1, False, "MacKeyboard", 1.02)
        ev_sh_up = RawKeyEvent(KEY_LEFTSHIFT, 0, False, "MacKeyboard", 1.03)
        self.assertFalse(gate.on_modifier(ev_sh_dn, 1.01, delivered.append))
        self.assertTrue(gate.on_key_down(4, ev_h_dn, False, 1.02, delivered.append))
        self.assertFalse(gate.on_modifier(ev_sh_up, 1.03, delivered.append))

        # Cmd+C shortcut during grab: Cmd passes through, C passes through (never swallowed or replayed)
        ev_cmd_dn = RawKeyEvent(KEY_LEFTMETA, 1, False, "MacKeyboard", 1.04)
        ev_c_dn = RawKeyEvent(KEY_C, 1, False, "MacKeyboard", 1.05)
        ev_c_up = RawKeyEvent(KEY_C, 0, False, "MacKeyboard", 1.06)
        ev_cmd_up = RawKeyEvent(KEY_LEFTMETA, 0, False, "MacKeyboard", 1.07)
        self.assertFalse(gate.on_modifier(ev_cmd_dn, 1.04, delivered.append))
        self.assertFalse(gate.on_key_down(8, ev_c_dn, True, 1.05, delivered.append))
        self.assertFalse(gate.on_key_up(8, ev_c_up, 1.06, delivered.append))
        self.assertFalse(gate.on_modifier(ev_cmd_up, 1.07, delivered.append))

        swallowed = gate.end_grab()
        self.assertEqual(swallowed, [ev_sh_dn, ev_h_dn, ev_sh_up, ev_cmd_dn, ev_cmd_up])
        # C never leaked into delivered queue after Cmd was released
        self.assertEqual(delivered, [])

    def test_failsafe_timeout_fails_open_without_double_typing(self) -> None:
        from retype.input_io import EventGrabGate, RawKeyEvent
        from retype.keycodes import KEY_A, KEY_B

        delivered: list[RawKeyEvent] = []

        def drain() -> list[RawKeyEvent]:
            out = list(delivered)
            delivered.clear()
            return out

        gate = EventGrabGate(failsafe_s=1.0)
        gate.begin_grab(drain, now=10.0)

        # Within failsafe: swallowed
        ev_a_dn = RawKeyEvent(KEY_A, 1, False, "MacKeyboard", 10.1)
        self.assertTrue(gate.on_key_down(0, ev_a_dn, False, 10.1, delivered.append))

        # Past failsafe (11.5 >= 10.0 + 1.0): fails open (delivered to OS, NOT in swallowed!)
        ev_b_dn = RawKeyEvent(KEY_B, 1, False, "MacKeyboard", 11.5)
        ev_a_up = RawKeyEvent(KEY_A, 0, False, "MacKeyboard", 11.6)
        self.assertFalse(gate.on_key_down(11, ev_b_dn, False, 11.5, delivered.append))
        # 'a' was swallowed earlier, so its key-up is still swallowed from OS & forwarded to daemon
        self.assertTrue(gate.on_key_up(0, ev_a_up, 11.6, delivered.append))

        self.assertEqual(delivered, [ev_b_dn, ev_a_up])
        # end_grab returns ONLY 'a' (the key that was actually swallowed), never 'b'!
        self.assertEqual(gate.end_grab(), [ev_a_dn])

    def test_gnome_english_qwerty_normalization(self) -> None:
        from retype.gnome_layout import _normalize_xkb_code, _parse_ibus_engine_name

        for sid in ("us", "us+intl", "gb", "gb+extd", "au", "ie", "nz", "ca+eng"):
            self.assertEqual(_normalize_xkb_code("xkb", sid), "us", sid)
        for sid in ("il", "il+si2"):
            self.assertEqual(_normalize_xkb_code("xkb", sid), "il", sid)
        for sid in ("us+dvorak", "us+colemak", "gb+dvorak", "il+qwerty"):
            self.assertIsNone(_normalize_xkb_code("xkb", sid), sid)
        self.assertIsNone(_normalize_xkb_code("ibus", "anthy"))

        self.assertEqual(_parse_ibus_engine_name("xkb:us::eng"), "us")
        self.assertEqual(_parse_ibus_engine_name("xkb:gb::eng"), "us")
        self.assertEqual(_parse_ibus_engine_name("xkb:au::eng"), "us")
        self.assertEqual(_parse_ibus_engine_name("xkb:ca:eng:eng"), "us")
        self.assertEqual(_parse_ibus_engine_name("xkb:il:si2:heb"), "il")
        self.assertIsNone(_parse_ibus_engine_name("xkb:us:dvorak:eng"))
        self.assertIsNone(_parse_ibus_engine_name("xkb:il:qwerty:heb"))


def _load_platform_win_for_abi_test():
    """Import retype.platform_win with Win32 branch active even on Linux/macOS."""
    import ctypes
    import importlib.util
    import sys
    import types
    from pathlib import Path
    from unittest import mock

    if sys.platform == "win32":
        import retype.platform_win as pw
        return pw, None

    class _FakeFunc:
        def __init__(self, name: str) -> None:
            self.name = name
            self.argtypes = None
            self.restype = None
            self.calls = []

        def __call__(self, *args):
            self.calls.append(args)
            if self.name == "CallNextHookEx":
                return 0x123456789ABC
            return 0

    class _FakeWinDLL:
        def __init__(self, name: str, use_last_error: bool = False) -> None:
            self.dll_name = name
            self.use_last_error = use_last_error
            self._funcs = {}

        def __getattr__(self, name: str) -> _FakeFunc:
            if name not in self._funcs:
                self._funcs[name] = _FakeFunc(name)
            return self._funcs[name]

    def _fake_winfunctype(restype, *argtypes):
        def _factory(fn):
            fn._restype_ = restype
            fn._argtypes_ = argtypes
            return fn
        _factory._restype_ = restype
        _factory._argtypes_ = argtypes
        return _factory

    class _FakeMSG(ctypes.Structure):
        _fields_ = []

    fake_wintypes = types.SimpleNamespace(
        DWORD=ctypes.c_uint32,
        WORD=ctypes.c_uint16,
        LONG=ctypes.c_int32,
        BOOL=ctypes.c_int32,
        UINT=ctypes.c_uint32,
        SHORT=ctypes.c_int16,
        WPARAM=ctypes.c_uint64,
        LPARAM=ctypes.c_int64,
        HHOOK=ctypes.c_void_p,
        HWND=ctypes.c_void_p,
        HKL=ctypes.c_void_p,
        HINSTANCE=ctypes.c_void_p,
        LPDWORD=ctypes.POINTER(ctypes.c_uint32),
        MSG=_FakeMSG,
    )

    dlls = []

    def _make_dll(name: str, use_last_error: bool = False):
        dll = _FakeWinDLL(name, use_last_error=use_last_error)
        dlls.append(dll)
        return dll

    mod_path = Path(__file__).resolve().parent.parent / "retype" / "platform_win.py"
    spec = importlib.util.spec_from_file_location("retype._test_platform_win_abi", mod_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)

    with mock.patch.object(sys, "platform", "win32"), \
         mock.patch.object(ctypes, "wintypes", fake_wintypes, create=True), \
         mock.patch.object(ctypes, "WinDLL", side_effect=_make_dll, create=True), \
         mock.patch.object(ctypes, "WINFUNCTYPE", side_effect=_fake_winfunctype, create=True):
        spec.loader.exec_module(mod)

    return mod, dlls


class TestWindowsHookABI(unittest.TestCase):
    def test_win64_hookproc_and_signatures_preserve_64bit_values(self) -> None:
        import ctypes
        import sys

        pw, dlls = _load_platform_win_for_abi_test()

        # LRESULT must be pointer-sized on both 32-bit and 64-bit Windows
        self.assertEqual(ctypes.sizeof(pw.LRESULT), ctypes.sizeof(ctypes.c_void_p))
        if sys.platform == "win32":
            self.assertEqual(pw.HOOKPROC._restype_, pw.LRESULT)
        else:
            self.assertEqual(pw.HOOKPROC._restype_, pw.LRESULT)
            dll_names = [(d.dll_name, d.use_last_error) for d in dlls]
            self.assertEqual(dll_names, [("user32", True), ("kernel32", True)])

        # CallNextHookEx, SetWindowsHookExW, UnhookWindowsHookEx must have explicit signatures
        for fn_name in ("CallNextHookEx", "SetWindowsHookExW", "UnhookWindowsHookEx"):
            fn = getattr(pw.user32, fn_name)
            self.assertIsNotNone(fn.argtypes, f"{fn_name} missing argtypes")
            self.assertIsNotNone(fn.restype, f"{fn_name} missing restype")

        # Verify pointer-sized types preserve values > 0xFFFFFFFF
        big_val = 0x1_2345_6789
        self.assertEqual(pw.user32.CallNextHookEx.restype(big_val).value, big_val)
        self.assertEqual(pw.user32.CallNextHookEx.argtypes[2](big_val).value, big_val)
        self.assertEqual(pw.user32.CallNextHookEx.argtypes[3](big_val).value, big_val)
        self.assertEqual(pw.user32.SetWindowsHookExW.restype(big_val).value, big_val)
        self.assertEqual(pw.user32.UnhookWindowsHookEx.argtypes[0](big_val).value, big_val)

        # INPUT must include MOUSEINPUT so sizeof(INPUT) matches Win32 (40B on 64-bit, 28B on 32-bit)
        expected_size = 40 if ctypes.sizeof(ctypes.c_void_p) == 8 else 28
        self.assertEqual(ctypes.sizeof(pw.INPUT), expected_size)

    def test_mouse_proc_fast_skips_mousemove_and_guards_callnexthookex(self) -> None:
        from unittest import mock

        from retype.keycodes import BTN_LEFT

        pw, _ = _load_platform_win_for_abi_test()

        with mock.patch.object(pw.WindowsInputMonitor, "_start_hook_thread"):
            mon = pw.WindowsInputMonitor()
        mon._h_mouse = 0xCAFE

        with mock.patch.object(pw.user32, "CallNextHookEx", return_value=7) as m_next:
            # WM_MOUSEMOVE (0x0200) must be fast-skipped without queueing
            ret = mon._mouse_proc(0, 0x0200, 0x1_0000_0001)
            self.assertEqual(ret, 7)
            self.assertEqual(mon.read_nonblocking(), [])
            m_next.assert_called_once_with(0xCAFE, 0, 0x0200, 0x1_0000_0001)

            # WM_LBUTTONDOWN must enqueue BTN_LEFT
            m_next.reset_mock()
            ret = mon._mouse_proc(0, pw.WM_LBUTTONDOWN, 0x1_0000_0002)
            self.assertEqual(ret, 7)
            evs = mon.read_nonblocking()
            self.assertEqual(len(evs), 1)
            self.assertEqual(evs[0].code, BTN_LEFT)
            self.assertTrue(evs[0].is_pointer)
            m_next.assert_called_once_with(0xCAFE, 0, pw.WM_LBUTTONDOWN, 0x1_0000_0002)

            # Even if queue.put raises, CallNextHookEx MUST still run
            m_next.reset_mock()
            with mock.patch.object(mon._queue, "put", side_effect=RuntimeError("boom")):
                ret = mon._mouse_proc(0, pw.WM_LBUTTONDOWN, 0x1_0000_0003)
            self.assertEqual(ret, 7)
            m_next.assert_called_once_with(0xCAFE, 0, pw.WM_LBUTTONDOWN, 0x1_0000_0003)

            # _kbd_proc must also still call CallNextHookEx on unexpected exception
            m_next.reset_mock()
            mon._h_kbd = 0xBEEF
            with mock.patch.object(pw.ctypes, "cast", side_effect=RuntimeError("boom")):
                ret = mon._kbd_proc(0, pw.WM_KEYDOWN, 0x1_0000_0004)
            self.assertEqual(ret, 7)
            m_next.assert_called_once_with(0xBEEF, 0, pw.WM_KEYDOWN, 0x1_0000_0004)

    def test_daemon_initializes_detector_before_platform_backends(self) -> None:
        from unittest import mock

        from retype import daemon as daemon_mod
        from retype.config import Config

        order = []

        def _fake_detector(*args, **kwargs):
            order.append("detector")
            return mock.MagicMock()

        def _fake_backends(cfg):
            order.append("backends")
            return (mock.MagicMock(), mock.MagicMock(), mock.MagicMock())

        with mock.patch.object(daemon_mod, "LanguageDetector", side_effect=_fake_detector), \
             mock.patch.object(daemon_mod, "create_platform_backends", side_effect=_fake_backends):
            daemon_mod.RetypeDaemon(Config())

        self.assertEqual(order, ["detector", "backends"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
