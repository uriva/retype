"""Windows backend for retype using native Win32 ctypes (zero extra dependencies).

- Global input monitor: SetWindowsHookExW (WH_KEYBOARD_LL + WH_MOUSE_LL) on a background
  message-loop thread, ignoring our own injected events (LLKHF_INJECTED).
- Active layout & switching: GetKeyboardLayout + PostMessageW(WM_INPUTLANGCHANGEREQUEST)
  targeting the exact HKL directly (no Alt+Shift / Win+Space conflicts).
- Key injection: SendInput with KEYEVENTF_SCANCODE / VK codes.
"""

from __future__ import annotations

import ctypes
import queue
import sys
import threading
import time
from typing import Callable, Dict, List, Optional, Tuple

from .input_io import InputDevice, RawKeyEvent
from .keycodes import (
    BTN_LEFT,
    BTN_MIDDLE,
    BTN_RIGHT,
    KEY_0,
    KEY_1,
    KEY_2,
    KEY_3,
    KEY_4,
    KEY_5,
    KEY_6,
    KEY_7,
    KEY_8,
    KEY_9,
    KEY_A,
    KEY_APOSTROPHE,
    KEY_B,
    KEY_BACKSLASH,
    KEY_BACKSPACE,
    KEY_C,
    KEY_CAPSLOCK,
    KEY_COMMA,
    KEY_D,
    KEY_DELETE,
    KEY_DOT,
    KEY_DOWN,
    KEY_E,
    KEY_END,
    KEY_ENTER,
    KEY_EQUAL,
    KEY_ESC,
    KEY_F,
    KEY_G,
    KEY_GRAVE,
    KEY_H,
    KEY_HOME,
    KEY_I,
    KEY_INSERT,
    KEY_J,
    KEY_K,
    KEY_L,
    KEY_LEFT,
    KEY_LEFTALT,
    KEY_LEFTBRACE,
    KEY_LEFTCTRL,
    KEY_LEFTMETA,
    KEY_LEFTSHIFT,
    KEY_M,
    KEY_MINUS,
    KEY_N,
    KEY_O,
    KEY_P,
    KEY_PAGEDOWN,
    KEY_PAGEUP,
    KEY_PAUSE,
    KEY_Q,
    KEY_R,
    KEY_RIGHT,
    KEY_RIGHTALT,
    KEY_RIGHTBRACE,
    KEY_RIGHTCTRL,
    KEY_RIGHTMETA,
    KEY_RIGHTSHIFT,
    KEY_S,
    KEY_SCROLLLOCK,
    KEY_SEMICOLON,
    KEY_SLASH,
    KEY_SPACE,
    KEY_T,
    KEY_TAB,
    KEY_U,
    KEY_UP,
    KEY_V,
    KEY_W,
    KEY_X,
    KEY_Y,
    KEY_Z,
    KeyStroke,
)

# Mapping between Linux evdev keycodes and Windows Virtual-Key (VK) codes
EVDEV_TO_VK: Dict[int, int] = {
    KEY_ESC: 0x1B,
    KEY_1: 0x31, KEY_2: 0x32, KEY_3: 0x33, KEY_4: 0x34, KEY_5: 0x35,
    KEY_6: 0x36, KEY_7: 0x37, KEY_8: 0x38, KEY_9: 0x39, KEY_0: 0x30,
    KEY_MINUS: 0xBD,       # VK_OEM_MINUS
    KEY_EQUAL: 0xBB,       # VK_OEM_PLUS
    KEY_BACKSPACE: 0x08,   # VK_BACK
    KEY_TAB: 0x09,         # VK_TAB
    KEY_Q: 0x51, KEY_W: 0x57, KEY_E: 0x45, KEY_R: 0x52, KEY_T: 0x54,
    KEY_Y: 0x59, KEY_U: 0x55, KEY_I: 0x49, KEY_O: 0x4F, KEY_P: 0x50,
    KEY_LEFTBRACE: 0xDB,   # VK_OEM_4
    KEY_RIGHTBRACE: 0xDD,  # VK_OEM_6
    KEY_ENTER: 0x0D,       # VK_RETURN
    KEY_LEFTCTRL: 0xA2,    # VK_LCONTROL
    KEY_A: 0x41, KEY_S: 0x53, KEY_D: 0x44, KEY_F: 0x46, KEY_G: 0x47,
    KEY_H: 0x48, KEY_J: 0x4A, KEY_K: 0x4B, KEY_L: 0x4C,
    KEY_SEMICOLON: 0xBA,   # VK_OEM_1
    KEY_APOSTROPHE: 0xDE,  # VK_OEM_7
    KEY_GRAVE: 0xC0,       # VK_OEM_3
    KEY_LEFTSHIFT: 0xA0,   # VK_LSHIFT
    KEY_BACKSLASH: 0xDC,   # VK_OEM_5
    KEY_Z: 0x5A, KEY_X: 0x58, KEY_C: 0x43, KEY_V: 0x56, KEY_B: 0x42,
    KEY_N: 0x4E, KEY_M: 0x4D,
    KEY_COMMA: 0xBC,       # VK_OEM_COMMA
    KEY_DOT: 0xBE,         # VK_OEM_PERIOD
    KEY_SLASH: 0xBF,       # VK_OEM_2
    KEY_RIGHTSHIFT: 0xA1,  # VK_RSHIFT
    KEY_LEFTALT: 0xA4,     # VK_LMENU
    KEY_SPACE: 0x20,       # VK_SPACE
    KEY_CAPSLOCK: 0x14,    # VK_CAPITAL
    KEY_SCROLLLOCK: 0x91,  # VK_SCROLL
    KEY_PAUSE: 0x13,       # VK_PAUSE
    KEY_RIGHTCTRL: 0xA3,   # VK_RCONTROL
    KEY_RIGHTALT: 0xA5,    # VK_RMENU
    KEY_HOME: 0x24,
    KEY_UP: 0x26,
    KEY_PAGEUP: 0x21,
    KEY_LEFT: 0x25,
    KEY_RIGHT: 0x27,
    KEY_END: 0x23,
    KEY_DOWN: 0x28,
    KEY_PAGEDOWN: 0x22,
    KEY_INSERT: 0x2D,
    KEY_DELETE: 0x2E,
    KEY_LEFTMETA: 0x5B,    # VK_LWIN
    KEY_RIGHTMETA: 0x5C,   # VK_RWIN
}

VK_TO_EVDEV: Dict[int, int] = {vk: ev for ev, vk in EVDEV_TO_VK.items()}
# Also map generic shift/ctrl/alt VKs if emitted
VK_TO_EVDEV.setdefault(0x10, KEY_LEFTSHIFT)
VK_TO_EVDEV.setdefault(0x11, KEY_LEFTCTRL)
VK_TO_EVDEV.setdefault(0x12, KEY_LEFTALT)

# Primary Windows LANGID (low 10 bits of HKL) -> XKB layout code
WIN_PRIMARY_LANG_TO_LAYOUT: Dict[int, str] = {
    0x09: "us",  # LANG_ENGLISH
    0x0D: "il",  # LANG_HEBREW
}


if sys.platform == "win32":
    from ctypes import wintypes

    # Use private WinDLL handles so configuring argtypes/restype never mutates
    # global ctypes.windll.user32/kernel32 shared with other modules (e.g. tray.py).
    user32 = ctypes.WinDLL("user32", use_last_error=True)
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)

    # Pointer-sized signed return type on both 32-bit and 64-bit Windows (Win64 LLP64).
    LRESULT = wintypes.LPARAM
    HOOKPROC = ctypes.WINFUNCTYPE(LRESULT, ctypes.c_int, wintypes.WPARAM, wintypes.LPARAM)

    WH_KEYBOARD_LL = 13
    WH_MOUSE_LL = 14
    WM_KEYDOWN = 0x0100
    WM_KEYUP = 0x0101
    WM_SYSKEYDOWN = 0x0104
    WM_SYSKEYUP = 0x0105
    WM_LBUTTONDOWN = 0x0201
    WM_RBUTTONDOWN = 0x0204
    WM_MBUTTONDOWN = 0x0207
    WM_INPUTLANGCHANGEREQUEST = 0x0050
    LLKHF_INJECTED = 0x10
    INPUT_KEYBOARD = 1
    KEYEVENTF_KEYUP = 0x0002

    _MOUSE_BTN_MAP: Dict[int, int] = {
        WM_LBUTTONDOWN: BTN_LEFT,
        WM_RBUTTONDOWN: BTN_RIGHT,
        WM_MBUTTONDOWN: BTN_MIDDLE,
    }

    class KBDLLHOOKSTRUCT(ctypes.Structure):
        _fields_ = [
            ("vkCode", wintypes.DWORD),
            ("scanCode", wintypes.DWORD),
            ("flags", wintypes.DWORD),
            ("time", wintypes.DWORD),
            ("dwExtraInfo", ctypes.c_size_t),
        ]

    class MOUSEINPUT(ctypes.Structure):
        _fields_ = [
            ("dx", wintypes.LONG),
            ("dy", wintypes.LONG),
            ("mouseData", wintypes.DWORD),
            ("dwFlags", wintypes.DWORD),
            ("time", wintypes.DWORD),
            ("dwExtraInfo", ctypes.c_size_t),
        ]

    class KEYBDINPUT(ctypes.Structure):
        _fields_ = [
            ("wVk", wintypes.WORD),
            ("wScan", wintypes.WORD),
            ("dwFlags", wintypes.DWORD),
            ("time", wintypes.DWORD),
            ("dwExtraInfo", ctypes.c_size_t),
        ]

    class _INPUT_UNION(ctypes.Union):
        # Include MOUSEINPUT so ctypes.sizeof(INPUT) matches Win32's full INPUT union
        # (40 bytes on Win64, 28 bytes on Win32); otherwise SendInput rejects it.
        _fields_ = [("mi", MOUSEINPUT), ("ki", KEYBDINPUT)]

    class INPUT(ctypes.Structure):
        _fields_ = [("type", wintypes.DWORD), ("u", _INPUT_UNION)]

    # Explicit Win32 signatures prevent ctypes from truncating 64-bit HHOOK, HWND,
    # HKL, WPARAM, LPARAM, and LRESULT values to 32-bit c_int on Win64.
    user32.GetKeyboardLayoutList.argtypes = [ctypes.c_int, ctypes.POINTER(wintypes.HKL)]
    user32.GetKeyboardLayoutList.restype = ctypes.c_int

    user32.GetForegroundWindow.argtypes = []
    user32.GetForegroundWindow.restype = wintypes.HWND

    user32.GetWindowThreadProcessId.argtypes = [wintypes.HWND, wintypes.LPDWORD]
    user32.GetWindowThreadProcessId.restype = wintypes.DWORD

    user32.GetKeyboardLayout.argtypes = [wintypes.DWORD]
    user32.GetKeyboardLayout.restype = wintypes.HKL

    user32.PostMessageW.argtypes = [
        wintypes.HWND,
        wintypes.UINT,
        wintypes.WPARAM,
        wintypes.LPARAM,
    ]
    user32.PostMessageW.restype = wintypes.BOOL

    user32.SetWindowsHookExW.argtypes = [
        ctypes.c_int,
        HOOKPROC,
        wintypes.HINSTANCE,
        wintypes.DWORD,
    ]
    user32.SetWindowsHookExW.restype = wintypes.HHOOK

    user32.UnhookWindowsHookEx.argtypes = [wintypes.HHOOK]
    user32.UnhookWindowsHookEx.restype = wintypes.BOOL

    user32.CallNextHookEx.argtypes = [
        wintypes.HHOOK,
        ctypes.c_int,
        wintypes.WPARAM,
        wintypes.LPARAM,
    ]
    user32.CallNextHookEx.restype = LRESULT

    user32.GetMessageW.argtypes = [
        ctypes.POINTER(wintypes.MSG),
        wintypes.HWND,
        wintypes.UINT,
        wintypes.UINT,
    ]
    user32.GetMessageW.restype = wintypes.BOOL

    user32.TranslateMessage.argtypes = [ctypes.POINTER(wintypes.MSG)]
    user32.TranslateMessage.restype = wintypes.BOOL

    user32.DispatchMessageW.argtypes = [ctypes.POINTER(wintypes.MSG)]
    user32.DispatchMessageW.restype = LRESULT

    user32.PostThreadMessageW.argtypes = [
        wintypes.DWORD,
        wintypes.UINT,
        wintypes.WPARAM,
        wintypes.LPARAM,
    ]
    user32.PostThreadMessageW.restype = wintypes.BOOL

    user32.GetKeyState.argtypes = [ctypes.c_int]
    user32.GetKeyState.restype = wintypes.SHORT

    user32.SendInput.argtypes = [wintypes.UINT, ctypes.POINTER(INPUT), ctypes.c_int]
    user32.SendInput.restype = wintypes.UINT

    kernel32.GetCurrentThreadId.argtypes = []
    kernel32.GetCurrentThreadId.restype = wintypes.DWORD

    class WindowsLayoutManager:
        """Tracks and switches foreground window keyboard layout via Win32 HKL."""

        def _list_hkls(self) -> List[int]:
            count = user32.GetKeyboardLayoutList(0, None)
            if count <= 0:
                return []
            arr = (wintypes.HKL * count)()
            got = user32.GetKeyboardLayoutList(count, arr)
            return [int(arr[i] or 0) for i in range(got)]

        @staticmethod
        def _hkl_to_layout(hkl: int) -> Optional[str]:
            primary = hkl & 0x3FF
            return WIN_PRIMARY_LANG_TO_LAYOUT.get(primary)

        def get_sources(self) -> List[str]:
            out: List[str] = []
            for hkl in self._list_hkls():
                code = self._hkl_to_layout(hkl)
                if code and code not in out:
                    out.append(code)
            return out

        def get_current_layout(self) -> Optional[str]:
            hwnd = user32.GetForegroundWindow()
            tid = user32.GetWindowThreadProcessId(hwnd, None) if hwnd else 0
            hkl = int(user32.GetKeyboardLayout(tid) or 0)
            return self._hkl_to_layout(hkl)

        def preferred_switch_method(self) -> str:
            return "win32_hkl"

        def switch_to(
            self,
            target_layout: str,
            send_switch_fn: Callable[[str], None],
            pump_fn: Optional[Callable[[], None]] = None,
            timeout_ms: float = 300.0,
            settle_ms: float = 15.0,
        ) -> bool:
            if self.get_current_layout() == target_layout:
                return True
            target_hkl = None
            for hkl in self._list_hkls():
                if self._hkl_to_layout(hkl) == target_layout:
                    target_hkl = hkl
                    break
            if target_hkl is None:
                return False
            hwnd = user32.GetForegroundWindow()
            if not hwnd:
                return False
            user32.PostMessageW(hwnd, WM_INPUTLANGCHANGEREQUEST, 0, target_hkl)
            deadline = time.monotonic() + (timeout_ms / 1000.0)
            while time.monotonic() < deadline:
                if pump_fn:
                    pump_fn()
                time.sleep(0.004)
                if self.get_current_layout() == target_layout:
                    if settle_ms > 0:
                        time.sleep(settle_ms / 1000.0)
                    return True
            return self.get_current_layout() == target_layout

    class WindowsInputMonitor:
        """Low-level Win32 keyboard & mouse hook delivering RawKeyEvents."""

        # grab_keyboards() is currently a no-op on Windows (keys are not swallowed).
        supports_grab = False
        can_grab_while_keys_held = False

        def __init__(self) -> None:
            self._queue: "queue.Queue[RawKeyEvent]" = queue.Queue()
            self._stop = threading.Event()
            self._ready = threading.Event()
            self._thread: Optional[threading.Thread] = None
            self._thread_id: int = 0
            self._h_kbd: Optional[int] = None
            self._h_mouse: Optional[int] = None
            self._kbd_cb = None
            self._mouse_cb = None
            self.permission_errors: List[str] = []
            self._start_hook_thread()

        def _kbd_proc(self, nCode: int, wParam: int, lParam: int) -> int:
            try:
                if nCode >= 0 and lParam:
                    kb = ctypes.cast(lParam, ctypes.POINTER(KBDLLHOOKSTRUCT)).contents
                    if not (kb.flags & LLKHF_INJECTED):
                        code = VK_TO_EVDEV.get(int(kb.vkCode))
                        if code is not None:
                            if wParam in (WM_KEYDOWN, WM_SYSKEYDOWN):
                                val = 1
                            elif wParam in (WM_KEYUP, WM_SYSKEYUP):
                                val = 0
                            else:
                                val = -1
                            if val >= 0:
                                self._queue.put(
                                    RawKeyEvent(code, val, False, "Win32Keyboard", time.monotonic())
                                )
            except Exception:
                pass
            return user32.CallNextHookEx(self._h_kbd, nCode, wParam, lParam)

        def _mouse_proc(self, nCode: int, wParam: int, lParam: int) -> int:
            try:
                if nCode >= 0 and wParam in _MOUSE_BTN_MAP:
                    self._queue.put(
                        RawKeyEvent(_MOUSE_BTN_MAP[wParam], 1, True, "Win32Mouse", time.monotonic())
                    )
            except Exception:
                pass
            return user32.CallNextHookEx(self._h_mouse, nCode, wParam, lParam)

        def _start_hook_thread(self) -> None:
            def _run() -> None:
                try:
                    self._thread_id = int(kernel32.GetCurrentThreadId())
                    self._kbd_cb = HOOKPROC(self._kbd_proc)
                    self._mouse_cb = HOOKPROC(self._mouse_proc)
                    self._h_kbd = user32.SetWindowsHookExW(WH_KEYBOARD_LL, self._kbd_cb, None, 0)
                    self._h_mouse = user32.SetWindowsHookExW(WH_MOUSE_LL, self._mouse_cb, None, 0)
                finally:
                    self._ready.set()
                msg = wintypes.MSG()
                try:
                    while not self._stop.is_set():
                        ret = user32.GetMessageW(ctypes.byref(msg), None, 0, 0)
                        if ret <= 0:
                            break
                        user32.TranslateMessage(ctypes.byref(msg))
                        user32.DispatchMessageW(ctypes.byref(msg))
                finally:
                    if self._h_kbd:
                        user32.UnhookWindowsHookEx(self._h_kbd)
                        self._h_kbd = None
                    if self._h_mouse:
                        user32.UnhookWindowsHookEx(self._h_mouse)
                        self._h_mouse = None

            self._thread = threading.Thread(target=_run, daemon=True)
            self._thread.start()

        def scan(self, force: bool = False) -> None:
            pass

        def grab_keyboards(self) -> None:
            pass

        def ungrab_keyboards(self) -> None:
            pass

        @property
        def keyboards(self) -> List[InputDevice]:
            return [InputDevice("win32-kbd", -1, "Windows Keyboard Hook", True, False)]

        @property
        def pointers(self) -> List[InputDevice]:
            return [InputDevice("win32-mouse", -1, "Windows Mouse Hook", False, True)]

        def is_capslock_on(self) -> bool:
            return bool(user32.GetKeyState(0x14) & 0x0001)

        def read_nonblocking(self) -> List[RawKeyEvent]:
            out: List[RawKeyEvent] = []
            while True:
                try:
                    out.append(self._queue.get_nowait())
                except queue.Empty:
                    break
            return out

        def poll(self, extra_fds=None, timeout: float = 0.2) -> Tuple[List[RawKeyEvent], List[int]]:
            out = self.read_nonblocking()
            if out:
                return out, []
            try:
                ev = self._queue.get(timeout=timeout)
                out.append(ev)
                out.extend(self.read_nonblocking())
            except queue.Empty:
                pass
            return out, []

        def close(self) -> None:
            self._stop.set()
            if self._thread is not None and not self._thread_id:
                self._ready.wait(timeout=0.5)
            if self._thread_id:
                user32.PostThreadMessageW(self._thread_id, 0x0012, 0, 0)  # WM_QUIT
            if self._thread is not None and self._thread is not threading.current_thread():
                self._thread.join(timeout=1.0)

    class WindowsVirtualKeyboard:
        """Win32 SendInput keyboard injector."""

        def __init__(self, key_delay_ms: float = 3.0) -> None:
            self.key_delay = max(0.0, key_delay_ms / 1000.0)

        def _send_vk(self, vk: int, key_up: bool = False) -> None:
            flags = KEYEVENTF_KEYUP if key_up else 0
            inp = INPUT(
                type=INPUT_KEYBOARD,
                u=_INPUT_UNION(ki=KEYBDINPUT(wVk=vk, wScan=0, dwFlags=flags, time=0, dwExtraInfo=None)),
            )
            user32.SendInput(1, ctypes.byref(inp), ctypes.sizeof(INPUT))

        def tap(self, evdev_code: int, delay: Optional[float] = None) -> None:
            vk = EVDEV_TO_VK.get(evdev_code)
            if vk is None:
                return
            d = self.key_delay if delay is None else delay
            self._send_vk(vk, False)
            if d > 0:
                time.sleep(d)
            self._send_vk(vk, True)
            if d > 0:
                time.sleep(d)

        def send_backspaces(self, count: int) -> None:
            for _ in range(count):
                self.tap(KEY_BACKSPACE)

        def send_switch_layout(self, method: str = "win32_hkl") -> None:
            # Direct HKL switching happens in WindowsLayoutManager.switch_to
            pass

        def replay_keystrokes(self, keys: List[KeyStroke]) -> None:
            shift_held = False
            try:
                for ks in keys:
                    if ks.shift and not shift_held:
                        self._send_vk(EVDEV_TO_VK[KEY_LEFTSHIFT], False)
                        time.sleep(max(self.key_delay, 0.002))
                        shift_held = True
                    elif not ks.shift and shift_held:
                        self._send_vk(EVDEV_TO_VK[KEY_LEFTSHIFT], True)
                        time.sleep(max(self.key_delay, 0.002))
                        shift_held = False
                    self.tap(ks.code)
            finally:
                if shift_held:
                    self._send_vk(EVDEV_TO_VK[KEY_LEFTSHIFT], True)

        def close(self) -> None:
            pass
