"""Main retype daemon: monitors keystrokes, detects wrong layout, deletes, switches, retypes."""

from __future__ import annotations

import json
import logging
import os
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Deque, Dict, List, Optional, Set, Tuple

from .config import (
    REPORT_HINT_CORRECTION_THRESHOLD,
    VALID_TOGGLE_HOTKEYS,
    Config,
    UsageState,
    control_socket_path,
    toggle_hotkey_label,
)
from .detector import LanguageDetector, TypoDecision
from .input_io import RawKeyEvent
from .report_client import (
    ReportUploadResult,
    format_update_notification,
    prepare_report_upload,
    submit_report_async,
)
from .keycodes import (
    ALT_KEYS,
    CTRL_KEYS,
    DIGIT_KEYS,
    KEY_1,
    KEY_A,
    KEY_APOSTROPHE,
    KEY_BACKSLASH,
    KEY_BACKSPACE,
    KEY_C,
    KEY_COMMA,
    KEY_DELETE,
    KEY_DOT,
    KEY_DOWN,
    KEY_E,
    KEY_END,
    KEY_EQUAL,
    KEY_F,
    KEY_GRAVE,
    KEY_HOME,
    KEY_L,
    KEY_LEFT,
    KEY_LEFTBRACE,
    KEY_LEFTCTRL,
    KEY_LEFTSHIFT,
    KEY_MINUS,
    KEY_PAUSE,
    KEY_RIGHT,
    KEY_RIGHTALT,
    KEY_RIGHTBRACE,
    KEY_RIGHTCTRL,
    KEY_RIGHTSHIFT,
    KEY_SCROLLLOCK,
    KEY_SEMICOLON,
    KEY_SLASH,
    KEY_SPACE,
    KEY_UP,
    KEY_V,
    KEY_Y,
    KEY_Z,
    LAYOUTS,
    META_KEYS,
    MOUSE_BUTTONS,
    NON_SHIFT_MODIFIERS,
    PRINTABLE_KEYS,
    RESET_KEYS,
    SHIFT_KEYS,
    SHORTCUT_EXCLUDE_MODIFIERS,
    SHORTCUT_SWITCH_MODIFIERS,
    KeyStroke,
    is_enter_key,
    is_layout_sensitive_key,
    is_universal_trigger,
    keycode_name,
    render_keystrokes,
)
from .platform_factory import create_platform_backends
from .reports import FlightRecorder, append_report, summarize_word_timing
from .tray import BaseTray, TrayController, create_tray

log = logging.getLogger("retype")

# Non-letter symbol/digit keys eligible for hardware-timed late-Shift rollover recovery
# (e.g. pressing KEY_0 6ms before RightShift when closing a parenthesis: 'issue0' -> 'issue)').
_LATE_SHIFT_SYMBOL_KEYS = frozenset(DIGIT_KEYS) | frozenset({
    KEY_MINUS,
    KEY_EQUAL,
    KEY_LEFTBRACE,
    KEY_RIGHTBRACE,
    KEY_SEMICOLON,
    KEY_APOSTROPHE,
    KEY_GRAVE,
    KEY_BACKSLASH,
    KEY_COMMA,
    KEY_DOT,
    KEY_SLASH,
})
_LATE_SHIFT_WINDOW_S = 0.045

# Closed grammatical class of Hebrew proclitic prefixes ('משה וכלב') that attach via '-'
# to foreign/English words (e.g. 'ש-worker', 'ב-github', 'ה-backend', 'שה-server').
_HEBREW_PROCLITIC_CHARS = frozenset("משהוכלב")
_TYPO_UNDO_WINDOW_S = 15.0
_TYPO_RECENT_WINDOW_S = 120.0
_TYPO_EDIT_RETYPE_WINDOW_S = 20.0
_TYPO_SUPPRESS_TTL_S = 1800.0
_TYPO_EDIT_RETYPE_SUPPRESS_TTL_S = 120.0
_MAX_SUPPRESSED_TYPOS = 500
_CURSOR_EDIT_KEYS = frozenset({KEY_LEFT, KEY_RIGHT, KEY_UP, KEY_DOWN, KEY_HOME, KEY_END, KEY_DELETE})
_AUTO_REPORT_ARROW_KEYS = frozenset({KEY_LEFT, KEY_RIGHT})
_AUTO_REPORT_TYPE_WINDOW_S = 20.0
_AUTO_REPORT_ARROW_WINDOW_S = 10.0
_AUTO_REPORT_EDIT_WINDOW_S = 15.0
_AUTO_REPORT_COOLDOWN_S = 15.0


def _typo_suppression_key(layout: str, text: str) -> Tuple[str, str]:
    core = text.strip(".,!?;:()[]{}\"'`~")
    return (layout, (core or text).lower())
# Hebrew final-form letters (sofit) that never start a Hebrew word
_HEBREW_SOFIT = frozenset("ךםןףץ")

# Pure in-field Ctrl-only editing/clipboard shortcuts (without Shift/Alt/Meta) that never take
# a following unmodified Latin chord key. When pressed while in a non-Latin layout (e.g. Hebrew),
# retype switches to 'us' so the shortcut works, then restores the original layout once Ctrl
# is released so continuing to edit Hebrew (e.g. Ctrl+A to fix a typo) stays in Hebrew.
_RESTORE_LAYOUT_SHORTCUT_KEYS = frozenset({KEY_A, KEY_E, KEY_C, KEY_V, KEY_Z, KEY_Y})

# Keyboard-only toggle hotkey mappings
_DOUBLE_TAP_HOTKEY_CODE = {
    "double_rshift": KEY_RIGHTSHIFT,
    "double_lshift": KEY_LEFTSHIFT,
    "double_rctrl": KEY_RIGHTCTRL,
    "double_lctrl": KEY_LEFTCTRL,
    "double_ralt": KEY_RIGHTALT,
}
_SINGLE_KEY_HOTKEY_CODE = {
    "scrolllock": KEY_SCROLLLOCK,
    "pause": KEY_PAUSE,
}


def _is_layout_invariant_punct_trigger(trigger: KeyStroke) -> bool:
    """Return True for sentence-ending word-trigger punctuation ('?' and '!') that produces
    the exact same character under both US and Hebrew layouts."""
    return bool(trigger.shift) and trigger.code in (KEY_SLASH, KEY_1)


@dataclass
class CompletedWord:
    keys: List[KeyStroke]
    trigger: Optional[KeyStroke]
    layout: str
    text: str
    timestamp: float
    back_correctable: bool = True
    extra_triggers: List[KeyStroke] = field(default_factory=list)
    omit_appended_char: str = ""
    swap_final_char: str = ""
    pre_typo_keys: Optional[List[KeyStroke]] = None
    mash_pairs: Tuple[Tuple[int, int], ...] = ()

    def all_triggers(self) -> List[KeyStroke]:
        if self.trigger is None:
            return []
        if not self.extra_triggers:
            return [self.trigger]
        return [self.trigger, *self.extra_triggers]

    def can_back_correct_trigger(self) -> bool:
        if self.trigger is None:
            return False
        if self.trigger.code == KEY_SPACE:
            return True
        return _is_layout_invariant_punct_trigger(self.trigger) and bool(self.extra_triggers)


@dataclass
class RetypeRecord:
    keys: List[KeyStroke]
    trigger: Optional[KeyStroke]
    from_layout: str
    to_layout: str
    from_text: str
    to_text: str
    reason: str
    timestamp: float


@dataclass
class _DoubleTapState:
    down_at: float = 0.0
    clean: bool = False
    last_tap: float = 0.0


_CACHED_COMPOSITOR_REPEAT_DELAY_S: Optional[float] = None


def _get_compositor_repeat_delay_s() -> float:
    """On Linux GNOME/Mutter, query the compositor's software key-repeat delay (default 500ms)
    and return a conservative poison threshold (delay - 60ms, e.g. 0.44s). Kernel evdev sends
    val==2 at ~250ms, which forward_raw() ignores; holds shorter than the compositor delay emit
    only 1 character and must not poison the word buffer. Returns 0.0 if unknown."""
    global _CACHED_COMPOSITOR_REPEAT_DELAY_S
    if _CACHED_COMPOSITOR_REPEAT_DELAY_S is not None:
        return _CACHED_COMPOSITOR_REPEAT_DELAY_S
    delay_s = 0.0
    if sys.platform.startswith("linux"):
        try:
            out = subprocess.check_output(
                ["gsettings", "get", "org.gnome.desktop.peripherals.keyboard", "delay"],
                stderr=subprocess.DEVNULL,
                text=True,
                timeout=0.5,
            ).strip()
            parts = out.split()
            ms = int(parts[-1]) if parts else 0
            if 150 <= ms <= 2000:
                delay_s = max(0.18, (ms - 60) / 1000.0)
        except Exception:
            delay_s = 0.0
    _CACHED_COMPOSITOR_REPEAT_DELAY_S = delay_s
    return delay_s


class RetypeDaemon:
    def __init__(
        self,
        config: Config,
        layout_mgr=None,
        detector: Optional[LanguageDetector] = None,
        monitor=None,
        vkbd=None,
        *,
        report_uploader: Optional[Callable[[Dict[str, Any], str], Any]] = None,
        usage_state_path: Optional[Path] = None,
        report_hint_threshold: int = REPORT_HINT_CORRECTION_THRESHOLD,
    ) -> None:
        self.config = config
        self.enabled = config.enabled
        self.running = False

        # Initialize LanguageDetector (~8s wordfreq load) before creating platform
        # backends so global low-level OS input hooks don't stall waiting on the GIL.
        self.detector = (
            detector
            if detector is not None
            else LanguageDetector(min_word_length=config.min_word_length)
        )
        if layout_mgr is None or monitor is None or vkbd is None:
            p_layout, p_monitor, p_vkbd = create_platform_backends(config)
            self.layout_mgr = layout_mgr if layout_mgr is not None else p_layout
            self.monitor = monitor if monitor is not None else p_monitor
            self.vkbd = vkbd if vkbd is not None else p_vkbd
            self._owns_vkbd = vkbd is None
        else:
            self.layout_mgr = layout_mgr
            self.monitor = monitor
            self.vkbd = vkbd
            self._owns_vkbd = False
        self._ipc_sock: Optional[socket.socket] = None

        # Modifier, held-key & word-buffer state
        self._held_shift: Set[int] = set()
        self._held_mods: Set[int] = set()
        self._held_keys: Set[int] = set()
        self._key_down_ts: Dict[int, float] = {}
        self._repeat_delay_s: float = _get_compositor_repeat_delay_s()
        self._word_buf: List[KeyStroke] = []
        self._word_key_down_ts: List[float] = []
        self._word_key_up_ts: List[Optional[float]] = []
        self._word_mash_pairs: List[Tuple[int, int]] = []
        self._word_lead_echo_arm: Optional[Tuple[int, float]] = None
        self._word_lead_echo_bounced: bool = False
        self._word_swap_echo_held: bool = False
        self._word_mid_switched = False
        self._word_idle_corrected = False
        self._buf_poisoned = False
        self._poison_bs_count = 0
        self._bs_popped_count = 0
        self._poison_saw_char = False
        self._last_bs_time = 0.0
        self._last_key_time = 0.0
        self._last_printable_ts = 0.0
        self._last_printable_code = -1
        self._word_first_key_ts = 0.0
        self._just_selected_all = False
        self._last_unshifted_sym: Optional[Tuple[int, float]] = None
        self._late_shift_armed: Optional[Tuple[int, float, float]] = None

        # Customizable keyboard toggle & issue-capture hotkey state
        self._toggle_hk = _DoubleTapState()
        self._report_hk = _DoubleTapState()
        self._tray: Optional[BaseTray] = None
        self._flight_recorder = FlightRecorder()
        self._reports_path: Optional[Path] = None
        self._last_observed_layout: Optional[str] = None

        # History for Multi-word Back-correction / Context / Status
        self._last_completed: Optional[CompletedWord] = None
        self._word_chain: Deque[CompletedWord] = deque(maxlen=5)
        self._last_auto: Optional[RetypeRecord] = None
        self._last_il_time: float = 0.0
        self._open_single_quote: bool = False
        self._single_space_at: float = 0.0
        self._post_punct_at: float = 0.0
        self._extra_space_at: float = 0.0
        self._shortcut_restore_layout: Optional[str] = None
        # Session-level undo suppression: if the user undoes/edits a minor typo fix
        # (Backspace >= 2 into the fixed word, Ctrl+Backspace, Ctrl+Z, or repositioning/deleting
        # back to re-type the exact original word), never fight the user by re-correcting it again.
        self._suppressed_typos: Dict[Tuple[str, str], float] = {}
        self._pending_typo_undo: Optional[Tuple[str, str, float, int, bool]] = None
        self._recent_typo_fixes: Deque[Tuple[str, str, float]] = deque(maxlen=15)
        self._cursor_edited_at: float = 0.0
        self._words_since_cursor_edit: int = 0
        self._last_text_key_at: float = 0.0
        self._edit_report_armed_at: float = 0.0
        self._edit_report_edited_at: float = 0.0
        self._edit_report_typed_fix: bool = False
        self._last_auto_report_at: float = 0.0
        self._recent_switches: Deque[dict] = deque(maxlen=15)
        self._switch_count = 0
        self._report_uploader = report_uploader
        self._usage_state_path = usage_state_path
        self._report_hint_threshold = max(1, int(report_hint_threshold))
        if self._usage_state_path is not None:
            self._usage_state = UsageState.load(self._usage_state_path)
        elif self._owns_vkbd:
            self._usage_state = UsageState.load()
        else:
            self._usage_state = UsageState()
        self._usage_unsaved_delta = 0
        self._started_at = time.time()
        self._notify_lock = threading.Lock()
        self._pending_notify_msg: Optional[Tuple[str, int, bool]] = None
        self._notify_worker_running = False
        self._notify_id = 0
        self._notify_bus = None
        self._notify_close_timer: Optional[threading.Timer] = None

    @property
    def _passthrough(self) -> bool:
        return bool(getattr(self.monitor, "is_passthrough", False))

    def _forward(self, code: int, value: int) -> None:
        if self._passthrough and self.vkbd is not None:
            self.vkbd.forward_raw(code, value)

    def _setup_ipc(self) -> None:
        if not hasattr(socket, "AF_UNIX"):
            return
        sock_path = control_socket_path()
        try:
            sock_path.unlink()
        except FileNotFoundError:
            pass
        try:
            sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            sock.bind(str(sock_path))
            try:
                os.chmod(sock_path, 0o600)
            except OSError:
                pass
            sock.listen(5)
            sock.setblocking(False)
            self._ipc_sock = sock
        except OSError:
            self._ipc_sock = None

    def _flush_usage_state(self) -> None:
        if self._usage_unsaved_delta <= 0:
            return
        if not self._owns_vkbd and self._usage_state_path is None:
            return
        try:
            self._usage_state.save(self._usage_state_path)
            self._usage_unsaved_delta = 0
        except OSError:
            pass

    def _record_correction_count(self) -> None:
        self._switch_count += 1
        if self._usage_state.report_hint_shown:
            return
        self._usage_state.correction_count += 1
        self._usage_unsaved_delta += 1
        if (
            self._usage_state.correction_count >= self._report_hint_threshold
            and self.config.report_hotkey != "none"
        ):
            self._usage_state.report_hint_shown = True
            self._flush_usage_state()
            hk_label = toggle_hotkey_label(self.config.report_hotkey)
            self._notify(
                f"Spot a missed switch or wrong fix? Press {hk_label} to report it "
                f"(checked locally for private info first).",
                timeout_ms=6000,
            )
        elif self._usage_unsaved_delta >= 5:
            self._flush_usage_state()

    def _cleanup(self) -> None:
        self._flush_usage_state()
        if self._tray is not None:
            try:
                self._tray.stop()
            except Exception:
                pass
            self._tray = None
        if self.vkbd is not None and hasattr(self.vkbd, "release_all_held"):
            try:
                self.vkbd.release_all_held()
            except OSError:
                pass
        self.monitor.close()
        if self.vkbd is not None and self._owns_vkbd:
            self.vkbd.close()
            self.vkbd = None
        if self._ipc_sock is not None:
            try:
                self._ipc_sock.close()
            except OSError:
                pass
            self._ipc_sock = None
        try:
            control_socket_path().unlink()
        except FileNotFoundError:
            pass

    def _clear_buffer(self, clear_history: bool = True) -> None:
        self._word_buf.clear()
        self._word_key_down_ts.clear()
        self._word_key_up_ts.clear()
        self._word_mash_pairs.clear()
        self._word_lead_echo_arm = None
        self._word_lead_echo_bounced = False
        self._word_swap_echo_held = False
        self._word_first_key_ts = 0.0
        self._word_mid_switched = False
        self._word_idle_corrected = False
        self._buf_poisoned = False
        self._poison_bs_count = 0
        self._bs_popped_count = 0
        self._poison_saw_char = False
        self._just_selected_all = False
        self._last_unshifted_sym = None
        self._late_shift_armed = None
        if clear_history:
            self._last_completed = None
            self._word_chain.clear()
            self._last_auto = None
            self._open_single_quote = False
            self._single_space_at = 0.0
            self._post_punct_at = 0.0
            self._extra_space_at = 0.0

    def _suppress_typo(
        self,
        layout: str,
        norm_from: str,
        reason: str,
        now: Optional[float] = None,
    ) -> None:
        key = (layout, norm_from)
        base_now = time.monotonic() if now is None else now
        ttl = (
            _TYPO_EDIT_RETYPE_SUPPRESS_TTL_S
            if reason == "edited-retyped"
            else _TYPO_SUPPRESS_TTL_S
        )
        exp = base_now + ttl
        prev_exp = self._suppressed_typos.get(key)
        if prev_exp is None or base_now > prev_exp:
            if (
                key not in self._suppressed_typos
                and len(self._suppressed_typos) >= _MAX_SUPPRESSED_TYPOS
            ):
                oldest = next(iter(self._suppressed_typos))
                self._suppressed_typos.pop(oldest, None)
            self._suppressed_typos[key] = exp
            log.info("Suppressing minor typo fix [%s] for %r (%s)", layout, norm_from, reason)
            self._flight_recorder.record_decision(
                "typo_suppressed", layout, layout, norm_from, norm_from, reason
            )
        else:
            self._suppressed_typos[key] = max(prev_exp, exp)
        self._pending_typo_undo = None

    def _mark_cursor_edit(self, ts: Optional[float] = None) -> None:
        self._cursor_edited_at = time.monotonic() if ts is None else ts
        self._words_since_cursor_edit = 0

    def _is_typo_blocked_by_user(self, layout: str, from_text: str, now: float) -> bool:
        key = _typo_suppression_key(layout, from_text)
        exp = self._suppressed_typos.get(key)
        if exp is not None:
            if now <= exp:
                return True
            self._suppressed_typos.pop(key, None)
        if self._pending_typo_undo is not None:
            t_lay, t_norm, t_ts, _, _ = self._pending_typo_undo
            if (now - t_ts) <= _TYPO_UNDO_WINDOW_S and key == (t_lay, t_norm):
                self._suppress_typo(t_lay, t_norm, "retyped", now=now)
                return True
        if (
            self._cursor_edited_at > 0.0
            and (now - self._cursor_edited_at) <= _TYPO_EDIT_RETYPE_WINDOW_S
        ):
            for r_lay, r_norm, r_ts in reversed(self._recent_typo_fixes):
                if (now - r_ts) > _TYPO_RECENT_WINDOW_S:
                    break
                if (
                    key == (r_lay, r_norm)
                    and self._words_since_cursor_edit <= max(1, len(r_norm.split()) - 1)
                ):
                    self._suppress_typo(r_lay, r_norm, "edited-retyped", now=now)
                    return True
        return False

    def _update_key_state(self, ev: RawKeyEvent) -> None:
        code, val = ev.code, ev.value
        if code in MOUSE_BUTTONS:
            return
        if val == 1:
            self._held_keys.add(code)
            self._key_down_ts[code] = ev.timestamp
            if code in SHIFT_KEYS:
                self._held_shift.add(code)
            elif code in NON_SHIFT_MODIFIERS:
                self._held_mods.add(code)
        elif val == 0:
            self._held_keys.discard(code)
            if code in SHIFT_KEYS:
                self._held_shift.discard(code)
            elif code in NON_SHIFT_MODIFIERS:
                self._held_mods.discard(code)

    def _perform_replace_passthrough(
        self,
        keys: List[KeyStroke],
        trigger: KeyStroke,
        target_layout: str,
        delete_count: Optional[int] = None,
        restore_keys: Optional[List[KeyStroke]] = None,
    ) -> bool:
        """Pass-through mode replacement: because physical keyboards are grabbed and
        `trigger` (Space / Enter / ! / ?) has NOT been forwarded to uinput yet, the
        focused app has EXACTLY `delete_count` (default `len(keys)`) characters on screen
        and ZERO physical keys can interleave while we delete, switch layout, replay,
        and then forward `trigger`."""
        if self.vkbd is None:
            return False

        # Release any currently held rollover/modifier keys on uinput so none collide with Super
        released_held = self.vkbd.release_all_held() if hasattr(self.vkbd, "release_all_held") else []
        held_mods = [c for c in released_held if c in SHIFT_KEYS or c in NON_SHIFT_MODIFIERS]

        # Tiny settle so the app finishes committing the last character before Backspaces
        settle_s = max(0.0, min(self.config.pre_delete_settle_ms, 12.0) / 1000.0)
        if settle_s > 0:
            time.sleep(settle_s)

        self.vkbd.send_backspaces(len(keys) if delete_count is None else delete_count)
        switched = self.layout_mgr.switch_to(
            target_layout,
            self.vkbd.send_switch_layout,
            timeout_ms=self.config.switch_timeout_ms,
            settle_ms=self.config.switch_settle_ms,
        )
        if not switched:
            log.warning(
                "Layout switch to %s not confirmed within %.0fms; restoring text",
                target_layout,
                self.config.switch_timeout_ms,
            )

        self.vkbd.replay_keystrokes(keys if (switched or restore_keys is None) else restore_keys)

        # Restore Shift/Ctrl/Alt if held for the trigger (e.g. '!', '?', Shift/Alt/Ctrl+Enter)
        for mc in held_mods:
            self.vkbd.press(mc)
        if held_mods:
            time.sleep(max(self.config.key_delay_ms / 1000.0, 0.002))
        self.vkbd.press(trigger.code)
        return switched

    def _perform_typo_replace_passthrough(
        self,
        delete_count: int,
        new_keys: List[KeyStroke],
        trigger: KeyStroke,
    ) -> bool:
        """Pass-through minor typo replacement within the current layout (no layout switch)."""
        if self.vkbd is None:
            return False
        released_held = self.vkbd.release_all_held() if hasattr(self.vkbd, "release_all_held") else []
        held_mods = [c for c in released_held if c in SHIFT_KEYS or c in NON_SHIFT_MODIFIERS]
        settle_s = max(0.0, min(self.config.pre_delete_settle_ms, 10.0) / 1000.0)
        if settle_s > 0:
            time.sleep(settle_s)
        self.vkbd.send_backspaces(delete_count)
        self.vkbd.replay_keystrokes(new_keys)
        for mc in held_mods:
            self.vkbd.press(mc)
        if held_mods:
            time.sleep(max(self.config.key_delay_ms / 1000.0, 0.002))
        self.vkbd.press(trigger.code)
        return True

    def _perform_idle_typo_replace_passthrough(
        self,
        delete_count: int,
        new_keys: List[KeyStroke],
    ) -> bool:
        """Pass-through idle-pause typo replacement (no trigger key yet)."""
        if self.vkbd is None:
            return False
        if hasattr(self.vkbd, "release_all_held"):
            self.vkbd.release_all_held()
        settle_s = max(0.0, min(self.config.pre_delete_settle_ms, 10.0) / 1000.0)
        if settle_s > 0:
            time.sleep(settle_s)
        self.vkbd.send_backspaces(delete_count)
        self.vkbd.replay_keystrokes(new_keys)
        return True

    def _maybe_apply_late_shift_symbol(self, now_ts: float) -> bool:
        """Fix an inverted Shift+symbol chord in pass-through mode when the symbol key
        landed <= 45ms before Shift while still held, and Shift was released unused."""
        armed = self._late_shift_armed
        self._late_shift_armed = None
        if armed is None:
            return False
        sym_code, sym_ts, dt_s = armed
        if (
            not self._passthrough
            or not self.enabled
            or not self.config.minor_typo_correction
            or self._held_mods
            or self._held_shift
            or sym_code in self._held_keys
            or self.monitor.is_capslock_on()
        ):
            return False
        if self._repeat_delay_s > 0.0 and (now_ts - sym_ts) >= self._repeat_delay_s:
            return False
        cur_layout = self.layout_mgr.get_current_layout() or self._last_observed_layout or "us"
        pair = LAYOUTS.get(cur_layout, {}).get(sym_code)
        if pair is None or pair[0].isalpha() or pair[1].isalpha() or pair[0] == pair[1]:
            return False
        ok = self._perform_idle_typo_replace_passthrough(1, [KeyStroke(sym_code, True)])
        if not ok:
            return False
        if self._word_buf and self._word_buf[-1] == KeyStroke(sym_code, False):
            self._word_buf[-1] = KeyStroke(sym_code, True)
        log.info(
            "Late-shift symbol fix [%s] (dt=%.0fms): %r -> %r",
            cur_layout,
            dt_s * 1000.0,
            pair[0],
            pair[1],
        )
        self._flight_recorder.record_decision(
            "typo_fix",
            cur_layout,
            cur_layout,
            pair[0],
            pair[1],
            f"typo:late-shift(dt:{dt_s * 1000.0:.0f}ms)",
            word_keys=list(self._word_buf),
        )
        return True

    def _perform_typo_replace_passive(
        self,
        delete_count: int,
        new_keys: List[KeyStroke],
        trigger: Optional[KeyStroke],
        pending_batch: Optional[Deque[RawKeyEvent]] = None,
    ) -> Tuple[bool, List[KeyStroke]]:
        """Passive-mode minor typo replacement within the current layout (macOS/Windows)."""
        if self.vkbd is None:
            return False, []
        ok_to_proceed, rollover_keys, can_grab = self._collect_rollover_and_settle(
            trigger, pending_batch
        )
        if not ok_to_proceed:
            return False, []

        grabbed_events: List[RawKeyEvent] = []
        trailing_keys: List[KeyStroke] = []
        aborted = False
        atomic_grab = False
        try:
            ok_grab, atomic_grab = self._begin_passive_grab(can_grab, rollover_keys)
            if not ok_grab:
                aborted = True
            else:
                total_chars = delete_count + (1 if trigger is not None else 0) + len(rollover_keys)
                self.vkbd.send_backspaces(total_chars)
                replay = list(new_keys)
                if trigger is not None:
                    replay.append(trigger)
                replay.extend(rollover_keys)
                self.vkbd.replay_keystrokes(replay)
                trailing_keys = list(rollover_keys)
                self._drain_and_retype_while_grabbed(
                    can_grab, atomic_grab, grabbed_events, trailing_keys
                )
        finally:
            if can_grab:
                ungrabbed = self.monitor.ungrab_keyboards()
                if ungrabbed:
                    grabbed_events.extend(ungrabbed)

        if grabbed_events:
            self._retype_grabbed(grabbed_events, trailing_keys)
        if aborted:
            return False, []
        return True, trailing_keys

    def _perform_mid_word_replace_passthrough(
        self,
        delete_count: int,
        replay_keys: List[KeyStroke],
        target_layout: str,
    ) -> bool:
        """Pass-through mid-word replacement: the latest key in `replay_keys` has NOT been
        forwarded yet, so exactly `delete_count` characters are on screen. Delete them,
        switch layout, and replay all keys including the new key in one strictly ordered burst."""
        if self.vkbd is None:
            return False

        if hasattr(self.vkbd, "release_all_held"):
            self.vkbd.release_all_held()

        settle_s = max(0.0, min(self.config.pre_delete_settle_ms, 10.0) / 1000.0)
        if settle_s > 0:
            time.sleep(settle_s)

        self.vkbd.send_backspaces(delete_count)
        switched = self.layout_mgr.switch_to(
            target_layout,
            self.vkbd.send_switch_layout,
            timeout_ms=self.config.switch_timeout_ms,
            settle_ms=self.config.switch_settle_ms,
        )
        if not switched:
            log.warning(
                "Mid-word layout switch to %s not confirmed within %.0fms; restoring text",
                target_layout,
                self.config.switch_timeout_ms,
            )

        self.vkbd.replay_keystrokes(replay_keys)
        return switched

    def _count_context_words(
        self,
        prior_chain: List[CompletedWord],
        current_layout: str,
        available: List[str],
        now: float,
    ) -> int:
        other_layouts = [l for l in available if l != current_layout]
        context_words = 0
        ref_ctx_time = now
        for pw in reversed(prior_chain):
            if pw.layout == current_layout and (ref_ctx_time - pw.timestamp) <= 10.0:
                ambiguous = any(
                    self.detector.should_back_correct(pw.keys, current_layout, ol)
                    for ol in other_layouts
                )
                if not ambiguous:
                    context_words += 1
                ref_ctx_time = pw.timestamp
            else:
                break
        return context_words

    def _collect_back_correct_prefixes(
        self,
        prior_chain: List[CompletedWord],
        from_layout: str,
        to_layout: str,
        now: float,
        context_words: int = 0,
        next_word: Optional[str] = None,
    ) -> List[Tuple[CompletedWord, List[KeyStroke]]]:
        prefix_words: List[Tuple[CompletedWord, List[KeyStroke]]] = []
        ref_time = now
        total_chars = 0
        cur_next_word = next_word
        for prev_word in reversed(prior_chain):
            trig_len = len(prev_word.all_triggers())
            word_chars = len(prev_word.keys) + trig_len
            if (
                prev_word.back_correctable
                and prev_word.layout == from_layout
                and prev_word.can_back_correct_trigger()
                and (ref_time - prev_word.timestamp) <= 6.0
                and (total_chars + word_chars) <= 45
            ):
                bc_keys = self.detector.back_correct_keys(
                    prev_word.keys,
                    from_layout,
                    to_layout,
                    allow_typo=self.config.minor_typo_correction,
                    context_words=context_words,
                    next_word=cur_next_word,
                )
                if bc_keys is not None:
                    prefix_words.append((prev_word, bc_keys))
                    total_chars += word_chars
                    ref_time = prev_word.timestamp
                    if cur_next_word is not None:
                        cur_next_word = render_keystrokes(bc_keys, to_layout)
                    continue
            break
        prefix_words.reverse()
        return prefix_words

    def _try_mid_word_switch(self, new_ks: KeyStroke) -> bool:
        """Check if appending `new_ks` makes the current word prefix unambiguously wrong-layout.
        If so, replace the already-typed prefix (+ any ambiguous preceding words) live BEFORE
        forwarding `new_ks` and return True."""
        if self.monitor.is_capslock_on():
            return False

        current_layout = self.layout_mgr.get_current_layout()
        if not current_layout:
            return False

        gnome_sources = self.layout_mgr.get_sources()
        available = [l for l in gnome_sources if l in self.config.layouts]
        if len(available) < 2:
            return False
        candidate_keys = self._word_buf + [new_ks]
        now = time.monotonic()
        prior_chain = list(self._word_chain)
        context_words = self._count_context_words(prior_chain, current_layout, available, now)

        decision = self.detector.detect_prefix(
            candidate_keys, current_layout, available, context_words=context_words
        )
        if decision is None:
            return False

        prefix_words = self._collect_back_correct_prefixes(
            prior_chain,
            decision.from_layout,
            decision.to_layout,
            now,
            context_words=context_words,
            next_word=None,
        )
        replay_keys: List[KeyStroke] = []
        delete_count = len(self._word_buf)
        from_parts: List[str] = []
        to_parts: List[str] = []
        for pw, bc_keys in prefix_words:
            replay_keys.extend(bc_keys)
            delete_count += len(pw.keys)
            for tks in pw.all_triggers():
                replay_keys.append(tks)
                delete_count += 1
            from_parts.append(pw.text)
            to_parts.append(render_keystrokes(bc_keys, decision.to_layout))

        replay_keys.extend(candidate_keys)
        from_parts.append(decision.from_text)
        to_parts.append(decision.to_text)
        from_text = " ".join(from_parts)
        to_text = " ".join(to_parts)

        self._word_chain.clear()
        log.info(
            "Mid-word switch [%s -> %s] (%s): %r -> %r",
            decision.from_layout,
            decision.to_layout,
            decision.reason,
            from_text,
            to_text,
        )

        ok = self._perform_mid_word_replace_passthrough(
            delete_count, replay_keys, decision.to_layout
        )
        self._word_buf = list(candidate_keys)
        self._word_mash_pairs.clear()
        self._word_lead_echo_arm = None
        self._word_lead_echo_bounced = False
        self._word_swap_echo_held = False
        self._word_mid_switched = True
        self._flight_recorder.record_decision(
            "mid_word_switch",
            decision.from_layout,
            decision.to_layout,
            from_text,
            to_text,
            decision.reason,
            context_words=context_words,
            word_keys=candidate_keys,
            extra={
                "ok": ok,
                "delete_count": delete_count,
                "prefix_words": [pw.text for pw, _ in prefix_words],
                "to_zipf": decision.to_zipf,
                "margin": decision.margin,
            },
        )
        if ok:
            self._last_observed_layout = decision.to_layout
            if decision.from_layout == "il" or decision.to_layout == "il":
                self._last_il_time = now
            if decision.to_layout == "us" and "'" in decision.to_text:
                if decision.to_text.startswith("'") and not decision.to_text.endswith("'"):
                    self._open_single_quote = True
                elif decision.to_text.endswith("'"):
                    self._open_single_quote = False
            self._record_correction_count()
            self._recent_switches.appendleft(
                {
                    "time": time.strftime("%H:%M:%S"),
                    "from": decision.from_layout,
                    "to": decision.to_layout,
                    "from_text": from_text,
                    "to_text": to_text,
                    "reason": decision.reason,
                }
            )
        return True

    @staticmethod
    def _recent_context_words(
        prior_chain: List[_ChainWord],
        current_layout: str,
        exclude_tail: int = 1,
        max_words: int = 3,
    ) -> List[str]:
        """Extract up to `max_words` clean preceding words from `prior_chain` for ContextGRU-LM."""
        if len(prior_chain) <= exclude_tail:
            return []
        end_idx = len(prior_chain) - exclude_tail
        words: List[str] = []
        ref_ts = prior_chain[end_idx].timestamp
        for idx in range(end_idx - 1, max(-1, end_idx - 1 - max_words), -1):
            cw = prior_chain[idx]
            if (
                cw.layout != current_layout
                or cw.trigger is None
                or cw.trigger.code != KEY_SPACE
                or (ref_ts - cw.timestamp) > 6.0
            ):
                break
            txt = render_keystrokes(cw.keys, current_layout).strip()
            if not txt or txt.endswith((".", "!", "?", ";", ":")):
                break
            # Take last space-separated token if cw holds a compound phrase
            tok = txt.split()[-1].strip(".,!?;:\"'()[]")
            if not tok:
                break
            words.append(tok)
            ref_ts = cw.timestamp
        words.reverse()
        return words

    @staticmethod
    def _recent_raw_tokens(
        prior_chain: List[_ChainWord],
        current_layout: str,
        exclude_tail: int = 1,
        max_words: int = 4,
    ) -> List[str]:
        """Extract up to `max_words` raw preceding whitespace-separated tokens from
        `prior_chain` (preserving punctuation, brackets, operators, and flags) within
        the same clause/line for code-context guards."""
        if len(prior_chain) <= exclude_tail:
            return []
        end_idx = len(prior_chain) - exclude_tail
        tokens: List[str] = []
        ref_ts = prior_chain[end_idx].timestamp
        for idx in range(end_idx - 1, max(-1, end_idx - 1 - max_words), -1):
            cw = prior_chain[idx]
            if (
                cw.layout != current_layout
                or cw.trigger is None
                or cw.trigger.code != KEY_SPACE
                or cw.extra_triggers
                or (ref_ts - cw.timestamp) > 6.0
            ):
                break
            raw_txt = (cw.text or render_keystrokes(cw.keys, current_layout)).strip()
            if not raw_txt or raw_txt.endswith((".", "!", "?")):
                break
            parts = raw_txt.split()
            for tok in reversed(parts):
                tokens.append(tok)
            ref_ts = cw.timestamp
        tokens.reverse()
        return tokens

    def _try_idle_correction(self, now: Optional[float] = None) -> bool:
        """After a brief typing pause (~350ms) with no keys held in pass-through mode,
        apply high-confidence layout switches or already-passed typos without waiting for Space."""
        idle_ms = self.config.idle_correction_ms
        if (
            idle_ms <= 0
            or not self._passthrough
            or not self.enabled
            or self._buf_poisoned
            or self._word_idle_corrected
            or len(self._word_buf) < 2
            or self._held_keys
            or self._held_mods
            or self._held_shift
            or self.monitor.is_capslock_on()
        ):
            return False

        now_ts = time.monotonic() if now is None else now
        if self._last_key_time <= 0.0 or (now_ts - self._last_key_time) < (idle_ms / 1000.0):
            return False
        # Never fight the user right after manual Backspace or cursor editing
        if self._last_bs_time > 0.0 and (now_ts - self._last_bs_time) < 1.2:
            self._word_idle_corrected = True
            return False
        if self._cursor_edited_at > 0.0 and (now_ts - self._cursor_edited_at) < 1.2:
            self._word_idle_corrected = True
            return False

        # Run at most once per typing pause
        self._word_idle_corrected = True

        current_layout = self.layout_mgr.get_current_layout()
        if not current_layout:
            return False

        keys = list(self._word_buf)
        mash_pairs = tuple(self._word_mash_pairs)
        rendered = render_keystrokes(keys, current_layout)
        if not rendered:
            return False

        is_prefix = self.detector.is_known_prefix(keys, current_layout)
        is_common_prefix = self.detector.is_common_prefix(keys, current_layout) if is_prefix else False

        gnome_sources = self.layout_mgr.get_sources()
        available = [l for l in gnome_sources if l in self.config.layouts]
        has_other_layout = any(l != current_layout for l in available)
        prior_chain = list(self._word_chain)
        context_words = (
            self._count_context_words(prior_chain, current_layout, available, now_ts)
            if has_other_layout
            else 0
        )

        # 1) Wrong-layout word sitting at end of input (e.g. 'cuer' -> 'בוקר', 'גקנוע' -> 'debug',
        #    or rare-prefix-only high-frequency target like 'euk' -> 'קול' / 'yuc' -> 'טוב' whose
        #    only English continuations are obscure words like 'eukaryotic' / 'yucca').
        #    Never rewrite a prefix of a common word in the current language while the user may be thinking.
        if has_other_layout and not self._word_mid_switched and (not is_prefix or not is_common_prefix):
            decision = self.detector.detect(
                keys, current_layout, available, context_words=context_words
            )
            if decision is not None and is_prefix:
                cur_sc = self.detector.score_candidate(rendered, current_layout)
                if not (
                    cur_sc.zipf == 0.0
                    and cur_sc.lm_score <= -3.50
                    and decision.to_zipf >= 4.8
                ):
                    decision = None
            if (
                decision is not None
                and not is_prefix
                and current_layout == "us"
                and context_words >= 1
                and decision.to_layout != current_layout
                and self.config.minor_typo_correction
            ):
                idle_pref_typo = self.detector.suggest_minor_typo(
                    keys,
                    current_layout,
                    open_single_quote=self._open_single_quote,
                    mash_pairs=mash_pairs,
                )
                if (
                    idle_pref_typo is not None
                    and not self._is_typo_blocked_by_user(
                        current_layout, idle_pref_typo.from_text, now_ts
                    )
                    and (
                        (
                            idle_pref_typo.kind in ("swap", "repeat", "rollover")
                            and decision.to_zipf < 4.8
                            and (idle_pref_typo.to_zipf - decision.to_zipf) >= 1.5
                        )
                        or (
                            idle_pref_typo.kind == "insert"
                            and idle_pref_typo.to_text
                            and idle_pref_typo.to_text[-1].lower() == rendered[-1].lower()
                            and decision.to_zipf < 4.8
                            and idle_pref_typo.to_zipf >= 6.0
                            and (idle_pref_typo.to_zipf - decision.to_zipf) >= 2.0
                        )
                    )
                ):
                    decision = None
            if decision is not None:
                prefix_words = self._collect_back_correct_prefixes(
                    prior_chain, decision.from_layout, decision.to_layout, now_ts
                )
                replay_keys: List[KeyStroke] = []
                delete_count = len(keys)
                from_parts: List[str] = []
                to_parts: List[str] = []
                for pw, bc_keys in prefix_words:
                    replay_keys.extend(bc_keys)
                    delete_count += len(pw.keys)
                    for tks in pw.all_triggers():
                        replay_keys.append(tks)
                        delete_count += 1
                    from_parts.append(pw.text)
                    to_parts.append(render_keystrokes(bc_keys, decision.to_layout))

                cur_replay_keys = decision.replay_keys or keys
                replay_keys.extend(cur_replay_keys)
                from_parts.append(decision.from_text)
                to_parts.append(decision.to_text)
                from_text = " ".join(from_parts)
                to_text = " ".join(to_parts)

                self._word_chain.clear()
                log.info(
                    "Idle switch [%s -> %s] (%s): %r -> %r",
                    decision.from_layout,
                    decision.to_layout,
                    decision.reason,
                    from_text,
                    to_text,
                )
                ok = self._perform_mid_word_replace_passthrough(
                    delete_count, replay_keys, decision.to_layout
                )
                self._word_buf = list(cur_replay_keys)
                self._word_key_down_ts.clear()
                self._word_key_up_ts.clear()
                self._word_mash_pairs.clear()
                self._word_lead_echo_arm = None
                self._word_lead_echo_bounced = False
                self._word_swap_echo_held = False
                self._word_mid_switched = True
                self._flight_recorder.record_decision(
                    "idle_switch",
                    decision.from_layout,
                    decision.to_layout,
                    from_text,
                    to_text,
                    decision.reason,
                    context_words=context_words,
                    word_keys=keys,
                    extra={
                        "ok": ok,
                        "delete_count": delete_count,
                        "prefix_words": [pw.text for pw, _ in prefix_words],
                        "to_zipf": decision.to_zipf,
                        "margin": decision.margin,
                    },
                )
                if ok:
                    self._last_observed_layout = decision.to_layout
                    if decision.from_layout == "il" or decision.to_layout == "il":
                        self._last_il_time = now_ts
                    self._record_correction_count()
                    self._recent_switches.appendleft(
                        {
                            "time": time.strftime("%H:%M:%S"),
                            "from": decision.from_layout,
                            "to": decision.to_layout,
                            "from_text": from_text,
                            "to_text": to_text,
                            "reason": f"idle:{decision.reason}",
                        }
                    )
                return ok

        # 2) Already-passed minor typo or accidental space split (e.g. 'toekn' -> 'token',
        #    'sisue' -> 'issue', "let;'s" -> "let's", 'a nother' -> 'another')
        if not self.config.minor_typo_correction:
            return False

        typo = (
            None
            if is_prefix
            else self.detector.suggest_minor_typo(
                keys,
                current_layout,
                open_single_quote=self._open_single_quote,
                mash_pairs=mash_pairs,
                check_other_layout=has_other_layout,
            )
        )
        delete_typo_count = len(keys)
        replaced_prev_word = False

        raw_minor_typo_kind = typo.kind if typo is not None else None

        if typo is not None:
            # Only apply mid-pause single-word typos where the user already typed past the error
            # (same final char, not an unclosed omission or trailing double-letter like 'congressionall',
            # and solid target frequency for short words so rare name prefixes stay untouched).
            # Exceptions:
            # - Closing punctuation (e.g. 'corect)'): omissions are safe because the word is finished.
            # - Final-2-char swap on a 4+ char word into a top-frequency target (Zipf >= 5.0) that is
            #   not a prefix of any attested word down to Zipf ~2.0 (e.g. 'רוהצ' -> 'רוצה', 'wiht' -> 'with').
            # - Final-2-char transposition on an 8+ char exact-anagram rollover (e.g. 'susbcirtiopsn' -> 'subscriptions')
            #   that is not a prefix of any attested word.
            closed_punct = rendered[-1] in '.,!?;:)]}"\''
            min_idle_z = (
                3.8
                if len(rendered) <= 6
                else (3.5 if len(rendered) <= 8 else (2.6 if closed_punct else 3.0))
            )
            if typo.kind == "rollover" and not self.detector.is_deep_prefix(keys, current_layout):
                if len(rendered) == 6:
                    min_idle_z = min(min_idle_z, 3.4)
                elif len(rendered) >= 8:
                    min_idle_z = min(min_idle_z, 2.4)
            final_char_ok = bool(typo.to_text) and (
                typo.to_text[-1].lower() == rendered[-1].lower()
                or (
                    typo.kind == "swap"
                    and len(rendered) >= 4
                    and typo.to_zipf >= 5.0
                    and not self.detector.is_deep_prefix(keys, current_layout)
                )
                or (
                    typo.kind == "rollover"
                    and len(rendered) >= 8
                    and len(typo.to_text) == len(rendered)
                    and rendered[-2:].lower() == (typo.to_text[-1] + typo.to_text[-2]).lower()
                    and not self.detector.is_deep_prefix(keys, current_layout)
                )
                or (
                    typo.kind == "edit2"
                    and len(rendered) >= 6
                    and typo.to_zipf >= 5.0
                    and rendered[-2:].lower() == (typo.to_text[-1] + typo.to_text[-2]).lower()
                    and (len(keys) - 2, len(keys) - 1) in mash_pairs
                    and not self.detector.is_deep_prefix(keys, current_layout)
                )
            )
            # - 8+ char US leading-character omission (e.g. 'quivalent' -> 'equivalent') where the
            #   user already typed the entire remainder of the word and it is not a prefix of any
            #   attested word down to Zipf ~2.0 (0 collisions across all 189k rare EN prefixes).
            lead_omit_ok = (
                typo.kind == "omit"
                and current_layout == "us"
                and len(rendered) >= 8
                and bool(typo.to_text)
                and len(typo.to_text) == len(rendered) + 1
                and typo.to_text[1:].lower() == rendered.lower()
                and not self.detector.is_deep_prefix(keys, current_layout)
            )
            # - 6+ char US lowercase doubled-letter omission with >=3 trailing chars already typed
            #   past the doubled letter (e.g. 'sesion' -> 'session', 'acessible' -> 'accessible')
            #   when not a known or deep prefix (0/126,124 proper-prefix collisions).
            dbl_internal_omit_ok = False
            if (
                typo.kind == "omit"
                and current_layout == "us"
                and rendered.islower()
                and rendered.isalpha()
                and len(rendered) >= 6
                and bool(typo.to_text)
                and len(typo.to_text) == len(rendered) + 1
                and typo.to_zipf >= 4.2
                and not self.detector.is_deep_prefix(keys, current_layout)
                and not self.detector.is_common_prefix(keys, current_layout)
            ):
                t_dbl = typo.to_text.lower()
                if any(
                    t_dbl[:i_d] + t_dbl[i_d + 1 :] == rendered and t_dbl[i_d] == t_dbl[i_d - 1]
                    for i_d in range(1, len(rendered) - 2)
                ):
                    dbl_internal_omit_ok = True
            # - 10+ char US lowercase strictly-OOV deep-internal single-char omission (e.g.
            #   'autnomously' -> 'autonomously', 'simultaneosly' -> 'simultaneously') where
            #   >=3 trailing chars were typed past the missing letter, the CharGRU LM confirms
            #   an unnatural OOV stem (cur_lm <= -1.95, Δlm >= +0.25), and the buffer is not
            #   a prefix of any attested word down to Zipf ~2.0 (0 real English prefix collisions
            #   across 55,818 proper prefixes of 400k wordfreq EN + 63k /usr/share/dict/words).
            deep_internal_omit_ok = False
            if (
                typo.kind == "omit"
                and current_layout == "us"
                and rendered.islower()
                and rendered.isalpha()
                and len(rendered) >= 10
                and bool(typo.to_text)
                and len(typo.to_text) == len(rendered) + 1
                and typo.to_text[0].lower() == rendered[0].lower()
                and typo.to_text[-3:].lower() == rendered[-3:].lower()
                and typo.to_zipf >= 2.5
                and typo.reason.startswith("typo:omit(z:0.0->")
                and not self.detector.is_deep_prefix(keys, current_layout)
            ):
                lm_u = self.detector._lms.get("us")
                if lm_u is not None:
                    cur_lm_u = lm_u.mean_log_prob(rendered)
                    if cur_lm_u <= -1.95 and (lm_u.mean_log_prob(typo.to_text.lower()) - cur_lm_u) >= 0.25:
                        morph_or_split_u = False
                        if "us" in self.detector._typo_engines:
                            from .typo_model import (
                                best_missing_space_split_zipf,
                                is_valid_morph_form,
                            )

                            w2z_u = self.detector._typo_engines["us"].index.word_to_zipf
                            if (
                                best_missing_space_split_zipf(rendered, "en", w2z_u) >= 3.0
                                or is_valid_morph_form(rendered, "us", w2z_u)
                            ):
                                morph_or_split_u = True
                        if not morph_or_split_u:
                            deep_internal_omit_ok = True
                            min_idle_z = min(min_idle_z, 2.5)
            was_deferred_omit = typo.kind == "omit"
            if (
                not final_char_ok
                or typo.kind == "case"
                or (
                    typo.kind == "omit"
                    and not closed_punct
                    and not lead_omit_ok
                    and not dbl_internal_omit_ok
                    and not deep_internal_omit_ok
                )
                or typo.to_zipf < min_idle_z
                or (
                    typo.kind == "repeat"
                    and len(rendered) >= 2
                    and rendered[-1].lower() == rendered[-2].lower()
                )
            ):
                typo = None
        else:
            was_deferred_omit = False

        # Missing-space split on idle pause only when the word is explicitly closed with
        # punctuation (e.g. 'they werecreated.' -> 'they were created.'): unfinished tokens
        # without closing punctuation stay untouched until Space so partial typing never splits.
        if (
            typo is None
            and not is_prefix
            and rendered[-1] in '.,!?;:)]}"\''
            and len(rendered) >= 5
        ):
            ms_idle = self.detector.suggest_missing_space_typo(keys, current_layout)
            if ms_idle is not None and ms_idle.to_text and ms_idle.to_text[-1] == rendered[-1]:
                typo = ms_idle

        if (
            (typo is None or typo.kind in ("omit", "repeat", "insert"))
            and prior_chain
            and prior_chain[-1].layout == current_layout
            and prior_chain[-1].trigger is not None
            and prior_chain[-1].trigger.code == KEY_SPACE
            and (now_ts - prior_chain[-1].timestamp) <= 6.0
        ):
            prev_w = prior_chain[-1]
            if not any(ks.code == KEY_SPACE for ks in prev_w.keys):
                if typo is None and not is_common_prefix and len(rendered) >= 4:
                    ctx_prev_idle = self._recent_context_words(prior_chain, current_layout, exclude_tail=1)
                    ctx_res = self.detector.suggest_context_typo(
                        prev_w.keys, keys, current_layout, prev_context_words=ctx_prev_idle
                    )
                    if ctx_res is not None:
                        ctx_typo, replaces_prev = ctx_res
                        if not replaces_prev and ctx_typo.to_text:
                            # Never fire a neural-oov fix on idle pause if a single-word omission
                            # was intentionally deferred to Space (e.g. 'hormone secrtion' -> 'secretion')
                            # or if a short neural-oov expands length. Allow 9+ char non-prefix
                            # contextual omissions when the user already typed >=2 chars past the
                            # missing letter (e.g. 'personal assitance' -> 'personal assistance').
                            neural_omit_idle = (
                                "neural-oov" in ctx_typo.reason
                                and (
                                    was_deferred_omit
                                    or (
                                        len(ctx_typo.to_text) > len(rendered)
                                        and not (
                                            len(rendered) >= 9
                                            and ctx_typo.to_text[-2:].lower() == rendered[-2:].lower()
                                            and not self.detector.is_deep_prefix(keys, current_layout)
                                        )
                                    )
                                )
                            )
                            same_end_ctx = (
                                not is_prefix
                                and not neural_omit_idle
                                and ctx_typo.to_text[-1].lower() == rendered[-1].lower()
                            )
                            end_swap_ctx = (
                                len(rendered) == len(ctx_typo.to_text)
                                and rendered[-2:].lower()
                                == (ctx_typo.to_text[-1] + ctx_typo.to_text[-2]).lower()
                                and ctx_typo.to_zipf >= 5.5
                            )
                            if same_end_ctx or end_swap_ctx:
                                typo = ctx_typo
                if (
                    typo is None
                    and not is_prefix
                    and prev_w.omit_appended_char
                    and self._word_first_key_ts > 0.0
                    and (self._word_first_key_ts - prev_w.timestamp) <= 0.65
                ):
                    leaked_typo = self.detector.suggest_leaked_omit_prefix_typo(
                        keys,
                        current_layout,
                        prev_w.omit_appended_char,
                        open_single_quote=self._open_single_quote,
                    )
                    if (
                        leaked_typo is not None
                        and leaked_typo.to_text
                        and leaked_typo.to_text[-1].lower() == rendered[-1].lower()
                        and leaked_typo.to_zipf >= (3.8 if len(rendered) <= 6 else (3.5 if len(rendered) <= 8 else 3.0))
                    ):
                        typo = leaked_typo
                if (
                    typo is None
                    and not is_prefix
                    and (self._word_lead_echo_bounced or (self._word_swap_echo_held and bool(prev_w.swap_final_char)))
                    and not prev_w.extra_triggers
                    and prev_w.keys
                    and keys[0] == prev_w.keys[-1]
                ):
                    echo_ch = render_keystrokes([keys[0]], current_layout)
                    if echo_ch and len(echo_ch) == 1:
                        echo_typo = self.detector.suggest_lead_echo_prefix_typo(
                            keys,
                            current_layout,
                            echo_ch,
                            from_swap=(not self._word_lead_echo_bounced and self._word_swap_echo_held),
                        )
                        if (
                            echo_typo is not None
                            and echo_typo.to_text
                            and echo_typo.to_text[-1].lower() == rendered[-1].lower()
                        ):
                            typo = echo_typo
                if typo is None or typo.kind in ("omit", "repeat", "insert"):
                    ctx_prev_sp_idle = self._recent_context_words(prior_chain, current_layout, exclude_tail=1)
                    space_typo = self.detector.suggest_space_shift_typo(
                        prev_w.keys,
                        keys,
                        current_layout,
                        prev_context_words=ctx_prev_sp_idle,
                        open_single_quote=self._open_single_quote,
                    )
                    if (
                        space_typo is not None
                        and space_typo.to_text
                        and space_typo.to_text[-1].lower() == rendered[-1].lower()
                        and (
                            raw_minor_typo_kind is None
                            or raw_minor_typo_kind in space_typo.override_kinds
                        )
                    ):
                        typo = space_typo
                        delete_typo_count = len(prev_w.keys) + 1 + len(keys)
                        replaced_prev_word = True

        if typo is None or self._is_typo_blocked_by_user(current_layout, typo.from_text, now_ts):
            return False

        log.info(
            "Idle typo fix [%s] (%s): %r -> %r",
            current_layout,
            typo.reason,
            typo.from_text,
            typo.to_text,
        )
        ok_t = self._perform_idle_typo_replace_passthrough(delete_typo_count, typo.keys)
        self._flight_recorder.record_decision(
            "idle_typo_fix",
            current_layout,
            current_layout,
            typo.from_text,
            typo.to_text,
            typo.reason,
            context_words=context_words,
            word_keys=keys,
            extra={
                "kind": typo.kind,
                "ok": ok_t,
                "to_zipf": typo.to_zipf,
                "replaced_prev_word": replaced_prev_word,
            },
        )
        if ok_t:
            self._record_correction_count()
            if replaced_prev_word and self._word_chain:
                self._word_chain.pop()
            # Keep _word_buf aligned with the final word on screen (split on Space if space-shift)
            sp_idx = -1
            for i, ks in enumerate(typo.keys):
                if ks.code == KEY_SPACE:
                    sp_idx = i
            if sp_idx >= 0:
                first_keys = list(typo.keys[:sp_idx])
                tail_keys = list(typo.keys[sp_idx + 1 :])
                first_completed = CompletedWord(
                    keys=first_keys,
                    trigger=KeyStroke(KEY_SPACE, False),
                    layout=current_layout,
                    text=render_keystrokes(first_keys, current_layout),
                    timestamp=now_ts,
                    back_correctable=False,
                )
                self._last_completed = first_completed
                self._word_chain.append(first_completed)
                self._word_buf = tail_keys
            else:
                self._word_buf = list(typo.keys)
            self._word_key_down_ts.clear()
            self._word_key_up_ts.clear()
            self._word_mash_pairs.clear()
            self._word_lead_echo_arm = None
            self._word_lead_echo_bounced = False
            self._word_swap_echo_held = False
            self._recent_switches.appendleft(
                {
                    "time": time.strftime("%H:%M:%S"),
                    "from": current_layout,
                    "to": current_layout,
                    "from_text": typo.from_text,
                    "to_text": typo.to_text,
                    "reason": f"idle:{typo.reason}",
                }
            )
            t_lay, t_norm = _typo_suppression_key(current_layout, typo.from_text)
            self._pending_typo_undo = (t_lay, t_norm, now_ts, 0, True)
            self._recent_typo_fixes.append((t_lay, t_norm, now_ts))
        return ok_t

    def _maybe_switch_for_shortcut(self, code: int) -> None:
        """In pass-through mode, if the user presses a Ctrl/Alt letter shortcut (like Ctrl+x
        followed by l in OpenCode, or Ctrl+c/v/f/z) while in a non-Latin layout (e.g. Hebrew),
        cleanly switch to 'us' BEFORE forwarding the shortcut key so the app receives a valid
        Latin shortcut AND any follow-up chord key (like 'l') is also in Latin."""
        if (
            not self._passthrough
            or not self.enabled
            or not self.config.switch_on_shortcut
            or self.vkbd is None
            or code not in PRINTABLE_KEYS
        ):
            return
        if not (self._held_mods & SHORTCUT_SWITCH_MODIFIERS):
            return
        if self._held_mods & SHORTCUT_EXCLUDE_MODIFIERS:
            return

        current_layout = self.layout_mgr.get_current_layout()
        is_restorable_edit_shortcut = (
            code in _RESTORE_LAYOUT_SHORTCUT_KEYS
            and not self._held_shift
            and bool(self._held_mods)
            and self._held_mods.issubset(CTRL_KEYS)
        )
        if not current_layout or current_layout == "us":
            if self._shortcut_restore_layout is not None and not is_restorable_edit_shortcut:
                self._shortcut_restore_layout = None
            return
        sources = self.layout_mgr.get_sources()
        if "us" not in sources or "us" not in self.config.layouts:
            return
        if not is_layout_sensitive_key(code, current_layout, "us"):
            return

        released = self.vkbd.release_all_held() if hasattr(self.vkbd, "release_all_held") else []
        held_mods_to_restore = [
            c for c in released if c in NON_SHIFT_MODIFIERS or c in SHIFT_KEYS
        ]

        switched = self.layout_mgr.switch_to(
            "us",
            self.vkbd.send_switch_layout,
            timeout_ms=self.config.switch_timeout_ms,
            settle_ms=self.config.switch_settle_ms,
        )
        for mc in held_mods_to_restore:
            self.vkbd.press(mc)
        if held_mods_to_restore:
            time.sleep(max(self.config.key_delay_ms / 1000.0, 0.002))

        if switched:
            self._last_observed_layout = "us"
            self._shortcut_restore_layout = current_layout if is_restorable_edit_shortcut else None
            self._record_correction_count()
            key_label = render_keystrokes([KeyStroke(code, False)], "us") or str(code)
            from_sc = f"shortcut+{render_keystrokes([KeyStroke(code, False)], current_layout)}"
            to_sc = f"shortcut+{key_label}"
            log.info("Shortcut switch [%s -> us]: shortcut+%r", current_layout, key_label)
            self._flight_recorder.record_decision(
                "shortcut_switch",
                current_layout,
                "us",
                from_sc,
                to_sc,
                "shortcut",
                extra={"restorable": is_restorable_edit_shortcut},
            )
            self._recent_switches.appendleft(
                {
                    "time": time.strftime("%H:%M:%S"),
                    "from": current_layout,
                    "to": "us",
                    "from_text": from_sc,
                    "to_text": to_sc,
                    "reason": "shortcut",
                }
            )

    def _restore_layout_after_shortcut(self, target_layout: str) -> None:
        """Restore the pre-shortcut layout (e.g. Hebrew) after a pure in-field Ctrl editing
        shortcut (Ctrl+A/E/C/V/Z/Y) completes and Ctrl is released."""
        if (
            not self._passthrough
            or not self.enabled
            or self.vkbd is None
            or not target_layout
        ):
            return
        current_layout = self.layout_mgr.get_current_layout()
        if not current_layout or current_layout == target_layout:
            return
        sources = self.layout_mgr.get_sources()
        if target_layout not in sources or target_layout not in self.config.layouts:
            return
        released = self.vkbd.release_all_held() if hasattr(self.vkbd, "release_all_held") else []
        held_shifts = [c for c in released if c in SHIFT_KEYS]
        settle_s = max(0.0, min(self.config.pre_delete_settle_ms, 8.0) / 1000.0)
        if settle_s > 0:
            time.sleep(settle_s)
        switched = self.layout_mgr.switch_to(
            target_layout,
            self.vkbd.send_switch_layout,
            timeout_ms=self.config.switch_timeout_ms,
            settle_ms=self.config.switch_settle_ms,
        )
        for sc in held_shifts:
            self.vkbd.press(sc)
        if held_shifts:
            time.sleep(max(self.config.key_delay_ms / 1000.0, 0.002))
        if switched:
            self._last_observed_layout = target_layout
            log.info("Shortcut restore [us -> %s]", target_layout)
            self._flight_recorder.record_decision(
                "shortcut_restore", "us", target_layout, "", "", "shortcut-restore"
            )

    # --- Passive mode helpers (macOS / Windows / non-passthrough tests) ---
    def _consume_rollover_event(
        self, ev: RawKeyEvent, rollover_keys: List[KeyStroke]
    ) -> bool:
        self._update_key_state(ev)
        if ev.code in MOUSE_BUTTONS and ev.value == 1:
            return False
        if ev.value == 1:
            if ev.code in NON_SHIFT_MODIFIERS or self._held_mods:
                return False
            if ev.code in RESET_KEYS:
                return False
            if ev.code == KEY_BACKSPACE:
                if rollover_keys:
                    rollover_keys.pop()
                else:
                    return False
            elif ev.code in PRINTABLE_KEYS or ev.code == KEY_SPACE:
                rollover_keys.append(KeyStroke(ev.code, bool(self._held_shift)))
        return True

    def _collect_rollover_and_settle(
        self,
        trigger: Optional[KeyStroke],
        pending_batch: Optional[Deque[RawKeyEvent]],
    ) -> Tuple[bool, List[KeyStroke], bool]:
        rollover_keys: List[KeyStroke] = []
        if pending_batch is not None:
            while pending_batch:
                ev = pending_batch.popleft()
                if not self._consume_rollover_event(ev, rollover_keys):
                    return False, rollover_keys, False

        wait_keys: Set[int] = set(self._held_shift)
        if trigger is not None and trigger.code in self._held_keys:
            wait_keys.add(trigger.code)
        if wait_keys:
            deadline = time.monotonic() + 0.09
            while (self._held_keys & wait_keys) and time.monotonic() < deadline:
                events, _ = self.monitor.poll(timeout=0.004)
                for ev in events:
                    if not self._consume_rollover_event(ev, rollover_keys):
                        return False, rollover_keys, False

        supports_grab = bool(getattr(self.monitor, "supports_grab", True))
        can_grab_while_held = bool(getattr(self.monitor, "can_grab_while_keys_held", False))

        if (
            self._held_keys
            and not can_grab_while_held
            and not (self._held_keys & NON_SHIFT_MODIFIERS)
        ):
            deadline = time.monotonic() + 0.045
            while self._held_keys and time.monotonic() < deadline:
                events, _ = self.monitor.poll(timeout=0.004)
                for ev in events:
                    if not self._consume_rollover_event(ev, rollover_keys):
                        return False, rollover_keys, False

        settle_s = max(0.0, self.config.pre_delete_settle_ms / 1000.0)
        if settle_s > 0:
            settle_end = time.monotonic() + settle_s
            while time.monotonic() < settle_end:
                for ev in self.monitor.read_nonblocking():
                    if not self._consume_rollover_event(ev, rollover_keys):
                        return False, rollover_keys, False
                time.sleep(min(0.003, max(0.0, settle_end - time.monotonic())))

        for ev in self.monitor.read_nonblocking():
            if not self._consume_rollover_event(ev, rollover_keys):
                return False, rollover_keys, False

        if self._held_shift or self._held_mods:
            return False, rollover_keys, False

        can_grab = supports_grab and (not bool(self._held_keys) or can_grab_while_held)
        return True, rollover_keys, can_grab

    def _begin_passive_grab(
        self,
        can_grab: bool,
        rollover_keys: List[KeyStroke],
    ) -> Tuple[bool, bool]:
        """Activate a passive-mode grab and fold any atomically returned pre-grab events
        (already on screen) into `rollover_keys`. Returns `(ok_to_proceed, atomic_grab)`.

        Legacy monitors whose `grab_keyboards()` returns `None` were already drained right
        before grabbing in `_collect_rollover_and_settle`; reading again after grabbing would
        misclassify newly grabbed (not-on-screen) events as rollover and send extra Backspaces.
        """
        if not can_grab:
            return True, False
        pre_grab = self.monitor.grab_keyboards()
        if pre_grab is None:
            return True, False
        for ev in pre_grab:
            if not self._consume_rollover_event(ev, rollover_keys):
                return False, True
        if self._held_shift or self._held_mods:
            return False, True
        return True, True

    def _drain_and_retype_while_grabbed(
        self,
        can_grab: bool,
        atomic_grab: bool,
        grabbed_events: List[RawKeyEvent],
        trailing_keys: List[KeyStroke],
    ) -> None:
        """Retype buffered grabbed events while the grab is STILL active so newly typed keys
        cannot overtake the replayed ones right after `ungrab_keyboards()`."""
        if not can_grab:
            return
        drain_fn = getattr(self.monitor, "drain_grabbed", None) if atomic_grab else self.monitor.read_nonblocking
        for _ in range(8):
            if drain_fn is not None:
                while True:
                    evs = drain_fn()
                    if not evs:
                        break
                    grabbed_events.extend(evs)
            if not grabbed_events:
                break
            batch = list(grabbed_events)
            grabbed_events.clear()
            self._retype_grabbed(batch, trailing_keys)

    def _retype_grabbed(
        self,
        grabbed_events: List[RawKeyEvent],
        trailing_keys: List[KeyStroke],
    ) -> None:
        """Re-type keys swallowed while a passive-mode grab was active, in order, and fold
        them into `trailing_keys` while keeping held-key/modifier state synchronized."""
        if not grabbed_events or self.vkbd is None:
            return
        grab_shift: Set[int] = set(self._held_shift)
        grab_mods: Set[int] = set(self._held_mods)
        for ev in grabbed_events:
            self._update_key_state(ev)
            if ev.code in SHIFT_KEYS:
                if ev.value == 1:
                    grab_shift.add(ev.code)
                elif ev.value == 0:
                    grab_shift.discard(ev.code)
                continue
            if ev.code in NON_SHIFT_MODIFIERS:
                if ev.value == 1:
                    grab_mods.add(ev.code)
                    trailing_keys.clear()
                elif ev.value == 0:
                    grab_mods.discard(ev.code)
                continue
            if ev.value == 1 and not grab_mods:
                ks = KeyStroke(ev.code, bool(grab_shift))
                self.vkbd.replay_keystrokes([ks])
                if ev.code in PRINTABLE_KEYS and not is_universal_trigger(ev.code, ks.shift):
                    trailing_keys.append(ks)
                elif ev.code == KEY_SPACE or ev.code in RESET_KEYS or is_universal_trigger(ev.code, ks.shift):
                    trailing_keys.clear()
                elif ev.code == KEY_BACKSPACE and trailing_keys:
                    trailing_keys.pop()

    def _perform_replace_passive(
        self,
        keys: List[KeyStroke],
        trigger: Optional[KeyStroke],
        target_layout: str,
        pending_batch: Optional[Deque[RawKeyEvent]] = None,
        delete_count: Optional[int] = None,
        restore_keys: Optional[List[KeyStroke]] = None,
    ) -> Tuple[bool, List[KeyStroke]]:
        if self.vkbd is None:
            return False, []

        ok_to_proceed, rollover_keys, can_grab = self._collect_rollover_and_settle(
            trigger, pending_batch
        )
        if not ok_to_proceed:
            return False, []

        grabbed_events: List[RawKeyEvent] = []
        atomic_grab = False

        def _pump_grabbed() -> None:
            if not can_grab or atomic_grab:
                return
            evs = self.monitor.read_nonblocking()
            if evs:
                grabbed_events.extend(evs)

        switched = False
        aborted = False
        trailing_keys: List[KeyStroke] = []
        try:
            ok_grab, atomic_grab = self._begin_passive_grab(can_grab, rollover_keys)
            if not ok_grab:
                aborted = True
            else:
                total_chars = (
                    (len(keys) if delete_count is None else delete_count)
                    + (1 if trigger is not None else 0)
                    + len(rollover_keys)
                )
                self.vkbd.send_backspaces(total_chars)
                _pump_grabbed()

                switched = self.layout_mgr.switch_to(
                    target_layout,
                    self.vkbd.send_switch_layout,
                    pump_fn=_pump_grabbed,
                    timeout_ms=self.config.switch_timeout_ms,
                    settle_ms=self.config.switch_settle_ms,
                )
                if not switched:
                    log.warning(
                        "Layout switch to %s not confirmed within %.0fms; restoring text",
                        target_layout,
                        self.config.switch_timeout_ms,
                    )

                _pump_grabbed()
                replay = list(keys if (switched or restore_keys is None) else restore_keys)
                if trigger is not None:
                    replay.append(trigger)
                replay.extend(rollover_keys)
                self.vkbd.replay_keystrokes(replay)
                trailing_keys = list(rollover_keys)
                self._drain_and_retype_while_grabbed(
                    can_grab, atomic_grab, grabbed_events, trailing_keys
                )
        finally:
            if can_grab:
                ungrabbed = self.monitor.ungrab_keyboards()
                if ungrabbed:
                    grabbed_events.extend(ungrabbed)

        if grabbed_events:
            self._retype_grabbed(grabbed_events, trailing_keys)
        if aborted:
            return False, []
        return switched, trailing_keys

    def _is_hebrew_comma_apostrophe(
        self,
        keys: List[KeyStroke],
        current_layout: str,
        now: float,
    ) -> bool:
        """Detect a trailing unshifted apostrophe (`KEY_APOSTROPHE`, which is `,` in Hebrew)
        typed at the end of an English word right after Hebrew context — e.g.:
        `אני עובד על worker'` -> `אני עובד על worker,`.
        Protects single-quoted strings (`'hello world'`), possessives (`users'`), and gerunds (`goin'`)."""
        if current_layout != "us" or len(keys) < 3:
            return False
        if keys[-1] != KeyStroke(KEY_APOSTROPHE, False):
            return False
        if self._last_il_time <= 0.0 or (now - self._last_il_time) > 20.0:
            return False
        if self._open_single_quote:
            return False
        rendered = render_keystrokes(keys, "us")
        if not rendered or not rendered.endswith("'") or rendered.count("'") != 1:
            return False
        stem = rendered[:-1].lower()
        if len(stem) < 2 or not all("a" <= c <= "z" for c in stem):
            return False
        if stem.endswith("s") or stem.endswith("in"):
            return False
        return True

    def _fix_trailing_apostrophe_before_switch_shortcut(self) -> None:
        """If the user just typed `worker'` after Hebrew and manually presses Super+Space
        to switch back to Hebrew, turn the trailing `'` into `,` before forwarding Super+Space."""
        if not self._passthrough or not self.enabled or self.vkbd is None or not self._word_buf:
            return
        now = time.monotonic()
        current_layout = self.layout_mgr.get_current_layout()
        if not current_layout or not self._is_hebrew_comma_apostrophe(self._word_buf, current_layout, now):
            return
        released = self.vkbd.release_all_held() if hasattr(self.vkbd, "release_all_held") else []
        held_mods_to_restore = [c for c in released if c in NON_SHIFT_MODIFIERS or c in SHIFT_KEYS]
        settle_s = max(0.0, min(self.config.pre_delete_settle_ms, 8.0) / 1000.0)
        if settle_s > 0:
            time.sleep(settle_s)
        self.vkbd.send_backspaces(1)
        self.vkbd.replay_keystrokes([KeyStroke(KEY_COMMA, False)])
        for mc in held_mods_to_restore:
            self.vkbd.press(mc)
        if held_mods_to_restore:
            time.sleep(max(self.config.key_delay_ms / 1000.0, 0.002))
        log.info("Hebrew comma fix [us]: trailing \"'\" -> ',' before layout switch")

    @staticmethod
    def _has_letter(text: str) -> bool:
        return any(("a" <= c.lower() <= "z") or ("\u05d0" <= c <= "\u05ea") for c in text)

    def _reset_space_tracking(self) -> None:
        self._single_space_at = 0.0
        self._post_punct_at = 0.0
        self._extra_space_at = 0.0

    def _record_post_word_trigger(
        self,
        trigger: KeyStroke,
        now: float,
        text: str,
        trailing: Optional[List[KeyStroke]] = None,
    ) -> None:
        self._words_since_cursor_edit += 1
        self._extra_space_at = 0.0
        if not self._has_letter(text):
            self._single_space_at = 0.0
            self._post_punct_at = 0.0
            return
        if trailing:
            if (
                trigger.code == KEY_SPACE
                and len(trailing) == 1
                and trailing[0].code == KEY_SPACE
                and not trailing[0].shift
                and self.config.minor_typo_correction
            ):
                self._single_space_at = 0.0
                self._post_punct_at = 0.0
                self._extra_space_at = now
            else:
                self._single_space_at = 0.0
                self._post_punct_at = 0.0
            return
        if trigger.code == KEY_SPACE:
            self._single_space_at = now
            self._post_punct_at = 0.0
        elif is_universal_trigger(trigger.code, trigger.shift):
            self._single_space_at = 0.0
            self._post_punct_at = now
        else:
            self._single_space_at = 0.0
            self._post_punct_at = 0.0

    def _is_word_start_key(self, ks: KeyStroke) -> bool:
        """Return True if `ks` starts a prose word (a letter in the current layout, or a
        non-sofit letter in another configured layout for wrong-layout typing). Excludes
        digits and code/alignment symbols (`#`, `=`, `-`, `/`, `|`, etc.) so PEP8 inline
        comments (`x = 1  # comment`) and aligned code/tables are never altered."""
        current_layout = self.layout_mgr.get_current_layout()
        if not current_layout:
            return False
        ch_cur = render_keystrokes([ks], current_layout)
        if not ch_cur:
            return False
        if ("a" <= ch_cur.lower() <= "z") or ("\u05d0" <= ch_cur <= "\u05ea"):
            return True
        sources = self.layout_mgr.get_sources()
        for layout in sources:
            if layout == current_layout or layout not in self.config.layouts:
                continue
            ch_other = render_keystrokes([ks], layout)
            if not ch_other:
                continue
            if "a" <= ch_other.lower() <= "z":
                return True
            if ("\u05d0" <= ch_other <= "\u05ea") and ch_other not in _HEBREW_SOFIT:
                return True
        return False

    def _collapse_extra_space_passthrough(self) -> bool:
        """In pass-through mode, delete one accidental extra space right before forwarding
        the first character of the next word, preserving any held modifiers (e.g. Shift)."""
        if self.vkbd is None:
            return False
        released_held = self.vkbd.release_all_held() if hasattr(self.vkbd, "release_all_held") else []
        held_mods = [c for c in released_held if c in SHIFT_KEYS or c in NON_SHIFT_MODIFIERS]
        settle_s = max(0.0, min(self.config.pre_delete_settle_ms, 10.0) / 1000.0)
        if settle_s > 0:
            time.sleep(settle_s)
        self.vkbd.send_backspaces(1)
        for mc in held_mods:
            self.vkbd.press(mc)
        if held_mods:
            time.sleep(max(self.config.key_delay_ms / 1000.0, 0.002))
        return True

    def _record_double_space_fix(self, current_layout: str) -> None:
        self._record_correction_count()
        log.info("Double-space fix [%s]: '  ' -> ' '", current_layout)
        self._flight_recorder.record_decision(
            "double_space_fix", current_layout, current_layout, "  ", " ", "typo:double-space"
        )
        self._recent_switches.appendleft(
            {
                "time": time.strftime("%H:%M:%S"),
                "from": current_layout,
                "to": current_layout,
                "from_text": "  ",
                "to_text": " ",
                "reason": "typo:double-space",
            }
        )

    def _on_word_boundary(
        self,
        trigger: KeyStroke,
        pending_batch: Optional[Deque[RawKeyEvent]] = None,
        trigger_ts: Optional[float] = None,
    ) -> None:
        keys = list(self._word_buf)
        mash_pairs = tuple(self._word_mash_pairs)
        word_timing = summarize_word_timing(
            self._word_key_down_ts, self._word_key_up_ts, mash_pairs
        )
        lead_echo_bounced = self._word_lead_echo_bounced
        swap_echo_held = self._word_swap_echo_held
        word_first_key_ts = self._word_first_key_ts
        poisoned = self._buf_poisoned
        prior_chain = list(self._word_chain)
        self._word_buf.clear()
        self._word_key_down_ts.clear()
        self._word_key_up_ts.clear()
        self._word_mash_pairs.clear()
        self._word_lead_echo_arm = None
        self._word_lead_echo_bounced = False
        self._word_swap_echo_held = False
        self._word_first_key_ts = 0.0
        self._word_mid_switched = False
        self._word_idle_corrected = False
        self._buf_poisoned = False
        self._poison_bs_count = 0
        self._bs_popped_count = 0
        self._poison_saw_char = False
        self._just_selected_all = False
        is_enter = is_enter_key(trigger.code)
        enter_graze_apos = (
            is_enter
            and bool(keys)
            and keys[-1] == KeyStroke(KEY_APOSTROPHE, False)
            and trigger_ts is not None
            and self._last_printable_ts > 0.0
            and 0.0 <= (trigger_ts - self._last_printable_ts) <= 0.15
        )
        question_graze_colon = (
            trigger == KeyStroke(KEY_SLASH, True)
            and bool(keys)
            and keys[-1] == KeyStroke(KEY_SEMICOLON, True)
            and trigger_ts is not None
            and self._last_printable_ts > 0.0
            and 0.0 <= (trigger_ts - self._last_printable_ts) <= 0.15
        )
        question_graze_lt = (
            trigger == KeyStroke(KEY_SLASH, True)
            and bool(keys)
            and keys[-1] == KeyStroke(KEY_DOT, True)
            and trigger_ts is not None
            and self._last_printable_ts > 0.0
            and 0.0 <= (trigger_ts - self._last_printable_ts) <= 0.045
        )

        if poisoned or not keys:
            now = time.monotonic()
            if poisoned and keys:
                lay = self._last_observed_layout or self.layout_mgr.get_current_layout() or ""
                self._flight_recorder.record_decision(
                    "poisoned_skip",
                    lay,
                    lay,
                    render_keystrokes(keys, lay) if lay else "",
                    "",
                    "buffer-poisoned",
                    word_keys=keys,
                    trigger=trigger,
                )
            self._forward(trigger.code, 1)
            if (
                not poisoned
                and trigger.code == KEY_SPACE
                and not trigger.shift
                and self.enabled
                and not self.monitor.is_capslock_on()
            ):
                if (
                    self._word_chain
                    and self._word_chain[-1].back_correctable
                    and self._word_chain[-1].trigger is not None
                    and _is_layout_invariant_punct_trigger(self._word_chain[-1].trigger)
                    and not self._word_chain[-1].extra_triggers
                    and (now - self._word_chain[-1].timestamp) <= 6.0
                ):
                    self._word_chain[-1].extra_triggers.append(KeyStroke(KEY_SPACE, False))
                    self._word_chain[-1].timestamp = now
                    if (
                        self.config.minor_typo_correction
                        and self._post_punct_at > 0.0
                        and (now - self._post_punct_at) <= 10.0
                    ):
                        self._post_punct_at = 0.0
                        self._single_space_at = now
                        self._extra_space_at = 0.0
                    else:
                        self._reset_space_tracking()
                    self._last_completed = None
                    self._last_auto = None
                    return
                if self.config.minor_typo_correction:
                    if self._post_punct_at > 0.0 and (now - self._post_punct_at) <= 10.0:
                        self._post_punct_at = 0.0
                        self._single_space_at = now
                        self._extra_space_at = 0.0
                        self._last_completed = None
                        self._word_chain.clear()
                        self._last_auto = None
                        return
                    if (
                        self._single_space_at > 0.0
                        and (now - self._single_space_at) <= 10.0
                        and self._extra_space_at == 0.0
                    ):
                        self._single_space_at = 0.0
                        self._extra_space_at = now
                        self._last_auto = None
                        return
            self._reset_space_tracking()
            self._last_completed = None
            self._word_chain.clear()
            self._last_auto = None
            return

        current_layout = self.layout_mgr.get_current_layout()
        if not current_layout:
            self._forward(trigger.code, 1)
            self._reset_space_tracking()
            if is_enter:
                self._word_chain.clear()
            return

        now = time.monotonic()
        rendered = render_keystrokes(keys, current_layout)
        completed = CompletedWord(
            keys=keys,
            trigger=trigger,
            layout=current_layout,
            text=rendered,
            timestamp=now,
            back_correctable=(
                trigger.code == KEY_SPACE or _is_layout_invariant_punct_trigger(trigger)
            ),
            mash_pairs=mash_pairs,
        )
        self._last_completed = completed
        self._last_auto = None

        if not self.enabled or self.monitor.is_capslock_on():
            self._forward(trigger.code, 1)
            self._reset_space_tracking()
            self._word_chain.clear()
            return

        gnome_sources = self.layout_mgr.get_sources()
        available = [l for l in gnome_sources if l in self.config.layouts]

        # Bayesian sentence-continuity context
        other_layouts = [l for l in available if l != current_layout]
        context_words = 0
        ref_ctx_time = now
        for pw in reversed(prior_chain):
            if pw.layout == current_layout and (ref_ctx_time - pw.timestamp) <= 10.0:
                ambiguous = any(
                    self.detector.should_back_correct(pw.keys, current_layout, ol)
                    for ol in other_layouts
                )
                if not ambiguous:
                    context_words += 1
                ref_ctx_time = pw.timestamp
            else:
                break

        decision = (
            self.detector.detect(
                keys, current_layout, available, context_words=context_words
            )
            if other_layouts
            else None
        )
        # Joint multi-word sequence detection (SPRT): if the single current word didn't cross
        # threshold on its own, check whether the last 2-3 uninterrupted Space-separated words
        # jointly favor another layout (e.g. 'guss purr' -> 'עודד פורר', 'nh pv' -> 'מי פה').
        seq_prefix_words: List[CompletedWord] = []
        if decision is None and other_layouts and prior_chain:
            eligible_rev: List[CompletedWord] = []
            ref_seq_time = now
            for prev_word in reversed(prior_chain):
                if (
                    prev_word.back_correctable
                    and prev_word.layout == current_layout
                    and prev_word.trigger is not None
                    and prev_word.trigger.code == KEY_SPACE
                    and (ref_seq_time - prev_word.timestamp) <= 6.0
                ):
                    eligible_rev.append(prev_word)
                    ref_seq_time = prev_word.timestamp
                    if len(eligible_rev) >= 2:
                        break
                else:
                    break
            for prefix_cnt in range(1, len(eligible_rev) + 1):
                span_prefixes = list(reversed(eligible_rev[:prefix_cnt]))
                span_ctx = self._count_context_words(
                    prior_chain[: len(prior_chain) - prefix_cnt],
                    current_layout,
                    available,
                    span_prefixes[0].timestamp,
                )
                seq_dec = self.detector.detect_sequence(
                    [pw.keys for pw in span_prefixes] + [keys],
                    current_layout,
                    available,
                    context_words=span_ctx,
                )
                if seq_dec is not None:
                    # Typo-over-obscure-switch also applies to sequence decisions: a
                    # high-confidence in-layout swap/repeat typo for the current word
                    # (e.g. 'abck' -> 'back', z=6.04) beats a rare joint Hebrew rendering
                    # (e.g. 'go abck' -> 'עם שנבל', z=2.44). Without this, blocking the
                    # single-word switch (ctx==0 short-token guard) would fall through
                    # to the joint sequence switch and retype both words wrongly.
                    seq_typo_preferred = False
                    if self.config.minor_typo_correction:
                        cand_typo = self.detector.suggest_minor_typo(keys, current_layout)
                        if (
                            cand_typo is not None
                            and cand_typo.kind in ("swap", "repeat", "rollover")
                            and not self._is_typo_blocked_by_user(
                                current_layout, cand_typo.from_text, now
                            )
                        ):
                            sw_z = seq_dec.to_zipf
                            tp_z = cand_typo.to_zipf
                            if (sw_z < 4.0 and (tp_z - sw_z) >= 1.8) or (
                                span_ctx >= 1 and sw_z < 4.8 and (tp_z - sw_z) >= 1.5
                            ):
                                seq_typo_preferred = True
                    if seq_typo_preferred:
                        break
                    decision = seq_dec
                    seq_prefix_words = span_prefixes
                    break

        # If a high-confidence current-layout swap/repeat typo (e.g. 'abck' -> 'back',
        # 'thsi' -> 'this', 'yuo' -> 'you') — or, mid-sentence in English, an ultra-high-
        # frequency adjacent-key insertion typo (e.g. 'trhe' -> 'the', z=7.73 vs 'אריק' z=4.68) —
        # competes with a rare/moderate other-layout word, prefer the in-layout typo fix over
        # an accidental switch. Restricting the 'insert' branch to current_layout == 'us' with
        # context_words >= 1 protects sentence-start Hebrew words ('trhe' -> 'אריק', 'anj' -> 'שמח')
        # and all IL->US switches whose Hebrew rendering has an internal sofit ('top', 'vol', 'jira').
        preferred_typo = None
        if (
            decision is not None
            and not seq_prefix_words
            and self.config.minor_typo_correction
            and decision.to_layout != current_layout
        ):
            cand_typo = self.detector.suggest_minor_typo(
                keys, current_layout, mash_pairs=mash_pairs
            )
            if (
                cand_typo is not None
                and not self._is_typo_blocked_by_user(current_layout, cand_typo.from_text, now)
            ):
                sw_z = decision.to_zipf
                tp_z = cand_typo.to_zipf
                if cand_typo.kind in ("swap", "repeat", "rollover") and (
                    (sw_z < 4.0 and (tp_z - sw_z) >= 1.8)
                    or (context_words >= 1 and sw_z < 4.8 and (tp_z - sw_z) >= 1.5)
                ):
                    preferred_typo = cand_typo
                    decision = None
                elif (
                    cand_typo.kind == "insert"
                    and current_layout == "us"
                    and context_words >= 1
                    and sw_z < 4.8
                    and tp_z >= 6.0
                    and (tp_z - sw_z) >= 2.0
                ):
                    preferred_typo = cand_typo
                    decision = None

        if decision is None:
            # Hebrew comma typed as `'` right after an English word in a Hebrew sentence
            # (e.g. `אני עובד על worker' ` -> `אני עובד על worker, `)
            if self._is_hebrew_comma_apostrophe(keys, current_layout, now):
                fixed_keys = keys[:-1] + [KeyStroke(KEY_COMMA, False)]
                fixed_text = rendered[:-1] + ","
                log.info("Hebrew comma fix [us]: %r -> %r", rendered, fixed_text)
                if self._passthrough:
                    ok_c = self._perform_typo_replace_passthrough(1, [KeyStroke(KEY_COMMA, False)], trigger)
                    trailing_c: List[KeyStroke] = []
                else:
                    ok_c, trailing_c = self._perform_typo_replace_passive(
                        1, [KeyStroke(KEY_COMMA, False)], trigger, pending_batch=pending_batch
                    )
                if trailing_c:
                    for ks in trailing_c:
                        if ks.code in PRINTABLE_KEYS and not is_universal_trigger(ks.code, ks.shift):
                            self._word_buf.append(ks)
                        else:
                            self._word_buf.clear()
                self._flight_recorder.record_decision(
                    "hebrew_comma",
                    current_layout,
                    current_layout,
                    rendered,
                    fixed_text,
                    "hebrew-comma",
                    context_words=context_words,
                    word_keys=keys,
                    trigger=trigger,
                    extra={"ok": ok_c},
                )
                if ok_c:
                    self._record_correction_count()
                    fixed_completed = CompletedWord(
                        keys=fixed_keys,
                        trigger=trigger,
                        layout=current_layout,
                        text=fixed_text,
                        timestamp=now,
                        back_correctable=False,
                    )
                    self._last_completed = fixed_completed
                    if trigger.code == KEY_SPACE:
                        self._word_chain.append(fixed_completed)
                    else:
                        self._word_chain.clear()
                    self._recent_switches.appendleft(
                        {
                            "time": time.strftime("%H:%M:%S"),
                            "from": current_layout,
                            "to": current_layout,
                            "from_text": rendered,
                            "to_text": fixed_text,
                            "reason": "hebrew-comma",
                        }
                    )
                    self._record_post_word_trigger(trigger, now, fixed_text, trailing=trailing_c)
                else:
                    self._reset_space_tracking()
                return

            # Track unmatched opening single-quote in English so `'hello world'` is never altered
            was_open_single_quote = self._open_single_quote
            if current_layout == "us" and "'" in rendered:
                if rendered.startswith("'") and not rendered.endswith("'"):
                    self._open_single_quote = True
                elif rendered.endswith("'"):
                    self._open_single_quote = False
            if current_layout == "il":
                self._last_il_time = now
            if is_enter:
                self._open_single_quote = False

            # Opt-out minimal single-char typo correction (repetition, adjacent swap, omission,
            # adjacent-key insertion, missing space split, or 1-char shifted space across two words)
            if self.config.minor_typo_correction:
                typo = (
                    preferred_typo
                    if preferred_typo is not None
                    else self.detector.suggest_minor_typo(
                        keys,
                        current_layout,
                        trigger_shift=trigger.shift,
                        open_single_quote=was_open_single_quote,
                        enter_graze_apos=enter_graze_apos,
                        question_graze_colon=question_graze_colon,
                        question_graze_lt=question_graze_lt,
                        clause_end=is_enter,
                        mash_pairs=mash_pairs,
                        check_other_layout=bool(other_layouts),
                    )
                )
                if typo is None:
                    typo = self.detector.suggest_missing_space_typo(keys, current_layout)
                delete_typo_count = len(keys)
                replaced_prev_word = False
                replaced_prev_count = 0
                if (
                    prior_chain
                    and prior_chain[-1].layout == current_layout
                    and prior_chain[-1].trigger is not None
                    and prior_chain[-1].trigger.code == KEY_SPACE
                    and not prior_chain[-1].extra_triggers
                    and (now - prior_chain[-1].timestamp) <= 6.0
                ):
                    prev_w = prior_chain[-1]
                    last_sp = -1
                    for sp_i, sp_ks in enumerate(prev_w.keys):
                        if sp_ks.code == KEY_SPACE:
                            last_sp = sp_i
                    prev_tail_keys = prev_w.keys[last_sp + 1 :] if last_sp >= 0 else prev_w.keys
                    ctx_prev_sp = self._recent_context_words(prior_chain, current_layout, exclude_tail=1)
                    space_typo = (
                        self.detector.suggest_space_shift_typo(
                            prev_w.keys,
                            keys,
                            current_layout,
                            prev_context_words=ctx_prev_sp,
                            open_single_quote=was_open_single_quote,
                        )
                        if last_sp < 0 and (typo is None or typo.kind in ("omit", "repeat", "insert"))
                        else None
                    )
                    if (
                        space_typo is None
                        and (typo is None or typo.kind == "omit")
                        and last_sp < 0
                        and prev_w.pre_typo_keys is not None
                    ):
                        space_typo = self.detector.suggest_pre_typo_space_shift_typo(
                            prev_w.pre_typo_keys, prev_w.keys, keys, current_layout
                        )
                    if space_typo is not None and (
                        typo is None or typo.kind in space_typo.override_kinds
                    ):
                        typo = space_typo
                        delete_typo_count = len(prev_w.keys) + 1 + len(keys)
                        replaced_prev_word = True
                        replaced_prev_count = 1
                        if (
                            current_layout == "us"
                            and rendered.startswith("'")
                            and not space_typo.to_text.startswith("'")
                        ):
                            self._open_single_quote = was_open_single_quote
                    elif typo is None and prev_tail_keys:
                        if not was_open_single_quote:
                            raw_prev_toks = self._recent_raw_tokens(
                                prior_chain, current_layout, exclude_tail=1
                            )
                            if last_sp >= 0:
                                prev_parts = (prev_w.text or "").split()
                                if len(prev_parts) > 1:
                                    raw_prev_toks = raw_prev_toks + prev_parts[:-1]
                            comma_typo = self.detector.suggest_space_before_comma_typo(
                                prev_tail_keys,
                                keys,
                                current_layout,
                                prev_raw_tokens=raw_prev_toks,
                                check_other_layout=bool(other_layouts),
                            )
                            if comma_typo is not None:
                                typo = comma_typo
                                delete_typo_count = len(prev_tail_keys) + 1 + len(keys)
                                replaced_prev_word = last_sp < 0
                                replaced_prev_count = 1 if last_sp < 0 else 0
                        if typo is None:
                            ctx_res = self.detector.suggest_context_typo(
                                prev_tail_keys,
                                keys,
                                current_layout,
                                prev_context_words=ctx_prev_sp,
                                prev_mash_pairs=(prev_w.mash_pairs if last_sp < 0 else ()),
                            )
                            if ctx_res is not None:
                                ctx_typo, replaces_prev = ctx_res
                                typo = ctx_typo
                                if replaces_prev:
                                    delete_typo_count = len(prev_tail_keys) + 1 + len(keys)
                                    replaced_prev_word = last_sp < 0
                                    replaced_prev_count = 1 if last_sp < 0 else 0
                        if (
                            typo is None
                            and last_sp < 0
                            and len(prior_chain) >= 2
                            and prior_chain[-2].layout == current_layout
                            and prior_chain[-2].trigger is not None
                            and prior_chain[-2].trigger.code == KEY_SPACE
                            and not prior_chain[-2].extra_triggers
                            and (prev_w.timestamp - prior_chain[-2].timestamp) <= 6.0
                        ):
                            prev2_w = prior_chain[-2]
                            prev2_last_sp = -1
                            for sp2_i, sp2_ks in enumerate(prev2_w.keys):
                                if sp2_ks.code == KEY_SPACE:
                                    prev2_last_sp = sp2_i
                            prev2_tail_keys = (
                                prev2_w.keys[prev2_last_sp + 1 :]
                                if prev2_last_sp >= 0
                                else prev2_w.keys
                            )
                            if prev2_tail_keys:
                                ctx_prev_tri = self._recent_context_words(prior_chain, current_layout, exclude_tail=2)
                                tri_res = self.detector.suggest_trigram_context_typo(
                                    prev2_tail_keys,
                                    prev_w.keys,
                                    keys,
                                    current_layout,
                                    prev_context_words=ctx_prev_tri,
                                )
                                if tri_res is not None:
                                    tri_typo, tri_prev_cnt = tri_res
                                    if tri_prev_cnt == 0:
                                        typo = tri_typo
                                    elif tri_prev_cnt == 1:
                                        typo = tri_typo
                                        delete_typo_count = len(prev_w.keys) + 1 + len(keys)
                                        replaced_prev_word = True
                                        replaced_prev_count = 1
                                    elif tri_prev_cnt == 2:
                                        typo = tri_typo
                                        delete_typo_count = (
                                            len(prev2_tail_keys)
                                            + 1
                                            + len(prev_w.keys)
                                            + 1
                                            + len(keys)
                                        )
                                        replaced_prev_word = True
                                        replaced_prev_count = 2 if prev2_last_sp < 0 else 1
                        if (
                            typo is None
                            and prev_w.omit_appended_char
                            and word_first_key_ts > 0.0
                            and (word_first_key_ts - prev_w.timestamp) <= 0.65
                        ):
                            leaked_typo = self.detector.suggest_leaked_omit_prefix_typo(
                                keys,
                                current_layout,
                                prev_w.omit_appended_char,
                                open_single_quote=was_open_single_quote,
                            )
                            if leaked_typo is not None:
                                typo = leaked_typo
                        if (
                            typo is None
                            and (lead_echo_bounced or (swap_echo_held and bool(prev_w.swap_final_char)))
                            and prev_w.keys
                            and keys[0] == prev_w.keys[-1]
                        ):
                            echo_ch = render_keystrokes([keys[0]], current_layout)
                            if echo_ch and len(echo_ch) == 1:
                                echo_typo = self.detector.suggest_lead_echo_prefix_typo(
                                    keys,
                                    current_layout,
                                    echo_ch,
                                    from_swap=(not lead_echo_bounced and swap_echo_held),
                                )
                                if echo_typo is not None:
                                    typo = echo_typo
                    elif (
                        typo is not None
                        and not replaced_prev_word
                        and prev_tail_keys
                        and typo.keys
                        and all(k.code != KEY_SPACE for k in typo.keys)
                    ):
                        # When the current word already has a standalone typo fix (e.g.
                        # 'rveeiw' -> 'review' or 'wlil' -> 'will'), allow retroactive
                        # context disambiguation on the preceding word using the corrected
                        # current word so consecutive typos ('want tp rveeiw' -> 'want to review',
                        # 'think seh wlil' -> 'think she will') resolve atomically.
                        eff_keys = typo.keys
                        raw_cur_text = typo.from_text
                        ctx_res2 = self.detector.suggest_context_typo(
                            prev_tail_keys,
                            eff_keys,
                            current_layout,
                            prev_context_words=ctx_prev_sp,
                            prev_mash_pairs=(prev_w.mash_pairs if last_sp < 0 else ()),
                        )
                        if ctx_res2 is not None and ctx_res2[1]:
                            ctx_typo2 = ctx_res2[0]
                            prev_raw_text = render_keystrokes(prev_tail_keys, current_layout)
                            typo = TypoDecision(
                                layout=ctx_typo2.layout,
                                from_text=f"{prev_raw_text} {raw_cur_text}",
                                to_text=ctx_typo2.to_text,
                                keys=ctx_typo2.keys,
                                kind=ctx_typo2.kind,
                                reason=f"{ctx_typo2.reason}+{typo.reason}",
                                to_zipf=ctx_typo2.to_zipf,
                            )
                            delete_typo_count = len(prev_tail_keys) + 1 + len(keys)
                            replaced_prev_word = last_sp < 0
                            replaced_prev_count = 1 if last_sp < 0 else 0
                        elif (
                            last_sp < 0
                            and len(prior_chain) >= 2
                            and prior_chain[-2].layout == current_layout
                            and prior_chain[-2].trigger is not None
                            and prior_chain[-2].trigger.code == KEY_SPACE
                            and not prior_chain[-2].extra_triggers
                            and (prev_w.timestamp - prior_chain[-2].timestamp) <= 6.0
                        ):
                            prev2_w = prior_chain[-2]
                            prev2_last_sp = -1
                            for sp2_i, sp2_ks in enumerate(prev2_w.keys):
                                if sp2_ks.code == KEY_SPACE:
                                    prev2_last_sp = sp2_i
                            prev2_tail_keys = (
                                prev2_w.keys[prev2_last_sp + 1 :]
                                if prev2_last_sp >= 0
                                else prev2_w.keys
                            )
                            if prev2_tail_keys:
                                ctx_prev_tri = self._recent_context_words(prior_chain, current_layout, exclude_tail=2)
                                tri_res2 = self.detector.suggest_trigram_context_typo(
                                    prev2_tail_keys,
                                    prev_w.keys,
                                    eff_keys,
                                    current_layout,
                                    prev_context_words=ctx_prev_tri,
                                )
                                if tri_res2 is not None and tri_res2[1] in (1, 2):
                                    tri_typo2, tri_prev_cnt2 = tri_res2
                                    prev_raw_text = render_keystrokes(prev_w.keys, current_layout)
                                    if tri_prev_cnt2 == 1:
                                        typo = TypoDecision(
                                            layout=tri_typo2.layout,
                                            from_text=f"{prev_raw_text} {raw_cur_text}",
                                            to_text=tri_typo2.to_text,
                                            keys=tri_typo2.keys,
                                            kind=tri_typo2.kind,
                                            reason=f"{tri_typo2.reason}+{typo.reason}",
                                            to_zipf=tri_typo2.to_zipf,
                                        )
                                        delete_typo_count = len(prev_w.keys) + 1 + len(keys)
                                        replaced_prev_word = True
                                        replaced_prev_count = 1
                                    else:
                                        prev2_raw_text = render_keystrokes(prev2_tail_keys, current_layout)
                                        typo = TypoDecision(
                                            layout=tri_typo2.layout,
                                            from_text=f"{prev2_raw_text} {prev_raw_text} {raw_cur_text}",
                                            to_text=tri_typo2.to_text,
                                            keys=tri_typo2.keys,
                                            kind=tri_typo2.kind,
                                            reason=f"{tri_typo2.reason}+{typo.reason}",
                                            to_zipf=tri_typo2.to_zipf,
                                        )
                                        delete_typo_count = (
                                            len(prev2_tail_keys)
                                            + 1
                                            + len(prev_w.keys)
                                            + 1
                                            + len(keys)
                                        )
                                        replaced_prev_word = True
                                        replaced_prev_count = 2 if prev2_last_sp < 0 else 1

                if typo is not None and self._is_typo_blocked_by_user(
                    current_layout, typo.from_text, now
                ):
                    typo = None

                if typo is not None:
                    log.info(
                        "Minor typo fix [%s] (%s): %r -> %r",
                        current_layout,
                        typo.reason,
                        typo.from_text,
                        typo.to_text,
                    )
                    if self._passthrough:
                        ok_t = self._perform_typo_replace_passthrough(
                            delete_typo_count, typo.keys, trigger
                        )
                        trailing_t: List[KeyStroke] = []
                    else:
                        ok_t, trailing_t = self._perform_typo_replace_passive(
                            delete_typo_count, typo.keys, trigger, pending_batch=pending_batch
                        )
                    if trailing_t:
                        for ks in trailing_t:
                            if ks.code in PRINTABLE_KEYS and not is_universal_trigger(ks.code, ks.shift):
                                if not self._word_buf:
                                    self._word_first_key_ts = now
                                self._word_buf.append(ks)
                            else:
                                self._word_buf.clear()
                                self._word_first_key_ts = 0.0
                    self._flight_recorder.record_decision(
                        "typo_fix",
                        current_layout,
                        current_layout,
                        typo.from_text,
                        typo.to_text,
                        typo.reason,
                        context_words=context_words,
                        word_keys=keys,
                        trigger=trigger,
                        timing=word_timing,
                        extra={
                            "kind": typo.kind,
                            "ok": ok_t,
                            "to_zipf": typo.to_zipf,
                            "replaced_prev_word": replaced_prev_word,
                        },
                    )
                    if ok_t:
                        self._record_correction_count()
                        for _ in range(replaced_prev_count):
                            if self._word_chain:
                                self._word_chain.pop()
                        omit_appended_ch = ""
                        if (
                            trigger.code == KEY_SPACE
                            and typo.kind == "omit"
                            and not replaced_prev_word
                            and len(typo.keys) == len(keys) + 1
                            and typo.keys[:-1] == keys
                        ):
                            ch_om = render_keystrokes([typo.keys[-1]], current_layout)
                            if ch_om and len(ch_om) == 1 and ch_om.isalpha():
                                omit_appended_ch = ch_om.lower() if current_layout == "us" else ch_om
                        pre_typo_keys: Optional[List[KeyStroke]] = None
                        swap_final_ch = ""
                        if (
                            trigger.code == KEY_SPACE
                            and typo.kind == "swap"
                            and not replaced_prev_word
                            and len(keys) == len(typo.keys) >= 3
                            and keys[:-2] == typo.keys[:-2]
                            and keys[-2] == typo.keys[-1]
                            and keys[-1] == typo.keys[-2]
                            and keys[-1] != keys[-2]
                        ):
                            if len(keys) >= 4:
                                pre_typo_keys = list(keys)
                            if current_layout == "us":
                                ch_sw = render_keystrokes([typo.keys[-1]], current_layout)
                                if ch_sw and len(ch_sw) == 1 and ch_sw.isascii() and ch_sw.isalpha():
                                    swap_final_ch = ch_sw.lower()
                        fixed_completed = CompletedWord(
                            keys=typo.keys,
                            trigger=trigger,
                            layout=current_layout,
                            text=typo.to_text,
                            timestamp=now,
                            back_correctable=False,
                            omit_appended_char=omit_appended_ch,
                            swap_final_char=swap_final_ch,
                            pre_typo_keys=pre_typo_keys,
                        )
                        self._last_completed = fixed_completed
                        if trigger.code == KEY_SPACE:
                            self._word_chain.append(fixed_completed)
                        else:
                            self._word_chain.clear()
                        self._recent_switches.appendleft(
                            {
                                "time": time.strftime("%H:%M:%S"),
                                "from": current_layout,
                                "to": current_layout,
                                "from_text": typo.from_text,
                                "to_text": typo.to_text,
                                "reason": typo.reason,
                            }
                        )
                        t_lay, t_norm = _typo_suppression_key(current_layout, typo.from_text)
                        self._pending_typo_undo = (t_lay, t_norm, now, 0, not bool(trailing_t))
                        self._recent_typo_fixes.append((t_lay, t_norm, now))
                        self._record_post_word_trigger(trigger, now, typo.to_text, trailing=trailing_t)
                    else:
                        self._pending_typo_undo = None
                        self._reset_space_tracking()
                    return

            self._pending_typo_undo = None
            log.debug("Keep [%s]: %r", current_layout, rendered)
            self._flight_recorder.record_decision(
                "keep",
                current_layout,
                current_layout,
                rendered,
                rendered,
                "keep",
                context_words=context_words,
                word_keys=keys,
                trigger=trigger,
                timing=word_timing,
            )
            self._forward(trigger.code, 1)
            if completed.back_correctable:
                self._word_chain.append(completed)
            else:
                self._word_chain.clear()
            self._record_post_word_trigger(trigger, now, rendered)
            return

        self._pending_typo_undo = None

        # Walk backward across up to 5 uninterrupted Space-separated prefix words (<= 45 chars)
        prefix_words: List[Tuple[CompletedWord, List[KeyStroke]]] = [
            (pw, list(pw.keys)) for pw in seq_prefix_words
        ]
        remaining_prior = (
            prior_chain[: len(prior_chain) - len(seq_prefix_words)]
            if seq_prefix_words
            else prior_chain
        )
        extra_prefixes: List[Tuple[CompletedWord, List[KeyStroke]]] = []
        ref_time = seq_prefix_words[0].timestamp if seq_prefix_words else now
        total_prefix_chars = sum(len(pw.keys) + 1 for pw in seq_prefix_words)
        next_to_word = (
            render_keystrokes(seq_prefix_words[0].keys, decision.to_layout)
            if seq_prefix_words
            else decision.to_text
        )
        for prev_word in reversed(remaining_prior):
            trig_len = len(prev_word.all_triggers())
            word_chars = len(prev_word.keys) + trig_len
            if (
                prev_word.back_correctable
                and prev_word.layout == decision.from_layout
                and prev_word.can_back_correct_trigger()
                and (ref_time - prev_word.timestamp) <= 6.0
                and (total_prefix_chars + word_chars) <= 45
            ):
                bc_keys = self.detector.back_correct_keys(
                    prev_word.keys,
                    decision.from_layout,
                    decision.to_layout,
                    allow_typo=self.config.minor_typo_correction,
                    context_words=context_words,
                    next_word=next_to_word,
                )
                if bc_keys is not None:
                    extra_prefixes.append((prev_word, bc_keys))
                    total_prefix_chars += word_chars
                    ref_time = prev_word.timestamp
                    next_to_word = render_keystrokes(bc_keys, decision.to_layout)
                    continue
            break
        extra_prefixes.reverse()
        prefix_words = extra_prefixes + prefix_words

        replace_keys: List[KeyStroke] = []
        restore_keys: List[KeyStroke] = []
        delete_count = len(keys)
        from_parts: List[str] = []
        to_parts: List[str] = []
        for pw, bc_keys in prefix_words:
            replace_keys.extend(bc_keys)
            restore_keys.extend(pw.keys)
            delete_count += len(pw.keys)
            for tks in pw.all_triggers():
                replace_keys.append(tks)
                restore_keys.append(tks)
                delete_count += 1
            from_parts.append(pw.text)
            to_parts.append(render_keystrokes(bc_keys, decision.to_layout))
        cur_replay_keys = (
            decision.replay_keys if (decision.replay_keys and not seq_prefix_words) else keys
        )
        replace_keys.extend(cur_replay_keys)
        restore_keys.extend(keys)
        if seq_prefix_words:
            from_parts.append(rendered)
            to_parts.append(render_keystrokes(keys, decision.to_layout))
        else:
            from_parts.append(decision.from_text)
            to_parts.append(decision.to_text)
        from_text = " ".join(from_parts)
        to_text = " ".join(to_parts)

        self._word_chain.clear()

        log.info(
            "Auto-switch [%s -> %s] (%s): %r -> %r",
            decision.from_layout,
            decision.to_layout,
            decision.reason,
            from_text,
            to_text,
        )

        if self._passthrough:
            ok = self._perform_replace_passthrough(
                replace_keys,
                trigger,
                decision.to_layout,
                delete_count=delete_count,
                restore_keys=restore_keys,
            )
            trailing_keys: List[KeyStroke] = []
        else:
            ok, trailing_keys = self._perform_replace_passive(
                replace_keys,
                trigger,
                decision.to_layout,
                pending_batch=pending_batch,
                delete_count=delete_count,
                restore_keys=restore_keys,
            )

        if trailing_keys:
            for ks in trailing_keys:
                if ks.code in PRINTABLE_KEYS and not is_universal_trigger(ks.code, ks.shift):
                    self._word_buf.append(ks)
                else:
                    self._word_buf.clear()

        self._flight_recorder.record_decision(
            "switch",
            decision.from_layout,
            decision.to_layout,
            from_text,
            to_text,
            decision.reason,
            context_words=context_words,
            word_keys=keys,
            trigger=trigger,
            timing=word_timing,
            extra={
                "ok": ok,
                "prefix_words": [pw.text for pw, _ in prefix_words],
                "seq_prefix_words": [pw.text for pw in seq_prefix_words],
                "to_zipf": decision.to_zipf,
                "margin": decision.margin,
            },
        )

        if ok:
            self._last_observed_layout = decision.to_layout
            if decision.from_layout == "il" or decision.to_layout == "il":
                self._last_il_time = now
            if decision.to_layout == "us" and "'" in decision.to_text:
                if decision.to_text.startswith("'") and not decision.to_text.endswith("'"):
                    self._open_single_quote = True
                elif decision.to_text.endswith("'"):
                    self._open_single_quote = False
            self._record_correction_count()
            rec = RetypeRecord(
                keys=replace_keys,
                trigger=trigger,
                from_layout=decision.from_layout,
                to_layout=decision.to_layout,
                from_text=from_text,
                to_text=to_text,
                reason=decision.reason,
                timestamp=time.monotonic(),
            )
            self._last_auto = rec
            switched_completed = CompletedWord(
                keys=replace_keys,
                trigger=trigger,
                layout=decision.to_layout,
                text=to_text,
                timestamp=rec.timestamp,
                back_correctable=False,
            )
            self._last_completed = switched_completed
            if trigger.code == KEY_SPACE:
                self._word_chain.append(switched_completed)
            self._recent_switches.appendleft(
                {
                    "time": time.strftime("%H:%M:%S"),
                    "from": decision.from_layout,
                    "to": decision.to_layout,
                    "from_text": from_text,
                    "to_text": to_text,
                    "reason": decision.reason,
                }
            )
            self._record_post_word_trigger(trigger, rec.timestamp, to_text, trailing=trailing_keys)
        else:
            self._reset_space_tracking()

    def _notify(self, message: str, *, timeout_ms: int = 1500, force_show: bool = False) -> None:
        if not self._owns_vkbd:
            return
        with self._notify_lock:
            self._pending_notify_msg = (message, int(timeout_ms), bool(force_show))
            if self._notify_worker_running:
                return
            self._notify_worker_running = True
        threading.Thread(
            target=self._drain_notifications,
            name="retype-notify",
            daemon=True,
        ).start()

    def _drain_notifications(self) -> None:
        while True:
            with self._notify_lock:
                item = self._pending_notify_msg
                self._pending_notify_msg = None
                if item is None:
                    self._notify_worker_running = False
                    return
            msg, timeout_ms, force_show = item
            try:
                self._send_notification(msg, timeout_ms=timeout_ms, force_show=force_show)
            except Exception as exc:
                log.warning("Desktop notification failed: %s", exc)

    def _schedule_linux_dbus_close(self, notif_id: int, timeout_ms: int) -> None:
        with self._notify_lock:
            if self._notify_close_timer is not None:
                self._notify_close_timer.cancel()
                self._notify_close_timer = None

        def _close() -> None:
            try:
                from gi.repository import GLib, Gio

                bus = self._notify_bus
                if bus is None:
                    return
                bus.call_sync(
                    "org.freedesktop.Notifications",
                    "/org/freedesktop/Notifications",
                    "org.freedesktop.Notifications",
                    "CloseNotification",
                    GLib.Variant("(u)", (int(notif_id),)),
                    None,
                    Gio.DBusCallFlags.NONE,
                    500,
                    None,
                )
            except Exception:
                pass
            finally:
                with self._notify_lock:
                    if self._notify_id == notif_id:
                        self._notify_id = 0
                    self._notify_close_timer = None

        timer = threading.Timer(max(0.5, timeout_ms / 1000.0), _close)
        timer.daemon = True
        with self._notify_lock:
            self._notify_close_timer = timer
        timer.start()

    def _send_linux_dbus_notification(
        self, message: str, *, timeout_ms: int = 1500, force_show: bool = False
    ) -> bool:
        """Send a transient, in-place-replacing Freedesktop D-Bus notification on Linux
        so GNOME Shell / KDE / etc. never accumulate stale toggle banners in the tray."""
        if not sys.platform.startswith("linux"):
            return False
        if self._notify_bus is None and not (
            os.environ.get("DBUS_SESSION_BUS_ADDRESS")
            or os.environ.get("DISPLAY")
            or os.environ.get("WAYLAND_DISPLAY")
        ):
            return False
        try:
            from gi.repository import Gio, GLib

            if self._notify_bus is None:
                self._notify_bus = Gio.bus_get_sync(Gio.BusType.SESSION, None)
            hints = {
                "transient": GLib.Variant("b", True),
                "x-canonical-private-synchronous": GLib.Variant("s", "retype"),
            }
            if force_show:
                hints["urgency"] = GLib.Variant("y", 2)
            params = GLib.Variant(
                "(susssasa{sv}i)",
                (
                    "retype",
                    int(self._notify_id),
                    "",
                    "retype",
                    message,
                    [],
                    hints,
                    int(timeout_ms),
                ),
            )
            res = self._notify_bus.call_sync(
                "org.freedesktop.Notifications",
                "/org/freedesktop/Notifications",
                "org.freedesktop.Notifications",
                "Notify",
                params,
                GLib.VariantType.new("(u)"),
                Gio.DBusCallFlags.NONE,
                500,
                None,
            )
            self._notify_id = int(res.unpack()[0])
            if force_show:
                self._schedule_linux_dbus_close(self._notify_id, timeout_ms)
            return True
        except Exception as exc:
            log.warning("D-Bus notification failed (falling back to notify-send): %s", exc)
            self._notify_bus = None
            self._notify_id = 0
            return False

    def _send_notification(
        self, message: str, *, timeout_ms: int = 1500, force_show: bool = False
    ) -> None:
        if self._send_linux_dbus_notification(
            message, timeout_ms=timeout_ms, force_show=force_show
        ):
            return
        notify_bin = shutil.which("notify-send")
        if notify_bin:
            try:
                cmd = [
                    notify_bin,
                    "-a",
                    "retype",
                    "-t",
                    str(int(timeout_ms)),
                ]
                if force_show:
                    cmd.extend(["-u", "critical"])
                cmd.extend([
                    "-h",
                    "boolean:transient:true",
                    "-h",
                    "string:x-canonical-private-synchronous:retype",
                    "retype",
                    message,
                ])
                subprocess.Popen(
                    cmd,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
            except OSError:
                pass
            return
        if sys.platform == "win32":
            if self._tray is not None:
                self._tray.show_notification("retype", message)
            return
        osascript_bin = shutil.which("osascript")
        if osascript_bin:
            safe_msg = (
                message.replace("\\", "\\\\")
                .replace('"', '\\"')
                .replace("\n", " ")
                .replace("\r", " ")
            )
            try:
                subprocess.Popen(
                    [osascript_bin, "-e", f'display notification "{safe_msg}" with title "retype"'],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
            except OSError:
                pass

    def _refresh_tray(self) -> None:
        if self._tray is not None:
            self._tray.refresh()

    def set_enabled(self, enabled: bool, source: str = "tray") -> None:
        self.enabled = bool(enabled)
        self.config.enabled = self.enabled
        if self._owns_vkbd:
            self.config.save()
        self._clear_buffer(clear_history=True)
        self._shortcut_restore_layout = None
        self._report_hk = _DoubleTapState()
        self._reset_auto_report_state()
        state = "Active" if self.enabled else "Paused"
        log.info("Auto-switching %s (%s)", state.upper(), source)
        self._notify(state)
        self._refresh_tray()

    def set_minor_typo_correction(self, enabled: bool) -> None:
        self.config.minor_typo_correction = bool(enabled)
        if self._owns_vkbd:
            self.config.save()
        log.info("Minor typo correction %s", "ENABLED" if enabled else "DISABLED")
        self._refresh_tray()

    def set_toggle_hotkey(self, hotkey_id: str) -> None:
        if hotkey_id not in VALID_TOGGLE_HOTKEYS:
            return
        self.config.toggle_hotkey = hotkey_id
        self.config.manual_hotkey_enabled = hotkey_id != "none"
        self._toggle_hk = _DoubleTapState()
        if self._owns_vkbd:
            self.config.save()
        log.info("Toggle hotkey set to %s (%s)", hotkey_id, toggle_hotkey_label(hotkey_id))
        self._refresh_tray()

    def set_report_hotkey(self, hotkey_id: str) -> None:
        if hotkey_id not in VALID_TOGGLE_HOTKEYS:
            return
        self.config.report_hotkey = hotkey_id
        self._report_hk = _DoubleTapState()
        if self._owns_vkbd:
            self.config.save()
        log.info("Report hotkey set to %s (%s)", hotkey_id, toggle_hotkey_label(hotkey_id))
        self._refresh_tray()

    def set_auto_report_on_edit(self, enabled: bool) -> None:
        self.config.auto_report_on_edit = bool(enabled)
        self._reset_auto_report_state()
        if self._owns_vkbd:
            self.config.save()
        log.info(
            "Auto-report on arrow-key edit %s",
            "ENABLED" if self.config.auto_report_on_edit else "DISABLED",
        )
        self._refresh_tray()

    def set_report_toast(self, enabled: bool) -> None:
        self.config.report_toast = bool(enabled)
        if self._owns_vkbd:
            self.config.save()
        log.info(
            "Manual report toast %s",
            "ENABLED" if self.config.report_toast else "DISABLED",
        )
        self._refresh_tray()

    def set_auto_report_toast(self, enabled: bool) -> None:
        self.config.auto_report_toast = bool(enabled)
        if self._owns_vkbd:
            self.config.save()
        log.info(
            "Auto-report toast %s",
            "ENABLED" if self.config.auto_report_toast else "DISABLED",
        )
        self._refresh_tray()

    def _reset_auto_report_state(self) -> None:
        self._edit_report_armed_at = 0.0
        self._edit_report_edited_at = 0.0
        self._edit_report_typed_fix = False

    def _arm_auto_report_on_arrow(self, now: Optional[float] = None) -> None:
        if not (self.enabled and self.config.auto_report_on_edit):
            return
        ts = time.monotonic() if now is None else now
        if self._edit_report_edited_at > 0.0 and self._edit_report_typed_fix:
            return
        if self._edit_report_armed_at > 0.0 and (ts - self._edit_report_armed_at) <= _AUTO_REPORT_ARROW_WINDOW_S:
            self._edit_report_armed_at = ts
            return
        if (
            self._last_text_key_at > 0.0
            and (ts - self._last_text_key_at) <= _AUTO_REPORT_TYPE_WINDOW_S
            and (ts - self._last_auto_report_at) >= _AUTO_REPORT_COOLDOWN_S
        ):
            self._edit_report_armed_at = ts
            self._edit_report_edited_at = 0.0
            self._edit_report_typed_fix = False

    def _mark_auto_report_edit(self, now: Optional[float] = None) -> None:
        if not (self.enabled and self.config.auto_report_on_edit):
            return
        ts = time.monotonic() if now is None else now
        if self._edit_report_armed_at > 0.0 and (ts - self._edit_report_armed_at) <= _AUTO_REPORT_ARROW_WINDOW_S:
            self._edit_report_edited_at = ts

    def _maybe_capture_auto_edit_report(self, now: Optional[float] = None) -> None:
        if not (self.enabled and self.config.auto_report_on_edit):
            return
        if self._edit_report_edited_at <= 0.0:
            return
        ts = time.monotonic() if now is None else now
        if (ts - self._edit_report_edited_at) > _AUTO_REPORT_EDIT_WINDOW_S:
            self._reset_auto_report_state()
            return
        if not self._edit_report_typed_fix:
            return
        if (ts - self._last_auto_report_at) < _AUTO_REPORT_COOLDOWN_S:
            self._reset_auto_report_state()
            return
        self._reset_auto_report_state()
        self._last_auto_report_at = ts
        self.capture_issue_report(source="Auto (arrow-key edit)")

    def set_reporting_enabled(self, enabled: bool) -> None:
        self.config.reporting_enabled = bool(enabled)
        if self._owns_vkbd:
            self.config.save()
        log.info(
            "Explicit hotkey report upload %s",
            "ENABLED" if self.config.reporting_enabled else "DISABLED (local-only)",
        )

    def request_quit(self) -> None:
        log.info("Quit requested from taskbar/IPC")
        self.running = False

    def _toggle_enabled(self) -> None:
        label = toggle_hotkey_label(self.config.toggle_hotkey)
        self.set_enabled(not self.enabled, source=label)

    def _on_manual_hotkey(self) -> None:
        """Configured keyboard toggle hotkey: toggle retype ON / OFF."""
        self._toggle_enabled()

    def _on_report_hotkey(self) -> None:
        """Configured keyboard report hotkey: save rolling flight-recorder snapshot locally."""
        if not self.enabled:
            return
        hk = self.config.report_hotkey
        strip_code = _DOUBLE_TAP_HOTKEY_CODE.get(hk) or _SINGLE_KEY_HOTKEY_CODE.get(hk)
        self.capture_issue_report(
            source=toggle_hotkey_label(hk),
            strip_trailing_key=strip_code,
        )

    def capture_issue_report(
        self,
        source: str = "hotkey",
        note: str = "",
        strip_trailing_key: Optional[int] = None,
    ) -> dict:
        """Freeze the rolling in-memory flight recorder and append a local JSONL report."""
        current_layout = self.layout_mgr.get_current_layout()
        if current_layout:
            self._last_observed_layout = current_layout

        buf_rendered = (
            {lay: render_keystrokes(self._word_buf, lay) for lay in self.config.layouts}
            if self._word_buf
            else {}
        )
        word_chain_data = [
            {
                "layout": w.layout,
                "text": w.text,
                "trigger": keycode_name(w.trigger.code) if w.trigger else None,
                "back_correctable": w.back_correctable,
            }
            for w in self._word_chain
        ]
        last_auto_data = None
        if self._last_auto is not None:
            last_auto_data = {
                "from_layout": self._last_auto.from_layout,
                "to_layout": self._last_auto.to_layout,
                "from_text": self._last_auto.from_text,
                "to_text": self._last_auto.to_text,
                "reason": self._last_auto.reason,
            }
        buf_timing = summarize_word_timing(
            self._word_key_down_ts, self._word_key_up_ts, self._word_mash_pairs
        )
        state = {
            "enabled": self.enabled,
            "passthrough": self._passthrough,
            "buf_poisoned": self._buf_poisoned,
            "word_mid_switched": self._word_mid_switched,
            "word_buf_keys": [[ks.code, ks.shift] for ks in self._word_buf],
            "word_buf_rendered": buf_rendered,
            "word_buf_timing": buf_timing,
            "word_chain": word_chain_data,
            "last_auto": last_auto_data,
            "config": {
                "layouts": list(self.config.layouts),
                "min_word_length": self.config.min_word_length,
                "mid_word_switch": self.config.mid_word_switch,
                "switch_on_shortcut": self.config.switch_on_shortcut,
                "minor_typo_correction": self.config.minor_typo_correction,
            },
        }

        def _score_keys(ks_list: List[KeyStroke]) -> Dict[str, dict]:
            scores = self.detector.score_all(ks_list, self.config.layouts)
            return {
                lay: {
                    "text": sc.text,
                    "lm": round(sc.lm_score, 4),
                    "zipf": round(sc.zipf, 3),
                    "total": round(sc.total, 4),
                }
                for lay, sc in scores.items()
            }

        snapshot = self._flight_recorder.build_snapshot(
            source=source,
            note=note,
            current_layout=current_layout,
            state=state,
            score_keys_fn=_score_keys,
            ml_trace_fn=self.detector.trace_ml_word,
            strip_trailing_key=strip_trailing_key,
        )
        saved = append_report(snapshot, path=self._reports_path)
        n_dec = len(saved.get("decisions") or [])
        n_ev = len(saved.get("events") or [])
        log.info("Captured issue report #%s (%s): %s", saved["id"], source, saved["summary"])

        prep = prepare_report_upload(
            saved,
            reporting_enabled=self.config.reporting_enabled,
            config_endpoint=self.config.report_endpoint,
        )
        upload_status = prep.status
        if prep.should_upload and prep.payload is not None:
            if self._report_uploader is not None:
                self._report_uploader(prep.payload, prep.endpoint)
                upload_status = "submitted"
            elif self._owns_vkbd:
                submit_report_async(
                    prep.payload,
                    endpoint=prep.endpoint,
                    on_done=self._on_report_upload_done,
                )
                upload_status = "queued"
            else:
                upload_status = "local_only"
        elif prep.status == "blocked_pii":
            log.info(
                "Report #%s kept local-only (blocked by local privacy check: %s)",
                saved["id"],
                ", ".join(prep.pii_reasons),
            )

        saved["upload_status"] = upload_status
        if prep.pii_reasons:
            saved["pii_reasons"] = list(prep.pii_reasons)

        is_auto = source.startswith("Auto")
        show_toast = self.config.auto_report_toast if is_auto else self.config.report_toast
        if show_toast:
            tag = " (auto)" if is_auto else ""
            if prep.status == "blocked_pii":
                self._notify(
                    f"Saved issue #{saved['id']}{tag} locally (upload skipped: private info detected)",
                    timeout_ms=2500,
                    force_show=True,
                )
            elif prep.status == "disabled":
                self._notify(
                    f"Saved issue #{saved['id']}{tag} locally ({n_dec} dec, {n_ev} ev)",
                    timeout_ms=2500,
                    force_show=True,
                )
            else:
                self._notify(
                    f"Saved issue #{saved['id']}{tag} ({n_dec} dec, {n_ev} ev): {saved['summary']}",
                    timeout_ms=2500,
                    force_show=True,
                )
        return saved

    def _on_report_upload_done(self, result: ReportUploadResult) -> None:
        if result.status == "outdated_version":
            prompt = format_update_notification(result)
            log.info("Update required before reporting: %s", prompt)
            self._notify(prompt, timeout_ms=8000)

    def _track_double_tap_state(
        self, hotkey_id: str, state: _DoubleTapState, code: int, val: int
    ) -> bool:
        hk_code = _DOUBLE_TAP_HOTKEY_CODE.get(hotkey_id)
        if hk_code is None:
            state.clean = False
            return False
        if code != hk_code:
            if val == 1:
                state.clean = False
            return False
        all_held_mods = self._held_mods | self._held_shift
        if val == 1:
            if all_held_mods == {hk_code}:
                state.down_at = time.monotonic()
                state.clean = True
            else:
                state.clean = False
        elif val == 0:
            if state.clean and not all_held_mods:
                now = time.monotonic()
                tap_dur_ms = (now - state.down_at) * 1000.0
                if tap_dur_ms <= 260.0:
                    if (now - state.last_tap) * 1000.0 <= self.config.manual_hotkey_window_ms:
                        state.last_tap = 0.0
                        state.clean = False
                        return True
                    state.last_tap = now
                else:
                    state.last_tap = 0.0
            state.clean = False
        return False

    def _track_double_tap_hotkey(self, code: int, val: int) -> None:
        if self._track_double_tap_state(self.config.toggle_hotkey, self._toggle_hk, code, val):
            self._on_manual_hotkey()
        if self.enabled and self.config.report_hotkey != self.config.toggle_hotkey:
            if self._track_double_tap_state(self.config.report_hotkey, self._report_hk, code, val):
                self._on_report_hotkey()
        else:
            self._report_hk.clean = False
            self._report_hk.last_tap = 0.0

    def _handle_event(
        self,
        ev: RawKeyEvent,
        pending_batch: Optional[Deque[RawKeyEvent]] = None,
    ) -> None:
        code = ev.code
        val = ev.value
        self._last_key_time = time.monotonic()
        self._update_key_state(ev)

        if (
            val == 1
            and code not in SHIFT_KEYS
            and code not in NON_SHIFT_MODIFIERS
            and code not in MOUSE_BUTTONS
        ) or self._last_observed_layout is None:
            cur_lay = self.layout_mgr.get_current_layout()
            if cur_lay:
                self._last_observed_layout = cur_lay
        self._flight_recorder.record_event(
            code=code,
            value=val,
            layout=self._last_observed_layout,
            shift=bool(self._held_shift),
            mods=self._held_mods,
            is_pointer=ev.is_pointer,
            device=ev.device_name,
        )
        if val == 0 and self._word_buf and len(self._word_key_up_ts) == len(self._word_buf):
            for idx_u in range(len(self._word_buf) - 1, -1, -1):
                if self._word_buf[idx_u].code == code and self._word_key_up_ts[idx_u] is None:
                    self._word_key_up_ts[idx_u] = ev.timestamp
                    break

        # Mouse button press clears buffer (pointer devices are never grabbed)
        if code in MOUSE_BUTTONS:
            if val == 1:
                self._mark_cursor_edit()
                self._clear_buffer(clear_history=True)
            return

        # Shift keys: always forward, track late-Shift symbol rollover & double-tap hotkey
        if code in SHIFT_KEYS:
            self._forward(code, val)
            late_shift_consumed = False
            if val == 1:
                if self._last_unshifted_sym is not None:
                    sym_code, sym_ts = self._last_unshifted_sym
                    self._last_unshifted_sym = None
                    dt_s = ev.timestamp - sym_ts
                    if (
                        self._passthrough
                        and self.enabled
                        and self.config.minor_typo_correction
                        and not self._held_mods
                        and not self.monitor.is_capslock_on()
                        and sym_code in self._held_keys
                        and 0.0 <= dt_s <= _LATE_SHIFT_WINDOW_S
                    ):
                        cur_lay = (
                            self._last_observed_layout
                            or self.layout_mgr.get_current_layout()
                            or "us"
                        )
                        pair = LAYOUTS.get(cur_lay, {}).get(sym_code)
                        if (
                            pair is not None
                            and not pair[0].isalpha()
                            and not pair[1].isalpha()
                            and pair[0] != pair[1]
                        ):
                            self._late_shift_armed = (sym_code, sym_ts, dt_s)
                            late_shift_consumed = True
                else:
                    self._late_shift_armed = None
            elif val == 0 and self._late_shift_armed is not None:
                late_shift_consumed = True
                sym_code = self._late_shift_armed[0]
                if not self._held_shift and sym_code not in self._held_keys:
                    self._maybe_apply_late_shift_symbol(ev.timestamp)
            if late_shift_consumed:
                self._toggle_hk.clean = False
                self._report_hk.clean = False
            else:
                self._track_double_tap_hotkey(code, val)
            return

        # Non-Shift modifiers (Ctrl, Alt, Super): always forward, track double-tap hotkey if configured
        if code in NON_SHIFT_MODIFIERS:
            if val == 1:
                self._last_unshifted_sym = None
                self._late_shift_armed = None
            self._forward(code, val)
            self._track_double_tap_hotkey(code, val)
            if val == 0 and not self._held_mods and self._shortcut_restore_layout is not None:
                restore_to = self._shortcut_restore_layout
                self._shortcut_restore_layout = None
                self._restore_layout_after_shortcut(restore_to)
            return

        if val == 1:
            self._toggle_hk.clean = False
            self._report_hk.clean = False
            self._late_shift_armed = None
            if (
                self._passthrough
                and code in _LATE_SHIFT_SYMBOL_KEYS
                and not self._held_shift
                and not self._held_mods
            ):
                self._last_unshifted_sym = (code, ev.timestamp)
            else:
                self._last_unshifted_sym = None
        elif val == 2:
            if self._last_unshifted_sym is not None and self._last_unshifted_sym[0] == code:
                self._last_unshifted_sym = None
            if self._late_shift_armed is not None and self._late_shift_armed[0] == code:
                self._late_shift_armed = None

        # Single-key toggle hotkeys (Scroll Lock, Pause / Break) when no modifiers are held
        sk_code = _SINGLE_KEY_HOTKEY_CODE.get(self.config.toggle_hotkey)
        if sk_code is not None and code == sk_code:
            if val == 1 and not self._held_mods and not self._held_shift:
                self._on_manual_hotkey()
                return
            if val == 0 and not self._held_mods and not self._held_shift:
                return
            self._forward(code, val)
            return

        # Single-key report hotkeys (Scroll Lock, Pause / Break) when enabled and no modifiers held
        if self.enabled and self.config.report_hotkey != self.config.toggle_hotkey:
            rk_code = _SINGLE_KEY_HOTKEY_CODE.get(self.config.report_hotkey)
            if rk_code is not None and code == rk_code:
                if val == 1 and not self._held_mods and not self._held_shift:
                    self._on_report_hotkey()
                    return
                if val == 0 and not self._held_mods and not self._held_shift:
                    return
                self._forward(code, val)
                return

        # Any key release: always forward; also detect long key holds that may have triggered
        # compositor software key-repeat even without a late kernel val==2 event.
        if val == 0:
            down_ts = self._key_down_ts.pop(code, None)
            long_hold = (
                self._passthrough
                and down_ts is not None
                and self._repeat_delay_s > 0.0
                and (ev.timestamp - down_ts) >= self._repeat_delay_s
                and (code in PRINTABLE_KEYS or code == KEY_BACKSPACE)
                and not self._held_mods
            )
            if self._word_lead_echo_arm is not None and self._word_lead_echo_arm[0] == code:
                arm_ts = self._word_lead_echo_arm[1]
                self._word_lead_echo_arm = None
                if not long_hold and self._word_buf and 0.0 <= (ev.timestamp - arm_ts) <= 0.035:
                    self._word_lead_echo_bounced = True
            if long_hold:
                self._word_buf.clear()
                self._word_mash_pairs.clear()
                self._word_lead_echo_arm = None
                self._word_lead_echo_bounced = False
                self._word_swap_echo_held = False
                self._word_mid_switched = False
                self._word_chain.clear()
                self._last_completed = None
                self._buf_poisoned = True
                self._bs_popped_count = 0
                self._poison_saw_char = code in PRINTABLE_KEYS
                if code == KEY_BACKSPACE:
                    self._poison_bs_count += 2
                    self._last_bs_time = time.monotonic()
                    self._mark_cursor_edit(self._last_bs_time)
            self._forward(code, 0)
            if self._last_unshifted_sym is not None and self._last_unshifted_sym[0] == code:
                self._last_unshifted_sym = None
            if self._late_shift_armed is not None and self._late_shift_armed[0] == code:
                if long_hold:
                    self._late_shift_armed = None
                elif not self._held_shift:
                    self._maybe_apply_late_shift_symbol(ev.timestamp)
            return

        # Shortcut (Ctrl/Alt/Super held): optionally switch to 'us' first (pass-through), then forward
        if self._held_mods:
            # Alt+Enter (newline in TUI/chat) and Ctrl+Enter (submit in forms/chat) end the current word
            if (
                val == 1
                and self._passthrough
                and is_enter_key(code)
                and self._word_buf
                and not (self._held_mods & META_KEYS)
            ):
                self._on_word_boundary(
                    KeyStroke(code, bool(self._held_shift)), pending_batch=pending_batch
                )
                return
            # Detect undo / word-delete immediately after a minor typo fix (Ctrl/Cmd/Alt+Backspace or Ctrl/Cmd+Z)
            if val == 1 and (
                (code == KEY_BACKSPACE and (self._held_mods & (CTRL_KEYS | META_KEYS | ALT_KEYS)))
                or (
                    code == KEY_Z
                    and (self._held_mods & (CTRL_KEYS | META_KEYS))
                    and not (self._held_mods & ALT_KEYS)
                )
            ):
                self._mark_cursor_edit()
            if val == 1 and self._pending_typo_undo is not None:
                t_lay, t_norm, t_ts, _, t_bs_active = self._pending_typo_undo
                if (time.monotonic() - t_ts) <= _TYPO_UNDO_WINDOW_S and t_bs_active:
                    # Explicit Ctrl/Cmd+Z immediately suppresses the typo fix.
                    # Ctrl/Cmd/Alt+Backspace (word-delete) only arms cursor-edit tracking above
                    # without permanently suppressing upfront: if the user actually wanted the
                    # original token they will retype it next (triggering immediate suppression
                    # via _is_typo_blocked_by_user), whereas deleting a correctly fixed word to
                    # rephrase a sentence ('reoslved' -> 'resolved' -> Ctrl+BS -> different word)
                    # must not suppress future fixes of that typo for the rest of the session.
                    if (
                        code == KEY_BACKSPACE
                        and (self._held_mods & (CTRL_KEYS | META_KEYS | ALT_KEYS))
                    ):
                        self._pending_typo_undo = (t_lay, t_norm, t_ts, 0, False)
                    elif (
                        code == KEY_Z
                        and (self._held_mods & (CTRL_KEYS | META_KEYS))
                        and not (self._held_mods & ALT_KEYS)
                    ):
                        self._suppress_typo(t_lay, t_norm, "undo")
                elif (time.monotonic() - t_ts) > _TYPO_UNDO_WINDOW_S:
                    self._pending_typo_undo = None
            # Ctrl/Cmd + A (select all), L (focus/select address bar), F (focus/select find box):
            # a following Backspace deletes the selection and leaves an empty field (never poison).
            is_select_all = (
                val == 1
                and code in (KEY_A, KEY_L, KEY_F)
                and bool(self._held_mods & (CTRL_KEYS | META_KEYS))
                and not (self._held_mods & ALT_KEYS)
            )
            if val == 1:
                if code == KEY_SPACE and (self._held_mods & META_KEYS):
                    self._fix_trailing_apostrophe_before_switch_shortcut()
                else:
                    self._maybe_switch_for_shortcut(code)
            self._forward(code, val)
            self._clear_buffer(clear_history=True)
            if is_select_all:
                self._just_selected_all = True
            return

        shift = bool(self._held_shift)

        # Word-ending triggers: Space, '!', '?' — and in pass-through mode ALSO Enter!
        is_trigger = is_universal_trigger(code, shift) or (
            self._passthrough and is_enter_key(code)
        )
        if is_trigger:
            if val == 1:
                self._on_word_boundary(
                    KeyStroke(code, shift),
                    pending_batch=pending_batch,
                    trigger_ts=ev.timestamp,
                )
                self._maybe_capture_auto_edit_report(now=ev.timestamp)
            else:
                self._forward(code, val)
                self._clear_buffer(clear_history=True)
            return

        # Navigation / control keys: forward and clear buffer
        if code in RESET_KEYS:
            if code in _CURSOR_EDIT_KEYS:
                self._mark_cursor_edit()
            if val == 1 and code in _AUTO_REPORT_ARROW_KEYS:
                self._arm_auto_report_on_arrow(now=ev.timestamp)
            elif val == 1 and code == KEY_DELETE:
                self._mark_auto_report_edit(now=ev.timestamp)
            self._forward(code, val)
            self._clear_buffer(clear_history=True)
            return

        # Backspace: forward and keep word buffer / chain in sync
        if code == KEY_BACKSPACE:
            if val == 1:
                self._mark_auto_report_edit(now=ev.timestamp)
            self._forward(code, val)
            self._last_auto = None
            if self._pending_typo_undo is not None:
                t_lay, t_norm, t_ts, t_bs, t_bs_active = self._pending_typo_undo
                now_bs = time.monotonic()
                if (now_bs - t_ts) > _TYPO_UNDO_WINDOW_S:
                    self._pending_typo_undo = None
                elif t_bs_active:
                    t_bs += 2 if val == 2 else 1
                    if t_bs >= 2:
                        self._mark_cursor_edit()
                        self._pending_typo_undo = (t_lay, t_norm, t_ts, t_bs, False)
                    else:
                        self._pending_typo_undo = (t_lay, t_norm, t_ts, t_bs, True)
            if val == 1 and self._extra_space_at > 0.0:
                # User manually deleted the accidental 2nd space; keep prior word chain intact.
                self._reset_space_tracking()
                return
            self._reset_space_tracking()
            self._last_completed = None
            if self._just_selected_all:
                # Deleting a Ctrl+A / Cmd+A selection leaves an empty field; never poison.
                self._buf_poisoned = False
                self._poison_bs_count = 0
                self._bs_popped_count = 0
                self._poison_saw_char = False
                return
            if val == 2 and self._passthrough:
                # Wayland/Mutter drives its own key-repeat rate independently of kernel val==2
                # events (which forward_raw ignores). Holds shorter than the compositor repeat
                # delay emit only 1 Backspace; once held long enough to repeat, poison until the
                # next word boundary to prevent miscounted deletes.
                down_ts = self._key_down_ts.get(code)
                if (
                    self._repeat_delay_s > 0.0
                    and down_ts is not None
                    and (ev.timestamp - down_ts) < self._repeat_delay_s
                ):
                    return
                self._word_buf.clear()
                self._word_mash_pairs.clear()
                self._word_lead_echo_arm = None
                self._word_lead_echo_bounced = False
                self._word_swap_echo_held = False
                self._word_mid_switched = False
                self._word_chain.clear()
                self._buf_poisoned = True
                self._bs_popped_count = 0
                self._poison_saw_char = False
                self._poison_bs_count += 2
                self._last_bs_time = time.monotonic()
                self._mark_cursor_edit(self._last_bs_time)
                return
            if self._word_buf:
                self._word_buf.pop()
                if self._word_key_down_ts:
                    self._word_key_down_ts.pop()
                if self._word_key_up_ts:
                    self._word_key_up_ts.pop()
                if self._word_mash_pairs:
                    buf_len = len(self._word_buf)
                    self._word_mash_pairs = [(a, b) for a, b in self._word_mash_pairs if b < buf_len]
                self._bs_popped_count += 1
                if not self._word_buf:
                    self._word_mid_switched = False
                    self._word_first_key_ts = 0.0
                    self._word_lead_echo_arm = None
                    self._word_lead_echo_bounced = False
                    self._word_swap_echo_held = False
            elif self._word_chain:
                if self._word_chain[-1].extra_triggers:
                    self._word_chain[-1].extra_triggers.pop()
                    self._bs_popped_count += 1
                    self._buf_poisoned = False
                    self._poison_bs_count = 0
                    self._poison_saw_char = False
                else:
                    prev = self._word_chain.pop()
                    last_space = -1
                    for idx, ks in enumerate(prev.keys):
                        if ks.code == KEY_SPACE:
                            last_space = idx
                    self._word_buf = list(prev.keys[last_space + 1 :])
                    self._word_key_down_ts.clear()
                    self._word_key_up_ts.clear()
                    self._word_mash_pairs.clear()
                    self._word_lead_echo_arm = None
                    self._word_lead_echo_bounced = False
                    self._word_swap_echo_held = False
                    self._word_first_key_ts = prev.timestamp if self._word_buf else 0.0
                    self._bs_popped_count += 1
                    self._word_mid_switched = False
                    self._buf_poisoned = False
                    self._poison_bs_count = 0
                    self._poison_saw_char = False
            else:
                if val == 2:
                    self._bs_popped_count = 0
                self._buf_poisoned = True
                self._poison_saw_char = False
                self._poison_bs_count += 2 if val == 2 else 1
                self._last_bs_time = time.monotonic()
                if self._poison_bs_count >= 2:
                    self._mark_cursor_edit(self._last_bs_time)
            return

        # Printable character: forward and record in buffer (with live mid-word switch in pass-through)
        if code in PRINTABLE_KEYS:
            self._just_selected_all = False
            self._last_auto = None
            if self._pending_typo_undo is not None and self._pending_typo_undo[4]:
                t_lay, t_norm, t_ts, t_bs, _ = self._pending_typo_undo
                if (time.monotonic() - t_ts) <= _TYPO_UNDO_WINDOW_S:
                    self._pending_typo_undo = (t_lay, t_norm, t_ts, t_bs, False)
                else:
                    self._pending_typo_undo = None
            if self._buf_poisoned and not self._word_buf and not self._poison_saw_char:
                if (
                    self._poison_bs_count >= 4
                    or (self._bs_popped_count >= 2 and self._poison_bs_count >= 1)
                    or (time.monotonic() - self._last_bs_time) >= 0.45
                ):
                    self._buf_poisoned = False
                    self._poison_bs_count = 0
                    self._poison_saw_char = False
            self._bs_popped_count = 0
            if self._buf_poisoned and val == 1:
                self._poison_saw_char = True

            # Hebrew proclitic + '-' boundary (e.g. 'ש-worker', 'ב-github', 'ה-backend', 'שה-server'):
            # Keep the Hebrew prefix untouched and start a fresh word right after '-' so the
            # following foreign/English word can switch cleanly without converting 'ש-' into 'a-'.
            if (
                val == 1
                and code == KEY_MINUS
                and not shift
                and not self._buf_poisoned
                and 1 <= len(self._word_buf) <= 2
            ):
                cur_layout = self.layout_mgr.get_current_layout()
                if cur_layout == "il":
                    prefix_text = render_keystrokes(self._word_buf, "il")
                    if prefix_text and all(ch in _HEBREW_PROCLITIC_CHARS for ch in prefix_text):
                        self._forward(code, val)
                        self._last_il_time = time.monotonic()
                        self._word_buf.clear()
                        self._word_mash_pairs.clear()
                        self._word_lead_echo_arm = None
                        self._word_lead_echo_bounced = False
                        self._word_swap_echo_held = False
                        self._word_mid_switched = False
                        self._word_chain.clear()
                        return

            ks = KeyStroke(code, shift)
            is_same_key_chatter = False
            if val == 1:
                if (
                    code == self._last_printable_code
                    and self._last_printable_ts > 0.0
                    and 0.0 <= (ev.timestamp - self._last_printable_ts) <= 0.035
                ):
                    is_same_key_chatter = True
                self._last_printable_ts = ev.timestamp
                self._last_printable_code = code
                self._last_text_key_at = ev.timestamp
                if (
                    self._edit_report_edited_at > 0.0
                    and (ev.timestamp - self._edit_report_edited_at) <= _AUTO_REPORT_EDIT_WINDOW_S
                ):
                    self._edit_report_typed_fix = True
            if val == 1 and self._extra_space_at > 0.0:
                extra_at = self._extra_space_at
                self._reset_space_tracking()
                if (
                    (time.monotonic() - extra_at) <= 10.0
                    and self.enabled
                    and self.config.minor_typo_correction
                    and not self.monitor.is_capslock_on()
                    and not self._buf_poisoned
                    and self._is_word_start_key(ks)
                ):
                    cur_layout = self.layout_mgr.get_current_layout() or ""
                    if self._passthrough:
                        if self._collapse_extra_space_passthrough():
                            self._record_double_space_fix(cur_layout)
                        else:
                            self._word_chain.clear()
                            self._last_completed = None
                    else:
                        ok_ds, trailing_ds = self._perform_typo_replace_passive(
                            1, [], ks, pending_batch=pending_batch
                        )
                        if ok_ds:
                            self._record_double_space_fix(cur_layout)
                            self._word_buf.append(ks)
                            for rks in trailing_ds:
                                if rks.code in PRINTABLE_KEYS and not is_universal_trigger(
                                    rks.code, rks.shift
                                ):
                                    self._word_buf.append(rks)
                                else:
                                    self._word_buf.clear()
                                    self._word_chain.clear()
                                    self._last_completed = None
                            return
                        self._word_chain.clear()
                        self._last_completed = None
                else:
                    # Extra space was intentionally kept (e.g. 'x = 1  # comment', 'foo  = 1',
                    # or expired window), so prior word chain no longer sits 1 space behind cursor.
                    self._word_chain.clear()
                    self._last_completed = None
            elif val == 1:
                self._single_space_at = 0.0
                self._post_punct_at = 0.0

            if val == 2 and self._passthrough:
                # Wayland/Mutter drives software key-repeat on its own timer (default 500ms) while
                # forward_raw() ignores kernel val==2 events (~250ms). Never append val==2 to
                # _word_buf; only poison once held long enough for compositor repeat to fire.
                self._forward(code, val)
                down_ts = self._key_down_ts.get(code)
                if (
                    self._repeat_delay_s > 0.0
                    and down_ts is not None
                    and (ev.timestamp - down_ts) < self._repeat_delay_s
                ):
                    return
                self._word_buf.clear()
                self._word_mash_pairs.clear()
                self._word_lead_echo_arm = None
                self._word_lead_echo_bounced = False
                self._word_swap_echo_held = False
                self._word_mid_switched = False
                self._word_chain.clear()
                self._last_completed = None
                self._buf_poisoned = True
                self._poison_saw_char = True
                return

            if not self._buf_poisoned and len(self._word_buf) < 48:
                # Hebrew post-'?' right-pinky graze: Shift+. ('<' on il) mashed within <=45ms
                # while Shift+/ ('?') is still physically held down right after a Hebrew word
                # (e.g. 'אני חושב שהגיעו לא?<' -> 'אני חושב שהגיעו לא?'). Strictly il-only so
                # US '?>' PHP/XML closing tags are never touched.
                if (
                    val == 1
                    and not self._word_buf
                    and code == KEY_DOT
                    and shift
                    and self.enabled
                    and self.config.minor_typo_correction
                    and not self.monitor.is_capslock_on()
                    and KEY_SLASH in self._held_keys
                    and self._word_chain
                    and self._word_chain[-1].layout == "il"
                    and self._word_chain[-1].trigger == KeyStroke(KEY_SLASH, True)
                    and not self._word_chain[-1].extra_triggers
                ):
                    slash_down_ts = self._key_down_ts.get(KEY_SLASH)
                    cur_lay_qg = self._last_observed_layout or self.layout_mgr.get_current_layout()
                    if (
                        cur_lay_qg == "il"
                        and slash_down_ts is not None
                        and 0.0 <= (ev.timestamp - slash_down_ts) <= 0.045
                    ):
                        if self._passthrough:
                            self._forward(code, val)
                            ok_qg = self._perform_idle_typo_replace_passthrough(1, [])
                        else:
                            ok_qg, _ = self._perform_typo_replace_passive(
                                1, [], None, pending_batch=pending_batch
                            )
                        self._flight_recorder.record_decision(
                            "typo_fix",
                            "il",
                            "il",
                            "?<",
                            "?",
                            "typo:insert(il-question-graze-lt)",
                            word_keys=[ks],
                            extra={"ok": ok_qg, "delete_count": 1},
                        )
                        if ok_qg:
                            self._record_correction_count()
                            self._recent_switches.appendleft(
                                {
                                    "time": time.strftime("%H:%M:%S"),
                                    "from": "il",
                                    "to": "il",
                                    "from_text": "?<",
                                    "to_text": "?",
                                    "reason": "typo:insert(il-question-graze-lt)",
                                }
                            )
                        return
                if (
                    val == 1
                    and self._passthrough
                    and self.enabled
                    and self.config.mid_word_switch
                    and not self._word_mid_switched
                    and len(self._word_buf) >= 2
                    and not shift
                    and self._try_mid_word_switch(ks)
                ):
                    return
                self._forward(code, val)
                if not self._word_buf:
                    self._word_first_key_ts = time.monotonic()
                    self._word_key_down_ts.clear()
                    self._word_key_up_ts.clear()
                    self._word_mash_pairs.clear()
                    self._word_lead_echo_arm = None
                    self._word_lead_echo_bounced = False
                    self._word_swap_echo_held = False
                    if (
                        val == 1
                        and not shift
                        and KEY_SPACE in self._held_keys
                        and self._word_chain
                    ):
                        prev_w = self._word_chain[-1]
                        space_down_ts = self._key_down_ts.get(KEY_SPACE)
                        if (
                            prev_w.trigger is not None
                            and prev_w.trigger.code == KEY_SPACE
                            and not prev_w.trigger.shift
                            and not prev_w.extra_triggers
                            and prev_w.keys
                            and prev_w.keys[-1] == ks
                            and space_down_ts is not None
                            and 0.0 <= (ev.timestamp - space_down_ts) <= 0.25
                        ):
                            self._word_lead_echo_arm = (code, ev.timestamp)
                            if prev_w.swap_final_char:
                                self._word_swap_echo_held = True
                elif (
                    val == 1
                    and is_same_key_chatter
                    and len(self._word_buf) >= 2
                    and self._word_buf[-1] == ks
                    and self._word_buf[-2] == ks
                ):
                    idx = len(self._word_buf)
                    self._word_mash_pairs.append((idx - 1, idx))
                elif (
                    val == 1
                    and self._word_buf[-1].code != code
                    and self._word_buf[-1].code in self._held_keys
                ):
                    prev_down = self._key_down_ts.get(self._word_buf[-1].code)
                    if prev_down is not None and 0.0 <= (ev.timestamp - prev_down) <= 0.030:
                        idx = len(self._word_buf)
                        self._word_mash_pairs.append((idx - 1, idx))
                self._word_buf.append(ks)
                self._word_key_down_ts.append(ev.timestamp)
                self._word_key_up_ts.append(None)
                self._word_idle_corrected = False
            else:
                self._forward(code, val)
                if not self._buf_poisoned:
                    self._buf_poisoned = True
            return

        # Any other key (F1-F12, media, volume, brightness, CapsLock, etc.): pass straight through
        self._forward(code, val)

    def process_events(self, events: List[RawKeyEvent]) -> None:
        pending = deque(events)
        while pending:
            ev = pending.popleft()
            self._handle_event(ev, pending_batch=pending)

    def _handle_ipc(self) -> None:
        if self._ipc_sock is None:
            return
        try:
            conn, _ = self._ipc_sock.accept()
        except OSError:
            return
        with conn:
            conn.settimeout(1.0)
            try:
                raw = conn.recv(4096).decode("utf-8", errors="replace").strip()
            except OSError:
                return
            parts = raw.split(None, 1)
            cmd = parts[0] if parts else "status"
            arg = parts[1].strip() if len(parts) > 1 else ""
            resp = self._dispatch_ipc(cmd, arg)
            try:
                conn.sendall((json.dumps(resp) + "\n").encode("utf-8"))
            except OSError:
                pass

    def _dispatch_ipc(self, cmd: str, arg: str = "") -> dict:
        captured_report: Optional[dict] = None
        if cmd == "toggle":
            self.set_enabled(not self.enabled, source="ipc")
        elif cmd == "pause":
            self.set_enabled(False, source="ipc")
        elif cmd == "resume":
            self.set_enabled(True, source="ipc")
        elif cmd == "typos":
            if arg in ("on", "1", "true"):
                self.set_minor_typo_correction(True)
            elif arg in ("off", "0", "false"):
                self.set_minor_typo_correction(False)
        elif cmd == "hotkey" and arg:
            self.set_toggle_hotkey(arg)
        elif cmd == "report_hotkey" and arg:
            self.set_report_hotkey(arg)
        elif cmd == "reporting":
            if arg in ("on", "1", "true"):
                self.set_reporting_enabled(True)
            elif arg in ("off", "0", "false"):
                self.set_reporting_enabled(False)
        elif cmd == "auto_report":
            if arg in ("on", "1", "true"):
                self.set_auto_report_on_edit(True)
            elif arg in ("off", "0", "false"):
                self.set_auto_report_on_edit(False)
        elif cmd == "report_toast":
            if arg in ("on", "1", "true"):
                self.set_report_toast(True)
            elif arg in ("off", "0", "false"):
                self.set_report_toast(False)
        elif cmd == "auto_toast":
            if arg in ("on", "1", "true"):
                self.set_auto_report_toast(True)
            elif arg in ("off", "0", "false"):
                self.set_auto_report_toast(False)
        elif cmd == "report":
            captured_report = self.capture_issue_report(source="ipc", note=arg)
        elif cmd == "quit":
            self.request_quit()
        elif cmd == "reload":
            self.config = Config.load()
            self.enabled = self.config.enabled
            self.detector.min_word_length = max(2, self.config.min_word_length)
            self.detector.reload_user_lists()
            self._refresh_tray()
            log.info("Reloaded config and word lists")

        resp = {
            "running": self.running,
            "enabled": self.enabled,
            "minor_typo_correction": self.config.minor_typo_correction,
            "toggle_hotkey": self.config.toggle_hotkey,
            "report_hotkey": self.config.report_hotkey,
            "auto_report_on_edit": self.config.auto_report_on_edit,
            "report_toast": self.config.report_toast,
            "auto_report_toast": self.config.auto_report_toast,
            "reporting_enabled": self.config.reporting_enabled,
            "pid": os.getpid(),
            "uptime_s": int(time.time() - self._started_at),
            "current_layout": self.layout_mgr.get_current_layout(),
            "gnome_sources": self.layout_mgr.get_sources(),
            "switch_method": self.layout_mgr.preferred_switch_method(),
            "mode": "passthrough" if self._passthrough else "passive",
            "model": self.detector.model_info,
            "keyboards": [d.name for d in self.monitor.keyboards],
            "pointers": [d.name for d in self.monitor.pointers],
            "permission_errors": len(self.monitor.permission_errors),
            "switch_count": self._switch_count,
            "recent_switches": list(self._recent_switches),
        }
        if captured_report is not None:
            resp["report"] = {
                "id": captured_report["id"],
                "summary": captured_report["summary"],
                "note": captured_report["note"],
            }
        return resp

    def _start_tray(self) -> None:
        if not self._owns_vkbd or not self.config.tray_enabled:
            return
        from .autostart import is_autostart_enabled, is_autostart_supported, set_autostart

        ctrl = TrayController(
            get_state=lambda: {
                "enabled": self.enabled,
                "minor_typo_correction": self.config.minor_typo_correction,
                "toggle_hotkey": self.config.toggle_hotkey,
                "report_hotkey": self.config.report_hotkey,
                "auto_report_on_edit": self.config.auto_report_on_edit,
                "layout": self.layout_mgr.get_current_layout(),
                "switch_count": self._switch_count,
                "autostart_supported": is_autostart_supported(),
                "autostart_enabled": is_autostart_enabled(),
            },
            set_enabled=lambda v: self.set_enabled(v, source="tray"),
            set_minor_typo_correction=self.set_minor_typo_correction,
            set_toggle_hotkey=self.set_toggle_hotkey,
            request_quit=self.request_quit,
            set_autostart=lambda v: set_autostart(v),
            set_report_hotkey=self.set_report_hotkey,
            set_auto_report_on_edit=self.set_auto_report_on_edit,
        )
        tray = create_tray(ctrl)
        if tray.start():
            self._tray = tray
            log.info("Taskbar tray icon active")

    def run(self) -> None:
        if (
            self._passthrough
            and self._owns_vkbd
            and callable(getattr(self.monitor, "is_virtual_keyboard_grabbed", None))
            and self.monitor.is_virtual_keyboard_grabbed()
        ):
            self._cleanup()
            raise RuntimeError(
                "Another keyboard remapper (such as keyd/xremap/interception) exclusively "
                "grabbed 'retype-virtual-keyboard'. Exclude 'retype-virtual-keyboard' "
                "in your remapper config to avoid an input loop."
            )
        self.monitor.scan(force=True)
        if not self.monitor.keyboards:
            if self.monitor.permission_errors:
                self._cleanup()
                raise PermissionError(
                    "Input permission denied: "
                    + "; ".join(self.monitor.permission_errors[:3])
                )
            log.warning("No physical keyboards found yet; will keep watching for hotplug.")

        self._setup_ipc()
        self.running = True
        self._start_tray()

        def _stop(signum, _frame):
            log.info("Received signal %d, shutting down...", signum)
            self.running = False

        signal.signal(signal.SIGINT, _stop)
        signal.signal(signal.SIGTERM, _stop)

        sources = self.layout_mgr.get_sources()
        log.info(
            "retype started | mode=%s | layout=%s | sources=%s | switch=%s | model=%s | keyboards=%s",
            "passthrough" if self._passthrough else "passive",
            self.layout_mgr.get_current_layout(),
            sources,
            self.layout_mgr.preferred_switch_method(),
            self.detector.model_info,
            [d.name for d in self.monitor.keyboards],
        )
        matching_sources = [s for s in sources if s in self.config.layouts]
        if len(matching_sources) == 0:
            log.warning(
                "No supported keyboard layouts detected (sources=%s). Add English (and optionally Hebrew) in your OS Keyboard settings.",
                sources,
            )
        elif len(matching_sources) == 1:
            if self.config.minor_typo_correction:
                log.info(
                    "Single-layout mode (%s): local typo correction active. Add another supported layout (e.g. Hebrew) anytime to also enable automatic layout switching.",
                    matching_sources[0],
                )
            else:
                log.warning(
                    "Only 1 supported layout detected (%s) and typo correction is disabled. Add another supported layout (e.g. Hebrew) or enable minor_typo_correction.",
                    matching_sources[0],
                )
        if os.uname().sysname == "Darwin" if hasattr(os, "uname") else False:
            log.info(
                "Keep this Terminal window open (or minimized) while using retype. Press Ctrl+C to stop."
            )

        is_mac = os.uname().sysname == "Darwin" if hasattr(os, "uname") else False
        poll_timeout = 0.05 if is_mac else 0.25
        try:
            while self.running:
                extra = [self._ipc_sock.fileno()] if self._ipc_sock else []
                wait_timeout = poll_timeout
                idle_ms = self.config.idle_correction_ms
                if (
                    idle_ms > 0
                    and self._passthrough
                    and self.enabled
                    and not self._buf_poisoned
                    and not self._word_idle_corrected
                    and len(self._word_buf) >= 2
                    and not self._held_keys
                    and not self._held_mods
                    and not self._held_shift
                    and self._last_key_time > 0.0
                ):
                    remaining_s = (idle_ms / 1000.0) - (time.monotonic() - self._last_key_time)
                    if remaining_s <= 0.0:
                        self._try_idle_correction()
                    else:
                        wait_timeout = min(poll_timeout, max(0.02, remaining_s))
                events, ready_extra = self.monitor.poll(extra_fds=extra, timeout=wait_timeout)
                if events:
                    self.process_events(events)
                elif (
                    idle_ms > 0
                    and self._passthrough
                    and not self._word_idle_corrected
                    and len(self._word_buf) >= 2
                ):
                    self._try_idle_correction()
                if ready_extra:
                    self._handle_ipc()
                if self._tray is not None:
                    self._tray.pump()
        finally:
            self._cleanup()
            log.info("retype stopped.")
