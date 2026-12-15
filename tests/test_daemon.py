"""End-to-end deterministic simulation tests for RetypeDaemon.

Simulates a real focused text editor, GNOME layout state, physical keyboard events
(including fast rollover, intra-batch events, EVIOCGRAB buffering, Backspace editing,
mouse clicks, shortcuts, CapsLock, and double-tap Right Shift), and verifies the exact
final text on screen."""

from __future__ import annotations

import time
import unittest
from collections import deque
from typing import Callable, Deque, List, Optional, Set
from unittest.mock import patch

from retype.config import Config
from retype.daemon import RetypeDaemon
from retype.detector import LanguageDetector
from retype.input_io import RawKeyEvent
from retype.keycodes import (
    BTN_LEFT,
    KEY_0,
    KEY_1,
    KEY_4,
    KEY_A,
    KEY_APOSTROPHE,
    KEY_BACKSPACE,
    KEY_C,
    KEY_ENTER,
    KEY_L,
    KEY_LEFT,
    KEY_LEFTALT,
    KEY_LEFTCTRL,
    KEY_LEFTMETA,
    KEY_LEFTSHIFT,
    KEY_PAUSE,
    KEY_RIGHTALT,
    KEY_RIGHTCTRL,
    KEY_RIGHTSHIFT,
    KEY_SCROLLLOCK,
    KEY_SLASH,
    KEY_SPACE,
    KEY_X,
    KEY_Z,
    LAYOUTS,
    NON_SHIFT_MODIFIERS,
    KeyStroke,
    render_keystrokes,
    string_to_keystrokes,
)


class SimulatedDesktop:
    """Simulates focused editor text buffer + GNOME layout + evdev grab + uinput replay."""

    def __init__(self, initial_layout: str = "us") -> None:
        self.layout = initial_layout
        self.sources = ["us", "il"]
        self.text = ""
        self.grabbed = False
        self.capslock = False
        self.shift_down = False
        self.ctrl_down = False
        self._queued_while_poll: Deque[RawKeyEvent] = deque()
        self._queued_during_grab: Deque[RawKeyEvent] = deque()
        self.switch_calls = 0

    def _apply_char(self, code: int, shift: bool) -> None:
        if code == KEY_SPACE:
            self.text += " "
            return
        if code == KEY_BACKSPACE:
            if self.text:
                self.text = self.text[:-1]
            return
        pair = LAYOUTS[self.layout].get(code)
        if pair is not None:
            self.text += pair[1] if shift else pair[0]

    def physical_event(self, code: int, value: int) -> RawKeyEvent:
        """Emit a physical key event; delivers to editor unless keyboard is grabbed."""
        if code in (KEY_LEFTSHIFT, KEY_RIGHTSHIFT):
            self.shift_down = value == 1
        elif code == KEY_LEFTCTRL:
            self.ctrl_down = value == 1
        elif value == 1 and not self.grabbed and not self.ctrl_down:
            self._apply_char(code, self.shift_down)
        return RawKeyEvent(
            code=code,
            value=value,
            is_pointer=(code == BTN_LEFT),
            device_name="SimKeyboard",
            timestamp=time.monotonic(),
        )

    # --- Mock EvdevMonitor interface ---
    def grab_keyboards(self) -> None:
        self.grabbed = True

    def ungrab_keyboards(self) -> None:
        self.grabbed = False

    def is_capslock_on(self) -> bool:
        return self.capslock

    def poll(self, extra_fds=None, timeout: float = 0.01):
        if self._queued_while_poll:
            evs = list(self._queued_while_poll)
            self._queued_while_poll.clear()
            return evs, []
        return [], []

    def read_nonblocking(self) -> List[RawKeyEvent]:
        if self.grabbed and self._queued_during_grab:
            ev = self._queued_during_grab.popleft()
            return [ev]
        if not self.grabbed and self._queued_while_poll:
            evs = list(self._queued_while_poll)
            self._queued_while_poll.clear()
            return evs
        return []

    def close(self) -> None:
        pass

    # --- Mock GnomeLayoutManager interface ---
    def get_sources(self) -> List[str]:
        return list(self.sources)

    def get_current_layout(self) -> str:
        return self.layout

    def preferred_switch_method(self) -> str:
        return "super_space"

    def switch_to(self, target_layout: str, send_switch_fn, pump_fn=None, timeout_ms=300, settle_ms=0) -> bool:
        if self.layout == target_layout:
            return True
        send_switch_fn("super_space")
        if pump_fn:
            pump_fn()
        return self.layout == target_layout

    # --- Mock VirtualKeyboard interface ---
    def send_backspaces(self, count: int) -> None:
        for _ in range(count):
            if self.text:
                self.text = self.text[:-1]

    def send_switch_layout(self, method: str = "super_space") -> None:
        self.switch_calls += 1
        idx = self.sources.index(self.layout)
        self.layout = self.sources[(idx + 1) % len(self.sources)]

    def replay_keystrokes(self, keys: List[KeyStroke]) -> None:
        for ks in keys:
            self._apply_char(ks.code, ks.shift)


def _tap_keystrokes(
    desktop: SimulatedDesktop,
    keys: List[KeyStroke],
    trailing_space: bool = True,
) -> List[RawKeyEvent]:
    """Generate clean physical press+release events for `keys` (+ optional Space)."""
    evs: List[RawKeyEvent] = []
    for ks in keys:
        if ks.shift:
            evs.append(desktop.physical_event(KEY_LEFTSHIFT, 1))
        evs.append(desktop.physical_event(ks.code, 1))
        evs.append(desktop.physical_event(ks.code, 0))
        if ks.shift:
            evs.append(desktop.physical_event(KEY_LEFTSHIFT, 0))
    if trailing_space:
        evs.append(desktop.physical_event(KEY_SPACE, 1))
        evs.append(desktop.physical_event(KEY_SPACE, 0))
    return evs


class TestDaemonEndToEnd(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.shared_detector = LanguageDetector(min_word_length=2)

    def _make_daemon(self, initial_layout: str = "us"):
        desktop = SimulatedDesktop(initial_layout=initial_layout)
        cfg = Config(
            enabled=True,
            layouts=["us", "il"],
            min_word_length=2,
            key_delay_ms=0.0,
            pre_delete_settle_ms=0.0,
            switch_settle_ms=0.0,
            switch_timeout_ms=100.0,
        )
        # Fresh copy of ignore set per test
        self.shared_detector.ignore_words = set()
        daemon = RetypeDaemon(
            config=cfg,
            layout_mgr=desktop,
            detector=self.shared_detector,
            monitor=desktop,
            vkbd=desktop,
        )
        return desktop, daemon

    def _type_word(
        self,
        desktop: SimulatedDesktop,
        daemon: RetypeDaemon,
        intended: str,
        intended_layout: str,
        trailing_space: bool = True,
    ) -> None:
        keys = string_to_keystrokes(intended, intended_layout)
        self.assertIsNotNone(keys)
        for ev in _tap_keystrokes(desktop, keys, trailing_space=trailing_space):
            daemon.process_events([ev])

    def test_simple_us_to_il_and_il_to_us(self) -> None:
        desktop, daemon = self._make_daemon("us")
        self._type_word(desktop, daemon, "שלום", "il")
        self.assertEqual(desktop.text, "שלום ")
        self.assertEqual(desktop.layout, "il")

        self._type_word(desktop, daemon, "hello", "us")
        self.assertEqual(desktop.text, "שלום hello ")
        self.assertEqual(desktop.layout, "us")

    def test_fast_typing_intra_batch_rollover_deletes_all(self) -> None:
        """Simulate typing 'hfuk kbxu,' ('יכול לנסות') where 'k' arrives in the SAME
        evdev read batch as Space — verifies ZERO leftover characters from 'hfuk'."""
        desktop, daemon = self._make_daemon("us")
        k1 = string_to_keystrokes("יכול", "il")
        k2 = string_to_keystrokes("לנסות", "il")

        # Type 'hfuk'
        for ev in _tap_keystrokes(desktop, k1, trailing_space=False):
            daemon.process_events([ev])

        # Space down, Space up, AND next letter 'k' (ל) down+up arrive in ONE batch!
        batch = [
            desktop.physical_event(KEY_SPACE, 1),
            desktop.physical_event(KEY_SPACE, 0),
            desktop.physical_event(k2[0].code, 1),
            desktop.physical_event(k2[0].code, 0),
        ]
        daemon.process_events(batch)
        self.assertEqual(desktop.layout, "il")
        self.assertEqual(desktop.text, "יכול ל")

        # Finish typing 'נסות ' (remaining letters of k2)
        for ev in _tap_keystrokes(desktop, k2[1:], trailing_space=True):
            daemon.process_events([ev])
        self.assertEqual(desktop.text, "יכול לנסות ")
        self.assertEqual(desktop.switch_calls, 1)

    def test_fast_typing_continuous_rollover_still_held_never_aborts(self) -> None:
        """Simulate 150 WPM rollover where finger is STILL holding down the next letter 'k'
        when Space releases — daemon must NOT abort and must delete all chars cleanly."""
        desktop, daemon = self._make_daemon("us")
        k1 = string_to_keystrokes("יכול", "il")
        k2 = string_to_keystrokes("לנסות", "il")

        for ev in _tap_keystrokes(desktop, k1, trailing_space=False):
            daemon.process_events([ev])

        # Space down -> 'k' down (rollover!) -> Space up (while 'k' is STILL held!)
        batch = [
            desktop.physical_event(KEY_SPACE, 1),
            desktop.physical_event(k2[0].code, 1),
            desktop.physical_event(KEY_SPACE, 0),
        ]
        daemon.process_events(batch)
        # Release 'k' afterwards and finish 'נסות '
        daemon.process_events([desktop.physical_event(k2[0].code, 0)])
        for ev in _tap_keystrokes(desktop, k2[1:], trailing_space=True):
            daemon.process_events([ev])

        self.assertEqual(desktop.layout, "il")
        self.assertEqual(desktop.text, "יכול לנסות ")

    def test_keys_typed_during_grab_are_replayed_in_new_layout(self) -> None:
        """Keys pressed while EVIOCGRAB is active during the ~50ms switch must be queued
        and replayed cleanly in the NEW layout right after the converted word."""
        desktop, daemon = self._make_daemon("us")
        k1 = string_to_keystrokes("שלום", "il")
        k2 = string_to_keystrokes("מה", "il")

        for ev in _tap_keystrokes(desktop, k1, trailing_space=False):
            daemon.process_events([ev])

        # Pre-queue physical events that will arrive DURING the grab (grabbed -> not on screen yet!)
        desktop._queued_during_grab.extend([
            RawKeyEvent(k2[0].code, 1, False, "SimKeyboard", time.monotonic()),
            RawKeyEvent(k2[0].code, 0, False, "SimKeyboard", time.monotonic()),
            RawKeyEvent(k2[1].code, 1, False, "SimKeyboard", time.monotonic()),
            RawKeyEvent(k2[1].code, 0, False, "SimKeyboard", time.monotonic()),
        ])

        daemon.process_events([
            desktop.physical_event(KEY_SPACE, 1),
            desktop.physical_event(KEY_SPACE, 0),
        ])
        self.assertEqual(desktop.layout, "il")
        self.assertEqual(desktop.text, "שלום מה")

        # Typing Space after 'מה' should keep it in Hebrew without switching back!
        daemon.process_events([
            desktop.physical_event(KEY_SPACE, 1),
            desktop.physical_event(KEY_SPACE, 0),
        ])
        self.assertEqual(desktop.text, "שלום מה ")
        self.assertEqual(desktop.layout, "il")

    def test_mid_sentence_bilingual_code_switching(self) -> None:
        """Typing a bilingual sentence without ever manually switching layout:
        'אני עובד על github עכשיו ' and 'I love שלום today '."""
        desktop, daemon = self._make_daemon("il")
        self._type_word(desktop, daemon, "אני", "il")
        self._type_word(desktop, daemon, "עובד", "il")
        self._type_word(desktop, daemon, "על", "il")
        self._type_word(desktop, daemon, "github", "us")
        self._type_word(desktop, daemon, "עכשיו", "il")
        self.assertEqual(desktop.text, "אני עובד על github עכשיו ")
        self.assertEqual(desktop.layout, "il")
        self.assertEqual(desktop.switch_calls, 2)

        desktop2, daemon2 = self._make_daemon("us")
        self._type_word(desktop2, daemon2, "I", "us")
        self._type_word(desktop2, daemon2, "love", "us")
        self._type_word(desktop2, daemon2, "שלום", "il")
        self._type_word(desktop2, daemon2, "today", "us")
        self.assertEqual(desktop2.text, "I love שלום today ")
        self.assertEqual(desktop2.layout, "us")
        self.assertEqual(desktop2.switch_calls, 2)

    def test_ambiguous_first_word_back_correction(self) -> None:
        """When an ambiguous first word ('fi'/'do'/'re'/'עם') is followed by a clear word
        in the other language, BOTH words are converted cleanly."""
        cases = [
            ("us", [("כן", "il"), ("בסדר", "il")], "כן בסדר ", "il"),
            ("us", [("גם", "il"), ("שלום", "il")], "גם שלום ", "il"),
            ("us", [("רק", "il"), ("רגע", "il")], "רק רגע ", "il"),
            ("il", [("go", "us"), ("home", "us")], "go home ", "us"),
            ("il", [("i", "us"), ("think", "us")], "i think ", "us"),
            ("il", [("a", "us"), ("good", "us")], "a good ", "us"),
            ("il", [("so", "us"), ("i", "us"), ("think", "us")], "so i think ", "us"),
            ("il", [("do", "us"), ("i", "us"), ("looks", "us")], "do i looks ", "us"),
        ]
        for start_layout, words, expected_text, expected_layout in cases:
            desktop, daemon = self._make_daemon(start_layout)
            for w, w_lay in words:
                self._type_word(desktop, daemon, w, w_lay)
            self.assertEqual(desktop.text, expected_text, f"Failed for {words}")
            self.assertEqual(desktop.layout, expected_layout)

    def test_mid_sentence_bilingual_with_ambiguous_transition(self) -> None:
        """'אני עובד על ' + 'go home ' or 'i think ' (without switching): back-corrects
        the English prefix while preserving 'על' in Hebrew!"""
        desktop, daemon = self._make_daemon("il")
        self._type_word(desktop, daemon, "אני", "il")
        self._type_word(desktop, daemon, "עובד", "il")
        self._type_word(desktop, daemon, "על", "il")
        self._type_word(desktop, daemon, "go", "us")
        self._type_word(desktop, daemon, "home", "us")
        self.assertEqual(desktop.text, "אני עובד על go home ")
        self.assertEqual(desktop.layout, "us")

        desktop2, daemon2 = self._make_daemon("il")
        self._type_word(desktop2, daemon2, "אני", "il")
        self._type_word(desktop2, daemon2, "עובד", "il")
        self._type_word(desktop2, daemon2, "על", "il")
        self._type_word(desktop2, daemon2, "i", "us")
        self._type_word(desktop2, daemon2, "think", "us")
        self.assertEqual(desktop2.text, "אני עובד על i think ")
        self.assertEqual(desktop2.layout, "us")

    def test_mid_word_and_bilingual_switch_preserves_preceding_real_hebrew_word(self) -> None:
        """Mid-sentence bilingual code-switching (e.g. Hebrew clause ending with real Hebrew
        word 'עם'/'גם'/'אם'/'רק'/'מקבל' followed by an English word typed without switching
        layouts) must switch ONLY the new English word and NEVER rewrite the preceding real
        Hebrew word into 'go'/'do'/'to'/'re'/'neck' during mid-word or word-end switch,
        while preserving sentence-start back-correction ('go home') and genuine mid-sentence
        English bigrams ('אני עובד על go home')."""
        for he_prefix, en_word, expected_text in [
            (["אני", "עובד", "עם"], "openstack", "אני עובד עם openstack "),
            (["אנחנו", "רצים", "עם"], "docker", "אנחנו רצים עם docker "),
            (["אני", "עובד", "עם"], "github", "אני עובד עם github "),
            (["אני", "רוצה", "גם"], "python", "אני רוצה גם python "),
            (["תבדוק", "אם"], "docker", "תבדוק אם docker "),
            (["זה", "עובד", "רק"], "typescript", "זה עובד רק typescript "),
            (["אני", "מקבל"], "timeout", "אני מקבל timeout "),
        ]:
            with self.subTest(prefix=he_prefix, en_word=en_word):
                desktop, daemon = self._make_daemon("il")
                for hw in he_prefix:
                    self._type_word(desktop, daemon, hw, "il")
                self._type_word(desktop, daemon, en_word, "us")
                self.assertEqual(desktop.text, expected_text)
                self.assertEqual(desktop.layout, "us")

        # Direct detector boundary guard unit checks
        _, daemon_chk = self._make_daemon("il")
        ks_im = string_to_keystrokes("עם", "il")
        self.assertIsNotNone(daemon_chk.detector.back_correct_keys(ks_im, "il", "us", context_words=0))
        self.assertIsNone(
            daemon_chk.detector.back_correct_keys(ks_im, "il", "us", context_words=2, next_word=None)
        )
        self.assertIsNone(
            daemon_chk.detector.back_correct_keys(ks_im, "il", "us", context_words=2, next_word="github")
        )
        self.assertIsNotNone(
            daemon_chk.detector.back_correct_keys(ks_im, "il", "us", context_words=2, next_word="home")
        )

    def test_backspace_editing_and_poisoned_buffer(self) -> None:
        desktop, daemon = self._make_daemon("us")
        # Type 'akuu' + Backspace + 'o ' -> 'שלום '
        keys = string_to_keystrokes("akuu", "us")
        for ev in _tap_keystrokes(desktop, keys, trailing_space=False):
            daemon.process_events([ev])
        daemon.process_events([
            desktop.physical_event(KEY_BACKSPACE, 1),
            desktop.physical_event(KEY_BACKSPACE, 0),
        ])
        for ev in _tap_keystrokes(desktop, string_to_keystrokes("o", "us"), trailing_space=True):
            daemon.process_events([ev])
        self.assertEqual(desktop.text, "שלום ")

        # Backspace past start of empty word (single quick BS into unknown text) stays poisoned
        desktop2, daemon2 = self._make_daemon("us")
        desktop2.text = "keep "
        daemon2.process_events([
            desktop2.physical_event(KEY_BACKSPACE, 1),
            desktop2.physical_event(KEY_BACKSPACE, 0),
        ])
        for ev in _tap_keystrokes(desktop2, string_to_keystrokes("akuo", "us"), trailing_space=True):
            daemon2.process_events([ev])
        self.assertEqual(desktop2.text, "keepakuo ")
        self.assertEqual(desktop2.layout, "us")

        # Deleting a just-switched word via Backspace ('שזה ') and then typing 'if i type '
        # must cleanly switch 'if' (first word!) with zero leftover 'ןכ'
        desktop3, daemon3 = self._make_daemon("us")
        self._type_word(desktop3, daemon3, "שזה", "il")
        self.assertEqual(desktop3.text, "שזה ")
        self.assertEqual(desktop3.layout, "il")
        for _ in range(4):  # Delete ' ', 'ה', 'ז', 'ש'
            daemon3.process_events([
                desktop3.physical_event(KEY_BACKSPACE, 1),
                desktop3.physical_event(KEY_BACKSPACE, 0),
            ])
        self.assertEqual(desktop3.text, "")
        for w in ["if", "i", "type"]:
            self._type_word(desktop3, daemon3, w, "us")
        self.assertEqual(desktop3.text, "if i type ")
        self.assertEqual(desktop3.layout, "us")

        # Clearing an existing unknown field by pressing Backspace 5 times then typing 'if i type '
        desktop4, daemon4 = self._make_daemon("il")
        desktop4.text = "hello"
        for _ in range(5):
            daemon4.process_events([
                desktop4.physical_event(KEY_BACKSPACE, 1),
                desktop4.physical_event(KEY_BACKSPACE, 0),
            ])
        self.assertEqual(desktop4.text, "")
        for w in ["if", "i", "type"]:
            self._type_word(desktop4, daemon4, w, "us")
        self.assertEqual(desktop4.text, "if i type ")
        self.assertEqual(desktop4.layout, "us")

        # Overshooting Backspace by 1 after erasing a just-typed 2+ char word ('gu' + 3 BS,
        # then 'gus ' + 'nz' + BS + 'avu ') must NOT poison 'gus' — it must back-correct to 'עוד משהו '
        desktop5, daemon5 = self._make_daemon("us")
        evs5 = _tap_keystrokes(desktop5, string_to_keystrokes("gu", "us"), trailing_space=False)
        for _ in range(3):
            evs5 += [desktop5.physical_event(KEY_BACKSPACE, 1), desktop5.physical_event(KEY_BACKSPACE, 0)]
        evs5 += _tap_keystrokes(desktop5, string_to_keystrokes("gus", "us"), trailing_space=True)
        evs5 += _tap_keystrokes(desktop5, string_to_keystrokes("nz", "us"), trailing_space=False)
        evs5 += [desktop5.physical_event(KEY_BACKSPACE, 1), desktop5.physical_event(KEY_BACKSPACE, 0)]
        evs5 += _tap_keystrokes(desktop5, string_to_keystrokes("avu", "us"), trailing_space=True)
        daemon5.process_events(evs5)
        self.assertEqual(desktop5.text, "עוד משהו ")
        self.assertEqual(desktop5.layout, "il")

        # Safety: typing only 1 char after unknown text and pressing 2 BS (deleting into unknown text)
        # MUST still stay poisoned
        desktop6, daemon6 = self._make_daemon("us")
        desktop6.text = "hello"
        evs6 = _tap_keystrokes(desktop6, string_to_keystrokes("a", "us"), trailing_space=False)
        for _ in range(2):
            evs6 += [desktop6.physical_event(KEY_BACKSPACE, 1), desktop6.physical_event(KEY_BACKSPACE, 0)]
        evs6 += _tap_keystrokes(desktop6, string_to_keystrokes("akuo", "us"), trailing_space=True)
        daemon6.process_events(evs6)
        self.assertEqual(desktop6.text, "hellakuo ")
        self.assertEqual(desktop6.layout, "us")

    def test_punctuation_triggers_exclamation_and_question(self) -> None:
        desktop, daemon = self._make_daemon("us")
        for ev in _tap_keystrokes(desktop, string_to_keystrokes("שלום", "il"), trailing_space=False):
            daemon.process_events([ev])
        # Shift + 1 ('!')
        daemon.process_events([
            desktop.physical_event(KEY_LEFTSHIFT, 1),
            desktop.physical_event(KEY_1, 1),
            desktop.physical_event(KEY_1, 0),
            desktop.physical_event(KEY_LEFTSHIFT, 0),
        ])
        self.assertEqual(desktop.text, "שלום!")
        self.assertEqual(desktop.layout, "il")

    def test_capslock_mouse_and_shortcuts_safety(self) -> None:
        # CapsLock skips auto-switch
        desktop, daemon = self._make_daemon("us")
        desktop.capslock = True
        self._type_word(desktop, daemon, "שלום", "il")
        self.assertEqual(desktop.layout, "us")
        self.assertEqual(desktop.text, "akuo ")

        # Mouse click prevents back-correcting an earlier word from a different position
        desktop2, daemon2 = self._make_daemon("us")
        self._type_word(desktop2, daemon2, "כן", "il")  # stays 'fi '
        daemon2.process_events([desktop2.physical_event(BTN_LEFT, 1), desktop2.physical_event(BTN_LEFT, 0)])
        self._type_word(desktop2, daemon2, "בסדר", "il")
        # 'fi ' was before the mouse click, so ONLY 'בסדר ' gets switched!
        self.assertEqual(desktop2.text, "fi בסדר ")

        # Ctrl+C clears buffer
        desktop3, daemon3 = self._make_daemon("us")
        for ev in _tap_keystrokes(desktop3, string_to_keystrokes("ak", "us"), trailing_space=False):
            daemon3.process_events([ev])
        daemon3.process_events([
            desktop3.physical_event(KEY_LEFTCTRL, 1),
            desktop3.physical_event(KEY_C, 1),
            desktop3.physical_event(KEY_C, 0),
            desktop3.physical_event(KEY_LEFTCTRL, 0),
        ])
        self.assertEqual(daemon3._word_buf, [])

    def test_mid_sentence_acronyms_do_not_false_trigger(self) -> None:
        """Acronyms and abbreviations inside an English sentence ('make me a csv',
        'set the env', 'install the sdk', 'I think tbh it works') must stay English."""
        sentences = [
            "make me a csv",
            "set the env",
            "install the sdk",
            "I think tbh it works",
        ]
        for sent in sentences:
            desktop, daemon = self._make_daemon("us")
            for w in sent.split():
                self._type_word(desktop, daemon, w, "us")
            self.assertEqual(desktop.text, sent + " ", f"False switch in {sent!r}")
            self.assertEqual(desktop.layout, "us")
            self.assertEqual(desktop.switch_calls, 0)

    def test_double_tap_right_shift_toggles_enabled(self) -> None:
        desktop, daemon = self._make_daemon("us")
        self.assertTrue(daemon.enabled)

        # Double-tap Right Shift -> pauses autoswitch
        for _ in range(2):
            daemon.process_events([
                desktop.physical_event(KEY_RIGHTSHIFT, 1),
                desktop.physical_event(KEY_RIGHTSHIFT, 0),
            ])
        self.assertFalse(daemon.enabled)

        # While paused, mistyped words are NOT switched
        self._type_word(desktop, daemon, "שלום", "il")
        self.assertEqual(desktop.text, "akuo ")
        self.assertEqual(desktop.layout, "us")

        # Double-tap Right Shift again -> resumes autoswitch
        for _ in range(2):
            daemon.process_events([
                desktop.physical_event(KEY_RIGHTSHIFT, 1),
                desktop.physical_event(KEY_RIGHTSHIFT, 0),
            ])
        self.assertTrue(daemon.enabled)

        # Now auto-switching works again
        self._type_word(desktop, daemon, "שלום", "il")
        self.assertEqual(desktop.text, "akuo שלום ")
        self.assertEqual(desktop.layout, "il")

    def test_accidental_double_space_passive_and_safety(self) -> None:
        """Passive mode (macOS/Windows) collapses accidental double spaces between words
        (including intra-batch rollover and back-correction), while preserving indentation
        and PEP8 inline comments."""
        desktop, daemon = self._make_daemon("us")
        # Type 'hello  world ' with intra-batch rollover across Space #2 -> 'wo'
        for ev in _tap_keystrokes(desktop, string_to_keystrokes("hello", "us"), trailing_space=True):
            daemon.process_events([ev])
        w_keys = string_to_keystrokes("world", "us")
        batch = [
            desktop.physical_event(KEY_SPACE, 1),
            desktop.physical_event(KEY_SPACE, 0),
            desktop.physical_event(w_keys[0].code, 1),
            desktop.physical_event(w_keys[0].code, 0),
            desktop.physical_event(w_keys[1].code, 1),
            desktop.physical_event(w_keys[1].code, 0),
        ]
        daemon.process_events(batch)
        for ev in _tap_keystrokes(desktop, w_keys[2:], trailing_space=True):
            daemon.process_events([ev])
        self.assertEqual(desktop.text, "hello world ")
        self.assertEqual(desktop.layout, "us")

        # Back-correction preserved across accidental double space ('fi  kdnrh ' -> 'כן לגמרי ')
        desktop2, daemon2 = self._make_daemon("us")
        self._type_word(desktop2, daemon2, "כן", "il", trailing_space=True)
        daemon2.process_events([
            desktop2.physical_event(KEY_SPACE, 1),
            desktop2.physical_event(KEY_SPACE, 0),
        ])
        self._type_word(desktop2, daemon2, "לגמרי", "il", trailing_space=True)
        self.assertEqual(desktop2.text, "כן לגמרי ")
        self.assertEqual(desktop2.layout, "il")

        # Leading indentation and PEP8 'x = 1  # comment ' stay untouched
        desktop3, daemon3 = self._make_daemon("us")
        for _ in range(4):
            daemon3.process_events([
                desktop3.physical_event(KEY_SPACE, 1),
                desktop3.physical_event(KEY_SPACE, 0),
            ])
        for tok in ["x", "=", "1"]:
            self._type_word(desktop3, daemon3, tok, "us", trailing_space=True)
        daemon3.process_events([
            desktop3.physical_event(KEY_SPACE, 1),
            desktop3.physical_event(KEY_SPACE, 0),
        ])
        self._type_word(desktop3, daemon3, "#note", "us", trailing_space=True)
        self.assertEqual(desktop3.text, "    x = 1  #note ")

    def test_keys_typed_during_typo_fix_grab_are_retyped_in_order(self) -> None:
        """Legacy EVIOCGRAB passive monitor: keys queued while grabbed during a typo fix
        must be retyped in order after the fix, not dropped."""
        desktop, daemon = self._make_daemon("us")
        for ev in (
            _tap_keystrokes(desktop, string_to_keystrokes("ok", "us"), trailing_space=True)
            + _tap_keystrokes(desktop, string_to_keystrokes("helllo", "us"), trailing_space=False)
        ):
            daemon.process_events([ev])
        w, o = string_to_keystrokes("wo", "us")
        desktop._queued_during_grab.extend([
            RawKeyEvent(w.code, 1, False, "SimKeyboard", time.monotonic()),
            RawKeyEvent(w.code, 0, False, "SimKeyboard", time.monotonic()),
            RawKeyEvent(o.code, 1, False, "SimKeyboard", time.monotonic()),
            RawKeyEvent(o.code, 0, False, "SimKeyboard", time.monotonic()),
        ])
        daemon.process_events([
            desktop.physical_event(KEY_SPACE, 1),
            desktop.physical_event(KEY_SPACE, 0),
        ])
        self.assertEqual(desktop.text, "ok hello wo")

    def test_mac_event_tap_fast_typing_held_key_and_typo_retypes_cleanly(self) -> None:
        """Passive event-tap grab (macOS):
        1) Fast typing 'how are you' on Hebrew layout with 'a' still physically held when Space
           releases grabs immediately, swallows 're you', and retypes them in order -> 'how are you'.
        2) Key pressed during grab and released AFTER ungrab: typed once, no orphan OS key-up,
           and daemon._held_keys clears on release.
        3) Typo fix ('ok helllo' -> 'ok hello ') holds and retypes 'Wo' with Shift preserved and
           exact backspace count (never eating the preceding space).
        4) Exact pre-grab / during-grab / post-ungrab boundary partitioning: zero lost or doubled chars.
        5) Pre-grab mouse click aborts the correction cleanly without deleting text in the new window."""
        from retype.input_io import EventGrabGate

        class SimulatedEventTapDesktop(SimulatedDesktop):
            """Simulates macOS CGEventTap backed by the real EventGrabGate."""

            supports_grab = True
            can_grab_while_keys_held = True

            def __init__(self, initial_layout: str = "us") -> None:
                super().__init__(initial_layout)
                self.gate = EventGrabGate(failsafe_s=1.0)
                self._delivered: Deque[RawKeyEvent] = deque()
                self.os_held_keys: Set[int] = set()
                self.orphan_os_keyups: List[int] = []
                self.on_before_grab: Optional[Callable[[], None]] = None
                self.on_during_grab: Optional[Callable[[], None]] = None
                self.on_after_ungrab: Optional[Callable[[], None]] = None

            def inject_hw_event(
                self,
                code: int,
                value: int,
                is_shortcut: bool = False,
                is_pointer: bool = False,
            ) -> RawKeyEvent:
                """Simulate a real hardware event arriving on the macOS CGEventTap callback."""
                now = time.monotonic()
                ev = RawKeyEvent(code, value, is_pointer, "MacMouse" if is_pointer else "MacKeyboard", now)
                if is_pointer:
                    self.gate.on_passthrough_event(ev, self._delivered.append)
                    return ev
                if code in (KEY_LEFTSHIFT, KEY_RIGHTSHIFT):
                    self.shift_down = value == 1
                    self.gate.on_modifier(ev, now, self._delivered.append)
                    return ev
                if code in NON_SHIFT_MODIFIERS:
                    if code == KEY_LEFTCTRL:
                        self.ctrl_down = value == 1
                    self.gate.on_modifier(ev, now, self._delivered.append)
                    return ev
                if value == 1:
                    swallowed = self.gate.on_key_down(code, ev, is_shortcut, now, self._delivered.append)
                    if not swallowed:
                        self.os_held_keys.add(code)
                        if not is_shortcut and not self.ctrl_down:
                            self._apply_char(code, self.shift_down)
                else:
                    swallowed = self.gate.on_key_up(code, ev, now, self._delivered.append)
                    if not swallowed:
                        if code in self.os_held_keys:
                            self.os_held_keys.discard(code)
                        else:
                            self.orphan_os_keyups.append(code)
                return ev

            def _drain_delivered(self) -> List[RawKeyEvent]:
                out = list(self._delivered)
                self._delivered.clear()
                return out

            def grab_keyboards(self) -> List[RawKeyEvent]:
                if self.on_before_grab is not None:
                    cb = self.on_before_grab
                    self.on_before_grab = None
                    cb()
                self.grabbed = True
                return self.gate.begin_grab(self._drain_delivered)

            def drain_grabbed(self) -> List[RawKeyEvent]:
                return self.gate.drain_swallowed()

            def ungrab_keyboards(self) -> List[RawKeyEvent]:
                self.grabbed = False
                swallowed = self.gate.end_grab()
                if self.on_after_ungrab is not None:
                    cb = self.on_after_ungrab
                    self.on_after_ungrab = None
                    cb()
                return swallowed

            def send_backspaces(self, count: int) -> None:
                super().send_backspaces(count)
                if self.on_during_grab is not None:
                    cb = self.on_during_grab
                    self.on_during_grab = None
                    cb()

            def read_nonblocking(self) -> List[RawKeyEvent]:
                return self._drain_delivered()

            def poll(self, extra_fds=None, timeout: float = 0.01):
                return self._drain_delivered(), []

        def make_mac_daemon(initial_layout: str):
            d = SimulatedEventTapDesktop(initial_layout)
            cfg = Config(pre_delete_settle_ms=0.0, switch_settle_ms=0.0, key_delay_ms=0.0)
            self.shared_detector.ignore_words = set()
            dm = RetypeDaemon(cfg, layout_mgr=d, detector=self.shared_detector, monitor=d, vkbd=d)
            return d, dm

        # 1) Fast typing 'how are you' on Hebrew layout with 'a' still held when Space releases
        d1, dm1 = make_mac_daemon("il")
        for ks in string_to_keystrokes("how", "us"):
            d1.inject_hw_event(ks.code, 1)
            d1.inject_hw_event(ks.code, 0)
        dm1.process_events(d1.read_nonblocking())
        k_are_you = (
            list(string_to_keystrokes("are", "us"))
            + [KeyStroke(KEY_SPACE, False)]
            + list(string_to_keystrokes("you", "us"))
        )

        def _type_rest_during_grab() -> None:
            # Release held 'a', then type 're you' while grabbed
            d1.inject_hw_event(k_are_you[0].code, 0)
            for ks in k_are_you[1:]:
                d1.inject_hw_event(ks.code, 1)
                d1.inject_hw_event(ks.code, 0)

        d1.on_during_grab = _type_rest_during_grab
        d1.inject_hw_event(KEY_SPACE, 1)
        d1.inject_hw_event(k_are_you[0].code, 1)  # 'a' pressed and STILL HELD when Space releases
        d1.inject_hw_event(KEY_SPACE, 0)
        dm1.process_events(d1.read_nonblocking())
        dm1.process_events(d1.read_nonblocking())
        self.assertEqual(d1.layout, "us")
        self.assertEqual(d1.text, "how are you")
        self.assertEqual(dm1._held_keys, set())
        self.assertEqual(d1.orphan_os_keyups, [])

        # 2) Key 'y' pressed DURING grab, still held across ungrab, released AFTER ungrab
        d2, dm2 = make_mac_daemon("il")
        for ks in string_to_keystrokes("hello", "us"):
            d2.inject_hw_event(ks.code, 1)
            d2.inject_hw_event(ks.code, 0)
        dm2.process_events(d2.read_nonblocking())
        k_y = string_to_keystrokes("y", "us")[0]
        d2.on_during_grab = lambda: d2.inject_hw_event(k_y.code, 1)
        d2.inject_hw_event(KEY_SPACE, 1)
        d2.inject_hw_event(KEY_SPACE, 0)
        dm2.process_events(d2.read_nonblocking())
        self.assertEqual(d2.layout, "us")
        self.assertEqual(d2.text, "hello y")
        self.assertIn(k_y.code, dm2._held_keys)
        # Release physical 'y' after ungrab: OS must NOT get orphan key-up, daemon clears _held_keys
        d2.inject_hw_event(k_y.code, 0)
        dm2.process_events(d2.read_nonblocking())
        self.assertEqual(d2.orphan_os_keyups, [])
        self.assertNotIn(k_y.code, dm2._held_keys)
        self.assertEqual(d2.text, "hello y")

        # 3) Typo fix ('ok helllo ') holds and retypes 'Wo' with Shift preserved & exact backspace count
        d3, dm3 = make_mac_daemon("us")
        for ks in list(string_to_keystrokes("ok", "us")) + [KeyStroke(KEY_SPACE, False)] + list(string_to_keystrokes("helllo", "us")):
            d3.inject_hw_event(ks.code, 1)
            d3.inject_hw_event(ks.code, 0)
        dm3.process_events(d3.read_nonblocking())
        k_w, k_o = string_to_keystrokes("wo", "us")

        def _type_Wo_during_typo() -> None:
            d3.inject_hw_event(KEY_LEFTSHIFT, 1)
            d3.inject_hw_event(k_w.code, 1)
            d3.inject_hw_event(k_w.code, 0)
            d3.inject_hw_event(KEY_LEFTSHIFT, 0)
            d3.inject_hw_event(k_o.code, 1)
            d3.inject_hw_event(k_o.code, 0)

        d3.on_during_grab = _type_Wo_during_typo
        d3.inject_hw_event(KEY_SPACE, 1)
        d3.inject_hw_event(KEY_SPACE, 0)
        dm3.process_events(d3.read_nonblocking())
        self.assertEqual(d3.text, "ok hello Wo")
        self.assertEqual(d3.orphan_os_keyups, [])

        # 4) Exact boundary test: 'a' arrives right BEFORE grab, 'b' DURING grab, 'd' arrives
        # WHILE 'b' is being replayed (still grabbed!), and 'c' arrives right AFTER ungrab -> 'ok hello abdc'
        d4, dm4 = make_mac_daemon("us")
        for ks in list(string_to_keystrokes("ok", "us")) + [KeyStroke(KEY_SPACE, False)] + list(string_to_keystrokes("helllo", "us")):
            d4.inject_hw_event(ks.code, 1)
            d4.inject_hw_event(ks.code, 0)
        dm4.process_events(d4.read_nonblocking())
        k_a, k_b, k_d, k_c = string_to_keystrokes("abdc", "us")
        orig_replay = d4.replay_keystrokes
        injected_d = False

        def _replay_and_inject_d(keys: List[KeyStroke]) -> None:
            nonlocal injected_d
            orig_replay(keys)
            if not injected_d and len(keys) == 1 and keys[0].code == k_b.code:
                injected_d = True
                d4.inject_hw_event(k_d.code, 1)
                d4.inject_hw_event(k_d.code, 0)

        d4.replay_keystrokes = _replay_and_inject_d  # type: ignore[method-assign]
        d4.on_before_grab = lambda: (d4.inject_hw_event(k_a.code, 1), d4.inject_hw_event(k_a.code, 0))
        d4.on_during_grab = lambda: (d4.inject_hw_event(k_b.code, 1), d4.inject_hw_event(k_b.code, 0))
        d4.on_after_ungrab = lambda: (d4.inject_hw_event(k_c.code, 1), d4.inject_hw_event(k_c.code, 0))
        d4.inject_hw_event(KEY_SPACE, 1)
        d4.inject_hw_event(KEY_SPACE, 0)
        dm4.process_events(d4.read_nonblocking())
        dm4.process_events(d4.read_nonblocking())
        self.assertEqual(d4.text, "ok hello abdc")

        # 5) Pre-grab mouse click aborts correction cleanly without deleting text
        d5, dm5 = make_mac_daemon("us")
        for ks in string_to_keystrokes("helllo", "us"):
            d5.inject_hw_event(ks.code, 1)
            d5.inject_hw_event(ks.code, 0)
        dm5.process_events(d5.read_nonblocking())
        d5.on_before_grab = lambda: d5.inject_hw_event(BTN_LEFT, 1, is_pointer=True)
        d5.inject_hw_event(KEY_SPACE, 1)
        d5.inject_hw_event(KEY_SPACE, 0)
        dm5.process_events(d5.read_nonblocking())
        self.assertEqual(d5.text, "helllo ")

    def test_non_holding_monitor_windows_never_double_types_on_switch_or_typo(self) -> None:
        """On a non-holding passive monitor (like Windows, where grab_keyboards is a no-op and
        supports_grab=False), keys typed during a layout switch or typo fix already went to the
        app and must NEVER be retyped a second time."""

        class SimulatedNonHoldingDesktop(SimulatedDesktop):
            supports_grab = False
            can_grab_while_keys_held = False

            def __init__(self, initial_layout: str = "us") -> None:
                super().__init__(initial_layout)
                self._delivered: Deque[RawKeyEvent] = deque()
                self.on_during_replay: Optional[Callable[[], None]] = None

            def grab_keyboards(self) -> None:
                # Non-holding monitor: does NOT block keys from reaching the app
                pass

            def ungrab_keyboards(self) -> None:
                pass

            def type_during_fix(self, code: int) -> None:
                # Key reaches the app immediately AND is queued in the monitor
                self._apply_char(code, False)
                now = time.monotonic()
                self._delivered.append(RawKeyEvent(code, 1, False, "Win32Keyboard", now))
                self._delivered.append(RawKeyEvent(code, 0, False, "Win32Keyboard", now))

            def replay_keystrokes(self, keys: List[KeyStroke]) -> None:
                super().replay_keystrokes(keys)
                if self.on_during_replay is not None:
                    cb = self.on_during_replay
                    self.on_during_replay = None
                    cb()

            def read_nonblocking(self) -> List[RawKeyEvent]:
                out = list(self._delivered)
                self._delivered.clear()
                return out

            def poll(self, extra_fds=None, timeout: float = 0.01):
                return self.read_nonblocking(), []

        # 1) Typo fix: 'helllo ' + user types 'wo' right after replay -> must NOT become 'hello wowo'
        d1 = SimulatedNonHoldingDesktop("us")
        cfg = Config(pre_delete_settle_ms=0.0, switch_settle_ms=0.0, key_delay_ms=0.0)
        self.shared_detector.ignore_words = set()
        dm1 = RetypeDaemon(cfg, layout_mgr=d1, detector=self.shared_detector, monitor=d1, vkbd=d1)
        for ev in _tap_keystrokes(d1, string_to_keystrokes("helllo", "us"), trailing_space=False):
            dm1.process_events([ev])
        k_w, k_o = string_to_keystrokes("wo", "us")
        d1.on_during_replay = lambda: (d1.type_during_fix(k_w.code), d1.type_during_fix(k_o.code))
        dm1.process_events([d1.physical_event(KEY_SPACE, 1), d1.physical_event(KEY_SPACE, 0)])
        self.assertEqual(d1.text, "hello wo")

        # 2) Layout switch: 'שלום ' (typed on US) + user types 'מה' right after replay -> never double-typed
        d2 = SimulatedNonHoldingDesktop("us")
        dm2 = RetypeDaemon(cfg, layout_mgr=d2, detector=self.shared_detector, monitor=d2, vkbd=d2)
        for ev in _tap_keystrokes(d2, string_to_keystrokes("שלום", "il"), trailing_space=False):
            dm2.process_events([ev])
        k_m, k_h = string_to_keystrokes("מה", "il")
        d2.on_during_replay = lambda: (d2.type_during_fix(k_m.code), d2.type_during_fix(k_h.code))
        dm2.process_events([d2.physical_event(KEY_SPACE, 1), d2.physical_event(KEY_SPACE, 0)])
        self.assertEqual(d2.layout, "il")
        self.assertEqual(d2.text, "שלום מה")


class SimulatedPassthroughDesktop:
    """Simulates Linux pass-through mode (EVIOCGRAB on physical keyboard -> all keys
    reach the focused editor strictly via VirtualKeyboard)."""

    def __init__(self, initial_layout: str = "us") -> None:
        self.layout = initial_layout
        self.sources = ["us", "il"]
        self.text = ""
        self.is_passthrough = True
        self.capslock = False
        self._uinput_held: set[int] = set()
        self.switch_calls = 0
        self.shortcuts_seen: List[tuple] = []

    def _apply_uinput_press(self, code: int) -> None:
        if code in NON_SHIFT_MODIFIERS or code in {KEY_LEFTSHIFT, KEY_RIGHTSHIFT}:
            return
        mods = self._uinput_held & NON_SHIFT_MODIFIERS
        if mods:
            pair = LAYOUTS[self.layout].get(code)
            ch = (pair[1] if (self._uinput_held & {KEY_LEFTSHIFT, KEY_RIGHTSHIFT}) else pair[0]) if pair else str(code)
            self.shortcuts_seen.append((frozenset(mods), bool(self._uinput_held & {KEY_LEFTSHIFT, KEY_RIGHTSHIFT}), ch, self.layout))
            return
        if code == KEY_SPACE:
            self.text += " "
            return
        if code == KEY_BACKSPACE:
            if self.text:
                self.text = self.text[:-1]
            return
        if code in (KEY_ENTER,):
            self.text += "\n"
            return
        pair = LAYOUTS[self.layout].get(code)
        if pair is not None:
            shift = bool(self._uinput_held & {KEY_LEFTSHIFT, KEY_RIGHTSHIFT})
            self.text += pair[1] if shift else pair[0]

    def physical_event(self, code: int, value: int) -> RawKeyEvent:
        # In pass-through mode physical events NEVER reach the editor directly!
        return RawKeyEvent(
            code=code,
            value=value,
            is_pointer=(code == BTN_LEFT),
            device_name="SimPassthroughKbd",
            timestamp=time.monotonic(),
        )

    # --- EvdevMonitor interface ---
    def is_capslock_on(self) -> bool:
        return self.capslock

    def close(self) -> None:
        pass

    # --- GnomeLayoutManager interface ---
    def get_sources(self) -> List[str]:
        return list(self.sources)

    def get_current_layout(self) -> str:
        return self.layout

    def preferred_switch_method(self) -> str:
        return "super_space"

    def switch_to(self, target_layout: str, send_switch_fn, pump_fn=None, timeout_ms=300, settle_ms=0) -> bool:
        if self.layout == target_layout:
            return True
        send_switch_fn("super_space")
        return self.layout == target_layout

    # --- VirtualKeyboard interface ---
    def press(self, code: int) -> None:
        self._uinput_held.add(code)
        self._apply_uinput_press(code)

    def release(self, code: int) -> None:
        self._uinput_held.discard(code)

    def forward_raw(self, code: int, value: int) -> None:
        if value == 1:
            self.press(code)
        elif value == 0:
            self.release(code)

    def release_all_held(self) -> List[int]:
        held = list(self._uinput_held)
        self._uinput_held.clear()
        return held

    def send_backspaces(self, count: int) -> None:
        for _ in range(count):
            if self.text:
                self.text = self.text[:-1]

    def send_switch_layout(self, method: str = "super_space") -> None:
        self.switch_calls += 1
        idx = self.sources.index(self.layout)
        self.layout = self.sources[(idx + 1) % len(self.sources)]

    def replay_keystrokes(self, keys: List[KeyStroke]) -> None:
        for ks in keys:
            if ks.shift:
                self._uinput_held.add(KEY_LEFTSHIFT)
            else:
                self._uinput_held.discard(KEY_LEFTSHIFT)
            self._apply_uinput_press(ks.code)
        self._uinput_held.discard(KEY_LEFTSHIFT)


class TestDaemonPassthrough(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.shared_detector = LanguageDetector(min_word_length=2)

    def _make_daemon(self, initial_layout: str = "us"):
        desktop = SimulatedPassthroughDesktop(initial_layout=initial_layout)
        cfg = Config(
            enabled=True,
            layouts=["us", "il"],
            min_word_length=2,
            key_delay_ms=0.0,
            pre_delete_settle_ms=0.0,
            switch_settle_ms=0.0,
            switch_timeout_ms=100.0,
        )
        self.shared_detector.ignore_words = set()
        daemon = RetypeDaemon(
            config=cfg,
            layout_mgr=desktop,
            detector=self.shared_detector,
            monitor=desktop,
            vkbd=desktop,
        )
        return desktop, daemon

    def test_enter_fixes_fi_kdnrh_before_sending(self) -> None:
        """'fi kdnrh' + Enter (chat message without trailing Space) must become 'כן לגמרי\\n'."""
        desktop, daemon = self._make_daemon("us")
        events: List[RawKeyEvent] = []
        for word, sp in [("כן", True), ("לגמרי", False)]:
            events.extend(_tap_keystrokes(desktop, string_to_keystrokes(word, "il"), trailing_space=sp))
        events.append(desktop.physical_event(KEY_ENTER, 1))
        events.append(desktop.physical_event(KEY_ENTER, 0))
        daemon.process_events(events)
        self.assertEqual(desktop.text, "כן לגמרי\n")
        self.assertEqual(desktop.layout, "il")
        self.assertEqual(desktop._uinput_held, set())

    def test_enter_fixes_single_word_messages(self) -> None:
        """Single-word chat messages ('akuo<Enter>' -> 'שלום\\n', 'יקךךם<Enter>' -> 'hello\\n')."""
        desktop, daemon = self._make_daemon("us")
        evs = _tap_keystrokes(desktop, string_to_keystrokes("שלום", "il"), trailing_space=False)
        evs += [desktop.physical_event(KEY_ENTER, 1), desktop.physical_event(KEY_ENTER, 0)]
        daemon.process_events(evs)
        self.assertEqual(desktop.text, "שלום\n")
        self.assertEqual(desktop.layout, "il")

        evs2 = _tap_keystrokes(desktop, string_to_keystrokes("hello", "us"), trailing_space=False)
        evs2 += [desktop.physical_event(KEY_ENTER, 1), desktop.physical_event(KEY_ENTER, 0)]
        daemon.process_events(evs2)
        self.assertEqual(desktop.text, "שלום\nhello\n")
        self.assertEqual(desktop.layout, "us")

    def test_extreme_200wpm_rollover_hakol_mesukan_zero_garble(self) -> None:
        """Reproduces 'vהכלו מכן' bug: typing 'הכל מסוכן ' ('vfk nxufi ') with overlapping
        fingers all arriving in ONE batch must produce exact 'הכל מסוכן ' with zero stray chars."""
        desktop, daemon = self._make_daemon("us")
        k1 = string_to_keystrokes("הכל", "il")     # v, f, k
        k2 = string_to_keystrokes("מסוכן", "il")   # n, x, u, f, i

        # Simulate chaotic 200 WPM overlapping rollover (keys pressed before previous released!)
        batch = [
            desktop.physical_event(k1[0].code, 1),  # v down
            desktop.physical_event(k1[1].code, 1),  # f down
            desktop.physical_event(k1[0].code, 0),  # v up
            desktop.physical_event(k1[2].code, 1),  # k down
            desktop.physical_event(k1[1].code, 0),  # f up
            desktop.physical_event(KEY_SPACE, 1),   # Space down (while k STILL held!)
            desktop.physical_event(k2[0].code, 1),  # n down (before Space up!)
            desktop.physical_event(k1[2].code, 0),  # k up
            desktop.physical_event(k2[1].code, 1),  # x down
            desktop.physical_event(KEY_SPACE, 0),   # Space up
            desktop.physical_event(k2[2].code, 1),  # u down
            desktop.physical_event(k2[0].code, 0),  # n up
            desktop.physical_event(k2[3].code, 1),  # f down
            desktop.physical_event(k2[1].code, 0),  # x up
            desktop.physical_event(k2[4].code, 1),  # i down
            desktop.physical_event(k2[2].code, 0),  # u up
            desktop.physical_event(KEY_SPACE, 1),   # Space down
            desktop.physical_event(k2[3].code, 0),  # f up
            desktop.physical_event(k2[4].code, 0),  # i up
            desktop.physical_event(KEY_SPACE, 0),   # Space up
        ]
        daemon.process_events(batch)
        self.assertEqual(desktop.text, "הכל מסוכן ")
        self.assertEqual(desktop.layout, "il")
        self.assertEqual(desktop.switch_calls, 1)
        self.assertEqual(desktop._uinput_held, set())

    def test_shift_enter_preserves_shift_and_fixes_word(self) -> None:
        desktop, daemon = self._make_daemon("us")
        evs = _tap_keystrokes(desktop, string_to_keystrokes("שלום", "il"), trailing_space=False)
        evs += [
            desktop.physical_event(KEY_LEFTSHIFT, 1),
            desktop.physical_event(KEY_ENTER, 1),
            desktop.physical_event(KEY_ENTER, 0),
            desktop.physical_event(KEY_LEFTSHIFT, 0),
        ]
        daemon.process_events(evs)
        self.assertEqual(desktop.text, "שלום\n")
        self.assertEqual(desktop.layout, "il")
        self.assertEqual(desktop._uinput_held, set())

    def test_ctrl_x_l_chord_in_hebrew_switches_to_us_before_shortcut(self) -> None:
        """OpenCode chord Ctrl+x then l while in Hebrew ('il') must switch to 'us' BEFORE
        Ctrl+x reaches the app, so the app sees clean Ctrl+x ('us') and then 'l' ('us')."""
        desktop, daemon = self._make_daemon("il")
        evs = [
            desktop.physical_event(KEY_LEFTCTRL, 1),
            desktop.physical_event(KEY_X, 1),
            desktop.physical_event(KEY_X, 0),
            desktop.physical_event(KEY_LEFTCTRL, 0),
            desktop.physical_event(KEY_L, 1),
            desktop.physical_event(KEY_L, 0),
        ]
        daemon.process_events(evs)
        self.assertEqual(desktop.layout, "us")
        self.assertEqual(desktop.switch_calls, 1)
        self.assertEqual(
            desktop.shortcuts_seen,
            [(frozenset({KEY_LEFTCTRL}), False, "x", "us")],
        )
        self.assertEqual(desktop.text, "l")
        self.assertEqual(desktop._uinput_held, set())

    def test_ctrl_shift_c_preserves_shift_and_switches_to_us(self) -> None:
        desktop, daemon = self._make_daemon("il")
        evs = [
            desktop.physical_event(KEY_LEFTCTRL, 1),
            desktop.physical_event(KEY_LEFTSHIFT, 1),
            desktop.physical_event(KEY_C, 1),
            desktop.physical_event(KEY_C, 0),
            desktop.physical_event(KEY_LEFTSHIFT, 0),
            desktop.physical_event(KEY_LEFTCTRL, 0),
        ]
        daemon.process_events(evs)
        self.assertEqual(desktop.layout, "us")
        self.assertEqual(
            desktop.shortcuts_seen,
            [(frozenset({KEY_LEFTCTRL}), True, "C", "us")],
        )
        self.assertEqual(desktop._uinput_held, set())

    def test_ctrl_a_in_hebrew_sends_latin_and_restores_hebrew(self) -> None:
        """Pressing Ctrl+A while editing Hebrew must deliver Ctrl+a in 'us' so apps handle it,
        then restore 'il' once Ctrl is released so immediate Hebrew editing (e.g. typing 'ני')
        stays in Hebrew instead of producing English."""
        desktop, daemon = self._make_daemon("il")
        evs = [
            desktop.physical_event(KEY_LEFTCTRL, 1),
            desktop.physical_event(KEY_A, 1),
            desktop.physical_event(KEY_A, 0),
            desktop.physical_event(KEY_LEFTCTRL, 0),
        ]
        daemon.process_events(evs)
        self.assertEqual(
            desktop.shortcuts_seen,
            [(frozenset({KEY_LEFTCTRL}), False, "a", "us")],
        )
        self.assertEqual(desktop.layout, "il")
        self.assertEqual(desktop._uinput_held, set())
        # Immediately typing 2-char Hebrew ('ני') must stay in Hebrew!
        daemon.process_events(_tap_keystrokes(desktop, string_to_keystrokes("ני", "il"), trailing_space=False))
        self.assertEqual(desktop.text, "ני")
        self.assertEqual(desktop.layout, "il")

        # Holding Ctrl for Ctrl+A followed by Ctrl+X (chord prefix) must NOT restore Hebrew
        desktop2, daemon2 = self._make_daemon("il")
        evs2 = [
            desktop2.physical_event(KEY_LEFTCTRL, 1),
            desktop2.physical_event(KEY_A, 1),
            desktop2.physical_event(KEY_A, 0),
            desktop2.physical_event(KEY_X, 1),
            desktop2.physical_event(KEY_X, 0),
            desktop2.physical_event(KEY_LEFTCTRL, 0),
        ]
        daemon2.process_events(evs2)
        self.assertEqual(desktop2.layout, "us")
        self.assertEqual(desktop2._uinput_held, set())

    def test_non_letter_and_super_and_altgr_shortcuts_do_not_switch(self) -> None:
        """Super+x, Ctrl+Left, Ctrl+Backspace, Ctrl+0, AltGr+4 must stay in Hebrew."""
        desktop, daemon = self._make_daemon("il")
        combos = [
            (KEY_LEFTMETA, KEY_X),
            (KEY_LEFTCTRL, KEY_LEFT),
            (KEY_LEFTCTRL, KEY_BACKSPACE),
            (KEY_LEFTCTRL, KEY_0),
            (KEY_RIGHTALT, KEY_4),
        ]
        for mod, key in combos:
            daemon.process_events([
                desktop.physical_event(mod, 1),
                desktop.physical_event(key, 1),
                desktop.physical_event(key, 0),
                desktop.physical_event(mod, 0),
            ])
        self.assertEqual(desktop.layout, "il")
        self.assertEqual(desktop.switch_calls, 0)
        self.assertEqual(desktop._uinput_held, set())

    def test_paused_daemon_does_not_switch_on_shortcut(self) -> None:
        desktop, daemon = self._make_daemon("il")
        daemon.enabled = False
        daemon.process_events([
            desktop.physical_event(KEY_LEFTCTRL, 1),
            desktop.physical_event(KEY_X, 1),
            desktop.physical_event(KEY_X, 0),
            desktop.physical_event(KEY_LEFTCTRL, 0),
        ])
        self.assertEqual(desktop.layout, "il")
        self.assertEqual(desktop.switch_calls, 0)

    def test_mid_word_switches_kamuvan_and_thanks_without_space(self) -> None:
        """Typing 'כמובן' ('fnuci') or 'thanks' ('אישמלד') must switch LIVE mid-word
        so the corrected word is already on screen BEFORE pressing Space or Enter."""
        desktop, daemon = self._make_daemon("us")
        evs = _tap_keystrokes(desktop, string_to_keystrokes("כמובן", "il"), trailing_space=False)
        daemon.process_events(evs)
        self.assertEqual(desktop.text, "כמובן")
        self.assertEqual(desktop.layout, "il")
        self.assertEqual(desktop.switch_calls, 1)

        # Pressing Space afterwards keeps it cleanly without double-switching
        daemon.process_events([
            desktop.physical_event(KEY_SPACE, 1),
            desktop.physical_event(KEY_SPACE, 0),
        ])
        self.assertEqual(desktop.text, "כמובן ")
        self.assertEqual(desktop.switch_calls, 1)

        # Now type 'thanks' while in Hebrew ('אישמלד') without Space!
        desktop2, daemon2 = self._make_daemon("il")
        evs2 = _tap_keystrokes(desktop2, string_to_keystrokes("thanks", "us"), trailing_space=False)
        daemon2.process_events(evs2)
        self.assertEqual(desktop2.text, "thanks")
        self.assertEqual(desktop2.layout, "us")
        self.assertEqual(desktop2.switch_calls, 1)

        # Typing 3-char 'bob' while in Hebrew ('נםנ') must switch live immediately without Space!
        desktop3, daemon3 = self._make_daemon("il")
        evs3 = _tap_keystrokes(desktop3, string_to_keystrokes("bob", "us"), trailing_space=False)
        daemon3.process_events(evs3)
        self.assertEqual(desktop3.text, "bob")
        self.assertEqual(desktop3.layout, "us")
        self.assertEqual(desktop3.switch_calls, 1)

        # Continuing to type ('by') extends cleanly without double-switching
        evs3_more = _tap_keystrokes(desktop3, string_to_keystrokes("by", "us"), trailing_space=True)
        daemon3.process_events(evs3_more)
        self.assertEqual(desktop3.text, "bobby ")
        self.assertEqual(desktop3.layout, "us")
        self.assertEqual(desktop3.switch_calls, 1)

        # Also works immediately mid-sentence right after Hebrew context
        desktop4, daemon4 = self._make_daemon("il")
        evs4 = _tap_keystrokes(desktop4, string_to_keystrokes("שלום", "il"), trailing_space=True)
        evs4 += _tap_keystrokes(desktop4, string_to_keystrokes("bob", "us"), trailing_space=False)
        daemon4.process_events(evs4)
        self.assertEqual(desktop4.text, "שלום bob")
        self.assertEqual(desktop4.layout, "us")
        self.assertEqual(desktop4.switch_calls, 1)

    def test_mid_word_switches_at_grok_even_after_hebrew(self) -> None:
        """Typing '@ערםל' (even mid-sentence after Hebrew) must switch live to '@grok'."""
        desktop, daemon = self._make_daemon("il")
        evs = _tap_keystrokes(desktop, string_to_keystrokes("היי", "il"), trailing_space=True)
        evs += _tap_keystrokes(desktop, string_to_keystrokes("@grok", "us"), trailing_space=False)
        daemon.process_events(evs)
        self.assertEqual(desktop.text, "היי @grok")
        self.assertEqual(desktop.layout, "us")
        self.assertEqual(desktop.switch_calls, 1)

    def test_mid_word_back_corrects_fi_kdnrh_before_space(self) -> None:
        """Typing 'fi kdnrh' without Space/Enter must back-correct 'fi' -> 'כן' live
        when 'kdnr' triggers mid-word, finishing as 'כן לגמרי'."""
        desktop, daemon = self._make_daemon("us")
        evs = _tap_keystrokes(desktop, string_to_keystrokes("כן", "il"), trailing_space=True)
        evs += _tap_keystrokes(desktop, string_to_keystrokes("לגמרי", "il"), trailing_space=False)
        daemon.process_events(evs)
        self.assertEqual(desktop.text, "כן לגמרי")
        self.assertEqual(desktop.layout, "il")
        self.assertEqual(desktop.switch_calls, 1)

    def test_mid_word_preserves_preceding_real_hebrew_word_before_english_word(self) -> None:
        """Typing an established Hebrew sentence ending in a real Hebrew word ('עם', 'גם', 'רק')
        followed by an English word without switching layouts must switch ONLY the English word
        mid-word and NEVER rewrite the preceding real Hebrew word into 'go'/'do'/'re'."""
        for he_words, en_word, expected in [
            (["אני", "עובד", "עם"], "openstack", "אני עובד עם openstack"),
            (["אנחנו", "רצים", "עם"], "docker", "אנחנו רצים עם docker"),
            (["אני", "רוצה", "גם"], "docker", "אני רוצה גם docker"),
            (["זה", "עובד", "רק"], "typescript", "זה עובד רק typescript"),
        ]:
            with self.subTest(he_words=he_words, en_word=en_word):
                desktop, daemon = self._make_daemon("il")
                evs = []
                for hw in he_words:
                    evs += _tap_keystrokes(desktop, string_to_keystrokes(hw, "il"), trailing_space=True)
                evs += _tap_keystrokes(desktop, string_to_keystrokes(en_word, "us"), trailing_space=False)
                daemon.process_events(evs)
                self.assertEqual(desktop.text, expected)
                self.assertEqual(desktop.layout, "us")
                self.assertEqual(desktop.switch_calls, 1)

    def test_mid_word_does_not_corrupt_same_layout_typos(self) -> None:
        """Same-layout minor typos like 'ahrd' (intended 'hard') or 'למןע' (intended
        'למען') must NOT trigger a mid-word layout switch into gibberish; they must
        stay in the active layout and resolve cleanly at word boundary."""
        # English sentence ending with 'ahrd?' -> 'hard?' (never 'שירג?')
        desktop, daemon = self._make_daemon("us")
        for w in ["it", "is", "too"]:
            daemon.process_events(
                _tap_keystrokes(desktop, string_to_keystrokes(w, "us"), trailing_space=True)
            )
        daemon.process_events(
            _tap_keystrokes(desktop, string_to_keystrokes("ahrd?", "us"), trailing_space=True)
        )
        self.assertEqual(desktop.text, "it is too hard? ")
        self.assertEqual(desktop.layout, "us")
        self.assertEqual(desktop.switch_calls, 0)

        # Hebrew sentence with 'למןע' -> 'למען' (never 'knig')
        desktop_he, daemon_he = self._make_daemon("il")
        for w in ["זה", "למןע"]:
            daemon_he.process_events(
                _tap_keystrokes(desktop_he, string_to_keystrokes(w, "il"), trailing_space=True)
            )
        self.assertEqual(desktop_he.text, "זה למען ")
        self.assertEqual(desktop_he.layout, "il")
        self.assertEqual(desktop_he.switch_calls, 0)

        # Genuine Hebrew word 'ולראות' typed on US layout still switches live mid-word
        desktop_sw, daemon_sw = self._make_daemon("us")
        daemon_sw.process_events(
            _tap_keystrokes(desktop_sw, string_to_keystrokes("ולראות", "il"), trailing_space=False)
        )
        self.assertEqual(desktop_sw.text, "ולראות")
        self.assertEqual(desktop_sw.layout, "il")
        self.assertEqual(desktop_sw.switch_calls, 1)

        # Replay of captured report: 'gu' + 3 BS (1 overshoot on empty box) + 'gus ' + 'nz' + BS + 'avu '
        # must live-switch 'navu' -> 'משהו' AND back-correct 'gus' -> 'עוד' ('עוד משהו ').
        desktop2, daemon2 = self._make_daemon("us")
        evs2 = _tap_keystrokes(desktop2, string_to_keystrokes("gu", "us"), trailing_space=False)
        for _ in range(3):
            evs2 += [desktop2.physical_event(KEY_BACKSPACE, 1), desktop2.physical_event(KEY_BACKSPACE, 0)]
        evs2 += _tap_keystrokes(desktop2, string_to_keystrokes("gus", "us"), trailing_space=True)
        evs2 += _tap_keystrokes(desktop2, string_to_keystrokes("nz", "us"), trailing_space=False)
        evs2 += [desktop2.physical_event(KEY_BACKSPACE, 1), desktop2.physical_event(KEY_BACKSPACE, 0)]
        evs2 += _tap_keystrokes(desktop2, string_to_keystrokes("avu", "us"), trailing_space=True)
        daemon2.process_events(evs2)
        self.assertEqual(desktop2.text, "עוד משהו ")
        self.assertEqual(desktop2.layout, "il")
        self.assertEqual(desktop2.switch_calls, 1)

    def test_hebrew_proclitic_hyphen_keeps_prefix_for_english_word(self) -> None:
        """'הדבר המוזר הוא ש-' + 'worker' (typed while still in Hebrew) + ' יכול '
        must produce 'הדבר המוזר הוא ש-worker יכול ' (NOT 'a-worker'!)."""
        desktop, daemon = self._make_daemon("il")
        evs: List[RawKeyEvent] = []
        for w in ["הדבר", "המוזר", "הוא"]:
            evs.extend(_tap_keystrokes(desktop, string_to_keystrokes(w, "il"), trailing_space=True))
        # Type 'ש-' in Hebrew, then 'worker ' (still physically in Hebrew), then 'יכול ' (in US)
        evs.extend(_tap_keystrokes(desktop, string_to_keystrokes("ש-", "il"), trailing_space=False))
        evs.extend(_tap_keystrokes(desktop, string_to_keystrokes("worker", "us"), trailing_space=True))
        evs.extend(_tap_keystrokes(desktop, string_to_keystrokes("יכול", "il"), trailing_space=True))
        daemon.process_events(evs)
        self.assertEqual(desktop.text, "הדבר המוזר הוא ש-worker יכול ")
        self.assertEqual(desktop.layout, "il")

    def test_minor_typo_correction_and_opt_out(self) -> None:
        """Default minor_typo_correction=True fixes 'swtich ', 'helllo ', 'uninstal ';
        setting minor_typo_correction=False disables it completely."""
        desktop, daemon = self._make_daemon("us")
        for w in ["swtich", "helllo", "uninstal", "fierst", "creat", "ebias"]:
            daemon.process_events(_tap_keystrokes(desktop, string_to_keystrokes(w, "us"), trailing_space=True))
        self.assertEqual(desktop.text, "switch hello uninstall first create bias ")
        self.assertEqual(desktop.layout, "us")

        # Opt out via controller method (same as taskbar menu)
        daemon.set_minor_typo_correction(False)
        daemon.process_events(_tap_keystrokes(desktop, string_to_keystrokes("swtich", "us"), trailing_space=True))
        self.assertEqual(desktop.text, "switch hello uninstall first create bias swtich ")

    def test_customizable_keyboard_toggle_hotkeys(self) -> None:
        """User can customize the keyboard-only toggle key (e.g. double Left Shift,
        double Right Ctrl, Scroll Lock, Pause, or Disabled)."""
        desktop, daemon = self._make_daemon("us")
        daemon.set_toggle_hotkey("double_lshift")
        # Right Shift no longer toggles
        for _ in range(2):
            daemon.process_events([
                desktop.physical_event(KEY_RIGHTSHIFT, 1),
                desktop.physical_event(KEY_RIGHTSHIFT, 0),
            ])
        self.assertTrue(daemon.enabled)
        # Double-tap Left Shift toggles OFF
        for _ in range(2):
            daemon.process_events([
                desktop.physical_event(KEY_LEFTSHIFT, 1),
                desktop.physical_event(KEY_LEFTSHIFT, 0),
            ])
        self.assertFalse(daemon.enabled)

        # Single-key Scroll Lock toggles back ON
        daemon.set_toggle_hotkey("scrolllock")
        daemon.process_events([
            desktop.physical_event(KEY_SCROLLLOCK, 1),
            desktop.physical_event(KEY_SCROLLLOCK, 0),
        ])
        self.assertTrue(daemon.enabled)

        # Single-key Pause toggles OFF
        daemon.set_toggle_hotkey("pause")
        daemon.process_events([
            desktop.physical_event(KEY_PAUSE, 1),
            desktop.physical_event(KEY_PAUSE, 0),
        ])
        self.assertFalse(daemon.enabled)

        # Double-tap Right Ctrl toggles back ON
        daemon.set_toggle_hotkey("double_rctrl")
        for _ in range(2):
            daemon.process_events([
                desktop.physical_event(KEY_RIGHTCTRL, 1),
                desktop.physical_event(KEY_RIGHTCTRL, 0),
            ])
        self.assertTrue(daemon.enabled)

        # Disabled ('none'): neither Shift nor Scroll Lock toggles
        daemon.set_toggle_hotkey("none")
        for _ in range(2):
            daemon.process_events([
                desktop.physical_event(KEY_RIGHTSHIFT, 1),
                desktop.physical_event(KEY_RIGHTSHIFT, 0),
            ])
        self.assertTrue(daemon.enabled)

    def test_hebrew_comma_after_english_word_in_hebrew_sentence(self) -> None:
        """Hebrew -> English word -> Hebrew comma key (KEY_APOSTROPHE = ',' in IL, ''' in US)
        -> Space / Hebrew must fix trailing apostrophe to ',' in both auto-switch and manual Super+Space flows."""
        # Flow A: no manual switch ('אני עובד על worker' + KEY_APOSTROPHE + Space + 'יכול ')
        desktop, daemon = self._make_daemon("il")
        evs: List[RawKeyEvent] = []
        for w in ["אני", "עובד", "על"]:
            evs.extend(_tap_keystrokes(desktop, string_to_keystrokes(w, "il"), trailing_space=True))
        evs.extend(_tap_keystrokes(desktop, string_to_keystrokes("worker", "us"), trailing_space=False))
        evs.extend([desktop.physical_event(KEY_APOSTROPHE, 1), desktop.physical_event(KEY_APOSTROPHE, 0)])
        evs.extend([desktop.physical_event(KEY_SPACE, 1), desktop.physical_event(KEY_SPACE, 0)])
        evs.extend(_tap_keystrokes(desktop, string_to_keystrokes("יכול", "il"), trailing_space=True))
        daemon.process_events(evs)
        self.assertEqual(desktop.text, "אני עובד על worker, יכול ")
        self.assertEqual(desktop.layout, "il")

        # Flow B: Hebrew -> English word -> KEY_APOSTROPHE -> manual Super+Space -> Space -> Hebrew
        desktop2, daemon2 = self._make_daemon("il")
        evs2: List[RawKeyEvent] = []
        for w in ["אני", "עובד", "על"]:
            evs2.extend(_tap_keystrokes(desktop2, string_to_keystrokes(w, "il"), trailing_space=True))
        evs2.extend(_tap_keystrokes(desktop2, string_to_keystrokes("worker", "us"), trailing_space=False))
        evs2.extend([desktop2.physical_event(KEY_APOSTROPHE, 1), desktop2.physical_event(KEY_APOSTROPHE, 0)])
        # User manually hits Super+Space to switch back to Hebrew
        evs2.extend([
            desktop2.physical_event(KEY_LEFTMETA, 1),
            desktop2.physical_event(KEY_SPACE, 1),
            desktop2.physical_event(KEY_SPACE, 0),
            desktop2.physical_event(KEY_LEFTMETA, 0),
        ])
        daemon2.process_events(evs2)
        self.assertEqual(desktop2.text, "אני עובד על worker,")

        # Flow C: safety — single-quoted strings ('hello world'), possessives (users'), gerunds (goin') stay untouched!
        desktop3, daemon3 = self._make_daemon("il")
        evs3 = _tap_keystrokes(desktop3, string_to_keystrokes("שלום", "il"), trailing_space=True)
        evs3 += _tap_keystrokes(desktop3, string_to_keystrokes("'hello", "us"), trailing_space=True)
        evs3 += _tap_keystrokes(desktop3, string_to_keystrokes("world'", "us"), trailing_space=True)
        evs3 += _tap_keystrokes(desktop3, string_to_keystrokes("users'", "us"), trailing_space=True)
        daemon3.process_events(evs3)
        self.assertEqual(desktop3.text, "שלום 'hello world' users' ")

    def test_slash_command_in_hebrew_switches_live_and_on_enter(self) -> None:
        """Typing `/new` while stuck in Hebrew (`.מק'`) must switch live mid-word to `/new`
        before Enter, and also work right after Hebrew context."""
        desktop, daemon = self._make_daemon("il")
        evs = _tap_keystrokes(desktop, string_to_keystrokes("/new", "us"), trailing_space=False)
        daemon.process_events(evs)
        self.assertEqual(desktop.text, "/new")
        self.assertEqual(desktop.layout, "us")

        # Pressing Enter submits `/new\n` cleanly
        daemon.process_events([
            desktop.physical_event(KEY_ENTER, 1),
            desktop.physical_event(KEY_ENTER, 0),
        ])
        self.assertEqual(desktop.text, "/new\n")

        # Also works mid-sentence right after Hebrew words
        desktop2, daemon2 = self._make_daemon("il")
        evs2 = _tap_keystrokes(desktop2, string_to_keystrokes("תריץ", "il"), trailing_space=True)
        evs2 += _tap_keystrokes(desktop2, string_to_keystrokes("/help", "us"), trailing_space=True)
        daemon2.process_events(evs2)
        self.assertEqual(desktop2.text, "תריץ /help ")
        self.assertEqual(desktop2.layout, "us")

        # Slash commands whose Hebrew core is a real Hebrew word (`.נוע` -> `/bug`) switch live too
        desktop3, daemon3 = self._make_daemon("il")
        daemon3.process_events(_tap_keystrokes(desktop3, string_to_keystrokes("/bug", "us"), trailing_space=False))
        self.assertEqual(desktop3.text, "/bug")
        self.assertEqual(desktop3.layout, "us")

        # Colon emoji shortcodes typed in Hebrew (`:עןעעךק` -> `:giggle`) switch live mid-word too
        desktop4, daemon4 = self._make_daemon("il")
        daemon4.process_events(_tap_keystrokes(desktop4, string_to_keystrokes(":giggle", "us"), trailing_space=False))
        self.assertEqual(desktop4.text, ":giggle")
        self.assertEqual(desktop4.layout, "us")

    def test_contraction_typos_select_all_backspace_and_typo_over_obscure_switch(self) -> None:
        """1) Ctrl+A + Backspace must NOT poison the first word ('somehwere' -> 'somewhere').
        2) Contraction typos like \"shouln'dt\" -> \"shouldn't\" must be fixed in-layout.
        3) High-confidence English 1-swap typos ('abck' -> 'back', 'thsi' -> 'this') must not
           accidentally switch to rare Hebrew words ('שנבל', 'אידן'), while common Hebrew words
           ('tunr' -> 'אומר', 'fnu' -> 'כמו') still switch normally."""
        desktop, daemon = self._make_daemon("us")
        desktop.text = "old draft"
        # Ctrl+A then Backspace clears the field cleanly
        daemon.process_events([
            desktop.physical_event(KEY_LEFTCTRL, 1),
            desktop.physical_event(KEY_A, 1),
            desktop.physical_event(KEY_A, 0),
            desktop.physical_event(KEY_LEFTCTRL, 0),
            desktop.physical_event(KEY_BACKSPACE, 1),
            desktop.physical_event(KEY_BACKSPACE, 0),
        ])
        desktop.text = ""
        for w in ["somehwere", "we", "need", "to", "say", "-", "you", "shouln'dt", "install", "assistnat"]:
            daemon.process_events(_tap_keystrokes(desktop, string_to_keystrokes(w, "us"), trailing_space=True))
        self.assertEqual(desktop.text, "somewhere we need to say - you shouldn't install assistant ")
        self.assertEqual(desktop.layout, "us")

        # 'abck' and 'thsi' must fix to 'back' / 'this' instead of switching to rare Hebrew
        desktop2, daemon2 = self._make_daemon("us")
        for w in ["go", "abck", "to", "thsi"]:
            daemon2.process_events(_tap_keystrokes(desktop2, string_to_keystrokes(w, "us"), trailing_space=True))
        self.assertEqual(desktop2.text, "go back to this ")
        self.assertEqual(desktop2.layout, "us")

        # Common Hebrew words typed in US ('tunr' -> 'אומר', 'fnu' -> 'כמו') must STILL switch!
        desktop3, daemon3 = self._make_daemon("us")
        for w in ["אומר", "כמו"]:
            daemon3.process_events(_tap_keystrokes(desktop3, string_to_keystrokes(w, "il"), trailing_space=True))
        self.assertEqual(desktop3.text, "אומר כמו ")
        self.assertEqual(desktop3.layout, "il")

    def test_joint_sequence_switch_filename_2edit_contraction_and_alt_enter(self) -> None:
        """End-to-end tests for:
        1) Joint multi-word sequence switch ('guss purr ' -> 'עודד פורר ', 'nh pv ' -> 'מי פה ').
        2) Ctrl+L + Backspace + live mid-word switch ('tfkx euabhr' -> 'אכלס קושניר').
        3) Contraction fat-finger insertion, dotted filename typo, and 2-edit long-word typo.
        4) Alt+Enter newline trigger fixing trailing word ('senstence:' -> 'sentence:')."""
        # 1) Joint multi-word sequence switch
        desktop, daemon = self._make_daemon("us")
        for w in ["guss", "purr"]:
            daemon.process_events(_tap_keystrokes(desktop, string_to_keystrokes(w, "us"), trailing_space=True))
        self.assertEqual(desktop.text, "עודד פורר ")
        self.assertEqual(desktop.layout, "il")

        # 2) Ctrl+L + Backspace + live 'tfkx euabhr' without trailing Space
        desktop2, daemon2 = self._make_daemon("us")
        evs2 = [
            desktop2.physical_event(KEY_LEFTCTRL, 1),
            desktop2.physical_event(KEY_L, 1),
            desktop2.physical_event(KEY_L, 0),
            desktop2.physical_event(KEY_LEFTCTRL, 0),
            desktop2.physical_event(KEY_BACKSPACE, 1),
            desktop2.physical_event(KEY_BACKSPACE, 0),
        ]
        evs2 += _tap_keystrokes(desktop2, string_to_keystrokes("tfkx", "us"), trailing_space=True)
        evs2 += _tap_keystrokes(desktop2, string_to_keystrokes("euabhr", "us"), trailing_space=False)
        daemon2.process_events(evs2)
        self.assertEqual(desktop2.text, "אכלס קושניר")
        self.assertEqual(desktop2.layout, "il")

        # 3) Contraction fat-finger + dotted filename + 2-edit long word + 7-char insertion + missing-space split
        desktop3, daemon3 = self._make_daemon("us")
        for w in "autoswitch dfidn't fix agetns.md or cnetralie".split():
            daemon3.process_events(_tap_keystrokes(desktop3, string_to_keystrokes(w, "us"), trailing_space=True))
        self.assertEqual(desktop3.text, "autoswitch didn't fix agents.md or centralize ")
        self.assertEqual(desktop3.layout, "us")

        desktop3b, daemon3b = self._make_daemon("us")
        for w in "when done make an outreach to users about thisnew feature on giuthub".split():
            daemon3b.process_events(_tap_keystrokes(desktop3b, string_to_keystrokes(w, "us"), trailing_space=True))
        self.assertEqual(
            desktop3b.text,
            "when done make an outreach to users about this new feature on github ",
        )
        self.assertEqual(desktop3b.layout, "us")

        # 3c) Hebrew long insertion fix ('איחנטרקציה' -> 'אינטרקציה') and zero overcorrection on 'הוטרגת'
        desktop3c, daemon3c = self._make_daemon("il")
        for w in "אני אגיד עוד משהו שכל איחנטרקציה היום הוטרגת ככבר".split():
            daemon3c.process_events(_tap_keystrokes(desktop3c, string_to_keystrokes(w, "il"), trailing_space=True))
        self.assertEqual(
            desktop3c.text,
            "אני אגיד עוד משהו שכל אינטרקציה היום הוטרגת כבר ",
        )
        self.assertEqual(desktop3c.layout, "il")

        # 3d) Shifted double-consonant ('dillema' -> 'dilemma') + adverb split+spelling ('reallyknowledgable' -> 'really knowledgeable')
        desktop3d, daemon3d = self._make_daemon("us")
        for w in "if there is a dillema explain to me what tit is, otherwise i'm not reallyknowledgable about this am i".split():
            daemon3d.process_events(_tap_keystrokes(desktop3d, string_to_keystrokes(w, "us"), trailing_space=True))
        self.assertEqual(
            desktop3d.text,
            "if there is a dilemma explain to me what tit is, otherwise i'm not really knowledgeable about this am i ",
        )
        self.assertEqual(desktop3d.layout, "us")

        # 3e) Shift rollover ('correcT:' -> 'correct:', 'THis' -> 'This', 'hellO!' -> 'hello!', 'reallY?' -> 'really?')
        #     + anchored 2-edit ('maintentce' -> 'maintenance') while keeping 'prompt2bot' and 'ui' untouched
        desktop3e, daemon3e = self._make_daemon("us")
        for w in "did not correcT: prompt2bot ui maintentce THis".split():
            daemon3e.process_events(_tap_keystrokes(desktop3e, string_to_keystrokes(w, "us"), trailing_space=True))
        daemon3e.process_events(_tap_keystrokes(desktop3e, string_to_keystrokes("reallY?", "us"), trailing_space=False))
        daemon3e.process_events(self._type_spaces(desktop3e, 1))
        daemon3e.process_events(_tap_keystrokes(desktop3e, string_to_keystrokes("hellO!", "us"), trailing_space=False))
        self.assertEqual(
            desktop3e.text,
            "did not correct: prompt2bot ui maintenance This really? hello!",
        )
        self.assertEqual(desktop3e.layout, "us")

        # 3f) Trailing-apostrophe contraction typo ("tis'" -> "it's") works in prose,
        #     while closing a single-quoted span ("'hello dont'") stays untouched
        desktop3f, daemon3f = self._make_daemon("us")
        for w in "let's see how well tis' doing 'say dont'".split():
            daemon3f.process_events(_tap_keystrokes(desktop3f, string_to_keystrokes(w, "us"), trailing_space=True))
        self.assertEqual(
            desktop3f.text,
            "let's see how well it's doing 'say dont' ",
        )
        self.assertEqual(desktop3f.layout, "us")

        # 3g) Leading adj-key insertion ('sexpected.', 'tfast'), pure 2-omit ('sentec:'),
        #     spaced contractions ('can t'), high-conf space-shift ('didn ot'), 5-char 'theis',
        #     and Hebrew non-sofit swap ('אינ' -> 'אני')
        desktop3g, daemon3g = self._make_daemon("us")
        for w in "scroll as sexpected. didn ot correct this sentec: in theis message i can t type as tfast".split():
            daemon3g.process_events(_tap_keystrokes(desktop3g, string_to_keystrokes(w, "us"), trailing_space=True))
        self.assertEqual(
            desktop3g.text,
            "scroll as expected. did not correct this sentence: in this message i can't type as fast ",
        )
        self.assertEqual(desktop3g.layout, "us")

        desktop3h, daemon3h = self._make_daemon("il")
        for w in "אינ אוכל בשעות קבועות".split():
            daemon3h.process_events(_tap_keystrokes(desktop3h, string_to_keystrokes(w, "il"), trailing_space=True))
        self.assertEqual(desktop3h.text, "אני אוכל בשעות קבועות ")
        self.assertEqual(desktop3h.layout, "il")

        # 3i) Contextual disambiguation (lookbehind & lookahead), internal '[' fat-finger ('p[olymarket'),
        #     split+typo ('thesntence'), and 'eright?'
        desktop3i, daemon3i = self._make_daemon("us")
        for w in "i thnk p[olymarket is great in the beginning onf thesntence thnk you amd the fadt it fadt as".split():
            daemon3i.process_events(_tap_keystrokes(desktop3i, string_to_keystrokes(w, "us"), trailing_space=True))
        daemon3i.process_events(_tap_keystrokes(desktop3i, string_to_keystrokes("eright?", "us"), trailing_space=False))
        self.assertEqual(
            desktop3i.text,
            "i think polymarket is great in the beginning of the sentence thank you and the fact it fast as right?",
        )
        self.assertEqual(desktop3i.layout, "us")

        # 3j) 4-word ambiguous wrong-layout prefix back-correction ('so i do to think' typed in Hebrew)
        desktop3j, daemon3j = self._make_daemon("il")
        for w in ["so", "i", "do", "to", "think"]:
            daemon3j.process_events(_tap_keystrokes(desktop3j, string_to_keystrokes(w, "us"), trailing_space=True))
        self.assertEqual(desktop3j.text, "so i do to think ")
        self.assertEqual(desktop3j.layout, "us")

        # 3k) 'thse suers' -> 'these users' in full prose sentence
        desktop3k, daemon3k = self._make_daemon("us")
        for w in "i'm seeing some motion last few days, investigate how we got it and if thse suers are actually paying".split():
            daemon3k.process_events(_tap_keystrokes(desktop3k, string_to_keystrokes(w, "us"), trailing_space=True))
        self.assertEqual(
            desktop3k.text,
            "i'm seeing some motion last few days, investigate how we got it and if these users are actually paying ",
        )
        self.assertEqual(desktop3k.layout, "us")

        # 4) Alt+Enter fixes 'senstence:' cleanly and preserves Alt+Enter shortcut with zero stuck keys
        desktop4, daemon4 = self._make_daemon("us")
        evs4 = _tap_keystrokes(desktop4, string_to_keystrokes("senstence:", "us"), trailing_space=False)
        evs4 += [
            desktop4.physical_event(KEY_LEFTALT, 1),
            desktop4.physical_event(KEY_ENTER, 1),
            desktop4.physical_event(KEY_ENTER, 0),
            desktop4.physical_event(KEY_LEFTALT, 0),
        ]
        daemon4.process_events(evs4)
        self.assertEqual(desktop4.text, "sentence:")
        self.assertEqual(desktop4._uinput_held, set())
        self.assertEqual(desktop4.shortcuts_seen, [(frozenset({KEY_LEFTALT}), False, str(KEY_ENTER), "us")])

    def _type_spaces(self, desktop: SimulatedPassthroughDesktop, count: int) -> List[RawKeyEvent]:
        evs: List[RawKeyEvent] = []
        for _ in range(count):
            evs.append(desktop.physical_event(KEY_SPACE, 1))
            evs.append(desktop.physical_event(KEY_SPACE, 0))
        return evs

    def test_accidental_double_space_prose_hebrew_and_chains(self) -> None:
        """Pass-through mode collapses accidental double spaces in English, Hebrew, after '!',
        with Shift capitalization, after switches/typos, and preserves back-correction,
        joint sequence detection, space-shift typos, rollover, and manual Backspace."""
        # 1) English prose, capitalized next word, after '!', and single-letter word
        desktop, daemon = self._make_daemon("us")
        evs: List[RawKeyEvent] = []
        evs += _tap_keystrokes(desktop, string_to_keystrokes("hello", "us"), trailing_space=True)
        evs += self._type_spaces(desktop, 1)
        evs += _tap_keystrokes(desktop, string_to_keystrokes("world.", "us"), trailing_space=True)
        evs += self._type_spaces(desktop, 1)
        evs += _tap_keystrokes(desktop, string_to_keystrokes("Hello!", "us"), trailing_space=False)
        evs += self._type_spaces(desktop, 2)
        evs += _tap_keystrokes(desktop, string_to_keystrokes("I", "us"), trailing_space=True)
        evs += self._type_spaces(desktop, 1)
        evs += _tap_keystrokes(desktop, string_to_keystrokes("think", "us"), trailing_space=True)
        daemon.process_events(evs)
        self.assertEqual(desktop.text, "hello world. Hello! I think ")
        self.assertEqual(desktop._uinput_held, set())

        # 2) Hebrew prose (including 'ת' on KEY_COMMA) and bilingual 'שלום  world' (KEY_W)
        desktop2, daemon2 = self._make_daemon("il")
        evs2: List[RawKeyEvent] = []
        evs2 += _tap_keystrokes(desktop2, string_to_keystrokes("שלום", "il"), trailing_space=True)
        evs2 += self._type_spaces(desktop2, 1)
        evs2 += _tap_keystrokes(desktop2, string_to_keystrokes("תודה", "il"), trailing_space=True)
        evs2 += self._type_spaces(desktop2, 1)
        evs2 += _tap_keystrokes(desktop2, string_to_keystrokes("world", "us"), trailing_space=True)
        daemon2.process_events(evs2)
        self.assertEqual(desktop2.text, "שלום תודה world ")
        self.assertEqual(desktop2.layout, "us")
        self.assertEqual(desktop2._uinput_held, set())

        # 3) Right after auto-switch ('akuo  guko ') and typo fix ('swtich  now ')
        desktop3, daemon3 = self._make_daemon("us")
        evs3: List[RawKeyEvent] = []
        evs3 += _tap_keystrokes(desktop3, string_to_keystrokes("שלום", "il"), trailing_space=True)
        evs3 += self._type_spaces(desktop3, 1)
        evs3 += _tap_keystrokes(desktop3, string_to_keystrokes("עולם", "il"), trailing_space=True)
        daemon3.process_events(evs3)
        self.assertEqual(desktop3.text, "שלום עולם ")
        self.assertEqual(desktop3.layout, "il")

        desktop4, daemon4 = self._make_daemon("us")
        evs4: List[RawKeyEvent] = []
        evs4 += _tap_keystrokes(desktop4, string_to_keystrokes("swtich", "us"), trailing_space=True)
        evs4 += self._type_spaces(desktop4, 1)
        evs4 += _tap_keystrokes(desktop4, string_to_keystrokes("now", "us"), trailing_space=True)
        daemon4.process_events(evs4)
        self.assertEqual(desktop4.text, "switch now ")

        # 4) Back-correction ('fi  kdnrh '), joint sequence ('guss  purr '), and space-shift ('creat  ebias ')
        for start_lay, w1, l1, w2, l2, expected, exp_lay in [
            ("us", "כן", "il", "לגמרי", "il", "כן לגמרי ", "il"),
            ("us", "guss", "us", "purr", "us", "עודד פורר ", "il"),
            ("us", "creat", "us", "ebias", "us", "create bias ", "us"),
        ]:
            d_c, dm_c = self._make_daemon(start_lay)
            ev_c: List[RawKeyEvent] = []
            ev_c += _tap_keystrokes(d_c, string_to_keystrokes(w1, l1), trailing_space=True)
            ev_c += self._type_spaces(d_c, 1)
            ev_c += _tap_keystrokes(d_c, string_to_keystrokes(w2, l2), trailing_space=True)
            dm_c.process_events(ev_c)
            self.assertEqual(d_c.text, expected)
            self.assertEqual(d_c.layout, exp_lay)
            self.assertEqual(d_c._uinput_held, set())

        # 5) 200 WPM rollover: Space #2 still held when next letter 'w' is pressed
        desktop5, daemon5 = self._make_daemon("us")
        w_keys = string_to_keystrokes("world", "us")
        evs5 = _tap_keystrokes(desktop5, string_to_keystrokes("hello", "us"), trailing_space=True)
        evs5 += [
            desktop5.physical_event(KEY_SPACE, 1),   # Space #2 down
            desktop5.physical_event(w_keys[0].code, 1),  # 'w' down while Space #2 STILL held
            desktop5.physical_event(KEY_SPACE, 0),   # Space #2 up
            desktop5.physical_event(w_keys[0].code, 0),
        ]
        evs5 += _tap_keystrokes(desktop5, w_keys[1:], trailing_space=True)
        daemon5.process_events(evs5)
        self.assertEqual(desktop5.text, "hello world ")
        self.assertEqual(desktop5._uinput_held, set())

        # 6) Manual Backspace right after double space deletes only the 2nd space, keeping chain in sync
        desktop6, daemon6 = self._make_daemon("us")
        evs6 = _tap_keystrokes(desktop6, string_to_keystrokes("כן", "il"), trailing_space=True)
        evs6 += self._type_spaces(desktop6, 1)  # 'fi  '
        evs6 += [desktop6.physical_event(KEY_BACKSPACE, 1), desktop6.physical_event(KEY_BACKSPACE, 0)]  # 'fi '
        evs6 += _tap_keystrokes(desktop6, string_to_keystrokes("לגמרי", "il"), trailing_space=True)
        daemon6.process_events(evs6)
        self.assertEqual(desktop6.text, "כן לגמרי ")

        # Two Backspaces after 'hello  ' delete both spaces and let user edit 'hello'
        desktop7, daemon7 = self._make_daemon("us")
        evs7 = _tap_keystrokes(desktop7, string_to_keystrokes("hello", "us"), trailing_space=True)
        evs7 += self._type_spaces(desktop7, 1)  # 'hello  '
        for _ in range(3):  # delete 2nd space, 1st space, and 'o' -> 'hell'
            evs7 += [desktop7.physical_event(KEY_BACKSPACE, 1), desktop7.physical_event(KEY_BACKSPACE, 0)]
        evs7 += _tap_keystrokes(desktop7, string_to_keystrokes("p", "us"), trailing_space=True)
        daemon7.process_events(evs7)
        self.assertEqual(desktop7.text, "help ")

    def test_intentional_multi_space_code_indentation_and_opt_out_preserved(self) -> None:
        """Never alter leading indentation, 3+ spaces, PEP8 '# comment', aligned operators/numbers/comments,
        list/table markers ('-  item', '1.  item', '|  cell'), Markdown '  \\n', held Space repeat,
        stale pauses (>10s), CapsLock, or when minor_typo_correction=False."""
        # 1) Leading indentation + PEP8 2-space inline comment + 3-space alignment + Markdown '  \n'
        desktop, daemon = self._make_daemon("us")
        evs: List[RawKeyEvent] = []
        evs += self._type_spaces(desktop, 4)
        evs += _tap_keystrokes(desktop, string_to_keystrokes("x", "us"), trailing_space=True)
        evs += _tap_keystrokes(desktop, string_to_keystrokes("=", "us"), trailing_space=True)
        evs += _tap_keystrokes(desktop, string_to_keystrokes("1", "us"), trailing_space=True)
        evs += self._type_spaces(desktop, 1)
        evs += _tap_keystrokes(desktop, string_to_keystrokes("#", "us"), trailing_space=True)
        evs += _tap_keystrokes(desktop, string_to_keystrokes("note", "us"), trailing_space=False)
        evs += self._type_spaces(desktop, 2)
        evs += [desktop.physical_event(KEY_ENTER, 1), desktop.physical_event(KEY_ENTER, 0)]
        evs += _tap_keystrokes(desktop, string_to_keystrokes("foo", "us"), trailing_space=False)
        evs += self._type_spaces(desktop, 3)
        evs += _tap_keystrokes(desktop, string_to_keystrokes("bar", "us"), trailing_space=True)
        daemon.process_events(evs)
        self.assertEqual(desktop.text, "    x = 1  # note  \nfoo   bar ")

        # 2) Aligned operators/numbers/comments and non-letter markers ('-  item', '1.  item', '|  cell')
        for first, second, expected in [
            ("foo", "=", "foo  = "),
            ("col", "42", "col  42 "),
            ("foo", "//", "foo  // "),
            ("-", "item", "-  item "),
            ("1.", "item", "1.  item "),
            ("|", "cell", "|  cell "),
        ]:
            d_s, dm_s = self._make_daemon("us")
            ev_s = _tap_keystrokes(d_s, string_to_keystrokes(first, "us"), trailing_space=True)
            ev_s += self._type_spaces(d_s, 1)
            ev_s += _tap_keystrokes(d_s, string_to_keystrokes(second, "us"), trailing_space=True)
            dm_s.process_events(ev_s)
            self.assertEqual(d_s.text, expected, f"Unexpected collapse on {first!r}  {second!r}")

        # 3) Held Space repeat (val == 2) cancels double-space tracking
        desktop2, daemon2 = self._make_daemon("us")
        evs2 = _tap_keystrokes(desktop2, string_to_keystrokes("hello", "us"), trailing_space=True)
        evs2 += [
            desktop2.physical_event(KEY_SPACE, 1),
            desktop2.physical_event(KEY_SPACE, 2),
            desktop2.physical_event(KEY_SPACE, 0),
        ]
        evs2 += _tap_keystrokes(desktop2, string_to_keystrokes("world", "us"), trailing_space=True)
        daemon2.process_events(evs2)
        self.assertEqual(desktop2.text, "hello  world ")

        # 4) Opt-out (minor_typo_correction=False) disables double-space collapse
        desktop3, daemon3 = self._make_daemon("us")
        daemon3.set_minor_typo_correction(False)
        evs3 = _tap_keystrokes(desktop3, string_to_keystrokes("hello", "us"), trailing_space=True)
        evs3 += self._type_spaces(desktop3, 1)
        evs3 += _tap_keystrokes(desktop3, string_to_keystrokes("world", "us"), trailing_space=True)
        daemon3.process_events(evs3)
        self.assertEqual(desktop3.text, "hello  world ")

    def test_idle_pause_live_correction_and_safety(self) -> None:
        """After a brief ~350ms pause with no Space yet, pass-through mode fixes obvious
        already-passed typos ('toekn', 'sisue', "let;'s", 'a nother') and non-prefix wrong-layout
        words ('cuer' -> 'בוקר', 'גקנוע' -> 'debug'), while never touching valid prefixes,
        names ('valevs'), omissions ('recod', 'uninstal'), or active Backspace editing."""
        # 1) 'toekn' fixes on idle pause without Space, and typing 's ' afterward gives 'tokens '
        desktop, daemon = self._make_daemon("us")
        daemon.process_events(_tap_keystrokes(desktop, string_to_keystrokes("toekn", "us"), trailing_space=False))
        self.assertEqual(desktop.text, "toekn")
        self.assertTrue(daemon._try_idle_correction(now=daemon._last_key_time + 0.40))
        self.assertEqual(desktop.text, "token")
        # Continuing the word with 's ' works seamlessly
        daemon.process_events(_tap_keystrokes(desktop, string_to_keystrokes("s", "us"), trailing_space=True))
        self.assertEqual(desktop.text, "tokens ")

        # 2) More typos + accidental space split fixed on idle pause without waiting for Space
        for typed, expected in [
            ("sisue", "issue"),
            ("let;'s", "let's"),
            ("a nother", "another"),
            ("fo ryou", "for you"),
            ("t odo", "to do"),
        ]:
            d_i, dm_i = self._make_daemon("us")
            words = typed.split(" ")
            evs = []
            for idx, w in enumerate(words):
                evs += _tap_keystrokes(d_i, string_to_keystrokes(w, "us"), trailing_space=(idx < len(words) - 1))
            dm_i.process_events(evs)
            self.assertTrue(
                dm_i._try_idle_correction(now=dm_i._last_key_time + 0.40),
                f"Expected idle typo fix for {typed!r}",
            )
            self.assertEqual(d_i.text, expected)

        # 3) Non-prefix wrong-layout words switch on idle pause without Space ('cuer' -> 'בוקר', 'גקנוע' -> 'debug')
        d_he, dm_he = self._make_daemon("us")
        dm_he.process_events(_tap_keystrokes(d_he, string_to_keystrokes("בוקר", "il"), trailing_space=False))
        self.assertEqual(d_he.text, "cuer")
        self.assertTrue(dm_he._try_idle_correction(now=dm_he._last_key_time + 0.40))
        self.assertEqual(d_he.text, "בוקר")
        self.assertEqual(d_he.layout, "il")

        d_en, dm_en = self._make_daemon("il")
        dm_en.process_events(_tap_keystrokes(d_en, string_to_keystrokes("debug", "us"), trailing_space=False))
        self.assertTrue(dm_en._try_idle_correction(now=dm_en._last_key_time + 0.40))
        self.assertEqual(d_en.text, "debug")
        self.assertEqual(d_en.layout, "us")

        # 4) 'בבקשה' ('cceav') now switches LIVE mid-word without waiting for Space or idle!
        d_bb, dm_bb = self._make_daemon("us")
        dm_bb.process_events(_tap_keystrokes(d_bb, string_to_keystrokes("בבקשה", "il"), trailing_space=False))
        self.assertEqual(d_bb.text, "בבקשה")
        self.assertEqual(d_bb.layout, "il")

        # 5) Safety: must NOT fire on valid prefixes, names, omissions, or trailing double-letters
        for safe_prefix in ("valevs", "recod", "congressionall", "uninstal", "hel"):
            d_s, dm_s = self._make_daemon("us")
            dm_s.process_events(_tap_keystrokes(d_s, string_to_keystrokes(safe_prefix, "us"), trailing_space=False))
            self.assertFalse(
                dm_s._try_idle_correction(now=dm_s._last_key_time + 0.40),
                f"Unexpected idle correction on {safe_prefix!r}: got {d_s.text!r}",
            )
            self.assertEqual(d_s.text, safe_prefix)

        # 6) Safety: 'e,' and 'e.' during English editing must NEVER false-switch to 'קת'/'קץ'
        d_ed, dm_ed = self._make_daemon("us")
        evs_ed = _tap_keystrokes(d_ed, string_to_keystrokes("e,", "us"), trailing_space=True)
        evs_ed += _tap_keystrokes(d_ed, string_to_keystrokes("e.", "us"), trailing_space=True)
        dm_ed.process_events(evs_ed)
        self.assertEqual(d_ed.text, "e, e. ")
        self.assertEqual(d_ed.layout, "us")

        # 7) End-to-end regressions for captured reports ('wbeing', 'this way ou don't',
        #    'isntantdb otkens?', 'gh topklen is arleady given', 'only olately', 'lately, weh ave more',
        #    "waht's", 'make sopmoe noise', 'use my lknedin')
        for phrase, expected in [
            ("without wbeing annoying", "without being annoying "),
            ("this way ou don't have to", "this way you don't have to "),
            ("need isntantdb otkens?", "need instantdb tokens?"),
            ("gh topklen is arleady given", "gh token is already given "),
            ("added this metadata only olately", "added this metadata only lately "),
            ("lately, weh ave more", "lately, we have more "),
            ("waht's up", "what's up "),
            ("make sopmoe noise baout alice", "make some noise about alice "),
            ("use my lknedin", "use my linkedin "),
            ("secret encyption at rest", "secret encryption at rest "),
            ("don't havewebhook permissions?", "don't have webhook permissions?"),
            ("modals ar ea ppor expeirence on mobile", "modals are a poor experience on mobile "),
            ("i can delte thiss session?", "i can delete this session?"),
            ("shall we srtat now? wlka me htru", "shall we start now? walk me thru "),
            ("can you make sure all myt gh repos are green", "can you make sure all my gh repos are green "),
            ("yes plz. why doesn't it auto dupate", "yes plz. why doesn't it auto update "),
            ("no its for dekstop", "no its for desktop "),
            ("actually grab it from mty meail", "actually grab it from my email "),
            ("is gemiin down", "is gemini down "),
            ("i seea spike of 503", "i see a spike of 503 "),
            ("uri.valevski@gmial.com", "uri.valevski@gmail.com "),
            ("says withdrawas are paused", "says withdrawals are paused "),
            ("plz donj't update me per pr, just higlihgtes", "plz don't update me per pr, just highlights "),
            ("i'm an enterpuenrer", "i'm an entrepreneur "),
            ("i am basicall done", "i am basically done "),
            ("not showing me t he whole", "not showing me the whole "),
            ("switch the face for ascene", "switch the face for a scene "),
            ("m,ake pricing", "make pricing "),
            ("platform neverinnd", "platform nevermind "),
            ("give a constant mesage", "give a constant message "),
            ("si this relevant", "is this relevant "),
            ("ehre with this conveiton", "here with this convention "),
            ("head ci is jnot green", "head ci is not green "),
            ("qr code to sacn", "qr code to scan "),
            ("did we get opur tech", "did we get our tech "),
            ("move it to cluodfalre?", "move it to cloudflare?"),
            ("not really menaingulf", "not really meaningful "),
            ("conversations pass the fitler", "conversations pass the filter "),
            ("there woont be a vote", "there won't be a vote "),
            ("required for osomeone without", "required for someone without "),
            ("basicaly we want", "basically we want "),
            ("pc is sluggish, whyu", "pc is sluggish, why "),
            ("ah re this - cldouflare", "ah re this - cloudflare "),
            ("the swiope card should fit", "the swipe card should fit "),
            ("are you on dssktop", "are you on desktop "),
            ("expose the performers/vemuies", "expose the performers/venues "),
            ("as you se fit.", "as you see fit. "),
            ("what's our status/nexxt step", "what's our status/next step "),
            ("is it possible that suggggeestions", "is it possible that suggestions "),
            ("choices made by mistrake)", "choices made by mistake) "),
            ("no banner ont his", "no banner on this "),
            ("it should behave lke the other", "it should behave like the other "),
            ("it should behave liek the other", "it should behave like the other "),
            ("graphs are more succinet", "graphs are more succinct "),
            ("show me a visual exmplae", "show me a visual example "),
            ("it's imagef with agent fomo", "it's image with agent fomo "),
            ("i should esaiyl bebable to", "i should easily be able to "),
            ("it should detect this and heandle the move", "it should detect this and handle the move "),
            ("i don't understand how il'll get", "i don't understand how i'll get "),
            ("it wasn't clear it succeded", "it wasn't clear it succeeded "),
            ("notifications in tis flow", "notifications in this flow "),
            ("really easy t odo", "really easy to do "),
            ("eys", "yes "),
            ("linkedin didn't wrk", "linkedin didn't work "),
            ("but i ony have", "but i only have "),
            ("spybot and geting", "spybot and getting "),
            ("the sim is sitll active", "the sim is still active "),
            ("account disconnctes somehow", "account disconnects somehow "),
            ("just this accounts' vm", "just this account's vm "),
            ("just put my uisernmam,e", "just put my username "),
            ("in thje profile)", "in the profile) "),
            ("i thought on deksotp maybe", "i thought on desktop maybe "),
            ("i've laso made", "i've also made "),
            ("software-factorty landing page", "software-factory landing page "),
            ("might want to experiemmtn on this", "might want to experiment on this "),
            ("sundso good", "sounds good "),
            ("thanks for paying tattention.", "thanks for paying attention. "),
            ("and we'll tst.", "and we'll test. "),
            ("edit the document by tisrelf,", "edit the document by itself, "),
            ("and i shuld bne able to easily", "and i should be able to easily "),
            ("and ireversisble notice", "and irreversible notice "),
            ("version history the c ontext", "version history the context "),
            ("may iu change the main doc", "may i change the main doc "),
            ("correct stuff there if neded).", "correct stuff there if needed). "),
            ("claire can prpose edits,", "claire can propose edits, "),
            ("that won't be ture.", "that won't be true. "),
            ("also wtf is receipet? should isee this?", "also wtf is receipt? should i see this?"),
            ("moer issues reported", "more issues reported "),
            ("then after interst", "then after interest "),
            ("an end to end ecnypted free one?", "an end to end encrypted free one?"),
            ("5 users a dayu", "5 users a day "),
            ("it doesn't usnderstsand user is alreayd leogged in", "it doesn't understand user is already leogged in "),
            ("meta now charges releated here", "meta now charges related here "),
            ("meta now charges relayted here", "meta now charges related here "),
            ("and stuff luike that (uneless it's oto hard,)", "and stuff like that (unless it's too hard,) "),
            ("this takes oto long", "this takes too long "),
            ("agentmail ptla on this", "agentmail ptal on this "),
            ("you can update the sdk while your at it", "you can update the sdk while you're at it "),
            ("during your at bat", "during your at bat "),
            ("and alsop make sure", "and also make sure "),
            ("then tell me if the y created agents", "then tell me if they created agents "),
            ("check the y axis value", "check the y axis value "),
            ("did u loko at", "did u look at "),
            ("the loko tree", "the loko tree "),
            ("doing this fromp this sessions", "doing this from this sessions "),
            ("wait one ata time", "wait one at a time "),
            ("two ata devices", "two ata devices "),
            ("create an image of a club fomr outside", "create an image of a club from outside "),
            ("an image from outsdie", "an image from outside "),
            ("sounds good egenerate plz", "sounds good regenerate plz "),
            ("anything else i any other note i give", "anything else if any other note i give "),
            ("anything else i give you", "anything else i give you "),
            ("a new free model better t than", "a new free model better than "),
            ("a better t-shirt design", "a better t-shirt design "),
            ("text outside 24 hour vwindow in this project", "text outside 24 hour window in this project "),
            ("different angles like int he comcics", "different angles like in the comics "),
            ("the other profiles this is a priavaacyt violation", "the other profiles this is a privacy violation "),
            ("in verify, the form should only appear fater", "in verify, the form should only appear after "),
            ("hwo much is cheapest esim", "how much is cheapest esim "),
            ("the whole point of this project is fromally", "the whole point of this project is formally "),
            ("project is fromally verificable", "project is formally verifiable "),
            ("my mobile by scanning a qr i odnnt", "my mobile by scanning a qr i don't "),
            ("i don't understand what this i s", "i don't understand what this is "),
            ("a comcics file", "a comics file "),
            ("it was fromally signed", "it was fromally signed "),
            ("this i see", "this i see "),
            ("new repots incoming", "new reports incoming "),
            ("muc better.", "much better. "),
            ("speech and v id lenght", "speech and video length "),
            ("the repots incoming", "the repots incoming "),
            ("muc best", "muc best "),
            ("v id length", "v id length "),
            ("how did we convert thim", "how did we convert thim "),
            ("have to buy them all a t once", "have to buy them all at once "),
            ("we need a t least three", "we need at least three "),
            ("it takes a t most five", "it takes at most five "),
            ("wear a t shirt today", "wear a t shirt today "),
            ("run a t test now", "run a t test now "),
            ("typed a T once", "typed a T once "),
            ("ok i hope things are imporinig", "ok i hope things are imporinig "),
            ("reply to this i thiguoght:", "reply to this i thought: "),
            ("we thiguoght: maybe", "we thought: maybe "),
            ("handle prompt2bnot", "handle prompt2bnot "),
            ("ok thianks", "ok thanks "),
            ("he thianks so", "he thianks so "),
            ("ok Thianks", "ok Thianks "),
            ("cool sounds good! this iss mo much fun.", "cool sounds good! this is so much fun. "),
            ("check this iss claim", "check this iss claim "),
            ("costs 10 per mo much cheaper", "costs 10 per mo much cheaper "),
            ("ISS mo much", "ISS mo much "),
            ("it's very poweful", "it's very powerful "),
            ("do grocery shoipping", "do grocery shopping "),
            ("free shoipping today", "free shoipping today "),
            ("tell me whats going on", "tell me what's going on "),
            ("Whats going on?", "What's going on?"),
            ("the whys and whats going forward", "the whys and whats going forward "),
            ("WHATS going on", "WHATS going on "),
            ("whats going On", "whats going On "),
        ]:
            d_r, dm_r = self._make_daemon("us")
            words = phrase.split(" ")
            evs_r = []
            for idx, w in enumerate(words):
                evs_r += _tap_keystrokes(
                    d_r,
                    string_to_keystrokes(w, "us"),
                    trailing_space=(idx < len(words) - 1 or not w.endswith("?")),
                )
            dm_r.process_events(evs_r)
            self.assertEqual(d_r.text, expected)
            self.assertEqual(d_r._uinput_held, set())

        # Idle-pause live correction also handles these without waiting for Space
        # (including closed-punctuation omissions like 'corect)' -> 'correct)')
        for typed, expected in [
            ("wbeing", "being"),
            ("isntantdb", "instantdb"),
            ("topklen", "token"),
            ("olately", "lately"),
            ("waht's", "what's"),
            ("sopmoe", "some"),
            ("lknedin", "linkedin"),
            ("corect)", "correct)"),
            ("ppor", "poor"),
            ("dupate", "update"),
            ("dekstop", "desktop"),
            ("meail", "email"),
            ("uri.valevski@gmial.com", "uri.valevski@gmail.com"),
            ("higlihgtes", "highlights"),
            ("enterpuenrer", "entrepreneur"),
            ("jnot", "not"),
            ("sacn", "scan"),
            ("opur", "our"),
            ("jaavscirpt", "javascript"),
            ("fitler", "filter"),
            ("woont", "won't"),
            ("osomeone", "someone"),
            ("dssktop", "desktop"),
            ("status/nexxt", "status/next"),
            ("performers/vemuies", "performers/venues"),
            ("suggggeestions", "suggestions"),
            ("mistrake)", "mistake)"),
            ("exmplae", "example"),
            ("liek", "like"),
            ("heandle", "handle"),
            ("il'll", "i'll"),
            ("malfucntion", "malfunction"),
            ("uisernmam,e", "username"),
            ("sitll", "still"),
            ("thje", "the"),
            ("deksotp", "desktop"),
            ("laso", "also"),
            ("software-factorty", "software-factory"),
        ]:
            d_ir, dm_ir = self._make_daemon("us")
            dm_ir.process_events(_tap_keystrokes(d_ir, string_to_keystrokes(typed, "us"), trailing_space=False))
            self.assertTrue(
                dm_ir._try_idle_correction(now=dm_ir._last_key_time + 0.40),
                f"Expected idle correction for {typed!r}",
            )
            self.assertEqual(d_ir.text, expected)

        # Pausing on 'myt' (prefix of 'myth') must NOT fire idle correction before Space
        d_myt, dm_myt = self._make_daemon("us")
        dm_myt.process_events(_tap_keystrokes(d_myt, string_to_keystrokes("myt", "us"), trailing_space=False))
        self.assertFalse(dm_myt._try_idle_correction(now=dm_myt._last_key_time + 0.40))
        self.assertEqual(d_myt.text, "myt")

        # Report #1: fast Shift-rollover 'session:?' (<=150ms) -> 'session?', while slow (>200ms) stays 'session:?'
        d_qc, dm_qc = self._make_daemon("us")
        evs_qc = _tap_keystrokes(d_qc, string_to_keystrokes("conclude", "us"), trailing_space=True)
        evs_qc += _tap_keystrokes(d_qc, string_to_keystrokes("session:", "us"), trailing_space=False)
        dm_qc.process_events(evs_qc)
        t_last = dm_qc._last_printable_ts
        dm_qc.process_events([
            RawKeyEvent(KEY_RIGHTSHIFT, 1, False, "SimKeyboard", t_last + 0.01),
            RawKeyEvent(KEY_SLASH, 1, False, "SimKeyboard", t_last + 0.025),
            RawKeyEvent(KEY_SLASH, 0, False, "SimKeyboard", t_last + 0.045),
            RawKeyEvent(KEY_RIGHTSHIFT, 0, False, "SimKeyboard", t_last + 0.055),
        ])
        self.assertEqual(d_qc.text, "conclude session?")
        self.assertEqual(d_qc._uinput_held, set())

        d_qcs, dm_qcs = self._make_daemon("us")
        dm_qcs.process_events(_tap_keystrokes(d_qcs, string_to_keystrokes("session:", "us"), trailing_space=False))
        t_slow = dm_qcs._last_printable_ts
        dm_qcs.process_events([
            RawKeyEvent(KEY_RIGHTSHIFT, 1, False, "SimKeyboard", t_slow + 0.25),
            RawKeyEvent(KEY_SLASH, 1, False, "SimKeyboard", t_slow + 0.30),
            RawKeyEvent(KEY_SLASH, 0, False, "SimKeyboard", t_slow + 0.32),
            RawKeyEvent(KEY_RIGHTSHIFT, 0, False, "SimKeyboard", t_slow + 0.33),
        ])
        self.assertEqual(d_qcs.text, "session:?")

        # Report #2: Hebrew trailing-geresh word 'vet.w' ("הקאץ'") followed by 'vut' ("הוא")
        # back-corrects 'vet.w' -> "הקאץ' הוא "
        d_bc, dm_bc = self._make_daemon("us")
        evs_bc = _tap_keystrokes(d_bc, string_to_keystrokes("vet.w", "us"), trailing_space=True)
        evs_bc += _tap_keystrokes(d_bc, string_to_keystrokes("vut", "us"), trailing_space=True)
        dm_bc.process_events(evs_bc)
        self.assertEqual(d_bc.layout, "il")
        self.assertEqual(d_bc.text, "הקאץ' הוא ")

        # Report #3: domain 'supergreen.cc' typed after Hebrew switches cleanly (mid-word on compound
        # 'supergreen' -> 'supergreen.cc', and idle-switch on non-compound domain 'google.com')
        d_sg, dm_sg = self._make_daemon("il")
        evs_sg = _tap_keystrokes(d_sg, string_to_keystrokes("ברור", "il"), trailing_space=True)
        evs_sg += _tap_keystrokes(d_sg, string_to_keystrokes("-", "il"), trailing_space=True)
        evs_sg += _tap_keystrokes(d_sg, string_to_keystrokes("supergreen.cc", "us"), trailing_space=False)
        dm_sg.process_events(evs_sg)
        self.assertEqual(d_sg.layout, "us")
        self.assertEqual(d_sg.text, "ברור - supergreen.cc")

        # Report #2 (Dec 9 03:18): 'noauth' typed while stuck in Hebrew ('מםשואי') switches
        # immediately mid-word on 'h' (non-final sofit + English compound), before '.uriv.me'.
        d_na, dm_na = self._make_daemon("il")
        dm_na.process_events(_tap_keystrokes(d_na, string_to_keystrokes("noauth", "us"), trailing_space=False))
        self.assertEqual(d_na.layout, "us")
        self.assertEqual(d_na.text, "noauth")
        dm_na.process_events(_tap_keystrokes(d_na, string_to_keystrokes(".uriv.me", "us"), trailing_space=False))
        self.assertEqual(d_na.text, "noauth.uriv.me")

        # Report #4 (Dec 9 03:28): idle pause on 'do grocery shoipping' (no trailing Space)
        # fixes to 'do grocery shopping' via context lookbehind.
        d_gs, dm_gs = self._make_daemon("us")
        for w_gs in ("do", "grocery"):
            dm_gs.process_events(_tap_keystrokes(d_gs, string_to_keystrokes(w_gs, "us"), trailing_space=True))
        dm_gs.process_events(_tap_keystrokes(d_gs, string_to_keystrokes("shoipping", "us"), trailing_space=False))
        self.assertTrue(dm_gs._try_idle_correction(now=dm_gs._last_key_time + 1.0))
        self.assertEqual(d_gs.text, "do grocery shopping")

        d_dom, dm_dom = self._make_daemon("il")
        evs_dom = _tap_keystrokes(d_dom, string_to_keystrokes("כנס", "il"), trailing_space=True)
        evs_dom += _tap_keystrokes(d_dom, string_to_keystrokes("uriv.me", "us"), trailing_space=False)
        dm_dom.process_events(evs_dom)
        self.assertTrue(dm_dom._try_idle_correction(now=dm_dom._last_key_time + 0.40))
        self.assertEqual(d_dom.layout, "us")
        self.assertEqual(d_dom.text, "כנס uriv.me")

        # Report: 'xpro' typed in US at a sentence start (context wiped by tab/backspace
        # chaos) must NOT switch to IL 'ספרם' on Enter or idle pause.
        d_xp, dm_xp = self._make_daemon("us")
        dm_xp.process_events(_tap_keystrokes(d_xp, string_to_keystrokes("xpro", "us"), trailing_space=False))
        dm_xp.process_events([d_xp.physical_event(KEY_ENTER, 1), d_xp.physical_event(KEY_ENTER, 0)])
        self.assertEqual(d_xp.layout, "us")
        self.assertEqual(d_xp.text, "xpro\n")

        d_xpi, dm_xpi = self._make_daemon("us")
        dm_xpi.process_events(_tap_keystrokes(d_xpi, string_to_keystrokes("xpro", "us"), trailing_space=False))
        self.assertFalse(dm_xpi._try_idle_correction(now=dm_xpi._last_key_time + 0.40))
        self.assertEqual(d_xpi.layout, "us")
        self.assertEqual(d_xpi.text, "xpro")

        # Kernel auto-repeat (val == 2) in pass-through mode must poison the current word so
        # autoswitch NEVER miscounts Backspaces and eats the preceding word ('that ' -> 'th').
        d_rep, dm_rep = self._make_daemon("us")
        evs_rep = []
        for w in ("is", "it", "possible", "that"):
            evs_rep += _tap_keystrokes(d_rep, string_to_keystrokes(w, "us"), trailing_space=True)
        for ch in "sug":
            ks_r = string_to_keystrokes(ch, "us")[0]
            evs_rep += [d_rep.physical_event(ks_r.code, 1), d_rep.physical_event(ks_r.code, 0)]
        ks_g = string_to_keystrokes("g", "us")[0]
        evs_rep += [
            d_rep.physical_event(ks_g.code, 1),
            d_rep.physical_event(ks_g.code, 2),
            d_rep.physical_event(ks_g.code, 2),
            d_rep.physical_event(ks_g.code, 0),
        ]
        for ch in "estions":
            ks_r = string_to_keystrokes(ch, "us")[0]
            evs_rep += [d_rep.physical_event(ks_r.code, 1), d_rep.physical_event(ks_r.code, 0)]
        evs_rep += [d_rep.physical_event(KEY_SPACE, 1), d_rep.physical_event(KEY_SPACE, 0)]
        # Next word after Space must recover and auto-fix normally
        evs_rep += _tap_keystrokes(d_rep, string_to_keystrokes("fitler", "us"), trailing_space=True)
        dm_rep.process_events(evs_rep)
        self.assertEqual(d_rep.text, "is it possible that suggestions filter ")
        self.assertEqual(d_rep.layout, "us")

        # Hebrew end-to-end: 'זה גם מתקןם' -> 'זה גם מתקן ', 'אני ראוה שהמצב' -> 'אני רואה שהמצב ',
        # 'ואין צוךר במאת<Enter>' -> 'ואין צורך באמת\n', 'במאת לא ' -> 'באמת לא ',
        # while 'במאת האחוזים ' stays untouched.
        d_he, dm_he = self._make_daemon("il")
        for w in ["זה", "גם", "מתקןם", "אני", "ראוה", "שהמצב", "שאת", "תכעסבי", "זיוןני", "מוח", "בהלחה", "בצורה", "עצמאית,ף", "ולא"]:
            dm_he.process_events(_tap_keystrokes(d_he, string_to_keystrokes(w, "il"), trailing_space=True))
        self.assertEqual(d_he.text, "זה גם מתקן אני רואה שהמצב שאת תכעסי זיוני מוח בהצלחה בצורה עצמאית, ולא ")
        self.assertEqual(d_he.layout, "il")

        d_bm, dm_bm = self._make_daemon("il")
        evs_bm = _tap_keystrokes(d_bm, string_to_keystrokes("ואין", "il"), trailing_space=True)
        evs_bm += _tap_keystrokes(d_bm, string_to_keystrokes("צוךר", "il"), trailing_space=True)
        evs_bm += _tap_keystrokes(d_bm, string_to_keystrokes("במאת", "il"), trailing_space=False)
        evs_bm += [d_bm.physical_event(KEY_ENTER, 1), d_bm.physical_event(KEY_ENTER, 0)]
        evs_bm += _tap_keystrokes(d_bm, string_to_keystrokes("במאת", "il"), trailing_space=True)
        evs_bm += _tap_keystrokes(d_bm, string_to_keystrokes("לא", "il"), trailing_space=True)
        evs_bm += _tap_keystrokes(d_bm, string_to_keystrokes("במאת", "il"), trailing_space=True)
        evs_bm += _tap_keystrokes(d_bm, string_to_keystrokes("האחוזים", "il"), trailing_space=True)
        dm_bm.process_events(evs_bm)
        self.assertEqual(d_bm.text, "ואין צורך באמת\nבאמת לא במאת האחוזים ")
        self.assertEqual(d_bm.layout, "il")

        # Wrong-layout + minor-typo prefix back-correction: 'חדוא אישא ' ('jsut that ') -> 'just that ',
        # while standalone 'חדוא ' (calculus) stays Hebrew and 'כמו אישא ' stays 'כמו that '.
        d_jt, dm_jt = self._make_daemon("il")
        dm_jt.process_events(
            _tap_keystrokes(d_jt, string_to_keystrokes("jsut", "us"), trailing_space=True)
            + _tap_keystrokes(d_jt, string_to_keystrokes("that", "us"), trailing_space=True)
        )
        self.assertEqual(d_jt.text, "just that ")
        self.assertEqual(d_jt.layout, "us")

        d_hd, dm_hd = self._make_daemon("il")
        dm_hd.process_events(
            _tap_keystrokes(d_hd, string_to_keystrokes("כמו", "il"), trailing_space=True)
            + _tap_keystrokes(d_hd, string_to_keystrokes("that", "us"), trailing_space=True)
        )
        self.assertEqual(d_hd.text, "כמו that ")
        self.assertEqual(d_hd.layout, "us")

        # Hebrew laughter 'jj tuehh' -> 'חח אוקיי' via mid-word back-correction, while standalone
        # 'jj ' stays 'jj ' (Jujutsu CLI / Vim) and emoji shortcodes (':shru<Enter>') never switch to ':דירו'.
        d_jj, dm_jj = self._make_daemon("us")
        dm_jj.process_events(
            _tap_keystrokes(d_jj, string_to_keystrokes("jj", "us"), trailing_space=True)
            + _tap_keystrokes(d_jj, string_to_keystrokes("tuehh", "us"), trailing_space=False)
        )
        self.assertEqual(d_jj.text, "חח אוקיי")
        self.assertEqual(d_jj.layout, "il")

        d_em, dm_em = self._make_daemon("us")
        evs_em = _tap_keystrokes(d_em, string_to_keystrokes("won't", "us"), trailing_space=True)
        evs_em += _tap_keystrokes(d_em, string_to_keystrokes(":shru", "us"), trailing_space=False)
        evs_em += [d_em.physical_event(KEY_ENTER, 1), d_em.physical_event(KEY_ENTER, 0)]
        dm_em.process_events(evs_em)
        self.assertEqual(d_em.text, "won't :shru\n")
        self.assertEqual(d_em.layout, "us")

        # Idle-pause final-2-char swap ('מה אתה רוהצ' -> 'מה אתה רוצה') & lookbehind context
        # ('מה את אוצה' -> 'מה את רוצה'), while deep word prefixes ('האתמ', 'מיינ', 'veyr', 'shti')
        # and short context prefixes ('i se', 'can ou') stay untouched on idle pause.
        d_rh, dm_rh = self._make_daemon("il")
        dm_rh.process_events(
            _tap_keystrokes(d_rh, string_to_keystrokes("מה", "il"), trailing_space=True)
            + _tap_keystrokes(d_rh, string_to_keystrokes("אתה", "il"), trailing_space=True)
            + _tap_keystrokes(d_rh, string_to_keystrokes("רוהצ", "il"), trailing_space=False)
        )
        self.assertTrue(dm_rh._try_idle_correction(now=dm_rh._last_key_time + 0.40))
        self.assertEqual(d_rh.text, "מה אתה רוצה")

        d_oz, dm_oz = self._make_daemon("il")
        dm_oz.process_events(
            _tap_keystrokes(d_oz, string_to_keystrokes("מה", "il"), trailing_space=True)
            + _tap_keystrokes(d_oz, string_to_keystrokes("את", "il"), trailing_space=True)
            + _tap_keystrokes(d_oz, string_to_keystrokes("אוצה", "il"), trailing_space=False)
        )
        self.assertTrue(dm_oz._try_idle_correction(now=dm_oz._last_key_time + 0.40))
        self.assertEqual(d_oz.text, "מה את רוצה")

        for safe_deep, lay in [("האתמ", "il"), ("מיינ", "il"), ("perido", "us"), ("fiedl", "us")]:
            d_dp, dm_dp = self._make_daemon(lay)
            dm_dp.process_events(
                _tap_keystrokes(d_dp, string_to_keystrokes(safe_deep, lay), trailing_space=False)
            )
            self.assertFalse(
                dm_dp._try_idle_correction(now=dm_dp._last_key_time + 0.40),
                f"Unexpected idle final-swap on deep prefix {safe_deep!r}",
            )
            self.assertEqual(d_dp.text, safe_deep)

        for p_short, w_short in [("i", "se"), ("can", "ou")]:
            d_sc, dm_sc = self._make_daemon("us")
            dm_sc.process_events(
                _tap_keystrokes(d_sc, string_to_keystrokes(p_short, "us"), trailing_space=True)
                + _tap_keystrokes(d_sc, string_to_keystrokes(w_short, "us"), trailing_space=False)
            )
            self.assertFalse(dm_sc._try_idle_correction(now=dm_sc._last_key_time + 0.40))
            self.assertEqual(d_sc.text, f"{p_short} {w_short}")

        # End-to-end regressions for 'ncie' -> 'nice', 'missedone ' -> 'missed one ',
        # 'messagef ' -> 'message ', and 'keybod?' -> 'keyboard?'.
        for phrase, expected in [
            ("it's so ncie to use just tpye", "it's so nice to use just type "),
            ("ah it missedone", "ah it missed one "),
            ("not on the last messagef", "not on the last message "),
            ("did you try the android keybod?", "did you try the android keyboard?"),
        ]:
            d_r2, dm_r2 = self._make_daemon("us")
            words = phrase.split(" ")
            evs_r2 = []
            for idx, w in enumerate(words):
                tr = (idx < len(words) - 1) or not phrase.endswith("?")
                evs_r2 += _tap_keystrokes(d_r2, string_to_keystrokes(w, "us"), trailing_space=tr)
            dm_r2.process_events(evs_r2)
            self.assertEqual(d_r2.text, expected)

        # Kernel val==2 repeat shorter than GNOME compositor repeat delay (251ms < 440ms) must NOT
        # poison 'nbmur gctx ' -> 'מנצור עבאס ', whereas holding past 440ms MUST still poison.
        d_nb, dm_nb = self._make_daemon("us")
        dm_nb._repeat_delay_s = 0.44
        ks_n = string_to_keystrokes("n", "us")[0]
        evs_nb = [
            RawKeyEvent(code=ks_n.code, value=1, timestamp=100.000, is_pointer=False, device_name="sim"),
            RawKeyEvent(code=ks_n.code, value=2, timestamp=100.251, is_pointer=False, device_name="sim"),
            RawKeyEvent(code=ks_n.code, value=0, timestamp=100.266, is_pointer=False, device_name="sim"),
        ]
        for ch in "bmur":
            kch = string_to_keystrokes(ch, "us")[0]
            evs_nb += [d_nb.physical_event(kch.code, 1), d_nb.physical_event(kch.code, 0)]
        evs_nb += [d_nb.physical_event(KEY_SPACE, 1), d_nb.physical_event(KEY_SPACE, 0)]
        evs_nb += _tap_keystrokes(d_nb, string_to_keystrokes("gctx", "us"), trailing_space=True)
        dm_nb.process_events(evs_nb)
        self.assertEqual(d_nb.text, "מנצור עבאס ")
        self.assertEqual(d_nb.layout, "il")

        d_lh, dm_lh = self._make_daemon("us")
        dm_lh._repeat_delay_s = 0.44
        evs_lh = _tap_keystrokes(d_lh, string_to_keystrokes("that", "us"), trailing_space=True)
        ks_g2 = string_to_keystrokes("g", "us")[0]
        evs_lh += [
            RawKeyEvent(code=ks_g2.code, value=1, timestamp=200.000, is_pointer=False, device_name="sim"),
            RawKeyEvent(code=ks_g2.code, value=2, timestamp=200.460, is_pointer=False, device_name="sim"),
            RawKeyEvent(code=ks_g2.code, value=0, timestamp=200.520, is_pointer=False, device_name="sim"),
        ]
        dm_lh.process_events(evs_lh)
        self.assertTrue(dm_lh._buf_poisoned)

        # Elongated wrong-layout word with back-correction: 'tv xcccv ' -> 'אה סבבבה '
        d_el, dm_el = self._make_daemon("us")
        dm_el.process_events(
            _tap_keystrokes(d_el, string_to_keystrokes("tv", "us"), trailing_space=True)
            + _tap_keystrokes(d_el, string_to_keystrokes("xcccv", "us"), trailing_space=True)
        )
        self.assertEqual(d_el.text, "אה סבבבה ")
        self.assertEqual(d_el.layout, "il")

        # Enter-graze trailing apostrophe ('using'<Enter> within 150ms -> 'using\n'),
        # while a single-quoted span ("'using'<Enter>") stays untouched.
        d_eg, dm_eg = self._make_daemon("us")
        evs_eg = _tap_keystrokes(d_eg, string_to_keystrokes("using'", "us"), trailing_space=False)
        evs_eg += [d_eg.physical_event(KEY_ENTER, 1), d_eg.physical_event(KEY_ENTER, 0)]
        dm_eg.process_events(evs_eg)
        self.assertEqual(d_eg.text, "using\n")

        d_egq, dm_egq = self._make_daemon("us")
        evs_egq = _tap_keystrokes(d_egq, string_to_keystrokes("'hello", "us"), trailing_space=True)
        evs_egq += _tap_keystrokes(d_egq, string_to_keystrokes("using'", "us"), trailing_space=False)
        evs_egq += [d_egq.physical_event(KEY_ENTER, 1), d_egq.physical_event(KEY_ENTER, 0)]
        dm_egq.process_events(evs_egq)
        self.assertEqual(d_egq.text, "'hello using'\n")

        # Report #1: Hebrew 3-letter rollover ('שאתה שם קוד בפופריל ') -> 'שאתה שם קוד בפרופיל '
        d_pr, dm_pr = self._make_daemon("il")
        for w_pr in ("שאתה", "שם", "קוד", "בפופריל"):
            dm_pr.process_events(_tap_keystrokes(d_pr, string_to_keystrokes(w_pr, "il"), trailing_space=True))
        self.assertEqual(d_pr.text, "שאתה שם קוד בפרופיל ")
        self.assertEqual(d_pr.layout, "il")

        # Report #2: 'employee afthuk hfuk' (US layout) -> 'employee שכאילו יכול' via mid-word back-correction
        d_af, dm_af = self._make_daemon("us")
        dm_af.process_events(
            _tap_keystrokes(d_af, string_to_keystrokes("employee", "us"), trailing_space=True)
            + _tap_keystrokes(d_af, string_to_keystrokes("afthuk", "us"), trailing_space=True)
            + _tap_keystrokes(d_af, string_to_keystrokes("hfuk", "us"), trailing_space=False)
        )
        self.assertEqual(d_af.text, "employee שכאילו יכול")
        self.assertEqual(d_af.layout, "il")

        # Report #3: standalone 'טמקא' switches to 'ynet' on Enter AND on idle pause,
        # while mid-sentence Hebrew 'ראיתי טמקא ' keeps 'טמקא'.
        d_yn1, dm_yn1 = self._make_daemon("il")
        evs_yn1 = _tap_keystrokes(d_yn1, string_to_keystrokes("טמקא", "il"), trailing_space=False)
        evs_yn1 += [d_yn1.physical_event(KEY_ENTER, 1), d_yn1.physical_event(KEY_ENTER, 0)]
        dm_yn1.process_events(evs_yn1)
        self.assertEqual(d_yn1.text, "ynet\n")
        self.assertEqual(d_yn1.layout, "us")

        d_yn2, dm_yn2 = self._make_daemon("il")
        dm_yn2.process_events(_tap_keystrokes(d_yn2, string_to_keystrokes("טמקא", "il"), trailing_space=False))
        self.assertTrue(dm_yn2._try_idle_correction(now=dm_yn2._last_key_time + 0.40))
        self.assertEqual(d_yn2.text, "ynet")
        self.assertEqual(d_yn2.layout, "us")

        d_yn3, dm_yn3 = self._make_daemon("il")
        dm_yn3.process_events(
            _tap_keystrokes(d_yn3, string_to_keystrokes("ראיתי", "il"), trailing_space=True)
            + _tap_keystrokes(d_yn3, string_to_keystrokes("טמקא", "il"), trailing_space=True)
        )
        self.assertEqual(d_yn3.text, "ראיתי טמקא ")
        self.assertEqual(d_yn3.layout, "il")

        # Report #2: idle pause fixes 'paying tattention.' -> 'paying attention.' without Space/Enter
        d_ta, dm_ta = self._make_daemon("us")
        dm_ta.process_events(
            _tap_keystrokes(d_ta, string_to_keystrokes("paying", "us"), trailing_space=True)
            + _tap_keystrokes(d_ta, string_to_keystrokes("tattention.", "us"), trailing_space=False)
        )
        self.assertTrue(dm_ta._try_idle_correction(now=dm_ta._last_key_time + 0.40))
        self.assertEqual(d_ta.text, "paying attention.")

        # Report #3: "etcx' " at ctx=0 in US must NOT false-switch to Hebrew 'קאבס, '
        d_ex, dm_ex = self._make_daemon("us")
        dm_ex.process_events(_tap_keystrokes(d_ex, string_to_keystrokes("etcx'", "us"), trailing_space=True))
        self.assertEqual(d_ex.text, "etcx' ")
        self.assertEqual(d_ex.layout, "us")

        # Report #5: 'pgnnhho ' switches US->IL and fixes double-tap typo -> 'פעמיים '
        d_pg, dm_pg = self._make_daemon("us")
        dm_pg.process_events(_tap_keystrokes(d_pg, string_to_keystrokes("pgnnhho", "us"), trailing_space=True))
        self.assertEqual(d_pg.text, "פעמיים ")
        self.assertEqual(d_pg.layout, "il")

        # Report #11: idle pause on 'the c ontext.' merges into 'the context.' (never 'the c context.')
        d_co, dm_co = self._make_daemon("us")
        dm_co.process_events(
            _tap_keystrokes(d_co, string_to_keystrokes("the", "us"), trailing_space=True)
            + _tap_keystrokes(d_co, string_to_keystrokes("c", "us"), trailing_space=True)
            + _tap_keystrokes(d_co, string_to_keystrokes("ontext.", "us"), trailing_space=False)
        )
        self.assertTrue(dm_co._try_idle_correction(now=dm_co._last_key_time + 0.40))
        self.assertEqual(d_co.text, "the context.")

        # Report #2: back-correction across layout-invariant '?' / '!' + Space
        # ('aung? tbh רוצה ' -> 'שומע? אני רוצה ', 'fi? kdnrh ' -> 'כן? לגמרי ', 'fi! kdnrh ' -> 'כן! לגמרי ')
        d_q, dm_q = self._make_daemon("us")
        evs_q = (
            _tap_keystrokes(d_q, string_to_keystrokes("aung?", "us"), trailing_space=True)
            + _tap_keystrokes(d_q, string_to_keystrokes("tbh", "us"), trailing_space=True)
            + _tap_keystrokes(d_q, string_to_keystrokes("רוצה", "il"), trailing_space=True)
        )
        dm_q.process_events(evs_q)
        self.assertEqual(d_q.text, "שומע? אני רוצה ")
        self.assertEqual(d_q.layout, "il")

        for punct in ("?", "!"):
            d_fp, dm_fp = self._make_daemon("us")
            evs_fp = (
                _tap_keystrokes(d_fp, string_to_keystrokes("fi" + punct, "us"), trailing_space=True)
                + _tap_keystrokes(d_fp, string_to_keystrokes("kdnrh", "us"), trailing_space=True)
            )
            dm_fp.process_events(evs_fp)
            self.assertEqual(d_fp.text, f"כן{punct} לגמרי ")
            self.assertEqual(d_fp.layout, "il")

        # Backspace after 'aung? ' cleanly pops Space then '?' and restores 'aung' into word buffer
        d_qbs, dm_qbs = self._make_daemon("us")
        evs_qbs = _tap_keystrokes(d_qbs, string_to_keystrokes("aung?", "us"), trailing_space=True)
        evs_qbs += [
            d_qbs.physical_event(KEY_BACKSPACE, 1),
            d_qbs.physical_event(KEY_BACKSPACE, 0),
            d_qbs.physical_event(KEY_BACKSPACE, 1),
            d_qbs.physical_event(KEY_BACKSPACE, 0),
        ]
        dm_qbs.process_events(evs_qbs)
        self.assertEqual(d_qbs.text, "aung")
        self.assertEqual(len(dm_qbs._word_buf), 4)

        # Reports #3 & #4: "'גטצ" ('wdym' typed in Hebrew) switches on Space, '?', and idle pause
        d_wd, dm_wd = self._make_daemon("il")
        dm_wd.process_events(_tap_keystrokes(d_wd, string_to_keystrokes("wdym?", "us"), trailing_space=True))
        self.assertEqual(d_wd.text, "wdym? ")
        self.assertEqual(d_wd.layout, "us")

        d_wdi, dm_wdi = self._make_daemon("il")
        dm_wdi.process_events(_tap_keystrokes(d_wdi, string_to_keystrokes("wdym", "us"), trailing_space=False))
        self.assertTrue(dm_wdi._try_idle_correction(now=dm_wdi._last_key_time + 0.40))
        self.assertEqual(d_wdi.text, "wdym")
        self.assertEqual(d_wdi.layout, "us")

        # Report #5: Hebrew gershayim-dropped acronym 'שתפ' (שת"פ) MUST stay untouched (not 'שפת')
        d_sh, dm_sh = self._make_daemon("il")
        for w in ("אני", "סקרן", "איפה", "יכול", "להיות"):
            dm_sh.process_events(_tap_keystrokes(d_sh, string_to_keystrokes(w, "il"), trailing_space=True))
        dm_sh.process_events(_tap_keystrokes(d_sh, string_to_keystrokes("שתפ", "il"), trailing_space=False))
        dm_sh.process_events([d_sh.physical_event(KEY_ENTER, 1), d_sh.physical_event(KEY_ENTER, 0)])
        self.assertEqual(d_sh.text, "אני סקרן איפה יכול להיות שתפ\n")

        # Report #3: Hebrew low-Zipf high-frequency adjacent swap ('לגיב' -> 'לגבי')
        d_lg, dm_lg = self._make_daemon("il")
        for w in ("בודק", "לגיב", "השגיאה"):
            dm_lg.process_events(_tap_keystrokes(d_lg, string_to_keystrokes(w, "il"), trailing_space=True))
        dm_lg.process_events(_tap_keystrokes(d_lg, string_to_keystrokes("בהתחלה", "il"), trailing_space=False))
        dm_lg.process_events([d_lg.physical_event(KEY_ENTER, 1), d_lg.physical_event(KEY_ENTER, 0)])
        self.assertEqual(d_lg.text, "בודק לגבי השגיאה בהתחלה\n")

        # Report #6: 'euk' ('קול') switches on 350ms idle pause, while typing 'eukaryotic' fast stays English
        d_euk, dm_euk = self._make_daemon("us")
        dm_euk.process_events(_tap_keystrokes(d_euk, string_to_keystrokes("euk", "us"), trailing_space=False))
        self.assertEqual(d_euk.text, "euk")
        self.assertTrue(dm_euk._try_idle_correction(now=dm_euk._last_key_time + 0.40))
        self.assertEqual(d_euk.text, "קול")
        self.assertEqual(d_euk.layout, "il")

        d_euk2, dm_euk2 = self._make_daemon("us")
        dm_euk2.process_events(_tap_keystrokes(d_euk2, string_to_keystrokes("eukaryotic", "us"), trailing_space=True))
        self.assertEqual(d_euk2.text, "eukaryotic ")
        self.assertEqual(d_euk2.layout, "us")

        # Report #1: idle pause fixes "don't oveffit)" -> "don't overfit)" (7-char attested compound adj-key sub)
        d_ov, dm_ov = self._make_daemon("us")
        dm_ov.process_events(
            _tap_keystrokes(d_ov, string_to_keystrokes("don't", "us"), trailing_space=True)
            + _tap_keystrokes(d_ov, string_to_keystrokes("oveffit)", "us"), trailing_space=False)
        )
        self.assertTrue(dm_ov._try_idle_correction(now=dm_ov._last_key_time + 0.40))
        self.assertEqual(d_ov.text, "don't overfit)")

        # Report #2: Space-before-final-letter rollover after trailing-omit fix
        # ('they suppor twebhhook, ' -> 'they support webhook, ', and idle 'they suppor twebhhook.' -> 'they support webhook.'),
        # while valid 't'-words ('they suppor the ', 'they suppor tissues ') and paused starts stay untouched.
        d_wh1, dm_wh1 = self._make_daemon("us")
        dm_wh1.process_events(
            _tap_keystrokes(d_wh1, string_to_keystrokes("they", "us"), trailing_space=True)
            + _tap_keystrokes(d_wh1, string_to_keystrokes("suppor", "us"), trailing_space=True)
            + _tap_keystrokes(d_wh1, string_to_keystrokes("twebhhook,", "us"), trailing_space=True)
        )
        self.assertEqual(d_wh1.text, "they support webhook, ")

        d_wh2, dm_wh2 = self._make_daemon("us")
        dm_wh2.process_events(
            _tap_keystrokes(d_wh2, string_to_keystrokes("they", "us"), trailing_space=True)
            + _tap_keystrokes(d_wh2, string_to_keystrokes("suppor", "us"), trailing_space=True)
            + _tap_keystrokes(d_wh2, string_to_keystrokes("twebhhook.", "us"), trailing_space=False)
        )
        self.assertTrue(dm_wh2._try_idle_correction(now=dm_wh2._last_key_time + 0.40))
        self.assertEqual(d_wh2.text, "they support webhook.")

        for safe_next in ("the", "tissues"):
            d_whs, dm_whs = self._make_daemon("us")
            dm_whs.process_events(
                _tap_keystrokes(d_whs, string_to_keystrokes("they", "us"), trailing_space=True)
                + _tap_keystrokes(d_whs, string_to_keystrokes("suppor", "us"), trailing_space=True)
                + _tap_keystrokes(d_whs, string_to_keystrokes(safe_next, "us"), trailing_space=True)
            )
            self.assertEqual(d_whs.text, f"they support {safe_next} ")

        # Delayed (> 0.65s) start of next word after trailing-omit fix must NOT strip leaked prefix
        d_whd, dm_whd = self._make_daemon("us")
        dm_whd.process_events(
            _tap_keystrokes(d_whd, string_to_keystrokes("suppor", "us"), trailing_space=True)
        )
        dm_whd._word_chain[-1].timestamp -= 1.0
        dm_whd.process_events(
            _tap_keystrokes(d_whd, string_to_keystrokes("twebhook", "us"), trailing_space=True)
        )
        self.assertEqual(d_whd.text, "support twebhook ")

        # Report #3: 'webhhok. ' -> 'webhook. ' (shifted double-letter), while incomplete 'webhho ' stays untouched
        d_w3, dm_w3 = self._make_daemon("us")
        dm_w3.process_events(
            _tap_keystrokes(d_w3, string_to_keystrokes("webhho", "us"), trailing_space=True)
            + _tap_keystrokes(d_w3, string_to_keystrokes("webhhok.", "us"), trailing_space=True)
        )
        self.assertEqual(d_w3.text, "webhho webhook. ")

        # Reports #4 & #5: 'nitzan wrote in gtibhu ' -> 'nitzan wrote in github ',
        # 'that, whwy didn't ' -> 'that, why didn't '
        d_r45, dm_r45 = self._make_daemon("us")
        for w45 in ("nitzan", "wrote", "in", "gtibhu", "that,", "whwy", "didn't"):
            dm_r45.process_events(_tap_keystrokes(d_r45, string_to_keystrokes(w45, "us"), trailing_space=True))
        self.assertEqual(d_r45.text, "nitzan wrote in github that, why didn't ")

        # Report #1 & #2: space-shift overriding single-word omit/repeat when w1 is broken
        # ('claire justm anages her susbcirtiopsn ' -> 'claire just manages her subscriptions ',
        # 'thisp roblem ' -> 'this problem ', 'abou tthe ' -> 'about the '),
        # while valid previous words ('your esponse ', 'its ervice ', 'no tthe ') stay protected.
        d_jm, dm_jm = self._make_daemon("us")
        for wjm in ("assuming", "claire", "justm", "anages", "her", "susbcirtiopsn"):
            dm_jm.process_events(_tap_keystrokes(d_jm, string_to_keystrokes(wjm, "us"), trailing_space=True))
        self.assertEqual(d_jm.text, "assuming claire just manages her subscriptions ")

        # Idle-pause versions of both reports: 'claire justm anages' -> 'claire just manages',
        # 'her susbcirtiopsn' -> 'her subscriptions' (trailing 'ns'->'sn' rollover),
        # and 'your esponse' on idle pause must NOT corrupt 'your' -> 'you'.
        d_jmi, dm_jmi = self._make_daemon("us")
        dm_jmi.process_events(
            _tap_keystrokes(d_jmi, string_to_keystrokes("claire", "us"), trailing_space=True)
            + _tap_keystrokes(d_jmi, string_to_keystrokes("justm", "us"), trailing_space=True)
            + _tap_keystrokes(d_jmi, string_to_keystrokes("anages", "us"), trailing_space=False)
        )
        self.assertTrue(dm_jmi._try_idle_correction(now=dm_jmi._last_key_time + 0.40))
        self.assertEqual(d_jmi.text, "claire just manages")

        d_subi, dm_subi = self._make_daemon("us")
        dm_subi.process_events(
            _tap_keystrokes(d_subi, string_to_keystrokes("her", "us"), trailing_space=True)
            + _tap_keystrokes(d_subi, string_to_keystrokes("susbcirtiopsn", "us"), trailing_space=False)
        )
        self.assertTrue(dm_subi._try_idle_correction(now=dm_subi._last_key_time + 0.40))
        self.assertEqual(d_subi.text, "her subscriptions")

        d_ss_more, dm_ss_more = self._make_daemon("us")
        for wsm in ("thisp", "roblem", "abou", "tthe", "your", "esponse", "its", "ervice", "no", "tthe"):
            dm_ss_more.process_events(_tap_keystrokes(d_ss_more, string_to_keystrokes(wsm, "us"), trailing_space=True))
        self.assertEqual(d_ss_more.text, "this problem about the your response its service no the ")

        d_yr, dm_yr = self._make_daemon("us")
        dm_yr.process_events(
            _tap_keystrokes(d_yr, string_to_keystrokes("your", "us"), trailing_space=True)
            + _tap_keystrokes(d_yr, string_to_keystrokes("esponse", "us"), trailing_space=False)
        )
        self.assertFalse(dm_yr._try_idle_correction(now=dm_yr._last_key_time + 0.40))
        self.assertEqual(d_yr.text, "your esponse")

    def test_late_shift_symbol_rollover_and_safety(self) -> None:
        """Hardware-timed inverted Shift+symbol chord (e.g. pressing KEY_0 6ms before RightShift
        while KEY_0 is still held, then releasing Shift unused) fixes 'issue0' -> 'issue)' in
        pass-through mode, while never touching 'var0A', sequential 'var0' + delayed Shift,
        Shift+Enter, or Hebrew letter keys."""
        # 1) Exact Report #4 replay: "(could be a general issue0" with KEY_0 6ms before RightShift
        d, dm = self._make_daemon("us")
        evs = _tap_keystrokes(d, string_to_keystrokes("(could", "us"), trailing_space=True)
        for w in ("be", "a", "general"):
            evs += _tap_keystrokes(d, string_to_keystrokes(w, "us"), trailing_space=True)
        evs += _tap_keystrokes(d, string_to_keystrokes("issue", "us"), trailing_space=False)
        evs += [
            RawKeyEvent(code=KEY_0, value=1, timestamp=57.592, is_pointer=False, device_name="sim"),
            RawKeyEvent(code=KEY_RIGHTSHIFT, value=1, timestamp=57.598, is_pointer=False, device_name="sim"),
            RawKeyEvent(code=KEY_0, value=0, timestamp=57.689, is_pointer=False, device_name="sim"),
            RawKeyEvent(code=KEY_RIGHTSHIFT, value=0, timestamp=57.697, is_pointer=False, device_name="sim"),
            RawKeyEvent(code=KEY_ENTER, value=1, timestamp=57.855, is_pointer=False, device_name="sim"),
            RawKeyEvent(code=KEY_ENTER, value=0, timestamp=57.945, is_pointer=False, device_name="sim"),
        ]
        dm.process_events(evs)
        self.assertEqual(d.text, "(could be a general issue)\n")
        self.assertTrue(dm.enabled)

        # 2) Shift released slightly before symbol key also fixes ('hello1' -> 'hello!')
        d2, dm2 = self._make_daemon("us")
        evs2 = _tap_keystrokes(d2, string_to_keystrokes("hello", "us"), trailing_space=False)
        evs2 += [
            RawKeyEvent(code=KEY_1, value=1, timestamp=10.000, is_pointer=False, device_name="sim"),
            RawKeyEvent(code=KEY_LEFTSHIFT, value=1, timestamp=10.012, is_pointer=False, device_name="sim"),
            RawKeyEvent(code=KEY_LEFTSHIFT, value=0, timestamp=10.060, is_pointer=False, device_name="sim"),
            RawKeyEvent(code=KEY_1, value=0, timestamp=10.080, is_pointer=False, device_name="sim"),
        ]
        dm2.process_events(evs2)
        self.assertEqual(d2.text, "hello!")

        # 3) Safety: 'var0' followed immediately by Shift+A ('var0A') — Shift WAS used for 'A'!
        d3, dm3 = self._make_daemon("us")
        evs3 = _tap_keystrokes(d3, string_to_keystrokes("var", "us"), trailing_space=False)
        evs3 += [
            RawKeyEvent(code=KEY_0, value=1, timestamp=20.000, is_pointer=False, device_name="sim"),
            RawKeyEvent(code=KEY_RIGHTSHIFT, value=1, timestamp=20.008, is_pointer=False, device_name="sim"),
            RawKeyEvent(code=KEY_A, value=1, timestamp=20.050, is_pointer=False, device_name="sim"),
            RawKeyEvent(code=KEY_0, value=0, timestamp=20.060, is_pointer=False, device_name="sim"),
            RawKeyEvent(code=KEY_A, value=0, timestamp=20.090, is_pointer=False, device_name="sim"),
            RawKeyEvent(code=KEY_RIGHTSHIFT, value=0, timestamp=20.110, is_pointer=False, device_name="sim"),
        ]
        dm3.process_events(evs3)
        self.assertEqual(d3.text, "var0A")

        # 4) Safety: 'var0' then KEY_0 released then Shift tapped 100ms later -> stays 'var0'
        d4, dm4 = self._make_daemon("us")
        evs4 = _tap_keystrokes(d4, string_to_keystrokes("var", "us"), trailing_space=False)
        evs4 += [
            RawKeyEvent(code=KEY_0, value=1, timestamp=30.000, is_pointer=False, device_name="sim"),
            RawKeyEvent(code=KEY_0, value=0, timestamp=30.050, is_pointer=False, device_name="sim"),
            RawKeyEvent(code=KEY_RIGHTSHIFT, value=1, timestamp=30.150, is_pointer=False, device_name="sim"),
            RawKeyEvent(code=KEY_RIGHTSHIFT, value=0, timestamp=30.200, is_pointer=False, device_name="sim"),
        ]
        dm4.process_events(evs4)
        self.assertEqual(d4.text, "var0")

        # 5) Safety: 'var0' + Shift + Shift+Enter while Shift still held -> stays 'var0\n'
        d5, dm5 = self._make_daemon("us")
        evs5 = _tap_keystrokes(d5, string_to_keystrokes("var", "us"), trailing_space=False)
        evs5 += [
            RawKeyEvent(code=KEY_0, value=1, timestamp=40.000, is_pointer=False, device_name="sim"),
            RawKeyEvent(code=KEY_RIGHTSHIFT, value=1, timestamp=40.006, is_pointer=False, device_name="sim"),
            RawKeyEvent(code=KEY_0, value=0, timestamp=40.050, is_pointer=False, device_name="sim"),
            RawKeyEvent(code=KEY_ENTER, value=1, timestamp=40.070, is_pointer=False, device_name="sim"),
            RawKeyEvent(code=KEY_ENTER, value=0, timestamp=40.110, is_pointer=False, device_name="sim"),
            RawKeyEvent(code=KEY_RIGHTSHIFT, value=0, timestamp=40.130, is_pointer=False, device_name="sim"),
        ]
        dm5.process_events(evs5)
        self.assertEqual(d5.text, "var0\n")

        # 6) Safety: Hebrew letter key KEY_COMMA ('ת') with late Shift stays 'ת' (never becomes '>')
        d6, dm6 = self._make_daemon("il")
        ks_tav = string_to_keystrokes("ת", "il")[0]
        evs6 = [
            RawKeyEvent(code=ks_tav.code, value=1, timestamp=50.000, is_pointer=False, device_name="sim"),
            RawKeyEvent(code=KEY_RIGHTSHIFT, value=1, timestamp=50.006, is_pointer=False, device_name="sim"),
            RawKeyEvent(code=ks_tav.code, value=0, timestamp=50.060, is_pointer=False, device_name="sim"),
            RawKeyEvent(code=KEY_RIGHTSHIFT, value=0, timestamp=50.080, is_pointer=False, device_name="sim"),
        ]
        dm6.process_events(evs6)
        self.assertEqual(d6.text, "ת")

        # Poisoned buffer after Backspace must NEVER unpoison mid-word (Report #18 regression:
        # typing 'hjere' starting <0.45s after BS must stay poisoned through the whole word
        # rather than recording only the tail 're' once 0.45s elapses mid-word).
        d_ps, dm_ps = self._make_daemon("us")
        d_ps.text = "keep "
        dm_ps.process_events([
            d_ps.physical_event(KEY_BACKSPACE, 1),
            d_ps.physical_event(KEY_BACKSPACE, 0),
        ])
        self.assertTrue(dm_ps._buf_poisoned)
        # First 3 letters typed quickly (<0.45s after BS) stay poisoned
        dm_ps.process_events(_tap_keystrokes(d_ps, string_to_keystrokes("hje", "us"), trailing_space=False))
        self.assertTrue(dm_ps._buf_poisoned)
        self.assertEqual(dm_ps._word_buf, [])
        # Simulate >0.5s elapsing before the remaining letters 're': must STILL stay poisoned!
        dm_ps._last_bs_time -= 0.60
        dm_ps.process_events(_tap_keystrokes(d_ps, string_to_keystrokes("re", "us"), trailing_space=False))
        self.assertTrue(dm_ps._buf_poisoned)
        self.assertEqual(dm_ps._word_buf, [])

        # 5) Stale double space (>10s pause) does not collapse unexpectedly
        desktop4, daemon4 = self._make_daemon("us")
        daemon4.process_events(
            _tap_keystrokes(desktop4, string_to_keystrokes("hello", "us"), trailing_space=True)
            + self._type_spaces(desktop4, 1)
        )
        daemon4._extra_space_at -= 15.0
        daemon4.process_events(
            _tap_keystrokes(desktop4, string_to_keystrokes("world", "us"), trailing_space=True)
        )
        self.assertEqual(desktop4.text, "hello  world ")

    def test_typo_undo_suppresses_recorrection_in_session(self) -> None:
        """If the user undoes a minor typo fix (Backspace >= 2 into the word, Ctrl+Backspace,
        Ctrl+Z, or repositioning/clicking back to re-type the original word), never fight them
        by re-correcting it. Backspacing 1 space for punctuation or backspacing inside the NEXT
        word must NOT suppress."""
        # 1) Backspace into corrected word ('swtich ' -> 'switch ' -> Backspace x7 -> 'swtich ') suppresses it
        desktop, daemon = self._make_daemon("us")
        daemon.process_events(_tap_keystrokes(desktop, string_to_keystrokes("swtich", "us"), trailing_space=True))
        self.assertEqual(desktop.text, "switch ")
        bs_evs = []
        for _ in range(7):
            bs_evs.append(desktop.physical_event(KEY_BACKSPACE, 1))
            bs_evs.append(desktop.physical_event(KEY_BACKSPACE, 0))
        daemon.process_events(bs_evs)
        self.assertEqual(desktop.text, "")
        daemon.process_events(_tap_keystrokes(desktop, string_to_keystrokes("swtich", "us"), trailing_space=True))
        self.assertEqual(desktop.text, "swtich ")
        # Later in the session (after other words), 'swtich' remains suppressed
        daemon.process_events(_tap_keystrokes(desktop, string_to_keystrokes("and", "us"), trailing_space=True))
        daemon.process_events(_tap_keystrokes(desktop, string_to_keystrokes("swtich", "us"), trailing_space=True))
        self.assertEqual(desktop.text, "swtich and swtich ")

        # 2) Ctrl+Z immediately after typo fix suppresses it
        desktop2, daemon2 = self._make_daemon("us")
        daemon2.process_events(_tap_keystrokes(desktop2, string_to_keystrokes("hellp", "us"), trailing_space=True))
        self.assertEqual(desktop2.text, "help ")
        daemon2.process_events([
            desktop2.physical_event(KEY_LEFTCTRL, 1),
            desktop2.physical_event(KEY_Z, 1),
            desktop2.physical_event(KEY_Z, 0),
            desktop2.physical_event(KEY_LEFTCTRL, 0),
        ])
        desktop2.text = ""
        daemon2.process_events(_tap_keystrokes(desktop2, string_to_keystrokes("hellp", "us"), trailing_space=True))
        self.assertEqual(desktop2.text, "hellp ")

        # 3) Immediate re-type without Backspace (e.g., mouse-selected & overwritten) suppresses it
        desktop3, daemon3 = self._make_daemon("us")
        daemon3.process_events(_tap_keystrokes(desktop3, string_to_keystrokes("swtich", "us"), trailing_space=True))
        self.assertEqual(desktop3.text, "switch ")
        daemon3.process_events([
            desktop3.physical_event(BTN_LEFT, 1),
            desktop3.physical_event(BTN_LEFT, 0),
        ])
        desktop3.text = ""
        daemon3.process_events(_tap_keystrokes(desktop3, string_to_keystrokes("swtich", "us"), trailing_space=True))
        self.assertEqual(desktop3.text, "swtich ")

        # 3b) Clicking back AFTER typing other words still suppresses the recently fixed word
        desktop3b, daemon3b = self._make_daemon("us")
        daemon3b.process_events(_tap_keystrokes(desktop3b, string_to_keystrokes("swtich", "us"), trailing_space=True))
        daemon3b.process_events(_tap_keystrokes(desktop3b, string_to_keystrokes("hello", "us"), trailing_space=True))
        self.assertEqual(desktop3b.text, "switch hello ")
        daemon3b.process_events([
            desktop3b.physical_event(BTN_LEFT, 1),
            desktop3b.physical_event(BTN_LEFT, 0),
        ])
        desktop3b.text = ""
        daemon3b.process_events(_tap_keystrokes(desktop3b, string_to_keystrokes("swtich", "us"), trailing_space=True))
        self.assertEqual(desktop3b.text, "swtich ")

        # 3c) Report #5: clicking/editing to start a NEW sentence and typing 2+ unrelated words
        # before accidentally making the same typo ('אינ') again must NOT falsely suppress it
        desktop3c, daemon3c = self._make_daemon("il")
        daemon3c.process_events(_tap_keystrokes(desktop3c, string_to_keystrokes("אינ", "il"), trailing_space=True))
        self.assertEqual(desktop3c.text, "אני ")
        daemon3c.process_events([
            desktop3c.physical_event(BTN_LEFT, 1),
            desktop3c.physical_event(BTN_LEFT, 0),
        ])
        desktop3c.text = ""
        for w in ("רוצה", "לשלוח", "אינ"):
            daemon3c.process_events(_tap_keystrokes(desktop3c, string_to_keystrokes(w, "il"), trailing_space=True))
        self.assertEqual(desktop3c.text, "רוצה לשלוח אני ")

        # 4) Backspacing inside the NEXT word must NOT suppress the previous fixed word
        desktop4, daemon4 = self._make_daemon("us")
        daemon4.process_events(_tap_keystrokes(desktop4, string_to_keystrokes("teh", "us"), trailing_space=True))
        self.assertEqual(desktop4.text, "the ")
        evs4 = _tap_keystrokes(desktop4, string_to_keystrokes("caz", "us"), trailing_space=False)
        for _ in range(2):
            evs4.append(desktop4.physical_event(KEY_BACKSPACE, 1))
            evs4.append(desktop4.physical_event(KEY_BACKSPACE, 0))
        evs4 += _tap_keystrokes(desktop4, string_to_keystrokes("at", "us"), trailing_space=True)
        evs4 += _tap_keystrokes(desktop4, string_to_keystrokes("teh", "us"), trailing_space=True)
        daemon4.process_events(evs4)
        self.assertEqual(desktop4.text, "the cat the ")

        # 5) Single Backspace to attach punctuation (', ') must NOT suppress 'teh'
        desktop5, daemon5 = self._make_daemon("us")
        daemon5.process_events(_tap_keystrokes(desktop5, string_to_keystrokes("teh", "us"), trailing_space=True))
        self.assertEqual(desktop5.text, "the ")
        evs5 = [
            desktop5.physical_event(KEY_BACKSPACE, 1),
            desktop5.physical_event(KEY_BACKSPACE, 0),
        ]
        evs5 += _tap_keystrokes(desktop5, string_to_keystrokes(",", "us"), trailing_space=True)
        evs5 += _tap_keystrokes(desktop5, string_to_keystrokes("teh", "us"), trailing_space=True)
        daemon5.process_events(evs5)
        self.assertEqual(desktop5.text, "the, the ")

        # 6) Transliterated Hebrew names in English ('elad:', 'itay', 'liad') are never altered
        desktop6, daemon6 = self._make_daemon("us")
        for w in ("elad:", "itay", "liad", "beseder"):
            daemon6.process_events(_tap_keystrokes(desktop6, string_to_keystrokes(w, "us"), trailing_space=True))
        self.assertEqual(desktop6.text, "elad: itay liad beseder ")

    def test_simultaneous_same_finger_mash_typo_fix_and_safety(self) -> None:
        """Report #1 replay: pressing same-finger adjacent keys ('r'+'t') <=30ms apart while
        the first key is still held ('secrtion') fixes to 'section' on both idle pause and Space,
        whereas sequential or slow (>30ms) typing preserves 'secretion' and Backspace prunes state."""
        def _build_secrtion_events(desktop, r_t_gap_s: float, overlap: bool, trailing_space: bool):
            evs = []
            ts = 100.0
            for ch in "sec":
                ks = string_to_keystrokes(ch, "us")[0]
                evs.append(RawKeyEvent(code=ks.code, value=1, timestamp=ts, is_pointer=False, device_name="sim"))
                evs.append(RawKeyEvent(code=ks.code, value=0, timestamp=ts + 0.05, is_pointer=False, device_name="sim"))
                ts += 0.10
            ks_r = string_to_keystrokes("r", "us")[0]
            ks_t = string_to_keystrokes("t", "us")[0]
            if overlap:
                evs.append(RawKeyEvent(code=ks_r.code, value=1, timestamp=ts, is_pointer=False, device_name="sim"))
                evs.append(RawKeyEvent(code=ks_t.code, value=1, timestamp=ts + r_t_gap_s, is_pointer=False, device_name="sim"))
                evs.append(RawKeyEvent(code=ks_t.code, value=0, timestamp=ts + r_t_gap_s + 0.06, is_pointer=False, device_name="sim"))
                evs.append(RawKeyEvent(code=ks_r.code, value=0, timestamp=ts + r_t_gap_s + 0.08, is_pointer=False, device_name="sim"))
                ts += r_t_gap_s + 0.12
            else:
                evs.append(RawKeyEvent(code=ks_r.code, value=1, timestamp=ts, is_pointer=False, device_name="sim"))
                evs.append(RawKeyEvent(code=ks_r.code, value=0, timestamp=ts + 0.04, is_pointer=False, device_name="sim"))
                ts += r_t_gap_s
                evs.append(RawKeyEvent(code=ks_t.code, value=1, timestamp=ts, is_pointer=False, device_name="sim"))
                evs.append(RawKeyEvent(code=ks_t.code, value=0, timestamp=ts + 0.05, is_pointer=False, device_name="sim"))
                ts += 0.10
            for ch in "ion":
                ks = string_to_keystrokes(ch, "us")[0]
                evs.append(RawKeyEvent(code=ks.code, value=1, timestamp=ts, is_pointer=False, device_name="sim"))
                evs.append(RawKeyEvent(code=ks.code, value=0, timestamp=ts + 0.05, is_pointer=False, device_name="sim"))
                ts += 0.10
            if trailing_space:
                evs.append(RawKeyEvent(code=KEY_SPACE, value=1, timestamp=ts, is_pointer=False, device_name="sim"))
                evs.append(RawKeyEvent(code=KEY_SPACE, value=0, timestamp=ts + 0.04, is_pointer=False, device_name="sim"))
            return evs

        # 1) Exact Report #1 idle pause: 'rewrite this secrtion' with 6ms overlapping r+t -> 'section'
        d1, dm1 = self._make_daemon("us")
        evs1 = []
        for w in ("rewrite", "this"):
            evs1 += _tap_keystrokes(d1, string_to_keystrokes(w, "us"), trailing_space=True)
        evs1 += _build_secrtion_events(d1, r_t_gap_s=0.006, overlap=True, trailing_space=False)
        dm1.process_events(evs1)
        self.assertEqual(d1.text, "rewrite this secrtion")
        self.assertTrue(dm1._try_idle_correction(now=dm1._last_key_time + 0.40))
        self.assertEqual(d1.text, "rewrite this section")

        # 2) Same 6ms overlapping r+t mash followed by Space -> 'section ' (never 'secretion ')
        d2, dm2 = self._make_daemon("us")
        evs2 = _tap_keystrokes(d2, string_to_keystrokes("this", "us"), trailing_space=True)
        evs2 += _build_secrtion_events(d2, r_t_gap_s=0.006, overlap=True, trailing_space=True)
        dm2.process_events(evs2)
        self.assertEqual(d2.text, "this section ")

        # 3) Safety: sequential non-overlapping r->t (80ms apart) preserves omission 'secretion ' on Space
        #    and does not misfire 'section' on idle pause
        d3, dm3 = self._make_daemon("us")
        evs3 = _tap_keystrokes(d3, string_to_keystrokes("hormone", "us"), trailing_space=True)
        evs3 += _build_secrtion_events(d3, r_t_gap_s=0.080, overlap=False, trailing_space=False)
        dm3.process_events(evs3)
        self.assertFalse(dm3._try_idle_correction(now=dm3._last_key_time + 0.40))
        self.assertEqual(d3.text, "hormone secrtion")
        dm3.process_events([
            RawKeyEvent(code=KEY_SPACE, value=1, timestamp=105.0, is_pointer=False, device_name="sim"),
            RawKeyEvent(code=KEY_SPACE, value=0, timestamp=105.04, is_pointer=False, device_name="sim"),
        ])
        self.assertEqual(d3.text, "hormone secretion ")

        # 4) Safety: slow overlapping r->t (50ms > 30ms threshold) does NOT trigger mash insert
        d4, dm4 = self._make_daemon("us")
        dm4.process_events(_build_secrtion_events(d4, r_t_gap_s=0.050, overlap=True, trailing_space=True))
        self.assertEqual(d4.text, "secretion ")

        # 5) Safety: Backspace past a mashed key prunes _word_mash_pairs cleanly
        d5, dm5 = self._make_daemon("us")
        evs5 = _build_secrtion_events(d5, r_t_gap_s=0.006, overlap=True, trailing_space=False)[:10]
        # Above slice covers 'sec' (6 evs) + r down, t down, t up, r up -> 'secrt' with mash (3, 4)
        dm5.process_events(evs5)
        self.assertEqual(dm5._word_mash_pairs, [(3, 4)])
        dm5.process_events([
            RawKeyEvent(code=KEY_BACKSPACE, value=1, timestamp=102.0, is_pointer=False, device_name="sim"),
            RawKeyEvent(code=KEY_BACKSPACE, value=0, timestamp=102.04, is_pointer=False, device_name="sim"),
        ])
        self.assertEqual(dm5._word_mash_pairs, [])

    def test_bounced_lead_echo_after_space_fix_and_safety(self) -> None:
        """Report #2 replay: a <=35ms bounced echo of the previous word's final key pressed
        while Space is still held ('the eheader' -> 'the header') fixes on Space and idle pause,
        while normal holds (>35ms), post-Space taps, non-matching prev endings, Title/UPPER/code
        tokens, real words, and backspaced retypes stay untouched."""
        def _build_pair_events(
            prev_word: str,
            first_ch: str,
            rest_word: str,
            *,
            space_held_during_first: bool,
            first_hold_s: float,
            space_to_first_s: float = 0.114,
            trailing_space: bool = True,
        ) -> List[RawKeyEvent]:
            evs: List[RawKeyEvent] = []
            ts = 100.0
            for ch in prev_word[:-1]:
                ks = string_to_keystrokes(ch, "us")[0]
                evs.append(RawKeyEvent(code=ks.code, value=1, timestamp=ts, is_pointer=False, device_name="sim"))
                evs.append(RawKeyEvent(code=ks.code, value=0, timestamp=ts + 0.08, is_pointer=False, device_name="sim"))
                ts += 0.09
            # Final key of prev_word overlaps Space down as in Report #2
            ks_last = string_to_keystrokes(prev_word[-1], "us")[0]
            evs.append(RawKeyEvent(code=ks_last.code, value=1, timestamp=ts, is_pointer=False, device_name="sim"))
            sp_down = ts + 0.076
            evs.append(RawKeyEvent(code=KEY_SPACE, value=1, timestamp=sp_down, is_pointer=False, device_name="sim"))
            evs.append(RawKeyEvent(code=ks_last.code, value=0, timestamp=sp_down + 0.021, is_pointer=False, device_name="sim"))

            ks_first = string_to_keystrokes(first_ch, "us")[0]
            if space_held_during_first:
                first_down = sp_down + space_to_first_s
                first_up = first_down + first_hold_s
                sp_up = first_up + 0.008
                if ks_first.shift:
                    evs.append(RawKeyEvent(code=KEY_LEFTSHIFT, value=1, timestamp=first_down - 0.005, is_pointer=False, device_name="sim"))
                evs.append(RawKeyEvent(code=ks_first.code, value=1, timestamp=first_down, is_pointer=False, device_name="sim"))
                evs.append(RawKeyEvent(code=ks_first.code, value=0, timestamp=first_up, is_pointer=False, device_name="sim"))
                if ks_first.shift:
                    evs.append(RawKeyEvent(code=KEY_LEFTSHIFT, value=0, timestamp=first_up + 0.002, is_pointer=False, device_name="sim"))
                evs.append(RawKeyEvent(code=KEY_SPACE, value=0, timestamp=sp_up, is_pointer=False, device_name="sim"))
                ts = sp_up + 0.005
            else:
                sp_up = sp_down + 0.060
                evs.append(RawKeyEvent(code=KEY_SPACE, value=0, timestamp=sp_up, is_pointer=False, device_name="sim"))
                first_down = sp_up + 0.030
                first_up = first_down + first_hold_s
                evs.append(RawKeyEvent(code=ks_first.code, value=1, timestamp=first_down, is_pointer=False, device_name="sim"))
                evs.append(RawKeyEvent(code=ks_first.code, value=0, timestamp=first_up, is_pointer=False, device_name="sim"))
                ts = first_up + 0.020

            for ch in rest_word:
                ks = string_to_keystrokes(ch, "us")[0]
                evs.append(RawKeyEvent(code=ks.code, value=1, timestamp=ts, is_pointer=False, device_name="sim"))
                evs.append(RawKeyEvent(code=ks.code, value=0, timestamp=ts + 0.07, is_pointer=False, device_name="sim"))
                ts += 0.09
            if trailing_space:
                evs.append(RawKeyEvent(code=KEY_SPACE, value=1, timestamp=ts, is_pointer=False, device_name="sim"))
                evs.append(RawKeyEvent(code=KEY_SPACE, value=0, timestamp=ts + 0.05, is_pointer=False, device_name="sim"))
            return evs

        # 1) Exact Report #2 timing: 'the eheader ' -> 'the header ' (24ms bounce while Space held)
        d1, dm1 = self._make_daemon("us")
        dm1.process_events(
            _build_pair_events(
                "the", "e", "header", space_held_during_first=True, first_hold_s=0.024, trailing_space=True
            )
        )
        self.assertEqual(d1.text, "the header ")

        # 2) Same 24ms Space-held bounce also fixes cleanly on idle pause (without trailing Space)
        d2, dm2 = self._make_daemon("us")
        dm2.process_events(
            _build_pair_events(
                "the", "e", "header", space_held_during_first=True, first_hold_s=0.024, trailing_space=False
            )
        )
        self.assertEqual(d2.text, "the eheader")
        self.assertTrue(dm2._try_idle_correction(now=dm2._last_key_time + 0.40))
        self.assertEqual(d2.text, "the header")

        # 3) Safety: deliberate normal hold (60ms > 35ms) while Space held keeps 'the eheader '
        d3, dm3 = self._make_daemon("us")
        dm3.process_events(
            _build_pair_events(
                "the", "e", "header", space_held_during_first=True, first_hold_s=0.060, trailing_space=True
            )
        )
        self.assertEqual(d3.text, "the eheader ")

        # 4) Safety: fast 24ms tap AFTER Space was already released keeps 'the eheader '
        d4, dm4 = self._make_daemon("us")
        dm4.process_events(
            _build_pair_events(
                "the", "e", "header", space_held_during_first=False, first_hold_s=0.024, trailing_space=True
            )
        )
        self.assertEqual(d4.text, "the eheader ")

        # 5) Safety: prev word ends in a different letter ('this' != 'e') keeps 'this eheader '
        d5, dm5 = self._make_daemon("us")
        dm5.process_events(
            _build_pair_events(
                "this", "e", "header", space_held_during_first=True, first_hold_s=0.024, trailing_space=True
            )
        )
        self.assertEqual(d5.text, "this eheader ")

        # 6) Safety: real words, TitleCase, and deliberate code identifiers stay untouched
        for prev_w, ch0, rest_w, hold_s in [
            ("the", "e", "book", 0.024),
            ("the", "E", "header", 0.024),
            ("use", "e", "poll", 0.024),
            ("of", "f", "stat", 0.060),
            ("calc", "c", "time", 0.060),
        ]:
            ds, dms = self._make_daemon("us")
            dms.process_events(
                _build_pair_events(
                    prev_w, ch0, rest_w, space_held_during_first=True, first_hold_s=hold_s, trailing_space=True
                )
            )
            self.assertEqual(ds.text, f"{prev_w} {ch0}{rest_w} ")

        # 7) Safety: Backspace deleting the bounced 'e' clears bounce state before retyping 'eheader'
        d7, dm7 = self._make_daemon("us")
        evs_prefix = _build_pair_events(
            "the", "e", "", space_held_during_first=True, first_hold_s=0.024, trailing_space=False
        )
        dm7.process_events(evs_prefix)
        self.assertTrue(dm7._word_lead_echo_bounced)
        dm7.process_events([
            RawKeyEvent(code=KEY_BACKSPACE, value=1, timestamp=105.0, is_pointer=False, device_name="sim"),
            RawKeyEvent(code=KEY_BACKSPACE, value=0, timestamp=105.05, is_pointer=False, device_name="sim"),
        ])
        self.assertFalse(dm7._word_lead_echo_bounced)
        dm7.process_events(_tap_keystrokes(d7, string_to_keystrokes("eheader", "us"), trailing_space=True))
        self.assertEqual(d7.text, "the eheader ")

    def test_report6_quotqa_mash_and_happaend_replay_and_safety(self) -> None:
        """Report #6 replay: 'reduce his quotqa, email him explaining what happaend<Enter>'
        with 2ms overlapping q+a pinky mash fixes both 'quotqa,' -> 'quota,' and
        'happaend' -> 'happened', while deliberate non-overlapping 'quotqa,', TitleCase,
        and real words stay untouched."""
        def _build_quotqa_events(
            q_a_gap_s: float,
            overlap: bool,
            capitalized: bool = False,
            trailing_comma: bool = True,
            trailing_space: bool = True,
        ) -> List[RawKeyEvent]:
            evs: List[RawKeyEvent] = []
            ts = 100.0
            prefix = "Quot" if capitalized else "quot"
            for ks in string_to_keystrokes(prefix, "us"):
                if ks.shift:
                    evs.append(RawKeyEvent(code=KEY_LEFTSHIFT, value=1, timestamp=ts - 0.005, is_pointer=False, device_name="sim"))
                evs.append(RawKeyEvent(code=ks.code, value=1, timestamp=ts, is_pointer=False, device_name="sim"))
                evs.append(RawKeyEvent(code=ks.code, value=0, timestamp=ts + 0.07, is_pointer=False, device_name="sim"))
                if ks.shift:
                    evs.append(RawKeyEvent(code=KEY_LEFTSHIFT, value=0, timestamp=ts + 0.075, is_pointer=False, device_name="sim"))
                ts += 0.09
            q_code = string_to_keystrokes("q", "us")[0].code
            a_code = string_to_keystrokes("a", "us")[0].code
            if overlap:
                evs.append(RawKeyEvent(code=q_code, value=1, timestamp=ts, is_pointer=False, device_name="sim"))
                evs.append(RawKeyEvent(code=a_code, value=1, timestamp=ts + q_a_gap_s, is_pointer=False, device_name="sim"))
                evs.append(RawKeyEvent(code=q_code, value=0, timestamp=ts + 0.068, is_pointer=False, device_name="sim"))
                evs.append(RawKeyEvent(code=a_code, value=0, timestamp=ts + 0.094, is_pointer=False, device_name="sim"))
                ts += 0.112
            else:
                evs.append(RawKeyEvent(code=q_code, value=1, timestamp=ts, is_pointer=False, device_name="sim"))
                evs.append(RawKeyEvent(code=q_code, value=0, timestamp=ts + 0.05, is_pointer=False, device_name="sim"))
                ts += max(0.06, q_a_gap_s)
                evs.append(RawKeyEvent(code=a_code, value=1, timestamp=ts, is_pointer=False, device_name="sim"))
                evs.append(RawKeyEvent(code=a_code, value=0, timestamp=ts + 0.06, is_pointer=False, device_name="sim"))
                ts += 0.09
            if trailing_comma:
                c_code = string_to_keystrokes(",", "us")[0].code
                evs.append(RawKeyEvent(code=c_code, value=1, timestamp=ts, is_pointer=False, device_name="sim"))
                evs.append(RawKeyEvent(code=c_code, value=0, timestamp=ts + 0.06, is_pointer=False, device_name="sim"))
                ts += 0.10
            if trailing_space:
                evs.append(RawKeyEvent(code=KEY_SPACE, value=1, timestamp=ts, is_pointer=False, device_name="sim"))
                evs.append(RawKeyEvent(code=KEY_SPACE, value=0, timestamp=ts + 0.05, is_pointer=False, device_name="sim"))
            return evs

        # 1) Full sentence replay: 'reduce his quotqa, email him explaining what happaend\n'
        d1, dm1 = self._make_daemon("us")
        for w in ("reduce", "his"):
            dm1.process_events(_tap_keystrokes(d1, string_to_keystrokes(w, "us"), trailing_space=True))
        dm1.process_events(_build_quotqa_events(q_a_gap_s=0.002, overlap=True))
        for w in ("email", "him", "expalining", "what"):
            dm1.process_events(_tap_keystrokes(d1, string_to_keystrokes(w, "us"), trailing_space=True))
        dm1.process_events(_tap_keystrokes(d1, string_to_keystrokes("happaend", "us"), trailing_space=False))
        dm1.process_events([
            RawKeyEvent(code=KEY_ENTER, value=1, timestamp=105.0, is_pointer=False, device_name="sim"),
            RawKeyEvent(code=KEY_ENTER, value=0, timestamp=105.05, is_pointer=False, device_name="sim"),
        ])
        self.assertEqual(d1.text, "reduce his quota, email him explaining what happened\n")

        # 2) Safety: non-overlapping or slow (>30ms) q->a and TitleCase 'Quotqa,' stay untouched
        for gap_s, ov, cap, exp in [
            (0.080, False, False, "quotqa, "),
            (0.050, True, False, "quotqa, "),
            (0.002, True, True, "Quotqa, "),
        ]:
            ds, dms = self._make_daemon("us")
            dms.process_events(_build_quotqa_events(q_a_gap_s=gap_s, overlap=ov, capitalized=cap))
            self.assertEqual(ds.text, exp)

    def test_linux_notifications_are_transient_and_replace_in_place(self) -> None:
        """Linux enable/disable notifications must pass transient=True and reuse replaces_id
        so GNOME Shell never accumulates stale notifications in the notification tray."""
        import sys
        import types

        _, daemon = self._make_daemon("us")
        calls = []

        class _FakeResult:
            def __init__(self, nid: int) -> None:
                self._nid = nid

            def unpack(self):
                return (self._nid,)

        class _FakeBus:
            def call_sync(self, bus_name, obj_path, iface, method, params, reply_type, flags, timeout, cancellable):
                unpacked = params.unpack()
                calls.append(unpacked)
                replaces_id = unpacked[1]
                return _FakeResult(replaces_id if replaces_id else 77)

        def _fake_gi_modules():
            def _unpack(val):
                if isinstance(val, _FakeVariant):
                    return _unpack(val._value)
                if isinstance(val, tuple):
                    return tuple(_unpack(v) for v in val)
                if isinstance(val, list):
                    return [_unpack(v) for v in val]
                if isinstance(val, dict):
                    return {k: _unpack(v) for k, v in val.items()}
                return val

            class _FakeVariant:
                def __init__(self, fmt: str, value) -> None:
                    self._fmt = fmt
                    self._value = value

                def unpack(self):
                    return _unpack(self._value)

            class _FakeVariantType:
                @staticmethod
                def new(sig: str):
                    return sig

            class _FakeGLib:
                Variant = _FakeVariant
                VariantType = _FakeVariantType

            class _FakeGio:
                class BusType:
                    SESSION = 2

                class DBusCallFlags:
                    NONE = 0

            gi_mod = types.ModuleType("gi")
            repo_mod = types.ModuleType("gi.repository")
            repo_mod.Gio = _FakeGio
            repo_mod.GLib = _FakeGLib
            gi_mod.repository = repo_mod
            return {"gi": gi_mod, "gi.repository": repo_mod}

        try:
            from gi.repository import Gio as _RealGio, GLib as _RealGLib  # noqa: F401
            gi_patch = patch.dict(sys.modules, {})
        except Exception:
            gi_patch = patch.dict(sys.modules, _fake_gi_modules())

        daemon._notify_bus = _FakeBus()
        with patch("retype.daemon.sys.platform", "linux"), gi_patch:
            self.assertTrue(daemon._send_linux_dbus_notification("Paused"))
            self.assertTrue(daemon._send_linux_dbus_notification("Active"))

        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[0][1], 0)
        self.assertEqual(calls[0][4], "Paused")
        self.assertTrue(calls[0][6]["transient"])
        self.assertEqual(calls[0][6]["x-canonical-private-synchronous"], "retype")
        # Second notification replaces the first in-place via its returned ID
        self.assertEqual(calls[1][1], 77)
        self.assertEqual(calls[1][4], "Active")
        self.assertTrue(calls[1][6]["transient"])

        # Fallback to notify-send also includes transient hint
        popen_cmds = []
        with patch.object(daemon, "_send_linux_dbus_notification", return_value=False), \
             patch("retype.daemon.shutil.which", side_effect=lambda name: "/usr/bin/notify-send" if name == "notify-send" else None), \
             patch("retype.daemon.subprocess.Popen", side_effect=lambda cmd, **kw: popen_cmds.append(cmd)):
            daemon._send_notification("Paused")
        self.assertEqual(len(popen_cmds), 1)
        self.assertIn("boolean:transient:true", popen_cmds[0])
        self.assertIn("string:x-canonical-private-synchronous:retype", popen_cmds[0])

    def test_referesh_and_abruptly_variants_passthrough(self) -> None:
        """Reports #1-#3 (Dec 9): passthrough replays for 'until a referesh, and the ',
        'why did it stop abrpty?', 'why did it stop abrptyly?', and 'abriptly?' must fix
        to 'refresh,' and 'abruptly?', while leaving Title-Case/UPPER/real words untouched."""
        # Report #1: 'until a referesh, and the ' -> 'until a refresh, and the '
        d1, dm1 = self._make_daemon("us")
        evs1: List[RawKeyEvent] = []
        for w in ("until", "a", "referesh,", "and", "the"):
            evs1.extend(_tap_keystrokes(d1, string_to_keystrokes(w, "us"), trailing_space=True))
        dm1.process_events(evs1)
        self.assertEqual(d1.text, "until a refresh, and the ")

        # Reports #2-#3: 'abrpty?', 'abrptyly?', 'abriptly?' -> 'abruptly?' on Shift+'/' ('?')
        for typed_q in ("abrpty", "abrptyly", "abriptly"):
            dq, dmq = self._make_daemon("us")
            evsq: List[RawKeyEvent] = []
            for w in ("why", "did", "it", "stop"):
                evsq.extend(_tap_keystrokes(dq, string_to_keystrokes(w, "us"), trailing_space=True))
            evsq.extend(_tap_keystrokes(dq, string_to_keystrokes(typed_q, "us"), trailing_space=False))
            evsq.extend([
                dq.physical_event(KEY_RIGHTSHIFT, 1),
                dq.physical_event(KEY_SLASH, 1),
                dq.physical_event(KEY_SLASH, 0),
                dq.physical_event(KEY_RIGHTSHIFT, 0),
            ])
            dmq.process_events(evsq)
            self.assertEqual(dq.text, "why did it stop abruptly?", f"Failed replay for {typed_q!r}?")

        # Safety: Title-Case, ALL-CAPS, and real/code words stay untouched
        for safe_w in ("Referesh,", "Abriptly", "ABRIPTLY", "passwd", "humidify"):
            ds, dms = self._make_daemon("us")
            dms.process_events(_tap_keystrokes(ds, string_to_keystrokes(safe_w, "us"), trailing_space=True))
            self.assertEqual(ds.text, f"{safe_w} ", f"False positive replay on {safe_w!r}")

    def test_defiferent_passthrough_replay(self) -> None:
        """Report #1 (Dec 9): passthrough replay for 'if he can try on a defiferent device?'
        must fix 'defiferent' -> 'different' on Space while keeping Title/UPPER/real words untouched."""
        d, dm = self._make_daemon("us")
        evs: List[RawKeyEvent] = []
        for w in ("if", "he", "can", "try", "on", "a", "defiferent"):
            evs.extend(_tap_keystrokes(d, string_to_keystrokes(w, "us"), trailing_space=True))
        evs.extend(_tap_keystrokes(d, string_to_keystrokes("device", "us"), trailing_space=False))
        evs.extend([
            d.physical_event(KEY_RIGHTSHIFT, 1),
            d.physical_event(KEY_SLASH, 1),
            d.physical_event(KEY_SLASH, 0),
            d.physical_event(KEY_RIGHTSHIFT, 0),
        ])
        dm.process_events(evs)
        self.assertEqual(d.text, "if he can try on a different device?")

        for safe_w in ("Defiferent", "DEFIFERENT", "deferent", "defilement", "prodecution"):
            ds, dms = self._make_daemon("us")
            dms.process_events(_tap_keystrokes(ds, string_to_keystrokes(safe_w, "us"), trailing_space=True))
            self.assertEqual(ds.text, f"{safe_w} ", f"False positive replay on {safe_w!r}")

    def test_thb_mid_word_back_correct_replay(self) -> None:
        """Report #1 (Dec 9): typing 'thb tgkv ' (intended 'אני אעלה ' with 'h'+'b' rollover
        while in US layout) must mid-word switch 'tgkv' -> 'אעלה' and back-correct 'thb' -> 'אני',
        while preserving English 'thb', uppercase/Title 'THB'/'Thb', 'guis', and 'usd'."""
        # 1) Exact timing sequence from report #1 ('t', 'h'+'b' 1ms overlap, Space, 't','g','k','v', Space)
        d, dm = self._make_daemon("us")
        t0 = 100.0
        evs = [
            RawKeyEvent(code=20, value=1, timestamp=t0 + 0.000, is_pointer=False, device_name="test"),  # t
            RawKeyEvent(code=35, value=1, timestamp=t0 + 0.071, is_pointer=False, device_name="test"),  # h
            RawKeyEvent(code=48, value=1, timestamp=t0 + 0.072, is_pointer=False, device_name="test"),  # b
            RawKeyEvent(code=20, value=0, timestamp=t0 + 0.161, is_pointer=False, device_name="test"),
            RawKeyEvent(code=48, value=0, timestamp=t0 + 0.166, is_pointer=False, device_name="test"),
            RawKeyEvent(code=KEY_SPACE, value=1, timestamp=t0 + 0.192, is_pointer=False, device_name="test"),
            RawKeyEvent(code=35, value=0, timestamp=t0 + 0.240, is_pointer=False, device_name="test"),
            RawKeyEvent(code=KEY_SPACE, value=0, timestamp=t0 + 0.288, is_pointer=False, device_name="test"),
            RawKeyEvent(code=20, value=1, timestamp=t0 + 1.119, is_pointer=False, device_name="test"),  # t
            RawKeyEvent(code=20, value=0, timestamp=t0 + 1.208, is_pointer=False, device_name="test"),
            RawKeyEvent(code=34, value=1, timestamp=t0 + 1.299, is_pointer=False, device_name="test"),  # g
            RawKeyEvent(code=34, value=0, timestamp=t0 + 1.412, is_pointer=False, device_name="test"),
            RawKeyEvent(code=37, value=1, timestamp=t0 + 1.442, is_pointer=False, device_name="test"),  # k
            RawKeyEvent(code=47, value=1, timestamp=t0 + 1.595, is_pointer=False, device_name="test"),  # v
            RawKeyEvent(code=37, value=0, timestamp=t0 + 1.727, is_pointer=False, device_name="test"),
            RawKeyEvent(code=47, value=0, timestamp=t0 + 1.727, is_pointer=False, device_name="test"),
            RawKeyEvent(code=KEY_SPACE, value=1, timestamp=t0 + 1.728, is_pointer=False, device_name="test"),
            RawKeyEvent(code=KEY_SPACE, value=0, timestamp=t0 + 1.852, is_pointer=False, device_name="test"),
        ]
        dm.process_events(evs)
        self.assertEqual(d.text, "אני אעלה ")
        self.assertEqual(d.layout, "il")

        # 2) Boundary switch sequence: 'thb kt ' -> 'אני לא '
        d2, dm2 = self._make_daemon("us")
        evs2: List[RawKeyEvent] = []
        for w in ("thb", "kt"):
            evs2.extend(_tap_keystrokes(d2, string_to_keystrokes(w, "us"), trailing_space=True))
        dm2.process_events(evs2)
        self.assertEqual(d2.text, "אני לא ")
        self.assertEqual(d2.layout, "il")

        # 3) Safety: English prose with 'thb' stays untouched
        d3, dm3 = self._make_daemon("us")
        evs3: List[RawKeyEvent] = []
        for w in ("100", "thb", "to", "usd"):
            evs3.extend(_tap_keystrokes(d3, string_to_keystrokes(w, "us"), trailing_space=True))
        dm3.process_events(evs3)
        self.assertEqual(d3.text, "100 thb to usd ")
        self.assertEqual(d3.layout, "us")

        # 4) Safety: uppercase/Title 'THB'/'Thb' and real words/currencies stay untouched before Hebrew
        for safe_prefix in ("THB", "Thb", "guis", "usd"):
            ds, dms = self._make_daemon("us")
            evss: List[RawKeyEvent] = []
            for w in (safe_prefix, "tgkv"):
                evss.extend(_tap_keystrokes(ds, string_to_keystrokes(w, "us"), trailing_space=True))
            dms.process_events(evss)
            self.assertEqual(
                ds.text,
                f"{safe_prefix} אעלה ",
                f"False positive back-correction on {safe_prefix!r}",
            )

    def test_report1_movei_t_pre_swap_space_shift_replay_and_safety(self) -> None:
        """Report #1 (Dec 9): rolling 'i' of 'it' 22ms before Space turns 'move it' into
        'movei' + Space + 't' + Space; 'movei' initially swaps to 'movie', then 't' recovers
        both words to 'move it'. Legitimate 'movei -> movie', directly typed 'movie t',
        attested following words, Title/UPPER/code tokens, and idle-paused swaps stay safe."""
        # 1) Exact Report #1 timing replay (passthrough): 'let me movei t there)' -> 'let me move it there)'
        d, dm = self._make_daemon("us")
        t0 = 100.0
        evs: List[RawKeyEvent] = []
        for w in ("let", "me"):
            evs.extend(_tap_keystrokes(d, string_to_keystrokes(w, "us"), trailing_space=True))
        # Exact captured sequence for 'movei' + Space (22ms after 'i' down while 'i' held) + 't' + Space
        evs.extend([
            RawKeyEvent(code=50, value=1, timestamp=t0 + 0.000, is_pointer=False, device_name="test"),  # m
            RawKeyEvent(code=24, value=1, timestamp=t0 + 0.070, is_pointer=False, device_name="test"),  # o
            RawKeyEvent(code=50, value=0, timestamp=t0 + 0.114, is_pointer=False, device_name="test"),
            RawKeyEvent(code=47, value=1, timestamp=t0 + 0.160, is_pointer=False, device_name="test"),  # v
            RawKeyEvent(code=24, value=0, timestamp=t0 + 0.167, is_pointer=False, device_name="test"),
            RawKeyEvent(code=18, value=1, timestamp=t0 + 0.252, is_pointer=False, device_name="test"),  # e
            RawKeyEvent(code=47, value=0, timestamp=t0 + 0.301, is_pointer=False, device_name="test"),
            RawKeyEvent(code=18, value=0, timestamp=t0 + 0.346, is_pointer=False, device_name="test"),
            RawKeyEvent(code=23, value=1, timestamp=t0 + 0.359, is_pointer=False, device_name="test"),  # i
            RawKeyEvent(code=KEY_SPACE, value=1, timestamp=t0 + 0.381, is_pointer=False, device_name="test"),
            RawKeyEvent(code=KEY_SPACE, value=0, timestamp=t0 + 0.470, is_pointer=False, device_name="test"),
            RawKeyEvent(code=23, value=0, timestamp=t0 + 0.470, is_pointer=False, device_name="test"),
            RawKeyEvent(code=20, value=1, timestamp=t0 + 0.523, is_pointer=False, device_name="test"),  # t
            RawKeyEvent(code=KEY_SPACE, value=1, timestamp=t0 + 0.594, is_pointer=False, device_name="test"),
            RawKeyEvent(code=20, value=0, timestamp=t0 + 0.617, is_pointer=False, device_name="test"),
            RawKeyEvent(code=KEY_SPACE, value=0, timestamp=t0 + 0.713, is_pointer=False, device_name="test"),
        ])
        evs.extend(_tap_keystrokes(d, string_to_keystrokes("there)", "us"), trailing_space=False))
        dm.process_events(evs)
        self.assertEqual(d.text, "let me move it there)")

        # 2) Additional positive pairs in passthrough mode (TitleCase, outer punct, OOV w2, other swaps)
        for words, expected in [
            (("Movei", "t"), "Move it "),
            (("(movei", "t)"), "(move it) "),
            (("planst", "o"), "plans to "),
            (("movei", "ncluding"), "move including "),
        ]:
            dp, dmp = self._make_daemon("us")
            evp: List[RawKeyEvent] = []
            for w in words:
                evp.extend(_tap_keystrokes(dp, string_to_keystrokes(w, "us"), trailing_space=True))
            dmp.process_events(evp)
            self.assertEqual(dp.text, expected, f"Failed pre-swap space-shift for {words!r}")

        # 3) Passive mode (macOS/Windows) delete count verification
        dpas = SimulatedDesktop("us")
        cfg_pas = Config(
            enabled=True,
            layouts=["us", "il"],
            min_word_length=2,
            minor_typo_correction=True,
            pre_delete_settle_ms=0,
            key_delay_ms=0,
            switch_timeout_ms=50,
            switch_settle_ms=0,
        )
        dmpas = RetypeDaemon(cfg_pas, layout_mgr=dpas, detector=LanguageDetector(), monitor=dpas, vkbd=dpas)
        for w in ("let", "me", "movei", "t"):
            dmpas.process_events(_tap_keystrokes(dpas, string_to_keystrokes(w, "us"), trailing_space=True))
        self.assertEqual(dpas.text, "let me move it ")

        # 4) Safety: legitimate 'movei -> movie' followed by normal prose stays 'movie ...'
        for words, expected in [
            (("watch", "a", "movei", "tonight"), "watch a movie tonight "),
            (("movie", "t"), "movie t "),        # directly typed 'movie' has no pre_typo_keys
            (("movei", "T"), "movie T "),        # uppercase 'T'
            (("movei", "to"), "movie to "),      # attested word 'to'
            (("movei", "a"), "movie a "),        # standalone 'a'
            (("movei", "i"), "movie i "),        # standalone 'i'
            (("niceh", "is"), "niche is "),      # attested 'is' after swap
            (("letf", "or"), "left or "),        # attested 'or' after swap
            (("planst", "he"), "plants he "),    # attested 'he' after swap
        ]:
            ds, dms = self._make_daemon("us")
            evs_s: List[RawKeyEvent] = []
            for w in words:
                evs_s.extend(_tap_keystrokes(ds, string_to_keystrokes(w, "us"), trailing_space=True))
            dms.process_events(evs_s)
            self.assertEqual(ds.text, expected, f"Safety failure on {words!r}")

        # 5) Safety: idle-pause swap ('movei' -> idle -> 'movie', then Space + 't' + Space) stays 'movie t '
        di, dmi = self._make_daemon("us")
        dmi.process_events(_tap_keystrokes(di, string_to_keystrokes("movei", "us"), trailing_space=False))
        self.assertTrue(dmi._try_idle_correction(now=dmi._last_key_time + 0.40))
        self.assertEqual(di.text, "movie")
        dmi.process_events([
            di.physical_event(KEY_SPACE, 1),
            di.physical_event(KEY_SPACE, 0),
        ])
        dmi.process_events(_tap_keystrokes(di, string_to_keystrokes("t", "us"), trailing_space=True))
        self.assertEqual(di.text, "movie t ")

    def test_report2_asgani_idle_and_youj_mash_replay_and_safety(self) -> None:
        """Report #2 (Dec 9):
        1) Exact replay of 'ah sry try asgani' (9ms a+s overlap, 6ms n+i overlap) fixes to
           'ah sry try again' on idle pause (and on Space), while non-overlapping, slow (>30ms),
           single-overlap, and Title-Case 'Asgani' stay untouched.
        2) Exact replay of 'youj want to see or not rn?' (1ms right-index u+j overlap) fixes to
           'you want to see or not rn?', while deliberate non-overlapping 'youj '/'getf '/'outf '
           and Title-Case 'Youj ' stay untouched.
        3) Safety: pausing mid-word on 'watchgn' (prefix of 'watchgnupg', no trailing overlap)
           must stay untouched."""
        def _build_asgani_events(
            as_gap_s: float = 0.009,
            ni_gap_s: float = 0.006,
            overlap_as: bool = True,
            overlap_ni: bool = True,
            capitalized: bool = False,
            trailing_space: bool = False,
        ) -> List[RawKeyEvent]:
            a_code = string_to_keystrokes("a", "us")[0].code
            s_code = string_to_keystrokes("s", "us")[0].code
            g_code = string_to_keystrokes("g", "us")[0].code
            n_code = string_to_keystrokes("n", "us")[0].code
            i_code = string_to_keystrokes("i", "us")[0].code
            evs: List[RawKeyEvent] = []
            ts = 200.0
            if capitalized:
                evs.append(RawKeyEvent(code=KEY_LEFTSHIFT, value=1, timestamp=ts - 0.005, is_pointer=False, device_name="sim"))
            if overlap_as:
                evs.append(RawKeyEvent(code=a_code, value=1, timestamp=ts, is_pointer=False, device_name="sim"))
                if capitalized:
                    evs.append(RawKeyEvent(code=KEY_LEFTSHIFT, value=0, timestamp=ts + 0.003, is_pointer=False, device_name="sim"))
                evs.append(RawKeyEvent(code=s_code, value=1, timestamp=ts + as_gap_s, is_pointer=False, device_name="sim"))
                evs.append(RawKeyEvent(code=s_code, value=0, timestamp=ts + as_gap_s + 0.048, is_pointer=False, device_name="sim"))
                evs.append(RawKeyEvent(code=g_code, value=1, timestamp=ts + 0.066, is_pointer=False, device_name="sim"))
                evs.append(RawKeyEvent(code=a_code, value=0, timestamp=ts + 0.085, is_pointer=False, device_name="sim"))
                ts += 0.156
            else:
                evs.append(RawKeyEvent(code=a_code, value=1, timestamp=ts, is_pointer=False, device_name="sim"))
                evs.append(RawKeyEvent(code=a_code, value=0, timestamp=ts + 0.040, is_pointer=False, device_name="sim"))
                if capitalized:
                    evs.append(RawKeyEvent(code=KEY_LEFTSHIFT, value=0, timestamp=ts + 0.045, is_pointer=False, device_name="sim"))
                ts += 0.080
                evs.append(RawKeyEvent(code=s_code, value=1, timestamp=ts, is_pointer=False, device_name="sim"))
                evs.append(RawKeyEvent(code=s_code, value=0, timestamp=ts + 0.040, is_pointer=False, device_name="sim"))
                ts += 0.080
                evs.append(RawKeyEvent(code=g_code, value=1, timestamp=ts, is_pointer=False, device_name="sim"))
                ts += 0.080
            evs.append(RawKeyEvent(code=a_code, value=1, timestamp=ts, is_pointer=False, device_name="sim"))
            evs.append(RawKeyEvent(code=g_code, value=0, timestamp=ts + 0.030, is_pointer=False, device_name="sim"))
            evs.append(RawKeyEvent(code=a_code, value=0, timestamp=ts + 0.116, is_pointer=False, device_name="sim"))
            ts += 0.173
            if overlap_ni:
                evs.append(RawKeyEvent(code=n_code, value=1, timestamp=ts, is_pointer=False, device_name="sim"))
                evs.append(RawKeyEvent(code=i_code, value=1, timestamp=ts + ni_gap_s, is_pointer=False, device_name="sim"))
                evs.append(RawKeyEvent(code=i_code, value=0, timestamp=ts + ni_gap_s + 0.090, is_pointer=False, device_name="sim"))
                evs.append(RawKeyEvent(code=n_code, value=0, timestamp=ts + 0.120, is_pointer=False, device_name="sim"))
                ts += 0.150
            else:
                evs.append(RawKeyEvent(code=n_code, value=1, timestamp=ts, is_pointer=False, device_name="sim"))
                evs.append(RawKeyEvent(code=n_code, value=0, timestamp=ts + 0.040, is_pointer=False, device_name="sim"))
                ts += 0.080
                evs.append(RawKeyEvent(code=i_code, value=1, timestamp=ts, is_pointer=False, device_name="sim"))
                evs.append(RawKeyEvent(code=i_code, value=0, timestamp=ts + 0.040, is_pointer=False, device_name="sim"))
                ts += 0.080
            if trailing_space:
                evs.append(RawKeyEvent(code=KEY_SPACE, value=1, timestamp=ts, is_pointer=False, device_name="sim"))
                evs.append(RawKeyEvent(code=KEY_SPACE, value=0, timestamp=ts + 0.050, is_pointer=False, device_name="sim"))
            return evs

        # 1a) Exact Report #2 idle-pause replay: 'ah sry try asgani' -> 'ah sry try again'
        d1, dm1 = self._make_daemon("us")
        for w in ("ah", "sry", "try"):
            dm1.process_events(_tap_keystrokes(d1, string_to_keystrokes(w, "us"), trailing_space=True))
        dm1.process_events(_build_asgani_events(trailing_space=False))
        self.assertEqual(dm1._word_mash_pairs, [(0, 1), (4, 5)])
        self.assertTrue(dm1._try_idle_correction(now=dm1._last_key_time + 0.40))
        self.assertEqual(d1.text, "ah sry try again")
        # Follow-up Space commits cleanly without re-corrupting
        dm1.process_events([d1.physical_event(KEY_SPACE, 1), d1.physical_event(KEY_SPACE, 0)])
        self.assertEqual(d1.text, "ah sry try again ")

        # 1b) Same hardware timing followed immediately by Space -> 'try again '
        d2, dm2 = self._make_daemon("us")
        dm2.process_events(_tap_keystrokes(d2, string_to_keystrokes("try", "us"), trailing_space=True))
        dm2.process_events(_build_asgani_events(trailing_space=True))
        self.assertEqual(d2.text, "try again ")

        # 1c) Safety: non-overlapping, slow (>30ms), single-overlap, or TitleCase stay untouched
        for kwargs, exp_idle in [
            ({"overlap_as": False, "overlap_ni": False}, "asgani"),
            ({"as_gap_s": 0.050, "ni_gap_s": 0.050}, "asgani"),
            ({"overlap_as": True, "overlap_ni": False}, "asgani"),
            ({"overlap_as": False, "overlap_ni": True}, "asgani"),
            ({"capitalized": True}, "Asgani"),
        ]:
            ds, dms = self._make_daemon("us")
            dms.process_events(_build_asgani_events(**kwargs, trailing_space=False))
            self.assertFalse(dms._try_idle_correction(now=dms._last_key_time + 0.40))
            self.assertEqual(ds.text, exp_idle, f"False positive idle fix for {kwargs}")
            ds2, dms2 = self._make_daemon("us")
            dms2.process_events(_build_asgani_events(**kwargs, trailing_space=True))
            self.assertEqual(ds2.text, f"{exp_idle} ", f"False positive boundary fix for {kwargs}")

        # 2) Exact Report #2 'youj' replay (1ms overlapping u+j right-index mash) -> 'you want '
        def _build_youj_events(uj_gap_s: float = 0.001, overlap: bool = True, capitalized: bool = False) -> List[RawKeyEvent]:
            y_code = string_to_keystrokes("y", "us")[0].code
            o_code = string_to_keystrokes("o", "us")[0].code
            u_code = string_to_keystrokes("u", "us")[0].code
            j_code = string_to_keystrokes("j", "us")[0].code
            evs: List[RawKeyEvent] = []
            ts = 300.0
            if capitalized:
                evs.append(RawKeyEvent(code=KEY_LEFTSHIFT, value=1, timestamp=ts - 0.005, is_pointer=False, device_name="sim"))
            evs.append(RawKeyEvent(code=y_code, value=1, timestamp=ts, is_pointer=False, device_name="sim"))
            evs.append(RawKeyEvent(code=y_code, value=0, timestamp=ts + 0.113, is_pointer=False, device_name="sim"))
            if capitalized:
                evs.append(RawKeyEvent(code=KEY_LEFTSHIFT, value=0, timestamp=ts + 0.118, is_pointer=False, device_name="sim"))
            ts += 0.251
            evs.append(RawKeyEvent(code=o_code, value=1, timestamp=ts, is_pointer=False, device_name="sim"))
            evs.append(RawKeyEvent(code=o_code, value=0, timestamp=ts + 0.080, is_pointer=False, device_name="sim"))
            ts += 0.113
            if overlap:
                evs.append(RawKeyEvent(code=u_code, value=1, timestamp=ts, is_pointer=False, device_name="sim"))
                evs.append(RawKeyEvent(code=j_code, value=1, timestamp=ts + uj_gap_s, is_pointer=False, device_name="sim"))
                evs.append(RawKeyEvent(code=KEY_SPACE, value=1, timestamp=ts + 0.050, is_pointer=False, device_name="sim"))
                evs.append(RawKeyEvent(code=u_code, value=0, timestamp=ts + 0.055, is_pointer=False, device_name="sim"))
                evs.append(RawKeyEvent(code=j_code, value=0, timestamp=ts + 0.055, is_pointer=False, device_name="sim"))
                evs.append(RawKeyEvent(code=KEY_SPACE, value=0, timestamp=ts + 0.171, is_pointer=False, device_name="sim"))
            else:
                evs.append(RawKeyEvent(code=u_code, value=1, timestamp=ts, is_pointer=False, device_name="sim"))
                evs.append(RawKeyEvent(code=u_code, value=0, timestamp=ts + 0.040, is_pointer=False, device_name="sim"))
                ts += 0.080
                evs.append(RawKeyEvent(code=j_code, value=1, timestamp=ts, is_pointer=False, device_name="sim"))
                evs.append(RawKeyEvent(code=j_code, value=0, timestamp=ts + 0.040, is_pointer=False, device_name="sim"))
                ts += 0.080
                evs.append(RawKeyEvent(code=KEY_SPACE, value=1, timestamp=ts, is_pointer=False, device_name="sim"))
                evs.append(RawKeyEvent(code=KEY_SPACE, value=0, timestamp=ts + 0.050, is_pointer=False, device_name="sim"))
            return evs

        d3, dm3 = self._make_daemon("us")
        dm3.process_events(_build_youj_events(uj_gap_s=0.001, overlap=True))
        dm3.process_events(_tap_keystrokes(d3, string_to_keystrokes("want", "us"), trailing_space=True))
        self.assertEqual(d3.text, "you want ")

        for kwargs_y, exp_y in [
            ({"overlap": False}, "youj "),
            ({"uj_gap_s": 0.045, "overlap": True}, "youj "),
            ({"uj_gap_s": 0.001, "overlap": True, "capitalized": True}, "Youj "),
        ]:
            dy, dmy = self._make_daemon("us")
            dmy.process_events(_build_youj_events(**kwargs_y))
            self.assertEqual(dy.text, exp_y, f"False positive youj replay for {kwargs_y}")

        for safe_code in ("getf", "outf"):
            dc, dmc = self._make_daemon("us")
            dmc.process_events(_tap_keystrokes(dc, string_to_keystrokes(safe_code, "us"), trailing_space=True))
            self.assertEqual(dc.text, f"{safe_code} ")

        # 3) Safety: pausing mid-word on 'watchgn' (prefix of 'watchgnupg', no trailing overlap)
        dw, dmw = self._make_daemon("us")
        dmw.process_events(_tap_keystrokes(dw, string_to_keystrokes("watchgn", "us"), trailing_space=False))
        self.assertFalse(dmw._try_idle_correction(now=dmw._last_key_time + 0.40))
        self.assertEqual(dw.text, "watchgn")

    def test_report6_alcie_cross_hand_rollover_idle_and_safety(self) -> None:
        """Report #6 (Dec 9): typing 'alcie' with 8ms overlapping cross-hand c+i rollover
        and pausing 569ms before continuing 'andbot.com' must idle-fix 'alcie' -> 'alice',
        producing 'you might like aliceandbot.com'. Without <=30ms overlap, on TitleCase
        'Alcie', or on 'ginat' with overlap, idle and boundary checks must strictly abstain."""
        def _build_alcie_events(
            ci_gap_s: float = 0.008,
            overlap: bool = True,
            capitalized: bool = False,
            trailing_space: bool = False,
        ) -> List[RawKeyEvent]:
            a_c = string_to_keystrokes("a", "us")[0].code
            l_c = string_to_keystrokes("l", "us")[0].code
            c_c = string_to_keystrokes("c", "us")[0].code
            i_c = string_to_keystrokes("i", "us")[0].code
            e_c = string_to_keystrokes("e", "us")[0].code
            evs: List[RawKeyEvent] = []
            ts = 400.0
            if capitalized:
                evs.append(RawKeyEvent(code=KEY_LEFTSHIFT, value=1, timestamp=ts - 0.005, is_pointer=False, device_name="sim"))
            evs.append(RawKeyEvent(code=a_c, value=1, timestamp=ts, is_pointer=False, device_name="sim"))
            if capitalized:
                evs.append(RawKeyEvent(code=KEY_LEFTSHIFT, value=0, timestamp=ts + 0.060, is_pointer=False, device_name="sim"))
            evs.append(RawKeyEvent(code=l_c, value=1, timestamp=ts + 0.144, is_pointer=False, device_name="sim"))
            evs.append(RawKeyEvent(code=a_c, value=0, timestamp=ts + 0.157, is_pointer=False, device_name="sim"))
            if overlap:
                evs.append(RawKeyEvent(code=c_c, value=1, timestamp=ts + 0.233, is_pointer=False, device_name="sim"))
                evs.append(RawKeyEvent(code=i_c, value=1, timestamp=ts + 0.233 + ci_gap_s, is_pointer=False, device_name="sim"))
                evs.append(RawKeyEvent(code=e_c, value=1, timestamp=ts + 0.327, is_pointer=False, device_name="sim"))
                evs.append(RawKeyEvent(code=l_c, value=0, timestamp=ts + 0.337, is_pointer=False, device_name="sim"))
                evs.append(RawKeyEvent(code=i_c, value=0, timestamp=ts + 0.384, is_pointer=False, device_name="sim"))
                evs.append(RawKeyEvent(code=c_c, value=0, timestamp=ts + 0.426, is_pointer=False, device_name="sim"))
                evs.append(RawKeyEvent(code=e_c, value=0, timestamp=ts + 0.450, is_pointer=False, device_name="sim"))
            else:
                evs.append(RawKeyEvent(code=l_c, value=0, timestamp=ts + 0.200, is_pointer=False, device_name="sim"))
                evs.append(RawKeyEvent(code=c_c, value=1, timestamp=ts + 0.240, is_pointer=False, device_name="sim"))
                evs.append(RawKeyEvent(code=c_c, value=0, timestamp=ts + 0.280, is_pointer=False, device_name="sim"))
                evs.append(RawKeyEvent(code=i_c, value=1, timestamp=ts + 0.320, is_pointer=False, device_name="sim"))
                evs.append(RawKeyEvent(code=i_c, value=0, timestamp=ts + 0.360, is_pointer=False, device_name="sim"))
                evs.append(RawKeyEvent(code=e_c, value=1, timestamp=ts + 0.400, is_pointer=False, device_name="sim"))
                evs.append(RawKeyEvent(code=e_c, value=0, timestamp=ts + 0.440, is_pointer=False, device_name="sim"))
            if trailing_space:
                evs.append(RawKeyEvent(code=KEY_SPACE, value=1, timestamp=ts + 0.500, is_pointer=False, device_name="sim"))
                evs.append(RawKeyEvent(code=KEY_SPACE, value=0, timestamp=ts + 0.550, is_pointer=False, device_name="sim"))
            return evs

        # 1) Exact Report #6 sequence: 'you mgiht like ' + 'alcie' [idle] + 'andbot.com'
        d1, dm1 = self._make_daemon("us")
        for w in ("you", "mgiht", "like"):
            dm1.process_events(_tap_keystrokes(d1, string_to_keystrokes(w, "us"), trailing_space=True))
        dm1.process_events(_build_alcie_events(ci_gap_s=0.008, overlap=True, trailing_space=False))
        self.assertTrue(dm1._try_idle_correction(now=dm1._last_key_time + 0.569))
        self.assertEqual(d1.text, "you might like alice")
        dm1.process_events(_tap_keystrokes(d1, string_to_keystrokes("andbot.com", "us"), trailing_space=False))
        self.assertEqual(d1.text, "you might like aliceandbot.com")

        # 2) Space boundary with 8ms overlap also fixes 'alcie ' -> 'alice '
        d2, dm2 = self._make_daemon("us")
        dm2.process_events(_build_alcie_events(ci_gap_s=0.008, overlap=True, trailing_space=True))
        self.assertEqual(d2.text, "alice ")

        # 3) Safety: no overlap, slow (>30ms) overlap, or TitleCase 'Alcie' stay untouched
        for kwargs_a, exp_a in [
            ({"overlap": False}, "alcie"),
            ({"ci_gap_s": 0.045, "overlap": True}, "alcie"),
            ({"ci_gap_s": 0.008, "overlap": True, "capitalized": True}, "Alcie"),
        ]:
            da, dma = self._make_daemon("us")
            dma.process_events(_build_alcie_events(**kwargs_a, trailing_space=False))
            self.assertFalse(dma._try_idle_correction(now=dma._last_key_time + 0.569))
            self.assertEqual(da.text, exp_a, f"False positive idle fix on {kwargs_a}")
            da2, dma2 = self._make_daemon("us")
            dma2.process_events(_build_alcie_events(**kwargs_a, trailing_space=True))
            self.assertEqual(da2.text, f"{exp_a} ", f"False positive space fix on {kwargs_a}")

    def test_report7_two_nelines_to_newlines_and_safety(self) -> None:
        """Report #7 (Dec 9): 'markdown rendering - two nelines not distinct enough' fixes
        'nelines' -> 'newlines' on Space and idle pause, while leaving standalone 'nelines',
        other preceding words, and Title/UPPER 'Nelines'/'NELINES' untouched."""
        d1, dm1 = self._make_daemon("us")
        for w in ("markdown", "rendering", "-", "two", "nelines", "not", "distinct", "enough"):
            dm1.process_events(_tap_keystrokes(d1, string_to_keystrokes(w, "us"), trailing_space=True))
        self.assertEqual(d1.text, "markdown rendering - two newlines not distinct enough ")

        # Idle pause after 'two nelines' also fixes cleanly
        d2, dm2 = self._make_daemon("us")
        dm2.process_events(_tap_keystrokes(d2, string_to_keystrokes("two", "us"), trailing_space=True))
        dm2.process_events(_tap_keystrokes(d2, string_to_keystrokes("nelines", "us"), trailing_space=False))
        self.assertTrue(dm2._try_idle_correction(now=dm2._last_key_time + 0.45))
        self.assertEqual(d2.text, "two newlines")

        # Safety: standalone, other prev words, Title/UPPER, and real 'felines' stay untouched
        for seq_n, exp_n in [
            (("nelines",), "nelines "),
            (("the", "nelines"), "the nelines "),
            (("two", "Nelines"), "two Nelines "),
            (("two", "NELINES"), "two NELINES "),
            (("two", "felines"), "two felines "),
        ]:
            dn, dmn = self._make_daemon("us")
            for w in seq_n:
                dmn.process_events(_tap_keystrokes(dn, string_to_keystrokes(w, "us"), trailing_space=True))
            self.assertEqual(dn.text, exp_n, f"False positive on {seq_n}")

    def test_report9_uin_leading_mash_and_safety(self) -> None:
        """Report #9 (Dec 9): typing 'uin' with 6ms overlapping u+i mash fixes 'uin' -> 'in'
        on Space and idle pause, while untimed 'uin', slow (>30ms) overlap, and 'Uin'/'UIN'
        stay strictly untouched."""
        def _build_uin_events(
            ui_gap_s: float = 0.006,
            overlap: bool = True,
            capitalized: bool = False,
            trailing_space: bool = True,
        ) -> List[RawKeyEvent]:
            u_c = string_to_keystrokes("u", "us")[0].code
            i_c = string_to_keystrokes("i", "us")[0].code
            n_c = string_to_keystrokes("n", "us")[0].code
            evs: List[RawKeyEvent] = []
            ts = 500.0
            if capitalized:
                evs.append(RawKeyEvent(code=KEY_LEFTSHIFT, value=1, timestamp=ts - 0.005, is_pointer=False, device_name="sim"))
            evs.append(RawKeyEvent(code=u_c, value=1, timestamp=ts, is_pointer=False, device_name="sim"))
            if capitalized:
                evs.append(RawKeyEvent(code=KEY_LEFTSHIFT, value=0, timestamp=ts + 0.040, is_pointer=False, device_name="sim"))
            if overlap:
                evs.append(RawKeyEvent(code=i_c, value=1, timestamp=ts + ui_gap_s, is_pointer=False, device_name="sim"))
                evs.append(RawKeyEvent(code=u_c, value=0, timestamp=ts + 0.051, is_pointer=False, device_name="sim"))
                evs.append(RawKeyEvent(code=i_c, value=0, timestamp=ts + 0.057, is_pointer=False, device_name="sim"))
            else:
                evs.append(RawKeyEvent(code=u_c, value=0, timestamp=ts + 0.040, is_pointer=False, device_name="sim"))
                evs.append(RawKeyEvent(code=i_c, value=1, timestamp=ts + 0.080, is_pointer=False, device_name="sim"))
                evs.append(RawKeyEvent(code=i_c, value=0, timestamp=ts + 0.120, is_pointer=False, device_name="sim"))
            evs.append(RawKeyEvent(code=n_c, value=1, timestamp=ts + 0.140, is_pointer=False, device_name="sim"))
            evs.append(RawKeyEvent(code=n_c, value=0, timestamp=ts + 0.200, is_pointer=False, device_name="sim"))
            if trailing_space:
                evs.append(RawKeyEvent(code=KEY_SPACE, value=1, timestamp=ts + 0.264, is_pointer=False, device_name="sim"))
                evs.append(RawKeyEvent(code=KEY_SPACE, value=0, timestamp=ts + 0.340, is_pointer=False, device_name="sim"))
            return evs

        # 1) Report #9 sequence on Space: 'buttons uin this apge ' -> 'buttons in this page '
        d1, dm1 = self._make_daemon("us")
        dm1.process_events(_tap_keystrokes(d1, string_to_keystrokes("butons", "us"), trailing_space=True))
        dm1.process_events(_build_uin_events(ui_gap_s=0.006, overlap=True, trailing_space=True))
        dm1.process_events(_tap_keystrokes(d1, string_to_keystrokes("this", "us"), trailing_space=True))
        dm1.process_events(_tap_keystrokes(d1, string_to_keystrokes("apge", "us"), trailing_space=True))
        self.assertEqual(d1.text, "buttons in this page ")

        # 2) Idle pause with 6ms u+i mash also fixes 'uin' -> 'in'
        d2, dm2 = self._make_daemon("us")
        dm2.process_events(_build_uin_events(ui_gap_s=0.006, overlap=True, trailing_space=False))
        self.assertTrue(dm2._try_idle_correction(now=dm2._last_key_time + 0.45))
        self.assertEqual(d2.text, "in")

        # 3) Safety: no overlap, slow (>30ms) overlap, and TitleCase 'Uin' stay untouched
        for kwargs_u, exp_u in [
            ({"overlap": False}, "uin"),
            ({"ui_gap_s": 0.045, "overlap": True}, "uin"),
            ({"ui_gap_s": 0.006, "overlap": True, "capitalized": True}, "Uin"),
        ]:
            du, dmu = self._make_daemon("us")
            dmu.process_events(_build_uin_events(**kwargs_u, trailing_space=True))
            self.assertEqual(du.text, f"{exp_u} ", f"False positive space fix on {kwargs_u}")
            du2, dmu2 = self._make_daemon("us")
            dmu2.process_events(_build_uin_events(**kwargs_u, trailing_space=False))
            self.assertFalse(dmu2._try_idle_correction(now=dmu2._last_key_time + 0.45))
            self.assertEqual(du2.text, exp_u, f"False positive idle fix on {kwargs_u}")

    def test_report10_mid_sentence_trhe_typo_beats_us_to_il_switch(self) -> None:
        """Report #10 (Dec 9): mid-English-sentence 'trhe' ('let claire choose the tag and trhe ')
        must fix to 'the' in US layout instead of switching us->il to 'אריק' (both on Space and
        idle pause). At sentence start (ctx==0), 'trhe' -> 'אריק' and 'anj' -> 'שמח' must still
        switch to Hebrew, and IL->US switches with internal sofit ('top', 'vol', 'jira') must
        stay untouched."""
        # 1) Exact Report #10 sequence on Space
        d1, dm1 = self._make_daemon("us")
        for w in ("let", "claire", "choose", "teh", "tag", "and", "trhe", "color"):
            dm1.process_events(_tap_keystrokes(d1, string_to_keystrokes(w, "us"), trailing_space=True))
        self.assertEqual(d1.text, "let claire choose the tag and the color ")
        self.assertEqual(d1.layout, "us")

        # 2) Mid-sentence 'trhe' followed by idle pause also fixes to 'the' in US
        d2, dm2 = self._make_daemon("us")
        for w in ("choose", "the", "tag", "and"):
            dm2.process_events(_tap_keystrokes(d2, string_to_keystrokes(w, "us"), trailing_space=True))
        dm2.process_events(_tap_keystrokes(d2, string_to_keystrokes("trhe", "us"), trailing_space=False))
        self.assertTrue(dm2._try_idle_correction(now=dm2._last_key_time + 0.45))
        self.assertEqual(d2.text, "choose the tag and the")
        self.assertEqual(d2.layout, "us")

        # 3) Safety: sentence-start Hebrew words typed in US still switch to IL
        for us_typed, exp_he in [("trhe", "אריק"), ("anj", "שמח")]:
            ds, dms = self._make_daemon("us")
            dms.process_events(_tap_keystrokes(ds, string_to_keystrokes(us_typed, "us"), trailing_space=True))
            self.assertEqual(ds.text, f"{exp_he} ", f"Sentence-start {us_typed!r} should switch to {exp_he!r}")
            self.assertEqual(ds.layout, "il")

        # 4) Safety: mid-Hebrew-sentence English words whose IL rendering has an internal sofit
        #    must STILL switch IL->US (never falsely rewritten by IL 'insert' typo)
        for en_word in ("top", "vol", "jira"):
            di, dmi = self._make_daemon("il")
            dmi.process_events(_tap_keystrokes(di, string_to_keystrokes("שלום", "il"), trailing_space=True))
            dmi.process_events(_tap_keystrokes(di, string_to_keystrokes(en_word, "us"), trailing_space=True))
            self.assertEqual(di.text, f"שלום {en_word} ", f"IL->US {en_word!r} should switch cleanly")
            self.assertEqual(di.layout, "us")

    def test_report11_etc_trailing_slash_no_idle_switch_to_hebrew(self) -> None:
        """Report #11 (Dec 9): typing 'etc/' mid-English-sentence ('all have good avatars,
        banners, bios etc/') and pausing 508ms before Backspace + '.' must NOT idle-switch
        US->IL to 'קאב.' (turning the user's fix into 'קאבץ'). Unix dirs + '/' ('src/', 'var/',
        'usr/', 'api/') also stay in US, while genuine Hebrew words + '.' typed in US
        ('akuo/' -> 'שלום.', 'yuc/' -> 'טוב.', ',usv/' -> 'תודה.') still switch cleanly."""
        # 1) Exact Report #11 sequence: idle pause after 'etc/', then user Backspace + '.'
        d1, dm1 = self._make_daemon("us")
        for w in ("the", "social", "hadnles", "all", "have", "good", "avatars,", "banners,", "bios"):
            dm1.process_events(_tap_keystrokes(d1, string_to_keystrokes(w, "us"), trailing_space=True))
        dm1.process_events(_tap_keystrokes(d1, string_to_keystrokes("etc/", "us"), trailing_space=False))
        self.assertFalse(dm1._try_idle_correction(now=dm1._last_key_time + 0.508))
        self.assertEqual(d1.layout, "us")
        self.assertEqual(d1.text, "the social handles all have good avatars, banners, bios etc/")

        dot_code = string_to_keystrokes(".", "us")[0].code
        t_bs = dm1._last_key_time + 0.510
        dm1.process_events([
            RawKeyEvent(code=KEY_BACKSPACE, value=1, timestamp=t_bs, is_pointer=False, device_name="sim"),
            RawKeyEvent(code=KEY_BACKSPACE, value=0, timestamp=t_bs + 0.025, is_pointer=False, device_name="sim"),
            RawKeyEvent(code=dot_code, value=1, timestamp=t_bs + 0.134, is_pointer=False, device_name="sim"),
            RawKeyEvent(code=dot_code, value=0, timestamp=t_bs + 0.246, is_pointer=False, device_name="sim"),
        ])
        self.assertEqual(d1.layout, "us")
        self.assertEqual(d1.text, "the social handles all have good avatars, banners, bios etc.")

        # 2) Safety: Unix dirs and English words + '/' stay in US on both Space and idle pause
        for tok in ("etc/", "src/", "var/", "usr/", "api/", "to/"):
            ds, dms = self._make_daemon("us")
            dms.process_events(_tap_keystrokes(ds, string_to_keystrokes(tok, "us"), trailing_space=True))
            self.assertEqual(ds.layout, "us", f"False Space switch on {tok!r}")
            self.assertEqual(ds.text, f"{tok} ")
            di, dmi = self._make_daemon("us")
            dmi.process_events(_tap_keystrokes(di, string_to_keystrokes(tok, "us"), trailing_space=False))
            self.assertFalse(dmi._try_idle_correction(now=dmi._last_key_time + 0.45))
            self.assertEqual(di.layout, "us", f"False idle switch on {tok!r}")
            self.assertEqual(di.text, tok)

        # 3) Positive: genuine Hebrew words + '.' typed in US still switch cleanly
        #    (mid-word for 'שלום.'/'תודה.', idle pause for 'טוב.'/'קצת.', and Space for all)
        for he_word, via_idle in (("שלום.", False), ("טוב.", True), ("תודה.", False), ("קצת.", True)):
            ks_he = string_to_keystrokes(he_word, "il")
            dh, dmh = self._make_daemon("us")
            dmh.process_events(_tap_keystrokes(dh, ks_he, trailing_space=True))
            self.assertEqual(dh.layout, "il")
            self.assertEqual(dh.text, f"{he_word} ")
            dhi, dmhi = self._make_daemon("us")
            dmhi.process_events(_tap_keystrokes(dhi, ks_he, trailing_space=False))
            if via_idle:
                self.assertTrue(dmhi._try_idle_correction(now=dmhi._last_key_time + 0.45))
            self.assertEqual(dhi.layout, "il")
            self.assertEqual(dhi.text, he_word)

    def test_reports12_to_14_passthrough_replays_and_safety(self) -> None:
        """Reports #12-#14 (Dec 9) end-to-end passthrough replays:
        - #12: 'we can ekeep them connected' with 9ms overlapping e+k mash -> 'we can keep them connected'
          (untimed/slow >30ms 'ekeep' stays untouched).
        - #13: 'because e,.g. now in ' -> 'because e.g. now in ' (valid 'e.g.,' stays untouched).
        - #14: 'to clouflare iiuc) ' -> 'to cloudflare iiuc) ' and
          'make sure it does and update agentsm.d\\n' -> 'make sure it does and update agents.md\\n'
          (Linux 'pam.d'/'system.d' and code 'point.y'/'self.s' stay untouched)."""
        # #12: 9ms overlapping e+k mash fixes 'ekeep' -> 'keep'
        def _build_ekeep_events(ek_gap_s: float = 0.009, overlap: bool = True, trailing_space: bool = True):
            evs = []
            ts = 100.0
            ks_e = string_to_keystrokes("e", "us")[0]
            ks_k = string_to_keystrokes("k", "us")[0]
            ks_p = string_to_keystrokes("p", "us")[0]
            if overlap:
                evs.append(RawKeyEvent(code=ks_e.code, value=1, timestamp=ts, is_pointer=False, device_name="sim"))
                evs.append(RawKeyEvent(code=ks_k.code, value=1, timestamp=ts + ek_gap_s, is_pointer=False, device_name="sim"))
                evs.append(RawKeyEvent(code=ks_e.code, value=0, timestamp=ts + 0.050, is_pointer=False, device_name="sim"))
                evs.append(RawKeyEvent(code=ks_k.code, value=0, timestamp=ts + ek_gap_s + 0.095, is_pointer=False, device_name="sim"))
                ts += 0.19
            else:
                evs.append(RawKeyEvent(code=ks_e.code, value=1, timestamp=ts, is_pointer=False, device_name="sim"))
                evs.append(RawKeyEvent(code=ks_e.code, value=0, timestamp=ts + 0.04, is_pointer=False, device_name="sim"))
                ts += ek_gap_s
                evs.append(RawKeyEvent(code=ks_k.code, value=1, timestamp=ts, is_pointer=False, device_name="sim"))
                evs.append(RawKeyEvent(code=ks_k.code, value=0, timestamp=ts + 0.05, is_pointer=False, device_name="sim"))
                ts += 0.10
            for ks in (ks_e, ks_e, ks_p):
                evs.append(RawKeyEvent(code=ks.code, value=1, timestamp=ts, is_pointer=False, device_name="sim"))
                evs.append(RawKeyEvent(code=ks.code, value=0, timestamp=ts + 0.05, is_pointer=False, device_name="sim"))
                ts += 0.12
            if trailing_space:
                evs.append(RawKeyEvent(code=KEY_SPACE, value=1, timestamp=ts, is_pointer=False, device_name="sim"))
                evs.append(RawKeyEvent(code=KEY_SPACE, value=0, timestamp=ts + 0.04, is_pointer=False, device_name="sim"))
            return evs

        d12, dm12 = self._make_daemon("us")
        for w in ("we", "can"):
            dm12.process_events(_tap_keystrokes(d12, string_to_keystrokes(w, "us"), trailing_space=True))
        dm12.process_events(_build_ekeep_events(ek_gap_s=0.009, overlap=True, trailing_space=True))
        dm12.process_events(_tap_keystrokes(d12, string_to_keystrokes("them", "us"), trailing_space=True))
        dm12.process_events(_tap_keystrokes(d12, string_to_keystrokes("connected", "us"), trailing_space=False))
        self.assertEqual(d12.text, "we can keep them connected")

        # Slow (>30ms) or non-overlapping 'ekeep' stays untouched
        for kw_s in ({"ek_gap_s": 0.060, "overlap": True}, {"ek_gap_s": 0.080, "overlap": False}):
            d12s, dm12s = self._make_daemon("us")
            dm12s.process_events(_build_ekeep_events(**kw_s, trailing_space=True))
            self.assertEqual(d12s.text, "ekeep ")

        # #13: 'because e,.g. now in ' -> 'because e.g. now in ' and valid 'e.g.,' untouched
        d13, dm13 = self._make_daemon("us")
        for w in ("because", "e,.g.", "now", "in"):
            dm13.process_events(_tap_keystrokes(d13, string_to_keystrokes(w, "us"), trailing_space=True))
        self.assertEqual(d13.text, "because e.g. now in ")

        d13s, dm13s = self._make_daemon("us")
        for w in ("e.g.,", "i.e.,"):
            dm13s.process_events(_tap_keystrokes(d13s, string_to_keystrokes(w, "us"), trailing_space=True))
        self.assertEqual(d13s.text, "e.g., i.e., ")

        # #14: 'to clouflare iiuc) ' and 'make sure it does and update agentsm.d\n'
        d14, dm14 = self._make_daemon("us")
        for w in ("to", "clouflare", "iiuc)"):
            dm14.process_events(_tap_keystrokes(d14, string_to_keystrokes(w, "us"), trailing_space=True))
        self.assertEqual(d14.text, "to cloudflare iiuc) ")

        d14b, dm14b = self._make_daemon("us")
        for w in ("make", "sure", "it", "does", "and", "update"):
            dm14b.process_events(_tap_keystrokes(d14b, string_to_keystrokes(w, "us"), trailing_space=True))
        dm14b.process_events(_tap_keystrokes(d14b, string_to_keystrokes("agentsm.d", "us"), trailing_space=False))
        dm14b.process_events([d14b.physical_event(KEY_ENTER, 1), d14b.physical_event(KEY_ENTER, 0)])
        self.assertEqual(d14b.text, "make sure it does and update agents.md\n")

        for safe_fn in ("pam.d", "system.d", "point.y", "self.s"):
            dsf, dmsf = self._make_daemon("us")
            dmsf.process_events(_tap_keystrokes(dsf, string_to_keystrokes(safe_fn, "us"), trailing_space=True))
            self.assertEqual(dsf.text, f"{safe_fn} ", f"False positive replay on {safe_fn!r}")

    def test_report1_targged_passthrough_replay_and_safety(self) -> None:
        """Report #1 (Dec 9 07:35): 'Only highly sensitive stuff are targged ' fixes
        'targged' -> 'tagged' on Space and idle pause, while leaving Title-Case 'Targged',
        ALL-CAPS 'TARGGED', and real words ('targeted', 'triggered') untouched."""
        d1, dm1 = self._make_daemon("us")
        for w in ("Only", "highly", "sensitive", "stuff", "are", "targged"):
            dm1.process_events(_tap_keystrokes(d1, string_to_keystrokes(w, "us"), trailing_space=True))
        self.assertEqual(d1.text, "Only highly sensitive stuff are tagged ")

        # Idle pause after 'targged' also fixes cleanly
        d2, dm2 = self._make_daemon("us")
        dm2.process_events(_tap_keystrokes(d2, string_to_keystrokes("targged", "us"), trailing_space=False))
        self.assertTrue(dm2._try_idle_correction(now=dm2._last_key_time + 0.45))
        self.assertEqual(d2.text, "tagged")

        for safe_w in ("Targged", "TARGGED", "targeted", "triggered"):
            ds, dms = self._make_daemon("us")
            dms.process_events(_tap_keystrokes(ds, string_to_keystrokes(safe_w, "us"), trailing_space=True))
            self.assertEqual(ds.text, f"{safe_w} ", f"False positive replay on {safe_w!r}")

    def test_report1_some_of_myprojects_passthrough_replay_and_safety(self) -> None:
        """Report #1 (Dec 9 16:24): 'but in general some of myprojects ' splits 'myprojects' ->
        'my projects' on Space (leaving 'some of' untouched via replaces_prev_count=0), while
        idle pause before Space (protects 'myprojects.com'/'myprojects/'), standalone 'myprojects',
        'part of myproject', 'contents of myprojects', Title/UPPER, and quoted forms stay untouched."""
        d1, dm1 = self._make_daemon("us")
        for w in ("but", "in", "general", "some", "of", "myprojects"):
            dm1.process_events(_tap_keystrokes(d1, string_to_keystrokes(w, "us"), trailing_space=True))
        self.assertEqual(d1.text, "but in general some of my projects ")

        # Idle pause without Space must NOT split (protects typing 'myprojects.com' / 'myprojects/')
        d2, dm2 = self._make_daemon("us")
        for w in ("some", "of"):
            dm2.process_events(_tap_keystrokes(d2, string_to_keystrokes(w, "us"), trailing_space=True))
        dm2.process_events(_tap_keystrokes(d2, string_to_keystrokes("myprojects", "us"), trailing_space=False))
        self.assertFalse(dm2._try_idle_correction(now=dm2._last_key_time + 0.50))
        self.assertEqual(d2.text, "some of myprojects")

        # Safety replays: standalone, non-partitive, singular, Title/UPPER, and quoted stay untouched
        for phrase in [
            ("cd", "myprojects"),
            ("part", "of", "myproject"),
            ("contents", "of", "myprojects"),
            ("some", "of", "MyProjects"),
            ("some", "of", "MYPROJECTS"),
            ("some", "of", '"myprojects"'),
        ]:
            ds, dms = self._make_daemon("us")
            for w in phrase:
                dms.process_events(_tap_keystrokes(ds, string_to_keystrokes(w, "us"), trailing_space=True))
            self.assertEqual(ds.text, " ".join(phrase) + " ", f"False positive replay on {phrase!r}")

    def test_report4_concisely_eg_and_quoted_limt_passthrough_replay(self) -> None:
        """Report #4 (Dec 9 16:29): 'concisely, e,g, \"limt users ' fixes 'e,g,' -> 'e.g.'
        via prose lookbehind and '\"limt' -> '\"limit' via 4-char dist-2 repeated-letter omission,
        while code tuples/lists ('return e,g,', 'a, b, d, e,g, f'), standalone 'e,g,',
        and Title/UPPER 'Limt'/'LIMT' stay untouched."""
        d1, dm1 = self._make_daemon("us")
        for w in ("simply", "and", "concisely,", "e,g,", '"limt', "users"):
            dm1.process_events(_tap_keystrokes(d1, string_to_keystrokes(w, "us"), trailing_space=True))
        self.assertEqual(d1.text, 'simply and concisely, e.g. "limit users ')

        # Parenthesized '(e,g,' after prose word also fixes cleanly
        d2, dm2 = self._make_daemon("us")
        for w in ("other", "projects", "(e,g,", "demo)"):
            dm2.process_events(_tap_keystrokes(d2, string_to_keystrokes(w, "us"), trailing_space=True))
        self.assertEqual(d2.text, "other projects (e.g. demo) ")

        # Safety replays: code/list contexts, standalone 'e,g,', and Title/UPPER stay untouched
        for phrase in [
            ("e,g,", "test"),
            ("return", "e,g,", "x"),
            ("d,", "e,g,", "f"),
            ("concisely,", "e.g,", "x"),
            ("concisely,", "E,G,", "x"),
            ("Limt", "users"),
            ("LIMT", "users"),
            ("prnt", "val"),
        ]:
            ds, dms = self._make_daemon("us")
            for w in phrase:
                dms.process_events(_tap_keystrokes(ds, string_to_keystrokes(w, "us"), trailing_space=True))
            self.assertEqual(ds.text, " ".join(phrase) + " ", f"False positive replay on {phrase!r}")

    def test_reports5_to_15_passthrough_replays_and_safety(self) -> None:
        """End-to-end passthrough replays for Reports #5, #6, #7, #10, #13, #15 (Dec 9 16:36-16:55):
        - #5: 'we are bootstrapepd so ' -> 'we are bootstrapped so '
        - #6 & #7: 'it makes more sense ot test on our oiwn ' -> 'it makes more sense to test on our own '
        - #10: idle pause after 'consider it quivalent' -> 'consider it equivalent' (safe on rare prefixes)
        - #13: 'produce thel ink?' -> 'produce the link?'
        - #15: 'maybe some coed or ideas ' -> 'maybe some code or ideas '."""
        # #5: bootstrapepd -> bootstrapped
        d5, dm5 = self._make_daemon("us")
        for w in ("we", "are", "bootstrapepd", "so"):
            dm5.process_events(_tap_keystrokes(d5, string_to_keystrokes(w, "us"), trailing_space=True))
        self.assertEqual(d5.text, "we are bootstrapped so ")

        # #6 & #7: sense ot test + oiwn
        d67, dm67 = self._make_daemon("us")
        for w in ("it", "makes", "more", "sense", "ot", "test", "on", "our", "oiwn"):
            dm67.process_events(_tap_keystrokes(d67, string_to_keystrokes(w, "us"), trailing_space=True))
        self.assertEqual(d67.text, "it makes more sense to test on our own ")

        # #10: idle pause on 8+ char leading-char omission ('quivalent' -> 'equivalent')
        d10, dm10 = self._make_daemon("us")
        for w in ("or", "we", "can", "consider", "it"):
            dm10.process_events(_tap_keystrokes(d10, string_to_keystrokes(w, "us"), trailing_space=True))
        dm10.process_events(_tap_keystrokes(d10, string_to_keystrokes("quivalent", "us"), trailing_space=False))
        self.assertTrue(dm10._try_idle_correction(now=dm10._last_key_time + 0.45))
        self.assertEqual(d10.text, "or we can consider it equivalent")

        # Idle-omit safety: trailing omissions, shorter leading omits, and rare prefixes stay untouched
        for safe_idle in ("committe", "differen", "ressure", "ettling", "superor", "zaland"):
            dsi, dmsi = self._make_daemon("us")
            dmsi.process_events(_tap_keystrokes(dsi, string_to_keystrokes(safe_idle, "us"), trailing_space=False))
            self.assertFalse(
                dmsi._try_idle_correction(now=dmsi._last_key_time + 0.45),
                f"False positive idle omit on {safe_idle!r} -> {dsi.text!r}",
            )

        # #13: 'produce thel ink?' -> 'produce the link?'
        d13, dm13 = self._make_daemon("us")
        for w in ("produce", "thel"):
            dm13.process_events(_tap_keystrokes(d13, string_to_keystrokes(w, "us"), trailing_space=True))
        dm13.process_events(_tap_keystrokes(d13, string_to_keystrokes("ink?", "us"), trailing_space=False))
        self.assertEqual(d13.text, "produce the link?")

        # #15: 'maybe some coed or ideas ' -> 'maybe some code or ideas '
        d15, dm15 = self._make_daemon("us")
        for w in ("maybe", "some", "coed", "or", "ideas"):
            dm15.process_events(_tap_keystrokes(d15, string_to_keystrokes(w, "us"), trailing_space=True))
        self.assertEqual(d15.text, "maybe some code or ideas ")

        # Safety replays: ambiguous/real phrases stay untouched
        for safe_phrase in [
            ("need", "ot", "pay"),
            ("sense", "OT", "test"),
            ("some", "coed", "dorms"),
            ("Coed", "or", "ideas"),
            ("Thel", "ink"),
            ("opwn", "file"),
        ]:
            ds, dms = self._make_daemon("us")
            for w in safe_phrase:
                dms.process_events(_tap_keystrokes(ds, string_to_keystrokes(w, "us"), trailing_space=True))
            self.assertEqual(ds.text, " ".join(safe_phrase) + " ", f"False positive replay on {safe_phrase!r}")

    def test_reports1_to_3_he_echo_he_lead_graze_how_ware_passthrough_replays(self) -> None:
        """End-to-end passthrough replays for Reports #1-#3 (Dec 9 17:11-17:13):
        - #1: 'אז עכשיו זה עבובד הרבה יותר טוב' -> 'אז עכשיו זה עובד הרבה יותר טוב'
        - #2: 'hi friends how ware yuo ' -> 'hi friends how are you '
        - #3: 'היי חברים קרציתי להראות ' -> 'היי חברים רציתי להראות '."""
        # #1: עבובד -> עובד
        d1, dm1 = self._make_daemon("il")
        for w in ("אז", "עכשיו", "זה", "עבובד", "הרבה", "יותר", "טוב"):
            dm1.process_events(_tap_keystrokes(d1, string_to_keystrokes(w, "il"), trailing_space=True))
        self.assertEqual(d1.text, "אז עכשיו זה עובד הרבה יותר טוב ")

        # #2: how ware yuo -> how are you
        d2, dm2 = self._make_daemon("us")
        for w in ("hi", "friends", "how", "ware", "yuo"):
            dm2.process_events(_tap_keystrokes(d2, string_to_keystrokes(w, "us"), trailing_space=True))
        self.assertEqual(d2.text, "hi friends how are you ")

        # #3: קרציתי -> רציתי
        d3, dm3 = self._make_daemon("il")
        for w in ("היי", "חברים", "קרציתי", "להראות"):
            dm3.process_events(_tap_keystrokes(d3, string_to_keystrokes(w, "il"), trailing_space=True))
        self.assertEqual(d3.text, "היי חברים רציתי להראות ")

        # Safety replays
        for layout, phrase in [
            ("us", ("how,", "ware")),
            ("us", ("how", "Ware")),
            ("us", ("the", "ware")),
            ("il", ("שרציתי", "להראות")),
            ("il", ("אעבור", "לדלעת")),
        ]:
            ds, dms = self._make_daemon(layout)
            for w in phrase:
                dms.process_events(_tap_keystrokes(ds, string_to_keystrokes(w, layout), trailing_space=True))
            self.assertEqual(ds.text, " ".join(phrase) + " ", f"False positive replay on {phrase!r}")

    def test_report1_propmt2bot_alnum_swap_passthrough_replay(self) -> None:
        """Report #1 (Dec 9 17:24): 'by using compaction adn dreaming in propmt2bot and '
        fixes 'adn' -> 'and' and 'propmt2bot' -> 'prompt2bot', while leaving 'prompt2bnot',
        'Propmt2bot', 'propmt2bot.com', and 'oauth2token' untouched."""
        d1, dm1 = self._make_daemon("us")
        for w in ("by", "using", "compaction", "adn", "dreaming", "in", "propmt2bot", "and"):
            dm1.process_events(_tap_keystrokes(d1, string_to_keystrokes(w, "us"), trailing_space=True))
        self.assertEqual(d1.text, "by using compaction and dreaming in prompt2bot and ")

        # Also works on idle pause
        d2, dm2 = self._make_daemon("us")
        dm2.process_events(_tap_keystrokes(d2, string_to_keystrokes("propmt2bot", "us"), trailing_space=False))
        self.assertTrue(dm2._try_idle_correction(now=dm2._last_key_time + 0.45))
        self.assertEqual(d2.text, "prompt2bot")

        for safe_w in ("prompt2bnot", "Propmt2bot", "propmt2bot.com", "oauth2token"):
            ds, dms = self._make_daemon("us")
            dms.process_events(_tap_keystrokes(ds, string_to_keystrokes(safe_w, "us"), trailing_space=True))
            self.assertEqual(ds.text, f"{safe_w} ", f"False positive replay on {safe_w!r}")

        # Report #2 (Dec 9 17:26): 'number, desopite aafaik it ' -> 'number, despite afaik it '
        d_af, dm_af = self._make_daemon("us")
        for w in ("number,", "desopite", "aafaik", "it"):
            dm_af.process_events(_tap_keystrokes(d_af, string_to_keystrokes(w, "us"), trailing_space=True))
        self.assertEqual(d_af.text, "number, despite afaik it ")

    def test_reports3_and_4_prioroitized_textent_stravation_godo_passthrough_replays(self) -> None:
        """End-to-end passthrough replays for Reports #3-#4 (Dec 9 17:28-17:29):
        - #3a: 'should be prioroitized over ' -> 'should be prioritized over '
        - #3b+#3c: 'but not to the textent of stravation' (idle) -> 'but not to the extent of starvation'
        - #4: 'yes sounds godo' (idle) -> 'yes sounds good', while 'use godo' (idle) stays untouched."""
        d3a, dm3a = self._make_daemon("us")
        for w in ("should", "be", "prioroitized", "over"):
            dm3a.process_events(_tap_keystrokes(d3a, string_to_keystrokes(w, "us"), trailing_space=True))
        self.assertEqual(d3a.text, "should be prioritized over ")

        d3b, dm3b = self._make_daemon("us")
        for w in ("but", "not", "to", "the", "textent", "of"):
            dm3b.process_events(_tap_keystrokes(d3b, string_to_keystrokes(w, "us"), trailing_space=True))
        dm3b.process_events(_tap_keystrokes(d3b, string_to_keystrokes("stravation", "us"), trailing_space=False))
        self.assertTrue(dm3b._try_idle_correction(now=dm3b._last_key_time + 0.45))
        self.assertEqual(d3b.text, "but not to the extent of starvation")

        d4, dm4 = self._make_daemon("us")
        for w in ("yes", "sounds"):
            dm4.process_events(_tap_keystrokes(d4, string_to_keystrokes(w, "us"), trailing_space=True))
        dm4.process_events(_tap_keystrokes(d4, string_to_keystrokes("godo", "us"), trailing_space=False))
        self.assertTrue(dm4._try_idle_correction(now=dm4._last_key_time + 0.45))
        self.assertEqual(d4.text, "yes sounds good")

        # Safety: 'use godo' pausing mid-word on 'godot' must NOT idle-rewrite
        d4s, dm4s = self._make_daemon("us")
        dm4s.process_events(_tap_keystrokes(d4s, string_to_keystrokes("use", "us"), trailing_space=True))
        dm4s.process_events(_tap_keystrokes(d4s, string_to_keystrokes("godo", "us"), trailing_space=False))
        self.assertFalse(dm4s._try_idle_correction(now=dm4s._last_key_time + 0.45))
        self.assertEqual(d4s.text, "use godo")

    def test_report2_requeuee_passthrough_replay_and_safety(self) -> None:
        """End-to-end passthrough replay for Report #2 (Dec 9 18:03):
        - 'i fixed the bug in prompt2bot and will requeuee ' -> '... will requeue ' on Space
        - Idle pause before Space leaves trailing double-letter 'requeuee' untouched
        - Safety: Title/UPPER, '-ee' nouns ('reinvitee', 'retirees'), 'reddwarf', and
          standalone 'jjjj' (Vim/less scroll navigation, Report #1) stay untouched."""
        d2, dm2 = self._make_daemon("us")
        for w in ("i", "fixed", "the", "bug", "in", "prompt2bot", "and", "will", "requeuee"):
            dm2.process_events(_tap_keystrokes(d2, string_to_keystrokes(w, "us"), trailing_space=True))
        self.assertEqual(d2.text, "i fixed the bug in prompt2bot and will requeue ")

        # Idle pause without Space must NOT rewrite trailing double-letter 'requeuee'
        d2i, dm2i = self._make_daemon("us")
        dm2i.process_events(_tap_keystrokes(d2i, string_to_keystrokes("requeuee", "us"), trailing_space=False))
        self.assertFalse(dm2i._try_idle_correction(now=dm2i._last_key_time + 1.10))
        self.assertEqual(d2i.text, "requeuee")

        for safe_w in ("Requeuee", "REQUEUEE", "reinvitee", "retirees", "reddwarf"):
            ds, dms = self._make_daemon("us")
            dms.process_events(_tap_keystrokes(ds, string_to_keystrokes(safe_w, "us"), trailing_space=True))
            self.assertEqual(ds.text, f"{safe_w} ", f"False positive replay on {safe_w!r}")

        # Report #1 safety: standalone 'jjjj' (indistinguishable from Vim/less scrolling) stays 'jjjj'
        d1s, dm1s = self._make_daemon("us")
        dm1s.process_events(_tap_keystrokes(d1s, string_to_keystrokes("jjjj", "us"), trailing_space=False))
        self.assertFalse(dm1s._try_idle_correction(now=dm1s._last_key_time + 1.50))
        self.assertEqual(d1s.text, "jjjj")
        self.assertEqual(d1s.layout, "us")

    def test_reports3_and_5_ptgal_mash_and_a_lot_fo_passthrough_replays(self) -> None:
        """End-to-end passthrough replays for Reports #3 & #5 (Dec 9 18:32-18:34):
        - #3: 'ptgal on this ' with 2ms overlapping t+g left-index mash -> 'ptal on this ';
          slow/non-overlapping 'ptgal ' and TitleCase 'Ptgal ' stay untouched.
        - #5: 'there is a lot fo friction' fixes 'fo' -> 'of' immediately on Space after 'fo'
          ('there is a lot of friction'), while idle pause on 'there is a lot fo' (prefix of
          'for'/'form'/'found') and safety phrases ('a lot FO ', 'a lot, fo ', 'a set fo ',
          'fo sho ') stay untouched.
        - #4 safety: 'can you link the instgaram forme' + Enter fixes 'instgaram' -> 'instagram'
          while leaving attested 'forme' untouched."""
        def _build_ptgal_events(
            tg_gap_s: float = 0.002,
            overlap: bool = True,
            capitalized: bool = False,
            trailing_space: bool = True,
        ) -> List[RawKeyEvent]:
            p_c = string_to_keystrokes("p", "us")[0].code
            t_c = string_to_keystrokes("t", "us")[0].code
            g_c = string_to_keystrokes("g", "us")[0].code
            a_c = string_to_keystrokes("a", "us")[0].code
            l_c = string_to_keystrokes("l", "us")[0].code
            evs: List[RawKeyEvent] = []
            ts = 500.0
            if capitalized:
                evs.append(RawKeyEvent(code=KEY_LEFTSHIFT, value=1, timestamp=ts - 0.005, is_pointer=False, device_name="sim"))
            evs.append(RawKeyEvent(code=p_c, value=1, timestamp=ts, is_pointer=False, device_name="sim"))
            if capitalized:
                evs.append(RawKeyEvent(code=KEY_LEFTSHIFT, value=0, timestamp=ts + 0.010, is_pointer=False, device_name="sim"))
            if overlap:
                evs.append(RawKeyEvent(code=t_c, value=1, timestamp=ts + 0.084, is_pointer=False, device_name="sim"))
                evs.append(RawKeyEvent(code=g_c, value=1, timestamp=ts + 0.084 + tg_gap_s, is_pointer=False, device_name="sim"))
                evs.append(RawKeyEvent(code=p_c, value=0, timestamp=ts + 0.093, is_pointer=False, device_name="sim"))
                evs.append(RawKeyEvent(code=a_c, value=1, timestamp=ts + 0.131, is_pointer=False, device_name="sim"))
                evs.append(RawKeyEvent(code=g_c, value=0, timestamp=ts + 0.182, is_pointer=False, device_name="sim"))
                evs.append(RawKeyEvent(code=t_c, value=0, timestamp=ts + 0.207, is_pointer=False, device_name="sim"))
                evs.append(RawKeyEvent(code=l_c, value=1, timestamp=ts + 0.219, is_pointer=False, device_name="sim"))
                evs.append(RawKeyEvent(code=l_c, value=0, timestamp=ts + 0.264, is_pointer=False, device_name="sim"))
                evs.append(RawKeyEvent(code=a_c, value=0, timestamp=ts + 0.280, is_pointer=False, device_name="sim"))
                ts += 0.314
            else:
                evs.append(RawKeyEvent(code=p_c, value=0, timestamp=ts + 0.040, is_pointer=False, device_name="sim"))
                ts += 0.080
                for c_k in (t_c, g_c, a_c, l_c):
                    evs.append(RawKeyEvent(code=c_k, value=1, timestamp=ts, is_pointer=False, device_name="sim"))
                    evs.append(RawKeyEvent(code=c_k, value=0, timestamp=ts + 0.040, is_pointer=False, device_name="sim"))
                    ts += 0.080
            if trailing_space:
                evs.append(RawKeyEvent(code=KEY_SPACE, value=1, timestamp=ts, is_pointer=False, device_name="sim"))
                evs.append(RawKeyEvent(code=KEY_SPACE, value=0, timestamp=ts + 0.069, is_pointer=False, device_name="sim"))
            return evs

        # 1a) Exact Report #3 replay: 'ptgal' (2ms t+g overlap) + 'on this ' -> 'ptal on this '
        d3, dm3 = self._make_daemon("us")
        dm3.process_events(_build_ptgal_events(tg_gap_s=0.002, overlap=True, trailing_space=False))
        self.assertEqual(dm3._word_mash_pairs, [(1, 2)])
        dm3.process_events([d3.physical_event(KEY_SPACE, 1), d3.physical_event(KEY_SPACE, 0)])
        for w in ("on", "this"):
            dm3.process_events(_tap_keystrokes(d3, string_to_keystrokes(w, "us"), trailing_space=True))
        self.assertEqual(d3.text, "ptal on this ")

        # 1b) Safety: non-overlapping, slow (>30ms), or TitleCase 'Ptgal' stay untouched
        for kwargs_p, exp_p in [
            ({"overlap": False}, "ptgal "),
            ({"tg_gap_s": 0.050, "overlap": True}, "ptgal "),
            ({"tg_gap_s": 0.002, "overlap": True, "capitalized": True}, "Ptgal "),
        ]:
            dsp, dmsp = self._make_daemon("us")
            dmsp.process_events(_build_ptgal_events(**kwargs_p, trailing_space=True))
            self.assertEqual(dsp.text, exp_p, f"False positive ptgal replay for {kwargs_p}")

        # 2a) Exact Report #5 replay: 'there is a lot fo ' -> 'there is a lot of ', then 'friction'
        d5, dm5 = self._make_daemon("us")
        for w in ("there", "is", "a", "lot", "fo"):
            dm5.process_events(_tap_keystrokes(d5, string_to_keystrokes(w, "us"), trailing_space=True))
        self.assertEqual(d5.text, "there is a lot of ")
        dm5.process_events(_tap_keystrokes(d5, string_to_keystrokes("friction", "us"), trailing_space=False))
        self.assertEqual(d5.text, "there is a lot of friction")

        # 2b) Idle-pause safety: 'there is a lot fo' without Space must NOT rewrite ('for'/'form')
        d5i, dm5i = self._make_daemon("us")
        for w in ("there", "is", "a", "lot"):
            dm5i.process_events(_tap_keystrokes(d5i, string_to_keystrokes(w, "us"), trailing_space=True))
        dm5i.process_events(_tap_keystrokes(d5i, string_to_keystrokes("fo", "us"), trailing_space=False))
        self.assertFalse(dm5i._try_idle_correction(now=dm5i._last_key_time + 0.60))
        self.assertEqual(d5i.text, "there is a lot fo")

        # 2c) Safety phrases around 'fo' stay untouched
        for seq_s, exp_s in [
            (("a", "lot", "FO"), "a lot FO "),
            (("a", "lot", "Fo"), "a lot Fo "),
            (("a", "lot,", "fo"), "a lot, fo "),
            (("a", "set", "fo"), "a set fo "),
            (("fo", "sho"), "fo sho "),
        ]:
            ds5, dms5 = self._make_daemon("us")
            for w in seq_s:
                dms5.process_events(_tap_keystrokes(ds5, string_to_keystrokes(w, "us"), trailing_space=True))
            self.assertEqual(ds5.text, exp_s, f"False positive fo replay on {seq_s!r}")

        # 3) Report #4 safety: 'can you link the instgaram forme' + Enter fixes 'instgaram', keeps 'forme'
        d4, dm4 = self._make_daemon("us")
        for w in ("can", "you", "link", "the", "instgaram"):
            dm4.process_events(_tap_keystrokes(d4, string_to_keystrokes(w, "us"), trailing_space=True))
        dm4.process_events(_tap_keystrokes(d4, string_to_keystrokes("forme", "us"), trailing_space=False))
        dm4.process_events([d4.physical_event(KEY_ENTER, 1), d4.physical_event(KEY_ENTER, 0)])
        self.assertEqual(d4.text, "can you link the instagram forme\n")

    def test_report6_dmoe_no_false_dome_passthrough_replay(self) -> None:
        """End-to-end passthrough replay for Report #6 (Dec 9 18:41):
        'or alternaticvely use a dmoe number with the code.' must fix 'alternaticvely' ->
        'alternatively' while abstaining on ambiguous 4-char rollover 'dmoe' (NOT rewriting
        it into 'dome' when tau-2 rivals 'mode' z=4.63 and 'demo' z=4.06 outrank 'dome' z=3.90).
        Also verifies TitleCase 'Dmoe ' and 'Aanl ' stay untouched."""
        d6, dm6 = self._make_daemon("us")
        for w in ("or", "alternaticvely", "use", "a", "dmoe", "number", "with", "the"):
            dm6.process_events(_tap_keystrokes(d6, string_to_keystrokes(w, "us"), trailing_space=True))
        dm6.process_events(_tap_keystrokes(d6, string_to_keystrokes("code.", "us"), trailing_space=False))
        self.assertEqual(d6.text, "or alternatively use a dmoe number with the code.")

        for safe_tok in ("Dmoe", "Aanl", "Fomr"):
            ds6, dms6 = self._make_daemon("us")
            dms6.process_events(_tap_keystrokes(ds6, string_to_keystrokes(safe_tok, "us"), trailing_space=True))
            self.assertEqual(ds6.text, f"{safe_tok} ", f"False positive replay on {safe_tok!r}")

    def test_report7_justadded_and_report8_teeing_passthrough_replays(self) -> None:
        """End-to-end passthrough replays for Reports #7-#8 (Dec 9 19:19):
        - #7: 'we started out with less things freom js and justadded them ' ->
          'we started out with less things from js and just added them '
        - #7 safety: 'Justadded ', 'withdrawn ', 'thevoice ' stay untouched.
        - #8 safety: 'as agents are used to teeing them up ' stays untouched."""
        d7, dm7 = self._make_daemon("us")
        for w in ("we", "started", "out", "with", "less", "things", "freom", "js", "and", "justadded", "them"):
            dm7.process_events(_tap_keystrokes(d7, string_to_keystrokes(w, "us"), trailing_space=True))
        self.assertEqual(d7.text, "we started out with less things from js and just added them ")

        for safe_w in ("Justadded", "withdrawn", "thevoice"):
            ds7, dms7 = self._make_daemon("us")
            dms7.process_events(_tap_keystrokes(ds7, string_to_keystrokes(safe_w, "us"), trailing_space=True))
            self.assertEqual(ds7.text, f"{safe_w} ", f"False positive replay on {safe_w!r}")

        d8, dm8 = self._make_daemon("us")
        for w in ("as", "agents", "are", "used", "to", "teeing", "them", "up"):
            dm8.process_events(_tap_keystrokes(d8, string_to_keystrokes(w, "us"), trailing_space=True))
        self.assertEqual(d8.text, "as agents are used to teeing them up ")

    def test_report9_hebrew_optimizatzia_passthrough_replay(self) -> None:
        """End-to-end passthrough replay for Report #9 (Dec 9 19:23):
        'עבודות אופטעימיזציה על הרתמה ' -> 'עבודות אופטימיזציה על הרתמה ',
        while ambiguous 'עובודות ' and suffixed 'הרפובליקניתך ' stay untouched."""
        d9, dm9 = self._make_daemon("il")
        for w in ("עבודות", "אופטעימיזציה", "על", "הרתמה"):
            dm9.process_events(_tap_keystrokes(d9, string_to_keystrokes(w, "il"), trailing_space=True))
        self.assertEqual(d9.text, "עבודות אופטימיזציה על הרתמה ")

        for safe_he in ("עובודות", "הרפובליקניתך", "הסתייגותך"):
            ds9, dms9 = self._make_daemon("il")
            dms9.process_events(_tap_keystrokes(ds9, string_to_keystrokes(safe_he, "il"), trailing_space=True))
            self.assertEqual(ds9.text, f"{safe_he} ", f"False positive Hebrew replay on {safe_he!r}")

    def test_report2_hebrew_internal_sofit_idle_and_boundary_passthrough_replay(self) -> None:
        """End-to-end passthrough replay for Report #2 (Dec 9 19:34):
        - Idle pause: 'brtv' (mid-word switch -> 'נראה') + ' סבבה אפשר להםיץ' + 350ms idle ->
          'נראה סבבה אפשר להפיץ'
        - Word boundary: 'אפשר להםיץ ' -> 'אפשר להפיץ '
        - Safety: 'שלוםלך', 'שלוםלב', 'פעיםות', 'באוךן', 'עבןדה' stay untouched on both idle & Space."""
        desk = SimulatedPassthroughDesktop("us")
        cfg = Config(
            key_delay_ms=0.0,
            pre_delete_settle_ms=0.0,
            switch_settle_ms=0.0,
            switch_timeout_ms=50.0,
        )
        dm = RetypeDaemon(
            cfg,
            layout_mgr=desk,
            detector=self.shared_detector,
            monitor=desk,
            vkbd=desk,
        )
        # Type 'brtv ' (mid-word switches us->il to 'נראה ') then 'סבבה אפשר להםיץ' without trailing space
        dm.process_events(_tap_keystrokes(desk, string_to_keystrokes("brtv", "us"), trailing_space=True))
        for w in ("סבבה", "אפשר"):
            dm.process_events(_tap_keystrokes(desk, string_to_keystrokes(w, "il"), trailing_space=True))
        dm.process_events(_tap_keystrokes(desk, string_to_keystrokes("להםיץ", "il"), trailing_space=False))
        self.assertEqual(desk.layout, "il")
        self.assertEqual(desk.text, "נראה סבבה אפשר להםיץ")
        fired = dm._try_idle_correction(now=time.monotonic() + 1.0)
        self.assertTrue(fired)
        self.assertEqual(desk.text, "נראה סבבה אפשר להפיץ")

        # Word-boundary replay with trailing Space
        d2, dm2 = self._make_daemon("il")
        for w in ("אפשר", "להםיץ"):
            dm2.process_events(_tap_keystrokes(d2, string_to_keystrokes(w, "il"), trailing_space=True))
        self.assertEqual(d2.text, "אפשר להפיץ ")

        # Missing-space Hebrew sofit pair splits cleanly on Space (never corrupted by sofit sub)
        ds_ms, dms_ms = self._make_daemon("il")
        dms_ms.process_events(
            _tap_keystrokes(ds_ms, string_to_keystrokes("שלוםלך", "il"), trailing_space=True)
        )
        self.assertEqual(ds_ms.text, "שלום לך ")

        # Safety: mid-word pause / wrong-sofit / ambiguous tokens stay untouched on idle and Space
        for safe_he in ("שלוםלד", "פעיםות", "באוךן", "עבןדה"):
            ds_idle = SimulatedPassthroughDesktop("il")
            dms_idle = RetypeDaemon(
                cfg,
                layout_mgr=ds_idle,
                detector=self.shared_detector,
                monitor=ds_idle,
                vkbd=ds_idle,
            )
            dms_idle.process_events(
                _tap_keystrokes(ds_idle, string_to_keystrokes(safe_he, "il"), trailing_space=False)
            )
            dms_idle._try_idle_correction(now=time.monotonic() + 1.0)
            self.assertEqual(ds_idle.text, safe_he, f"False positive idle replay on {safe_he!r}")

            ds_sp, dms_sp = self._make_daemon("il")
            dms_sp.process_events(
                _tap_keystrokes(ds_sp, string_to_keystrokes(safe_he, "il"), trailing_space=True)
            )
            self.assertEqual(ds_sp.text, f"{safe_he} ", f"False positive boundary replay on {safe_he!r}")

    def test_report3_contraction_apostrophe_bracket_passthrough_replay(self) -> None:
        """End-to-end passthrough replay for Report #3 (Dec 9 19:44):
        - Word boundary: "can'[t click on buttons whatsapp " -> "can't click on buttons whatsapp "
        - Idle pause: "can'[t" + 350ms idle -> "can't"
        - Safety: dict indexing ("it['s ok'] ", idle "it['s"), quoted string indexing
          ("'can'[t] ", "'hello can'[t] "), and bracketed array access ("p[i] ") stay untouched."""
        # 1) Full sentence replay from Report #3
        d3, dm3 = self._make_daemon("us")
        for w in ("can'[t", "click", "on", "buttons", "whatsapp"):
            dm3.process_events(_tap_keystrokes(d3, string_to_keystrokes(w, "us"), trailing_space=True))
        self.assertEqual(d3.text, "can't click on buttons whatsapp ")

        # 2) Idle-pause fix on "can'[t" without Space
        d_idle, dm_idle = self._make_daemon("us")
        dm_idle.process_events(
            _tap_keystrokes(d_idle, string_to_keystrokes("can'[t", "us"), trailing_space=False)
        )
        self.assertEqual(d_idle.text, "can'[t")
        self.assertTrue(dm_idle._try_idle_correction(now=dm_idle._last_key_time + 0.40))
        self.assertEqual(d_idle.text, "can't")

        # 3) Safety: dict indexing, quoted string indexing, and array access stay untouched
        for phrase in ("it['s ok']", "'can'[t]", "'hello can'[t]", "p[i]"):
            ds, dms = self._make_daemon("us")
            for w in phrase.split(" "):
                dms.process_events(_tap_keystrokes(ds, string_to_keystrokes(w, "us"), trailing_space=True))
            self.assertEqual(ds.text, f"{phrase} ", f"False positive replay on {phrase!r}")

        # 4) Safety: idle pause while typing dict key "it['s" must NOT rewrite to "it's"
        ds_dict, dms_dict = self._make_daemon("us")
        dms_dict.process_events(
            _tap_keystrokes(ds_dict, string_to_keystrokes("it['s", "us"), trailing_space=False)
        )
        self.assertFalse(dms_dict._try_idle_correction(now=dms_dict._last_key_time + 0.40))
        self.assertEqual(ds_dict.text, "it['s")

    def test_reports4_to_7_il_sofit_swap_itts_and_link_top_it_passthrough_replays(self) -> None:
        """End-to-end passthrough replays for Reports #4-#7 (Dec 9 19:52-20:36):
        - #4: typing 'prmoptb2ot' (or 'prmopt2bot ') while stuck in Hebrew after Hebrew prose
          mid-word switches IL->US at 'פרצםפא' ('prmopt'); 'prmopt2bot ' further fixes to
          'prompt2bot ', while Hebrew 'אפשר להםיץ ' stays in IL and fixes to 'אפשר להפיץ '.
        - #5: 'chaff landing page should explain itt's the official ' -> \"... it's the official \",
          while 'ITT's ' and 'Itt's ' stay untouched.
        - #6 safety: 'for tewx and voice ' stays untouched.
        - #7: 'and voice and link top it<Enter>' -> 'and voice and link to it\\n' (and Space/period),
          while idle pause mid-'it' and 'link top items ' / 'can top it ' stay untouched."""
        # #4a: exact Report #4 sequence
        d4, dm4 = self._make_daemon("il")
        for w in ("בגדול", "איך", "שזה", "עובד"):
            dm4.process_events(_tap_keystrokes(d4, string_to_keystrokes(w, "il"), trailing_space=True))
        dm4.process_events(_tap_keystrokes(d4, string_to_keystrokes("prmoptb2ot", "us"), trailing_space=False))
        self.assertEqual(d4.text, "בגדול איך שזה עובד prmoptb2ot")
        self.assertEqual(d4.layout, "us")

        # #4b: 'prmopt2bot ' typed while stuck in Hebrew switches mid-word AND fixes to 'prompt2bot '
        d4b, dm4b = self._make_daemon("il")
        for w in ("איך", "שזה", "עובד"):
            dm4b.process_events(_tap_keystrokes(d4b, string_to_keystrokes(w, "il"), trailing_space=True))
        dm4b.process_events(_tap_keystrokes(d4b, string_to_keystrokes("prmopt2bot", "us"), trailing_space=True))
        self.assertEqual(d4b.text, "איך שזה עובד prompt2bot ")
        self.assertEqual(d4b.layout, "us")

        # #5: 'itt's' -> "it's" on Space and idle pause, while 'ITT's'/'Itt's' stay untouched
        d5, dm5 = self._make_daemon("us")
        for w in ("chaff", "landing", "page", "should", "explain", "itt's", "the", "ofificila"):
            dm5.process_events(_tap_keystrokes(d5, string_to_keystrokes(w, "us"), trailing_space=True))
        self.assertEqual(d5.text, "chaff landing page should explain it's the official ")

        d5i, dm5i = self._make_daemon("us")
        dm5i.process_events(_tap_keystrokes(d5i, string_to_keystrokes("itt's", "us"), trailing_space=False))
        self.assertTrue(dm5i._try_idle_correction(now=dm5i._last_key_time + 0.45))
        self.assertEqual(d5i.text, "it's")

        for safe_c in ("ITT's", "Itt's", "hee's"):
            ds5, dms5 = self._make_daemon("us")
            dms5.process_events(_tap_keystrokes(ds5, string_to_keystrokes(safe_c, "us"), trailing_space=True))
            self.assertEqual(ds5.text, f"{safe_c} ")

        # #6 safety: 'for tewx and voice ' stays untouched
        d6, dm6 = self._make_daemon("us")
        for w in ("uses", "for", "tewx", "and", "voice"):
            dm6.process_events(_tap_keystrokes(d6, string_to_keystrokes(w, "us"), trailing_space=True))
        self.assertEqual(d6.text, "uses for tewx and voice ")

        # #7: 'and voice and link top it<Enter>' -> 'and voice and link to it\n',
        # with idle pause before finishing 'it' protected for 'link top items'
        d7, dm7 = self._make_daemon("us")
        for w in ("and", "voice", "and", "link", "top"):
            dm7.process_events(_tap_keystrokes(d7, string_to_keystrokes(w, "us"), trailing_space=True))
        dm7.process_events(_tap_keystrokes(d7, string_to_keystrokes("it", "us"), trailing_space=False))
        self.assertFalse(dm7._try_idle_correction(now=dm7._last_key_time + 0.45))
        dm7.process_events([d7.physical_event(KEY_ENTER, 1), d7.physical_event(KEY_ENTER, 0)])
        self.assertEqual(d7.text, "and voice and link to it\n")

        for safe_phrase in ("link top items", "can top it", "to top it off", "link top us news"):
            ds7, dms7 = self._make_daemon("us")
            for w in safe_phrase.split(" "):
                dms7.process_events(_tap_keystrokes(ds7, string_to_keystrokes(w, "us"), trailing_space=True))
            self.assertEqual(ds7.text, f"{safe_phrase} ", f"False positive replay on {safe_phrase!r}")

    def test_hebrew_et_takpidu_and_leading_sofit_passthrough_replays(self) -> None:
        """End-to-end passthrough replays for Reports #1-#2 (Dec 9 21:09):
        - #1: '...וסיים את תקפידו ' -> '...וסיים את תפקידו ' (both Space and idle pause),
          while 'אתם תקפידו על זה ', 'רק תקפידו ', 'את תקפידי על זה ', 'אתה ואת תקפידו '
          stay untouched.
        - #2: 'ץפקידו' -> 'תפקידו' on both idle pause (exact report capture without Space)
          and Space boundary, while dotfiles typed in IL never turn into Hebrew words."""
        # #1a: exact Report #1 sentence
        d1, dm1 = self._make_daemon("il")
        for w in ("מאז", "שמנצור", "עבאס", "ניצח", "בבחירות", "וסיים", "את", "תקפידו"):
            dm1.process_events(_tap_keystrokes(d1, string_to_keystrokes(w, "il"), trailing_space=True))
        self.assertEqual(d1.text, "מאז שמנצור עבאס ניצח בבחירות וסיים את תפקידו ")

        # #1b: idle-pause fix on 'וסיים את תקפידו' without Space
        d1i, dm1i = self._make_daemon("il")
        for w in ("וסיים", "את"):
            dm1i.process_events(_tap_keystrokes(d1i, string_to_keystrokes(w, "il"), trailing_space=True))
        dm1i.process_events(_tap_keystrokes(d1i, string_to_keystrokes("תקפידו", "il"), trailing_space=False))
        self.assertTrue(dm1i._try_idle_correction(now=dm1i._last_key_time + 0.45))
        self.assertEqual(d1i.text, "וסיים את תפקידו")

        # #1 safety replays
        for safe_he in ("אתם תקפידו על זה", "רק תקפידו לשתות מים", "את תקפידי על זה", "אתה ואת תקפידו"):
            ds1, dms1 = self._make_daemon("il")
            for w in safe_he.split(" "):
                dms1.process_events(_tap_keystrokes(ds1, string_to_keystrokes(w, "il"), trailing_space=True))
            self.assertEqual(ds1.text, f"{safe_he} ", f"False positive replay on {safe_he!r}")

        # #2a: exact Report #2 idle-pause capture ('ץפקידו' without trailing Space)
        d2i, dm2i = self._make_daemon("il")
        dm2i.process_events(_tap_keystrokes(d2i, string_to_keystrokes("ץפקידו", "il"), trailing_space=False))
        self.assertEqual(d2i.text, "ץפקידו")
        self.assertTrue(dm2i._try_idle_correction(now=dm2i._last_key_time + 0.45))
        self.assertEqual(d2i.text, "תפקידו")

        # #2b: Space-boundary fix on 'ץפקידו '
        d2s, dm2s = self._make_daemon("il")
        dm2s.process_events(_tap_keystrokes(d2s, string_to_keystrokes("ץפקידו", "il"), trailing_space=True))
        self.assertEqual(d2s.text, "תפקידו ")

    def test_report1_hebrew_lash_to_shel_trigram_passthrough_replay(self) -> None:
        """End-to-end passthrough replay for Report #1 (Dec 9 21:34):
        - Exact captured flow: Alt+D (il->us), 'thl ' -> 'איך ', 'קוראים לסיעה לש בנט'+Enter
          -> 'איך קוראים לסיעה של בנט\\n'.
        - Space-triggered trigram ('הממשלה לש נתניהו ' -> 'הממשלה של נתניהו ').
        - Safety replays: verb 'לש', syndrome/brand 'לש', standalone 'קוראים לסיעה לש'+Enter,
          and existential predicate 'לסיעה לש יש חמישה מנדטים ' all stay untouched."""
        # 1) Exact Report #1 capture flow (Alt+D -> 'thl ' -> 'קוראים לסיעה לש בנט' + Enter)
        d1, dm1 = self._make_daemon("il")
        dm1.process_events([
            d1.physical_event(KEY_LEFTALT, 1),
            d1.physical_event(32, 1),  # KEY_D
            d1.physical_event(KEY_LEFTALT, 0),
            d1.physical_event(32, 0),
        ])
        self.assertEqual(d1.layout, "us")
        dm1.process_events(_tap_keystrokes(d1, string_to_keystrokes("thl", "us"), trailing_space=True))
        self.assertEqual(d1.layout, "il")
        for w in ("קוראים", "לסיעה", "לש"):
            dm1.process_events(_tap_keystrokes(d1, string_to_keystrokes(w, "il"), trailing_space=True))
        dm1.process_events(_tap_keystrokes(d1, string_to_keystrokes("בנט", "il"), trailing_space=False))
        dm1.process_events([d1.physical_event(KEY_ENTER, 1), d1.physical_event(KEY_ENTER, 0)])
        self.assertEqual(d1.text, "איך קוראים לסיעה של בנט\n")

        # 2) Space-triggered positive
        d2, dm2 = self._make_daemon("il")
        for w in ("הממשלה", "לש", "נתניהו"):
            dm2.process_events(_tap_keystrokes(d2, string_to_keystrokes(w, "il"), trailing_space=True))
        self.assertEqual(d2.text, "הממשלה של נתניהו ")

        # 3) Safety replays (verb, brand/syndrome, clause-end name, existential predicate)
        for safe_he in (
            "הוא לש את הבצק",
            "האופה לש בצק",
            "איך קוראים לתסמונת לש ניהן בעברית",
            "לחנות לש יש מבצע",
            "לסיעה לש יש חמישה מנדטים",
        ):
            ds, dms = self._make_daemon("il")
            for w in safe_he.split(" "):
                dms.process_events(_tap_keystrokes(ds, string_to_keystrokes(w, "il"), trailing_space=True))
            self.assertEqual(ds.text, f"{safe_he} ", f"False positive replay on {safe_he!r}")

        # Clause-end naming statement ('קוראים לסיעה לש' + Enter) stays untouched
        de, dme = self._make_daemon("il")
        for w in ("קוראים", "לסיעה"):
            dme.process_events(_tap_keystrokes(de, string_to_keystrokes(w, "il"), trailing_space=True))
        dme.process_events(_tap_keystrokes(de, string_to_keystrokes("לש", "il"), trailing_space=False))
        dme.process_events([de.physical_event(KEY_ENTER, 1), de.physical_event(KEY_ENTER, 0)])
        self.assertEqual(de.text, "קוראים לסיעה לש\n")

    def test_report1_pxiel_cross_hand_rollover_and_safety(self) -> None:
        """Report #1 (Dec 9): 'run on the pxiel ' with 10ms overlapping cross-hand x+i rollover
        (and a 771ms pause after 'pxi' before typing 'el') must keep 'pxi' untouched on idle
        and fix 'pxiel' -> 'pixel' on Space (and on idle pause after 'pxiel'). Without <=30ms
        overlap, with slow (>30ms) overlap, or on TitleCase 'Pxiel', must strictly abstain."""
        def _build_pxiel_events(
            xi_gap_s: float = 0.010,
            overlap: bool = True,
            capitalized: bool = False,
            trailing_space: bool = True,
        ) -> List[RawKeyEvent]:
            p_c = string_to_keystrokes("p", "us")[0].code
            x_c = string_to_keystrokes("x", "us")[0].code
            i_c = string_to_keystrokes("i", "us")[0].code
            e_c = string_to_keystrokes("e", "us")[0].code
            l_c = string_to_keystrokes("l", "us")[0].code

            def _ev(code: int, val: int, t: float) -> RawKeyEvent:
                return RawKeyEvent(
                    code=code, value=val, timestamp=t, is_pointer=False, device_name="sim"
                )

            evs: List[RawKeyEvent] = []
            ts = 500.0
            if capitalized:
                evs.append(_ev(KEY_LEFTSHIFT, 1, ts - 0.005))
            evs.append(_ev(p_c, 1, ts))
            if capitalized:
                evs.append(_ev(KEY_LEFTSHIFT, 0, ts + 0.050))
            if overlap:
                evs.append(_ev(x_c, 1, ts + 0.124))
                evs.append(_ev(i_c, 1, ts + 0.124 + xi_gap_s))
                evs.append(_ev(p_c, 0, ts + 0.162))
                evs.append(_ev(i_c, 0, ts + 0.272))
                evs.append(_ev(x_c, 0, ts + 0.335))
            else:
                evs.append(_ev(p_c, 0, ts + 0.060))
                evs.append(_ev(x_c, 1, ts + 0.124))
                evs.append(_ev(x_c, 0, ts + 0.180))
                evs.append(_ev(i_c, 1, ts + 0.240))
                evs.append(_ev(i_c, 0, ts + 0.300))
            evs.append(_ev(e_c, 1, ts + 0.905))
            evs.append(_ev(l_c, 1, ts + 1.027))
            evs.append(_ev(e_c, 0, ts + 1.064))
            evs.append(_ev(l_c, 0, ts + 1.207))
            if trailing_space:
                evs.append(_ev(KEY_SPACE, 1, ts + 1.361))
                evs.append(_ev(KEY_SPACE, 0, ts + 1.494))
            return evs

        # 1) Exact Report #1 sequence: 'run on the pxiel ' -> 'run on the pixel '
        # Also verify the 771ms mid-word pause after 'pxi' does not falsely rewrite 'pxi'.
        d1, dm1 = self._make_daemon("us")
        for w in ("run", "on", "the"):
            dm1.process_events(_tap_keystrokes(d1, string_to_keystrokes(w, "us"), trailing_space=True))
        evs1 = _build_pxiel_events(xi_gap_s=0.010, overlap=True, trailing_space=True)
        # Process up through 'x' release (first 6 events: p1, x1, i1, p0, i0, x0), check idle on 'pxi'
        for ev in evs1[:6]:
            dm1.process_events([ev])
        self.assertFalse(dm1._try_idle_correction(now=dm1._last_key_time + 0.500))
        self.assertEqual(d1.text, "run on the pxi")
        # Finish typing 'el '
        for ev in evs1[6:]:
            dm1.process_events([ev])
        self.assertEqual(d1.text, "run on the pixel ")

        # 2) On idle pause without Space, 'pxiel' (z=3.72 < min_idle_z 3.8) stays untouched
        # until Space completes the word.
        d2, dm2 = self._make_daemon("us")
        dm2.process_events(_build_pxiel_events(xi_gap_s=0.010, overlap=True, trailing_space=False))
        self.assertFalse(dm2._try_idle_correction(now=dm2._last_key_time + 0.500))
        self.assertEqual(d2.text, "pxiel")

        # 3) Safety: no overlap, slow (>30ms) overlap, or TitleCase 'Pxiel' stay untouched
        for kwargs_p, exp_p in [
            ({"overlap": False}, "pxiel"),
            ({"xi_gap_s": 0.045, "overlap": True}, "pxiel"),
            ({"xi_gap_s": 0.010, "overlap": True, "capitalized": True}, "Pxiel"),
        ]:
            dp, dmp = self._make_daemon("us")
            dmp.process_events(_build_pxiel_events(**kwargs_p, trailing_space=False))
            self.assertFalse(dmp._try_idle_correction(now=dmp._last_key_time + 0.500))
            self.assertEqual(dp.text, exp_p, f"False positive idle fix on {kwargs_p}")
            dp2, dmp2 = self._make_daemon("us")
            dmp2.process_events(_build_pxiel_events(**kwargs_p, trailing_space=True))
            self.assertEqual(dp2.text, f"{exp_p} ", f"False positive space fix on {kwargs_p}")

    def test_report3_hebrew_ma_tshgidu_idle_and_boundary_and_safety(self) -> None:
        """Report #3 (Dec 9): Hebrew 'אני יכול\\nמה תשגידו' (after backspacing 'מצה ' to 'מה ')
        fixes 'תשגידו' -> 'שתגידו' on both idle pause and Space/Enter/punctuation boundaries,
        while real Hebrew words ('מה תגידו', 'מה תשמידו', 'אל תשרצו', 'אכלתי מצה') and
        punctuated prev ('מה, תשגידו') stay untouched."""
        # 1) Exact Report #3 tail replay with backspace correction of 'מצה' -> 'מה' + idle pause
        d1, dm1 = self._make_daemon("us")
        dm1.process_events(_tap_keystrokes(d1, string_to_keystrokes("tbh", "us"), trailing_space=True))
        dm1.process_events(_tap_keystrokes(d1, string_to_keystrokes("יכול", "il"), trailing_space=False))
        dm1.process_events([d1.physical_event(KEY_ENTER, 1), d1.physical_event(KEY_ENTER, 0)])
        dm1.process_events(_tap_keystrokes(d1, string_to_keystrokes("מצה", "il"), trailing_space=True))
        for _ in range(3):
            dm1.process_events([d1.physical_event(KEY_BACKSPACE, 1), d1.physical_event(KEY_BACKSPACE, 0)])
        dm1.process_events(_tap_keystrokes(d1, string_to_keystrokes("ה", "il"), trailing_space=True))
        dm1.process_events(_tap_keystrokes(d1, string_to_keystrokes("תשגידו", "il"), trailing_space=False))
        self.assertTrue(dm1._try_idle_correction(now=dm1._last_key_time + 0.45))
        self.assertEqual(d1.text, "אני יכול\nמה שתגידו")
        self.assertEqual(d1.layout, "il")

        # 2) Space and Enter boundaries also fix 'מה תשגידו' -> 'מה שתגידו'
        d2, dm2 = self._make_daemon("il")
        dm2.process_events(_tap_keystrokes(d2, string_to_keystrokes("מה", "il"), trailing_space=True))
        dm2.process_events(_tap_keystrokes(d2, string_to_keystrokes("תשגידו", "il"), trailing_space=True))
        self.assertEqual(d2.text, "מה שתגידו ")

        d3, dm3 = self._make_daemon("il")
        dm3.process_events(_tap_keystrokes(d3, string_to_keystrokes("מה", "il"), trailing_space=True))
        dm3.process_events(_tap_keystrokes(d3, string_to_keystrokes("תשגידו", "il"), trailing_space=False))
        dm3.process_events([d3.physical_event(KEY_ENTER, 1), d3.physical_event(KEY_ENTER, 0)])
        self.assertEqual(d3.text, "מה שתגידו\n")

        # 3) Safety: nearby real Hebrew phrases and punctuated prev stay untouched
        for w1, w2 in [
            ("מה", "תגידו"),
            ("מה", "שתגידו"),
            ("מה", "תשמידו"),
            ("אל", "תשרצו"),
            ("אכלתי", "מצה"),
            ("מה,", "תשגידו"),
        ]:
            ds, dms = self._make_daemon("il")
            dms.process_events(_tap_keystrokes(ds, string_to_keystrokes(w1, "il"), trailing_space=True))
            dms.process_events(_tap_keystrokes(ds, string_to_keystrokes(w2, "il"), trailing_space=True))
            self.assertEqual(ds.text, f"{w1} {w2} ", f"False positive daemon fix on '{w1} {w2}'")

    def test_hebrew_mahzahik_doubly_adjacent_passthrough_replay(self) -> None:
        """End-to-end passthrough replay for Report #6 (Dec 10 00:55):
        - Exact sequence: US 'bfui ' mid-word switches to IL 'נכון ', then 'מחצחיק'
          fixes to 'מצחיק' on idle pause (as captured without trailing Space) and on Space.
        - Safety: valid Hebrew morphology/loanwords/missing-space pairs stay untouched."""
        # 1) Exact Report #6 capture (bfui -> נכון + מחצחיק + idle pause)
        d, dm = self._make_daemon("us")
        dm.process_events(_tap_keystrokes(d, string_to_keystrokes("bfui", "us"), trailing_space=True))
        self.assertEqual(d.layout, "il")
        self.assertEqual(d.text, "נכון ")
        dm.process_events(_tap_keystrokes(d, string_to_keystrokes("מחצחיק", "il"), trailing_space=False))
        self.assertEqual(d.text, "נכון מחצחיק")
        self.assertTrue(dm._try_idle_correction(now=dm._last_key_time + 0.45))
        self.assertEqual(d.text, "נכון מצחיק")

        # 2) Space-boundary fix on 'נכון מחצחיק '
        d2, dm2 = self._make_daemon("il")
        dm2.process_events(_tap_keystrokes(d2, string_to_keystrokes("נכון", "il"), trailing_space=True))
        dm2.process_events(_tap_keystrokes(d2, string_to_keystrokes("מחצחיק", "il"), trailing_space=True))
        self.assertEqual(d2.text, "נכון מצחיק ")

        # 3) Safety: morphology, loanwords, and missing-space pairs stay untouched
        for safe_w in ("הוטרגת", "הוטרדת", "דוקטוראט", "כוחלכם"):
            ds, dms = self._make_daemon("il")
            dms.process_events(_tap_keystrokes(ds, string_to_keystrokes(safe_w, "il"), trailing_space=True))
            self.assertEqual(ds.text, f"{safe_w} ", f"False positive daemon fix on {safe_w!r}")

    def test_report1_cases_wg_and_certian_passthrough_replay(self) -> None:
        """End-to-end passthrough replay for Report #1 (Dec 10 04:06):
        - 'for some use cases, w.g. ' -> 'for some use cases, e.g. ' (and idle pause)
        - 'of certian ' -> 'of certain '
        - Safety: initials ('W.G. Grace'), units ('in. w.g.', '18 w.g.', 'pressure (w.g.)'),
          code ('set w.g.', 'w.f, w.g.'), standalone 'w.g.', and Title/UPPER 'Certian'/'CERTIAN'
          stay untouched."""
        # 1) Exact Report #1 Space-boundary replay ('for some use cases, w.g. ')
        d1, dm1 = self._make_daemon("us")
        for w in ("we", "need", "some", "metric", "wrt", "GEO/SEO", "for", "some", "use", "cases,", "w.g."):
            dm1.process_events(_tap_keystrokes(d1, string_to_keystrokes(w, "us"), trailing_space=True))
        self.assertEqual(d1.text, "we need some metric wrt GEO/SEO for some use cases, e.g. ")

        # 2) Idle-pause replay ('cases, w.g.' without trailing Space)
        d2, dm2 = self._make_daemon("us")
        dm2.process_events(_tap_keystrokes(d2, string_to_keystrokes("cases,", "us"), trailing_space=True))
        dm2.process_events(_tap_keystrokes(d2, string_to_keystrokes("w.g.", "us"), trailing_space=False))
        self.assertTrue(dm2._try_idle_correction(now=dm2._last_key_time + 0.45))
        self.assertEqual(d2.text, "cases, e.g.")

        # 3) Earlier draft in Report #1 ('of certian ' -> 'of certain ')
        d3, dm3 = self._make_daemon("us")
        for w in ("metric", "wrt", "SEO/GEO", "of", "certian"):
            dm3.process_events(_tap_keystrokes(d3, string_to_keystrokes(w, "us"), trailing_space=True))
        self.assertEqual(d3.text, "metric wrt SEO/GEO of certain ")

        # 4) Safety replays: initials, units, code, standalone 'w.g.', Title/UPPER 'Certian'
        for phrase in [
            ("w.g.", "test"),
            ("cases,", "W.G.", "Grace"),
            ("cases,", "W.g.", "Grace"),
            ("in.", "w.g.", "pressure"),
            ("inches", "w.g.", "max"),
            ("18", "w.g.", "wire"),
            ("14k", "w.g.", "ring"),
            ("pressure", "(w.g.)", "drop"),
            ("set", "w.g.", "now"),
            ("w.f,", "w.g.", "done"),
            ("of", "Certian"),
            ("of", "CERTIAN"),
        ]:
            ds, dms = self._make_daemon("us")
            for w in phrase:
                dms.process_events(_tap_keystrokes(ds, string_to_keystrokes(w, "us"), trailing_space=True))
            self.assertEqual(ds.text, " ".join(phrase) + " ", f"False positive replay on {phrase!r}")

    def test_report2_unque_to_unique_passthrough_replay_and_safety(self) -> None:
        """End-to-end passthrough replay for Report #2 (Dec 10 04:06):
        - 'e.g. agents in groups or other unque ' -> 'e.g. agents in groups or other unique '
        - Enter boundary ('other unque\\n' -> 'other unique\\n')
        - Idle-pause safety: pausing on 'unque' without Space stays untouched (protects
          prefixes like 'unquestionable'/'unquestioned'/'unquenchable').
        - Safety replays: Title/UPPER, code/filename, '-s' stem plural, and real OOV
          dict/tech tokens stay untouched."""
        # 1) Exact Report #2 Space-boundary replay
        d1, dm1 = self._make_daemon("us")
        for w in ("e.g.", "agents", "in", "groups", "or", "other", "unque"):
            dm1.process_events(_tap_keystrokes(d1, string_to_keystrokes(w, "us"), trailing_space=True))
        self.assertEqual(d1.text, "e.g. agents in groups or other unique ")

        # 2) Enter-boundary replay
        d2, dm2 = self._make_daemon("us")
        dm2.process_events(_tap_keystrokes(d2, string_to_keystrokes("other", "us"), trailing_space=True))
        dm2.process_events(_tap_keystrokes(d2, string_to_keystrokes("unque", "us"), trailing_space=False))
        dm2.process_events([d2.physical_event(KEY_ENTER, 1), d2.physical_event(KEY_ENTER, 0)])
        self.assertEqual(d2.text, "other unique\n")

        # 3) Idle-pause safety: never rewrite unfinished 'unque' (prefix of 'unquestionable')
        d3, dm3 = self._make_daemon("us")
        dm3.process_events(_tap_keystrokes(d3, string_to_keystrokes("other", "us"), trailing_space=True))
        dm3.process_events(_tap_keystrokes(d3, string_to_keystrokes("unque", "us"), trailing_space=False))
        self.assertFalse(dm3._try_idle_correction(now=dm3._last_key_time + 0.45))
        self.assertEqual(d3.text, "other unque")

        # 4) Safety replays on Space boundary
        for safe_tok in ("Unque", "UNQUE", "awads", "deice", "wrier", "stdio", "unque.py", "unque_id"):
            ds, dms = self._make_daemon("us")
            dms.process_events(_tap_keystrokes(ds, string_to_keystrokes("other", "us"), trailing_space=True))
            dms.process_events(_tap_keystrokes(ds, string_to_keystrokes(safe_tok, "us"), trailing_space=True))
            self.assertEqual(ds.text, f"other {safe_tok} ", f"False positive replay on {safe_tok!r}")

    def test_en_an_emila_passthrough_replay_and_safety(self) -> None:
        """End-to-end passthrough replay for Report #1 (Dec 10 04:27):
        - Exact sequence '/new\\ngot an emila: ' -> '/new\\ngot an email: ' on Space boundary.
        - Idle pause on 'got an emila:' (after typing ':') -> 'got an email:'.
        - Safety: 'hi emila', 'from emila', 'an Emila', 'an, emila', 'my emila' stay untouched."""
        # 1) Exact Report #1 Space-boundary replay
        d1, dm1 = self._make_daemon("us")
        dm1.process_events(_tap_keystrokes(d1, string_to_keystrokes("/new", "us"), trailing_space=False))
        dm1.process_events([d1.physical_event(KEY_ENTER, 1), d1.physical_event(KEY_ENTER, 0)])
        for w in ("got", "an", "emila:"):
            dm1.process_events(_tap_keystrokes(d1, string_to_keystrokes(w, "us"), trailing_space=True))
        self.assertEqual(d1.text, "/new\ngot an email: ")

        # 2) Idle-pause fix once ':' closes 'emila:'
        d2, dm2 = self._make_daemon("us")
        for w in ("got", "an"):
            dm2.process_events(_tap_keystrokes(d2, string_to_keystrokes(w, "us"), trailing_space=True))
        dm2.process_events(_tap_keystrokes(d2, string_to_keystrokes("emila:", "us"), trailing_space=False))
        self.assertTrue(dm2._try_idle_correction(now=dm2._last_key_time + 0.45))
        self.assertEqual(d2.text, "got an email:")

        # 3) Safety replays
        for phrase in ("hi emila", "from emila", "an Emila", "an, emila", "my emila"):
            ds, dms = self._make_daemon("us")
            for w in phrase.split(" "):
                dms.process_events(_tap_keystrokes(ds, string_to_keystrokes(w, "us"), trailing_space=True))
            self.assertEqual(ds.text, f"{phrase} ", f"False positive replay on {phrase!r}")

    def test_report1_usbortiidnate_passthrough_replay_and_safety(self) -> None:
        """End-to-end passthrough replay for Report #1 (Dec 10 04:39):
        - Exact sequence '...for retnetion (a usbortiidnate' with idle pause (no Space)
          fixes 'retnetion ' -> 'retention ' on Space and 'usbortiidnate' -> 'subordinate'
          on idle pause.
        - Space-boundary replay ('(a usbortiidnate ') -> '(a subordinate '.
        - Safety replays: TitleCase/UPPER, real/scientific words, and code tokens stay untouched."""
        # 1) Exact Report #1 idle-pause replay
        d1, dm1 = self._make_daemon("us")
        for w in ("is", "required", "for", "retnetion", "(a"):
            dm1.process_events(_tap_keystrokes(d1, string_to_keystrokes(w, "us"), trailing_space=True))
        dm1.process_events(_tap_keystrokes(d1, string_to_keystrokes("usbortiidnate", "us"), trailing_space=False))
        self.assertTrue(dm1._try_idle_correction(now=dm1._last_key_time + 0.45))
        self.assertEqual(d1.text, "is required for retention (a subordinate")

        # 2) Space-boundary replay
        d2, dm2 = self._make_daemon("us")
        for w in ("(a", "usbortiidnate"):
            dm2.process_events(_tap_keystrokes(d2, string_to_keystrokes(w, "us"), trailing_space=True))
        self.assertEqual(d2.text, "(a subordinate ")

        # 3) Safety replays (idle and Space boundary)
        for safe_tok in (
            "Usbortiidnate",
            "USBORTIIDNATE",
            "deoxygenated",
            "reoccurring",
            "apparelling",
            "usbortiidnate_id",
        ):
            ds, dms = self._make_daemon("us")
            dms.process_events(_tap_keystrokes(ds, string_to_keystrokes("(a", "us"), trailing_space=True))
            dms.process_events(_tap_keystrokes(ds, string_to_keystrokes(safe_tok, "us"), trailing_space=False))
            self.assertFalse(
                dms._try_idle_correction(now=dms._last_key_time + 0.45),
                f"False positive idle replay on {safe_tok!r}",
            )
            self.assertEqual(ds.text, f"(a {safe_tok}")
            dms.process_events([ds.physical_event(KEY_SPACE, 1), ds.physical_event(KEY_SPACE, 0)])
            self.assertEqual(ds.text, f"(a {safe_tok} ", f"False positive Space replay on {safe_tok!r}")

    def test_reports1_to_8_passthrough_replays_and_safety(self) -> None:
        """End-to-end passthrough replays for Reports #1-#8 (Dec 10 04:55-05:50):
        - #1: idle pause on closed-punct 'don't publicicze)' -> 'don't publicize)'
        - #2: 'from the autosiwthc ' -> 'from the autoswitch '
        - #3: 'engineering proceeses- ' -> 'engineering processes- ', and 5ms h+j mash 'apply hjudgement ' -> 'apply judgement '
        - #4: 'beneath the scrool, ' -> 'beneath the scroll, '
        - #5: 'איזה מגניב זה מבאמת ' -> 'איזה מגניב זה באמת '
        - #6: 29ms hardware switch-chatter 'willl ' -> 'will ' (untimed 'willl ' stays untouched)
        - #7: idle pause & Space on 'or for personal assitance' -> 'or for personal assistance'
        - #8: Hebrew 24ms post-'?' graze 'אני חושב שהגיעו לא?<' -> 'אני חושב שהגיעו לא?' (slow 'לא?<' and US 'php?>' untouched)."""
        import dataclasses
        from retype.keycodes import KEY_DOT

        def kc(ch: str) -> int:
            return string_to_keystrokes(ch, "us")[0].code

        def pe(desktop, code: int, val: int, ts: float) -> RawKeyEvent:
            return dataclasses.replace(desktop.physical_event(code, val), timestamp=ts)

        # #1 idle pause on closed-punct 'publicicze)'
        d1, dm1 = self._make_daemon("us")
        dm1.process_events(_tap_keystrokes(d1, string_to_keystrokes("don't", "us"), trailing_space=True))
        dm1.process_events(_tap_keystrokes(d1, string_to_keystrokes("publicicze)", "us"), trailing_space=False))
        self.assertTrue(dm1._try_idle_correction(now=dm1._last_key_time + 0.50))
        self.assertEqual(d1.text, "don't publicize)")

        # #2 compound 2-swap 'autosiwthc' -> 'autoswitch'
        d2, dm2 = self._make_daemon("us")
        for w in ("from", "the", "autosiwthc"):
            dm2.process_events(_tap_keystrokes(d2, string_to_keystrokes(w, "us"), trailing_space=True))
        self.assertEqual(d2.text, "from the autoswitch ")

        # #3a trailing hyphen 'proceeses-' -> 'processes-'
        d3a, dm3a = self._make_daemon("us")
        for w in ("engineering", "proceeses-"):
            dm3a.process_events(_tap_keystrokes(d3a, string_to_keystrokes(w, "us"), trailing_space=True))
        self.assertEqual(d3a.text, "engineering processes- ")

        # #3b 5ms hardware H+J overlap mash: 'apply hjudgement ' -> 'apply judgement '
        d3b, dm3b = self._make_daemon("us")
        dm3b.process_events(_tap_keystrokes(d3b, string_to_keystrokes("apply", "us"), trailing_space=True))
        t3 = time.monotonic()
        evs3 = [
            pe(d3b, kc("h"), 1, t3),
            pe(d3b, kc("j"), 1, t3 + 0.005),
            pe(d3b, kc("u"), 1, t3 + 0.010),
            pe(d3b, kc("h"), 0, t3 + 0.055),
            pe(d3b, kc("u"), 0, t3 + 0.070),
            pe(d3b, kc("j"), 0, t3 + 0.080),
        ]
        for ks in string_to_keystrokes("dgement", "us"):
            t3 += 0.1
            evs3.append(pe(d3b, ks.code, 1, t3))
            evs3.append(pe(d3b, ks.code, 0, t3 + 0.05))
        t3 += 0.1
        evs3.extend([pe(d3b, KEY_SPACE, 1, t3), pe(d3b, KEY_SPACE, 0, t3 + 0.05)])
        dm3b.process_events(evs3)
        self.assertEqual(d3b.text, "apply judgement ")

        # #4 shifted double: 'beneath the scrool, ' -> 'beneath the scroll, '
        d4, dm4 = self._make_daemon("us")
        for w in ("beneath", "the", "scrool,"):
            dm4.process_events(_tap_keystrokes(d4, string_to_keystrokes(w, "us"), trailing_space=True))
        self.assertEqual(d4.text, "beneath the scroll, ")

        # #5 Hebrew anticipatory echo: 'איזה מגניב זה מבאמת ' -> 'איזה מגניב זה באמת '
        d5, dm5 = self._make_daemon("il")
        for w in ("איזה", "מגניב", "זה", "מבאמת"):
            dm5.process_events(_tap_keystrokes(d5, string_to_keystrokes(w, "il"), trailing_space=True))
        self.assertEqual(d5.text, "איזה מגניב זה באמת ")

        # #6 hardware switch-chatter 'willl ' (29ms bounce) -> 'will ', while deliberate slow 'willl ' stays
        d6, dm6 = self._make_daemon("us")
        t6 = time.monotonic()
        evs6 = []
        for code, d_dt, u_dt in [
            (kc("w"), 0.0, 0.05),
            (kc("i"), 0.12, 0.17),
            (kc("l"), 0.16, 0.21),
            (kc("l"), 0.26, 0.262),
            (kc("l"), 0.289, 0.35),
            (KEY_SPACE, 0.36, 0.41),
        ]:
            evs6.append(pe(d6, code, 1, t6 + d_dt))
            evs6.append(pe(d6, code, 0, t6 + u_dt))
        dm6.process_events(evs6)
        self.assertEqual(d6.text, "will ")

        d6s, dm6s = self._make_daemon("us")
        t6s = time.monotonic()
        evs6s = []
        for idx_k, ch_k in enumerate("willl"):
            evs6s.append(pe(d6s, kc(ch_k), 1, t6s + idx_k * 0.12))
            evs6s.append(pe(d6s, kc(ch_k), 0, t6s + idx_k * 0.12 + 0.05))
        evs6s.extend([pe(d6s, KEY_SPACE, 1, t6s + 0.72), pe(d6s, KEY_SPACE, 0, t6s + 0.77)])
        dm6s.process_events(evs6s)
        self.assertEqual(d6s.text, "willl ")

        # #7 idle pause & Space on web-noise omission 'or for personal assitance' -> 'assistance'
        d7, dm7 = self._make_daemon("us")
        for w in ("or", "for", "personal"):
            dm7.process_events(_tap_keystrokes(d7, string_to_keystrokes(w, "us"), trailing_space=True))
        dm7.process_events(_tap_keystrokes(d7, string_to_keystrokes("assitance", "us"), trailing_space=False))
        self.assertTrue(dm7._try_idle_correction(now=dm7._last_key_time + 0.50))
        self.assertEqual(d7.text, "or for personal assistance")

        # #8 Hebrew 24ms post-'?' graze: 'אני חושב שהגיעו לא?<' -> 'אני חושב שהגיעו לא?'
        d8, dm8 = self._make_daemon("il")
        for w in ("אני", "חושב", "שהגיעו"):
            dm8.process_events(_tap_keystrokes(d8, string_to_keystrokes(w, "il"), trailing_space=True))
        dm8.process_events(_tap_keystrokes(d8, string_to_keystrokes("לא", "il"), trailing_space=False))
        t8 = time.monotonic()
        for ev in [
            pe(d8, KEY_RIGHTSHIFT, 1, t8),
            pe(d8, KEY_SLASH, 1, t8 + 0.046),
            pe(d8, KEY_DOT, 1, t8 + 0.070),
            pe(d8, KEY_DOT, 0, t8 + 0.161),
            pe(d8, KEY_SLASH, 0, t8 + 0.166),
            pe(d8, KEY_RIGHTSHIFT, 0, t8 + 0.347),
        ]:
            dm8.process_events([ev])
        self.assertEqual(d8.text, "אני חושב שהגיעו לא?")

        # #8 mirror pre-'?' graze: 'אני חושב שהגיעו לא<?' -> 'אני חושב שהגיעו לא?'
        d8m, dm8m = self._make_daemon("il")
        for w in ("אני", "חושב", "שהגיעו"):
            dm8m.process_events(_tap_keystrokes(d8m, string_to_keystrokes(w, "il"), trailing_space=True))
        dm8m.process_events(_tap_keystrokes(d8m, string_to_keystrokes("לא", "il"), trailing_space=False))
        t8m = time.monotonic()
        for ev in [
            pe(d8m, KEY_RIGHTSHIFT, 1, t8m),
            pe(d8m, KEY_DOT, 1, t8m + 0.046),
            pe(d8m, KEY_SLASH, 1, t8m + 0.070),
            pe(d8m, KEY_DOT, 0, t8m + 0.161),
            pe(d8m, KEY_SLASH, 0, t8m + 0.166),
            pe(d8m, KEY_RIGHTSHIFT, 0, t8m + 0.347),
        ]:
            dm8m.process_events([ev])
        self.assertEqual(d8m.text, "אני חושב שהגיעו לא?")

        # #8 safety: slow deliberate Hebrew 'לא?<' and US PHP 'php?>' must stay untouched
        d8s, dm8s = self._make_daemon("il")
        dm8s.process_events(_tap_keystrokes(d8s, string_to_keystrokes("לא", "il"), trailing_space=False))
        t8s = time.monotonic()
        for ev in [
            pe(d8s, KEY_RIGHTSHIFT, 1, t8s),
            pe(d8s, KEY_SLASH, 1, t8s + 0.046),
            pe(d8s, KEY_SLASH, 0, t8s + 0.100),
            pe(d8s, KEY_DOT, 1, t8s + 0.180),
            pe(d8s, KEY_DOT, 0, t8s + 0.240),
            pe(d8s, KEY_RIGHTSHIFT, 0, t8s + 0.300),
        ]:
            dm8s.process_events([ev])
        self.assertEqual(d8s.text, "לא?<")

        d8u, dm8u = self._make_daemon("us")
        dm8u.process_events(_tap_keystrokes(d8u, string_to_keystrokes("php", "us"), trailing_space=False))
        t8u = time.monotonic()
        for ev in [
            pe(d8u, KEY_RIGHTSHIFT, 1, t8u),
            pe(d8u, KEY_SLASH, 1, t8u + 0.046),
            pe(d8u, KEY_DOT, 1, t8u + 0.070),
            pe(d8u, KEY_DOT, 0, t8u + 0.161),
            pe(d8u, KEY_SLASH, 0, t8u + 0.166),
            pe(d8u, KEY_RIGHTSHIFT, 0, t8u + 0.347),
        ]:
            dm8u.process_events([ev])
        self.assertEqual(d8u.text, "php?>")

        # #9 Mode B trigram omission: 'that humans shoud be ' -> 'that humans should be '
        d9, dm9 = self._make_daemon("us")
        for w in ("that", "humans", "shoud", "be"):
            dm9.process_events(_tap_keystrokes(d9, string_to_keystrokes(w, "us"), trailing_space=True))
        self.assertEqual(d9.text, "that humans should be ")

        # #12 closed-punct missing-space split on idle pause: 'they werecreated.' -> 'they were created.'
        d12, dm12 = self._make_daemon("us")
        dm12.process_events(_tap_keystrokes(d12, string_to_keystrokes("they", "us"), trailing_space=True))
        dm12.process_events(_tap_keystrokes(d12, string_to_keystrokes("werecreated.", "us"), trailing_space=False))
        self.assertTrue(dm12._try_idle_correction(now=dm12._last_key_time + 0.50))
        self.assertEqual(d12.text, "they were created.")

        # #12 safety: unclosed 'they werecreated' without punctuation stays untouched on idle pause
        d12u, dm12u = self._make_daemon("us")
        dm12u.process_events(_tap_keystrokes(d12u, string_to_keystrokes("they", "us"), trailing_space=True))
        dm12u.process_events(_tap_keystrokes(d12u, string_to_keystrokes("werecreated", "us"), trailing_space=False))
        self.assertFalse(dm12u._try_idle_correction(now=dm12u._last_key_time + 0.50))
        self.assertEqual(d12u.text, "they werecreated")

    def test_report1_hebrew_mash_and_internal_sofit_passthrough_replay(self) -> None:
        """End-to-end passthrough replay for Report #1 (Dec 10 10:34):
        - 5ms same-finger Y+U mash: 'בלבל בין החברים בקבטוצה ' -> 'בלבל בין החברים בקבוצה '
        - Slow deliberate 'בקבטוצה ' without mash stays untouched
        - 7+ char internal impossible sofit: 'וקריטריון ההצטרפוןת)' -> 'וקריטריון ההצטרפות)'
          on both idle pause (before and after ')') and Space
        - Safety: 'הוטרגת', 'שלוםלך', 'פעיםות', 'הציעל' stay untouched."""
        import dataclasses

        def pe(desk: SimulatedPassthroughDesktop, code: int, val: int, ts: float) -> RawKeyEvent:
            return dataclasses.replace(desk.physical_event(code, val), timestamp=ts)

        # 1) Exact 5ms Y('ט')+U('ו') mash replay for 'בלבל בין החברים בקבטוצה '
        d1, dm1 = self._make_daemon("il")
        for w in ("בלבל", "בין", "החברים"):
            dm1.process_events(_tap_keystrokes(d1, string_to_keystrokes(w, "il"), trailing_space=True))
        t1 = time.monotonic()
        # 'בקב' + 5ms overlapping 'טו' (KEY_Y=21, KEY_U=22) + 'צה '
        ks_prefix = string_to_keystrokes("בקב", "il")
        ks_suffix = string_to_keystrokes("צה", "il")
        evs1 = []
        for idx_k, ks in enumerate(ks_prefix):
            evs1.append(pe(d1, ks.code, 1, t1 + idx_k * 0.10))
            evs1.append(pe(d1, ks.code, 0, t1 + idx_k * 0.10 + 0.06))
        t_mash = t1 + 0.35
        evs1.extend([
            pe(d1, 21, 1, t_mash),
            pe(d1, 22, 1, t_mash + 0.005),
            pe(d1, 21, 0, t_mash + 0.056),
            pe(d1, 22, 0, t_mash + 0.061),
        ])
        for idx_k, ks in enumerate(ks_suffix):
            evs1.append(pe(d1, ks.code, 1, t_mash + 0.15 + idx_k * 0.10))
            evs1.append(pe(d1, ks.code, 0, t_mash + 0.15 + idx_k * 0.10 + 0.06))
        evs1.extend([pe(d1, KEY_SPACE, 1, t_mash + 0.40), pe(d1, KEY_SPACE, 0, t_mash + 0.46)])
        dm1.process_events(evs1)
        self.assertEqual(d1.text, "בלבל בין החברים בקבוצה ")

        # Slow deliberate 'בקבטוצה ' without mash overlap must stay untouched
        d1s, dm1s = self._make_daemon("il")
        dm1s.process_events(_tap_keystrokes(d1s, string_to_keystrokes("בקבטוצה", "il"), trailing_space=True))
        self.assertEqual(d1s.text, "בקבטוצה ")

        # 2) 'וקריטריון ההצטרפוןת)' idle pause after ')' and before ')', plus Space
        d2, dm2 = self._make_daemon("il")
        dm2.process_events(_tap_keystrokes(d2, string_to_keystrokes("וקריטריון", "il"), trailing_space=True))
        dm2.process_events(_tap_keystrokes(d2, string_to_keystrokes("ההצטרפוןת)", "il"), trailing_space=False))
        self.assertTrue(dm2._try_idle_correction(now=dm2._last_key_time + 0.50))
        self.assertEqual(d2.text, "וקריטריון ההצטרפות)")

        d2b, dm2b = self._make_daemon("il")
        dm2b.process_events(_tap_keystrokes(d2b, string_to_keystrokes("וקריטריון", "il"), trailing_space=True))
        dm2b.process_events(_tap_keystrokes(d2b, string_to_keystrokes("ההצטרפוןת", "il"), trailing_space=False))
        self.assertTrue(dm2b._try_idle_correction(now=dm2b._last_key_time + 0.50))
        self.assertEqual(d2b.text, "וקריטריון ההצטרפות")

        d2sp, dm2sp = self._make_daemon("il")
        dm2sp.process_events(_tap_keystrokes(d2sp, string_to_keystrokes("ההצטרפוןת)", "il"), trailing_space=True))
        self.assertEqual(d2sp.text, "ההצטרפות) ")

        # Safety replays: 'הוטרגת', 'פעיםות', 'הציעל' stay untouched on Space
        for safe_w in ("הוטרגת", "פעיםות", "הציעל"):
            ds, dms = self._make_daemon("il")
            dms.process_events(_tap_keystrokes(ds, string_to_keystrokes(safe_w, "il"), trailing_space=True))
            self.assertEqual(ds.text, f"{safe_w} ", f"False positive replay on {safe_w!r}")

    def test_report1_hebrew_webnoise_ctx_swap_passthrough_replay(self) -> None:
        """Report #1 (Dec 10 11:52): passthrough replay for 'ליטרלי לא מוכן לעשות לכום'
        must fix 'לכום' -> 'כלום' on both idle pause (without trailing Space) and Space/Enter,
        while keeping rare real Hebrew words in context ('זו הייתה אמורת', 'אנרגיה צבורה',
        'הבניין כולו רושת') untouched."""
        # 1) Idle pause replay (exact Report #1 scenario: user paused 1.78s without pressing Space)
        d1, dm1 = self._make_daemon("il")
        for w in ("ליטרלי", "לא", "מוכן", "לעשות"):
            dm1.process_events(_tap_keystrokes(d1, string_to_keystrokes(w, "il"), trailing_space=True))
        dm1.process_events(_tap_keystrokes(d1, string_to_keystrokes("לכום", "il"), trailing_space=False))
        self.assertEqual(d1.text, "ליטרלי לא מוכן לעשות לכום")
        self.assertTrue(dm1._try_idle_correction(now=dm1._last_key_time + 1.785))
        self.assertEqual(d1.text, "ליטרלי לא מוכן לעשות כלום")

        # 2) Space trigger replay
        d2, dm2 = self._make_daemon("il")
        for w in ("ליטרלי", "לא", "מוכן", "לעשות", "לכום"):
            dm2.process_events(_tap_keystrokes(d2, string_to_keystrokes(w, "il"), trailing_space=True))
        self.assertEqual(d2.text, "ליטרלי לא מוכן לעשות כלום ")

        # 3) Safety replays: rare real Hebrew words stay untouched on both idle pause and Space
        for phrase in ("זו הייתה אמורת", "אנרגיה צבורה", "הבניין כולו רושת"):
            ds, dms = self._make_daemon("il")
            words = phrase.split()
            for w in words[:-1]:
                dms.process_events(_tap_keystrokes(ds, string_to_keystrokes(w, "il"), trailing_space=True))
            dms.process_events(_tap_keystrokes(ds, string_to_keystrokes(words[-1], "il"), trailing_space=False))
            self.assertFalse(dms._try_idle_correction(now=dms._last_key_time + 1.0))
            dms.process_events([ds.physical_event(KEY_SPACE, 1), ds.physical_event(KEY_SPACE, 0)])
            self.assertEqual(ds.text, f"{phrase} ", f"False positive replay on {phrase!r}")

    def test_report2_moentiatzation_us_uk_twin_passthrough_replay(self) -> None:
        """Report #2 (Dec 10 17:15): passthrough replay for 'gives a data point for
        moentiatzation based on affilate link' must fix 'moentiatzation' -> 'monetization'
        (on Space trigger and closed-punctuation idle pause) and 'affilate' -> 'affiliate',
        generalize to unseen '-ization' typos, and keep British spellings ('monetisation',
        'tokenisation') and Title/UPPER/code tokens untouched."""
        # 1) Full phrase replay on Space trigger (exact Report #2 sentence)
        d1, dm1 = self._make_daemon("us")
        for w in ("gives", "a", "data", "point", "for", "moentiatzation", "based", "on", "affilate"):
            dm1.process_events(_tap_keystrokes(d1, string_to_keystrokes(w, "us"), trailing_space=True))
        dm1.process_events(_tap_keystrokes(d1, string_to_keystrokes("link", "us"), trailing_space=False))
        self.assertEqual(d1.text, "gives a data point for monetization based on affiliate link")

        # 2) Closed-punctuation idle-pause replay without trailing Space
        d2, dm2 = self._make_daemon("us")
        for w in ("data", "point", "for"):
            dm2.process_events(_tap_keystrokes(d2, string_to_keystrokes(w, "us"), trailing_space=True))
        dm2.process_events(_tap_keystrokes(d2, string_to_keystrokes("moentiatzation.", "us"), trailing_space=False))
        self.assertTrue(dm2._try_idle_correction(now=dm2._last_key_time + 1.0))
        self.assertEqual(d2.text, "data point for monetization.")

        # 3) Unseen generalization replay
        d3, dm3 = self._make_daemon("us")
        for w in ("needs", "better", "personlaiatzation", "and", "standardiatzation"):
            dm3.process_events(_tap_keystrokes(d3, string_to_keystrokes(w, "us"), trailing_space=True))
        self.assertEqual(d3.text, "needs better personalization and standardization ")

        # 4) Safety replays: British spellings and Title/UPPER/code tokens stay untouched
        for safe_w in ("monetisation", "tokenisation", "Moentiatzation", "MOENTIATZATION", "moentiatzation.py"):
            ds, dms = self._make_daemon("us")
            dms.process_events(_tap_keystrokes(ds, string_to_keystrokes(safe_w, "us"), trailing_space=False))
            self.assertFalse(dms._try_idle_correction(now=dms._last_key_time + 1.0))
            dms.process_events([ds.physical_event(KEY_SPACE, 1), ds.physical_event(KEY_SPACE, 0)])
            self.assertEqual(ds.text, f"{safe_w} ", f"False positive replay on {safe_w!r}")

    def test_report4_yues_same_finger_mash_passthrough_replay(self) -> None:
        """Report #4 (Dec 10 17:22): exact passthrough replay of 'yues' with 5ms
        overlapping right-index y+u mash must fix 'yues' -> 'yes' on idle pause
        (without trailing Space) and on Space/Enter, generalize to unseen 4-char
        same-finger internal mashes ('byut' -> 'but'), and stay untouched without
        overlap, with slow (>30ms) overlap, on Title/UPPER 'Yues'/'YUES', and on
        nearby real words ('hues', 'tues', 'dues')."""
        import dataclasses

        def _build_yues_events(
            desk: SimulatedPassthroughDesktop,
            yu_gap_s: float = 0.005,
            overlap: bool = True,
            capitalized: bool = False,
            all_caps: bool = False,
            trailing_space: bool = False,
        ) -> List[RawKeyEvent]:
            y_c = string_to_keystrokes("y", "us")[0].code
            u_c = string_to_keystrokes("u", "us")[0].code
            e_c = string_to_keystrokes("e", "us")[0].code
            s_c = string_to_keystrokes("s", "us")[0].code

            def pe(code: int, val: int, ts: float) -> RawKeyEvent:
                return dataclasses.replace(desk.physical_event(code, val), timestamp=ts)

            evs: List[RawKeyEvent] = []
            ts = 1000.0
            if capitalized or all_caps:
                evs.append(pe(KEY_LEFTSHIFT, 1, ts - 0.005))
            evs.append(pe(y_c, 1, ts))
            if capitalized and not all_caps:
                evs.append(pe(KEY_LEFTSHIFT, 0, ts + 0.002))
            if overlap:
                evs.append(pe(u_c, 1, ts + yu_gap_s))
                evs.append(pe(e_c, 1, ts + 0.070))
                evs.append(pe(y_c, 0, ts + 0.077))
                evs.append(pe(u_c, 0, ts + 0.082))
                evs.append(pe(s_c, 1, ts + 0.146))
                evs.append(pe(e_c, 0, ts + 0.237))
                evs.append(pe(s_c, 0, ts + 0.284))
            else:
                evs.append(pe(y_c, 0, ts + 0.050))
                evs.append(pe(u_c, 1, ts + 0.080))
                evs.append(pe(u_c, 0, ts + 0.130))
                evs.append(pe(e_c, 1, ts + 0.180))
                evs.append(pe(e_c, 0, ts + 0.230))
                evs.append(pe(s_c, 1, ts + 0.280))
                evs.append(pe(s_c, 0, ts + 0.330))
            if all_caps:
                evs.append(pe(KEY_LEFTSHIFT, 0, ts + 0.340))
            if trailing_space:
                evs.append(pe(KEY_SPACE, 1, ts + 0.360))
                evs.append(pe(KEY_SPACE, 0, ts + 0.420))
            return evs

        # 1) Exact Report #4 idle-pause replay (5ms y+u overlap, no Space)
        d1, dm1 = self._make_daemon("us")
        dm1.process_events(_build_yues_events(d1, yu_gap_s=0.005, overlap=True, trailing_space=False))
        self.assertEqual(d1.text, "yues")
        self.assertTrue(dm1._try_idle_correction(now=dm1._last_key_time + 1.487))
        self.assertEqual(d1.text, "yes")

        # 2) Space-boundary replay (5ms y+u overlap + Space)
        d2, dm2 = self._make_daemon("us")
        dm2.process_events(_build_yues_events(d2, yu_gap_s=0.005, overlap=True, trailing_space=True))
        self.assertEqual(d2.text, "yes ")

        # 3) Unseen generalization replay: 'byut' with 8ms overlapping right-index y+u mash
        d3, dm3 = self._make_daemon("us")
        b_c = string_to_keystrokes("b", "us")[0].code
        y_c = string_to_keystrokes("y", "us")[0].code
        u_c = string_to_keystrokes("u", "us")[0].code
        t_c = string_to_keystrokes("t", "us")[0].code
        t3 = 1200.0
        evs3 = [
            dataclasses.replace(d3.physical_event(b_c, 1), timestamp=t3),
            dataclasses.replace(d3.physical_event(b_c, 0), timestamp=t3 + 0.050),
            dataclasses.replace(d3.physical_event(y_c, 1), timestamp=t3 + 0.100),
            dataclasses.replace(d3.physical_event(u_c, 1), timestamp=t3 + 0.108),
            dataclasses.replace(d3.physical_event(y_c, 0), timestamp=t3 + 0.170),
            dataclasses.replace(d3.physical_event(u_c, 0), timestamp=t3 + 0.180),
            dataclasses.replace(d3.physical_event(t_c, 1), timestamp=t3 + 0.240),
            dataclasses.replace(d3.physical_event(t_c, 0), timestamp=t3 + 0.300),
            dataclasses.replace(d3.physical_event(KEY_SPACE, 1), timestamp=t3 + 0.340),
            dataclasses.replace(d3.physical_event(KEY_SPACE, 0), timestamp=t3 + 0.390),
        ]
        dm3.process_events(evs3)
        self.assertEqual(d3.text, "but ")

        # 4) Safety replays: no overlap, slow (>30ms) overlap, Title/UPPER stay untouched
        for kwargs_y, exp_y in [
            ({"overlap": False, "trailing_space": False}, "yues"),
            ({"yu_gap_s": 0.045, "overlap": True, "trailing_space": False}, "yues"),
            ({"yu_gap_s": 0.005, "overlap": True, "capitalized": True, "trailing_space": False}, "Yues"),
            ({"yu_gap_s": 0.005, "overlap": True, "all_caps": True, "trailing_space": False}, "YUES"),
        ]:
            ds, dms = self._make_daemon("us")
            dms.process_events(_build_yues_events(ds, **kwargs_y))
            self.assertFalse(
                dms._try_idle_correction(now=dms._last_key_time + 1.0),
                f"False positive idle replay for {kwargs_y}",
            )
            dms.process_events([ds.physical_event(KEY_SPACE, 1), ds.physical_event(KEY_SPACE, 0)])
            self.assertEqual(ds.text, f"{exp_y} ", f"False positive Space replay for {kwargs_y}")

        # 5) Safety: nearby real words with simultaneous overlap stay untouched
        for safe_w in ("hues", "tues", "dues"):
            ds2, dms2 = self._make_daemon("us")
            c0, c1, c2, c3 = [ks.code for ks in string_to_keystrokes(safe_w, "us")]
            ts2 = 1300.0
            dms2.process_events([
                dataclasses.replace(ds2.physical_event(c0, 1), timestamp=ts2),
                dataclasses.replace(ds2.physical_event(c1, 1), timestamp=ts2 + 0.005),
                dataclasses.replace(ds2.physical_event(c0, 0), timestamp=ts2 + 0.070),
                dataclasses.replace(ds2.physical_event(c1, 0), timestamp=ts2 + 0.080),
                dataclasses.replace(ds2.physical_event(c2, 1), timestamp=ts2 + 0.140),
                dataclasses.replace(ds2.physical_event(c2, 0), timestamp=ts2 + 0.200),
                dataclasses.replace(ds2.physical_event(c3, 1), timestamp=ts2 + 0.250),
                dataclasses.replace(ds2.physical_event(c3, 0), timestamp=ts2 + 0.310),
            ])
            self.assertFalse(dms2._try_idle_correction(now=dms2._last_key_time + 1.0))
            dms2.process_events([ds2.physical_event(KEY_SPACE, 1), ds2.physical_event(KEY_SPACE, 0)])
            self.assertEqual(ds2.text, f"{safe_w} ", f"False positive replay on {safe_w!r}")

    def test_reports6_to_8_hebrew_parlamentim_pashut_sofit_and_bracket_passthrough_replays(self) -> None:
        """End-to-end passthrough replays for Reports #6-#8 (Dec 10 18:06-18:07):
        - #6: 'יש פרלמהטים ' -> 'יש פרלמנטים ' on Space boundary
        - #7: 'אני םשוט ' -> 'אני פשוט ' on Space boundary AND idle pause without Space,
          while standalone 'םשוט ' and medial-rival 'הסירה בלי םשוט ' stay untouched
        - #8: 'פ]שוט ' -> 'פשוט ' on Space boundary AND idle pause without Space,
          while '[פ]שוט ', 'פ]שוט[ ', 'שלום]פשוט ', and 'פ]רק ' ('p[re') stay untouched."""
        # #6: Space-boundary replay of 'יש פרלמהטים ' -> 'יש פרלמנטים '
        d6, dm6 = self._make_daemon("il")
        for w in ("יש", "פרלמהטים"):
            dm6.process_events(_tap_keystrokes(d6, string_to_keystrokes(w, "il"), trailing_space=True))
        self.assertEqual(d6.text, "יש פרלמנטים ")

        # #7a: Space-boundary replay of Report #7 context ('שהולכים מכות גם אני םשוט ')
        d7, dm7 = self._make_daemon("il")
        for w in ("שהולכים", "מכות", "גם", "אני", "םשוט"):
            dm7.process_events(_tap_keystrokes(d7, string_to_keystrokes(w, "il"), trailing_space=True))
        self.assertEqual(d7.text, "שהולכים מכות גם אני פשוט ")

        # #7b: Idle-pause replay of 'אני םשוט' without trailing Space
        d7i, dm7i = self._make_daemon("il")
        dm7i.process_events(_tap_keystrokes(d7i, string_to_keystrokes("אני", "il"), trailing_space=True))
        dm7i.process_events(_tap_keystrokes(d7i, string_to_keystrokes("םשוט", "il"), trailing_space=False))
        self.assertEqual(d7i.text, "אני םשוט")
        self.assertTrue(dm7i._try_idle_correction(now=dm7i._last_key_time + 1.0))
        self.assertEqual(d7i.text, "אני פשוט")

        # #7c: Safety replays (standalone 'םשוט', medial rival, stretched slang, missing-space)
        for safe_seq in (["םשוט"], ["הסירה", "בלי", "םשוט"], ["אני", "כןןן"]):
            ds7, dms7 = self._make_daemon("il")
            for w in safe_seq[:-1]:
                dms7.process_events(_tap_keystrokes(ds7, string_to_keystrokes(w, "il"), trailing_space=True))
            dms7.process_events(_tap_keystrokes(ds7, string_to_keystrokes(safe_seq[-1], "il"), trailing_space=False))
            self.assertFalse(dms7._try_idle_correction(now=dms7._last_key_time + 1.0))
            dms7.process_events([ds7.physical_event(KEY_SPACE, 1), ds7.physical_event(KEY_SPACE, 0)])
            self.assertEqual(ds7.text, " ".join(safe_seq) + " ", f"False positive replay on {safe_seq!r}")

        # #8a: Space-boundary replay of 'פ]שוט ' -> 'פשוט ' and generalization 'לפ]ני אפ]שר '
        d8, dm8 = self._make_daemon("il")
        for w in ("פ]שוט", "לפ]ני", "אפ]שר"):
            dm8.process_events(_tap_keystrokes(d8, string_to_keystrokes(w, "il"), trailing_space=True))
        self.assertEqual(d8.text, "פשוט לפני אפשר ")

        # #8b: Idle-pause replay of 'פ]שוט' without trailing Space
        d8i, dm8i = self._make_daemon("il")
        dm8i.process_events(_tap_keystrokes(d8i, string_to_keystrokes("פ]שוט", "il"), trailing_space=False))
        self.assertEqual(d8i.text, "פ]שוט")
        self.assertTrue(dm8i._try_idle_correction(now=dm8i._last_key_time + 1.0))
        self.assertEqual(d8i.text, "פשוט")

        # #8c: Safety replays: matched brackets, edge brackets, non-adjacent ']', and EN 'p[re'
        for safe8 in ("[פ]שוט", "פ]שוט[", "]פשוט", "פשוט]", "שלום]פשוט", "פ]רק"):
            ds8, dms8 = self._make_daemon("il")
            dms8.process_events(_tap_keystrokes(ds8, string_to_keystrokes(safe8, "il"), trailing_space=False))
            self.assertFalse(dms8._try_idle_correction(now=dms8._last_key_time + 1.0))
            dms8.process_events([ds8.physical_event(KEY_SPACE, 1), ds8.physical_event(KEY_SPACE, 0)])
            self.assertEqual(ds8.text, f"{safe8} ", f"False positive replay on {safe8!r}")

    def test_report13_rpev_to_prev_passthrough_replay_and_safety(self) -> None:
        """Report #13 (Dec 10 18:54): exact passthrough replay of 'in the rpev ' (Space trigger)
        and idle-pause replay of 'in the rpev' must fix 'rpev' -> 'prev', generalize to unseen
        4-char OOV swaps ('in the ocnf ', 'need to sepc '), and leave standalone 'rpev ',
        Title/UPPER ('in the Rpev ', 'in the RPEV '), code tokens ('in the rpev.py '), and
        ambiguous/POSIX tokens ('in the dmoe ', 'in the vdev ', 'in the rlim ') untouched."""
        # 1) Exact Space-triggered passthrough replay of Report #13
        d1, dm1 = self._make_daemon("us")
        for w in ("in", "the", "rpev"):
            dm1.process_events(_tap_keystrokes(d1, string_to_keystrokes(w, "us"), trailing_space=True))
        self.assertEqual(d1.text, "in the prev ")

        # 2) Idle-pause replay without trailing Space (same ending 'v', non-prefix)
        d2, dm2 = self._make_daemon("us")
        for w in ("in", "the"):
            dm2.process_events(_tap_keystrokes(d2, string_to_keystrokes(w, "us"), trailing_space=True))
        dm2.process_events(_tap_keystrokes(d2, string_to_keystrokes("rpev", "us"), trailing_space=False))
        self.assertEqual(d2.text, "in the rpev")
        self.assertTrue(dm2._try_idle_correction(now=dm2._last_key_time + 1.0))
        self.assertEqual(d2.text, "in the prev")

        # 3) Unseen generalization replays
        for phrase, expected in [
            ("in the ocnf", "in the conf "),
            ("need to sepc", "need to spec "),
            ("on the xeec", "on the exec "),
        ]:
            dg, dmg = self._make_daemon("us")
            for w in phrase.split():
                dmg.process_events(_tap_keystrokes(dg, string_to_keystrokes(w, "us"), trailing_space=True))
            self.assertEqual(dg.text, expected, f"Expected unseen 4-char ctx swap for {phrase!r}")

        # 4) Safety replays: standalone 'rpev', Title/UPPER, code tokens, tau2 & POSIX IDs
        for safe_phrase in (
            "rpev",
            "in the Rpev",
            "in the RPEV",
            "in the rpev.py",
            "in the rpev_id",
            "in the dmoe",
            "in the fomr",
            "in the vdev",
            "in the rlim",
            "in the opst",
        ):
            ds, dms = self._make_daemon("us")
            words = safe_phrase.split()
            for w in words[:-1]:
                dms.process_events(_tap_keystrokes(ds, string_to_keystrokes(w, "us"), trailing_space=True))
            dms.process_events(_tap_keystrokes(ds, string_to_keystrokes(words[-1], "us"), trailing_space=False))
            self.assertFalse(dms._try_idle_correction(now=dms._last_key_time + 1.0))
            dms.process_events([ds.physical_event(KEY_SPACE, 1), ds.physical_event(KEY_SPACE, 0)])
            self.assertEqual(ds.text, f"{safe_phrase} ", f"False positive replay on {safe_phrase!r}")

    def test_report14_productioniaze_passthrough_replay_and_safety(self) -> None:
        """Report #14 (Dec 10 19:24): passthrough replay of 'productioniaze' must fix to
        'productionize' on both idle pause (1.04s pause before Space in the report) and
        immediate Space, generalize to unseen productive '-ize' derivative typos
        ('containeriaze', 'productzie', 'operationaliaze'), and leave valid derivatives,
        -izer nouns, Title/UPPER/camelCase, and ambiguous 'productionizse' untouched."""
        # 1) Idle-pause replay matching Report #14's 1.04s pause after 'productioniaze'
        d1, dm1 = self._make_daemon("us")
        dm1.process_events(_tap_keystrokes(d1, string_to_keystrokes("productioniaze", "us"), trailing_space=False))
        self.assertEqual(d1.text, "productioniaze")
        self.assertTrue(dm1._try_idle_correction(now=dm1._last_key_time + 1.0))
        self.assertEqual(d1.text, "productionize")
        dm1.process_events([d1.physical_event(KEY_SPACE, 1), d1.physical_event(KEY_SPACE, 0)])
        dm1.process_events(_tap_keystrokes(d1, string_to_keystrokes("right", "us"), trailing_space=False))
        self.assertEqual(d1.text, "productionize right")

        # 2) Space-triggered replay without idle pause
        d2, dm2 = self._make_daemon("us")
        for w in ("we", "will", "make", "it", "productioniaze"):
            dm2.process_events(_tap_keystrokes(d2, string_to_keystrokes(w, "us"), trailing_space=True))
        self.assertEqual(d2.text, "we will make it productionize ")

        # 3) Unseen generalization replays
        for typo, expected in [
            ("containeriaze", "containerize "),
            ("productzie", "productize "),
            ("operationaliaze", "operationalize "),
            ("prodcutionize", "productionize "),
        ]:
            dg, dmg = self._make_daemon("us")
            dmg.process_events(_tap_keystrokes(dg, string_to_keystrokes(typo, "us"), trailing_space=True))
            self.assertEqual(dg.text, expected, f"Expected productive -ize replay fix for {typo!r}")

        # 4) Safety replays
        for safe in (
            "productionize",
            "productionizer",
            "productionizse",
            "Productioniaze",
            "PRODUCTIONIAZE",
            "metallizes",
            "reionization",
        ):
            ds, dms = self._make_daemon("us")
            dms.process_events(_tap_keystrokes(ds, string_to_keystrokes(safe, "us"), trailing_space=False))
            self.assertFalse(dms._try_idle_correction(now=dms._last_key_time + 1.0))
            dms.process_events([ds.physical_event(KEY_SPACE, 1), ds.physical_event(KEY_SPACE, 0)])
            self.assertEqual(ds.text, f"{safe} ", f"False positive replay on {safe!r}")

    def test_report1_io_dont_short_graze_passthrough_replay_and_safety(self) -> None:
        """Report #1 (Dec 10 20:55): exact passthrough timing replay of 'io don't ' where
        'i' and 'o' overlap by 25ms (hardware mash_pairs=((0, 1),)) must back-correct
        'io don't ' -> 'i don't ' on Space after 'don't', generalize to mid-sentence
        'but io don't ' and 'ik don't ', and leave deliberate non-overlapping 'io don't ',
        'io wait ', 'io can't ', 'cpu and io don't ', 'oi don't ', and 'IO don't ' untouched."""
        i_c = string_to_keystrokes("i", "us")[0].code
        o_c = string_to_keystrokes("o", "us")[0].code
        k_c = string_to_keystrokes("k", "us")[0].code

        def _mash_word_events(
            c1: int, c2: int, ts: float, gap_s: float = 0.025, overlap: bool = True
        ) -> List[RawKeyEvent]:
            if overlap:
                return [
                    RawKeyEvent(code=c1, value=1, timestamp=ts, is_pointer=False, device_name="sim"),
                    RawKeyEvent(code=c2, value=1, timestamp=ts + gap_s, is_pointer=False, device_name="sim"),
                    RawKeyEvent(code=c2, value=0, timestamp=ts + gap_s + 0.026, is_pointer=False, device_name="sim"),
                    RawKeyEvent(code=KEY_SPACE, value=1, timestamp=ts + 0.073, is_pointer=False, device_name="sim"),
                    RawKeyEvent(code=c1, value=0, timestamp=ts + 0.080, is_pointer=False, device_name="sim"),
                    RawKeyEvent(code=KEY_SPACE, value=0, timestamp=ts + 0.140, is_pointer=False, device_name="sim"),
                ]
            return [
                RawKeyEvent(code=c1, value=1, timestamp=ts, is_pointer=False, device_name="sim"),
                RawKeyEvent(code=c1, value=0, timestamp=ts + 0.060, is_pointer=False, device_name="sim"),
                RawKeyEvent(code=c2, value=1, timestamp=ts + 0.110, is_pointer=False, device_name="sim"),
                RawKeyEvent(code=c2, value=0, timestamp=ts + 0.170, is_pointer=False, device_name="sim"),
                RawKeyEvent(code=KEY_SPACE, value=1, timestamp=ts + 0.220, is_pointer=False, device_name="sim"),
                RawKeyEvent(code=KEY_SPACE, value=0, timestamp=ts + 0.260, is_pointer=False, device_name="sim"),
            ]

        # 1) Exact Report #1 BOS replay: mashed 'io ' + 'don't ' -> 'i don't '
        d1, dm1 = self._make_daemon("us")
        t0 = time.monotonic()
        dm1.process_events(_mash_word_events(i_c, o_c, t0, gap_s=0.025, overlap=True))
        self.assertEqual(d1.text, "io ")
        dm1.process_events(_tap_keystrokes(d1, string_to_keystrokes("don't", "us"), trailing_space=True))
        self.assertEqual(d1.text, "i don't ")

        # 2) Mid-sentence generalization: 'but io don't ' and 'ik don't '
        d2, dm2 = self._make_daemon("us")
        dm2.process_events(_tap_keystrokes(d2, string_to_keystrokes("but", "us"), trailing_space=True))
        dm2.process_events(_mash_word_events(i_c, o_c, time.monotonic(), gap_s=0.020, overlap=True))
        dm2.process_events(_tap_keystrokes(d2, string_to_keystrokes("don't", "us"), trailing_space=True))
        self.assertEqual(d2.text, "but i don't ")

        d3, dm3 = self._make_daemon("us")
        dm3.process_events(_mash_word_events(i_c, k_c, time.monotonic(), gap_s=0.015, overlap=True))
        dm3.process_events(_tap_keystrokes(d3, string_to_keystrokes("don't", "us"), trailing_space=True))
        self.assertEqual(d3.text, "i don't ")

        # 3) Safety: deliberate non-overlapping 'io don't ' stays 'io don't '
        ds1, dms1 = self._make_daemon("us")
        dms1.process_events(_mash_word_events(i_c, o_c, time.monotonic(), overlap=False))
        dms1.process_events(_tap_keystrokes(ds1, string_to_keystrokes("don't", "us"), trailing_space=True))
        self.assertEqual(ds1.text, "io don't ")

        # 4) Safety: even with 25ms overlap, 'io wait ', 'io can't ', 'cpu and io don't ',
        #    British 'oi don't ', and uppercase 'IO don't ' stay untouched
        for prefix_words, c1, c2, nxt in [
            ((), i_c, o_c, "wait"),
            ((), i_c, o_c, "can't"),
            (("cpu", "and"), i_c, o_c, "don't"),
            ((), o_c, i_c, "don't"),
        ]:
            ds, dms = self._make_daemon("us")
            for pw in prefix_words:
                dms.process_events(_tap_keystrokes(ds, string_to_keystrokes(pw, "us"), trailing_space=True))
            dms.process_events(_mash_word_events(c1, c2, time.monotonic(), gap_s=0.025, overlap=True))
            dms.process_events(_tap_keystrokes(ds, string_to_keystrokes(nxt, "us"), trailing_space=True))
            w_typed = render_keystrokes([KeyStroke(c1, False), KeyStroke(c2, False)], "us")
            exp_prefix = (" ".join(prefix_words) + " ") if prefix_words else ""
            self.assertEqual(ds.text, f"{exp_prefix}{w_typed} {nxt} ", f"False positive replay on {ds.text!r}")

    def test_report2_hebrew_sofit_split_false_positive_passthrough_replay(self) -> None:
        """Report #2 (Dec 10 21:04): after sending Hebrew prose + clicking to reset context,
        typing 'tldr ' while stuck in IL ('אךגר ') must NOT be falsely split into 'אך גר '
        (and stays back_correctable in word_chain); unseen Hebrew sofit-typo tokens ('בןגר ',
        'פעםים ', 'בןקר ', 'אךשר ', 'הםקום ') also avoid false splitting, while real Hebrew
        missing-space pairs ('שםיש ', 'איךזה ', 'איןבעיה ', 'שלוםלך ', 'שלוםעולם ') still split."""
        # 1) Exact passthrough replay of Report #2: Hebrew sentence + click + 'tldr ' ('אךגר ')
        d, dm = self._make_daemon("us")
        t = 1000.0
        for ks_word, trig in [
            (string_to_keystrokes("kt", "us"), KEY_SPACE),
            (string_to_keystrokes("מוזר", "il"), KEY_SPACE),
            (string_to_keystrokes("אני", "il"), KEY_SPACE),
            (string_to_keystrokes("יוצא", "il"), KEY_SPACE),
            (string_to_keystrokes("עכישו", "il"), KEY_ENTER),
        ]:
            evs = _tap_keystrokes(d, ks_word, trailing_space=False)
            evs.extend([d.physical_event(trig, 1), d.physical_event(trig, 0)])
            dm.process_events(evs)
        self.assertEqual(d.layout, "il")
        self.assertEqual(d.text, "לא מוזר אני יוצא עכשיו\n")
        # Pointer click resets context (word_chain empty)
        dm.process_events([
            RawKeyEvent(code=BTN_LEFT, value=1, timestamp=t + 13.1, device_name="mouse", is_pointer=True),
            RawKeyEvent(code=BTN_LEFT, value=0, timestamp=t + 13.2, device_name="mouse", is_pointer=True),
        ])
        # Type 'tldr ' in IL ('אךגר ') — switches cleanly to 'tldr ' (and never splits into 'אך גר ')
        dm.process_events(_tap_keystrokes(d, string_to_keystrokes("tldr", "us"), trailing_space=True))
        self.assertEqual(d.text, "לא מוזר אני יוצא עכשיו\ntldr ")
        self.assertEqual(d.layout, "us")

        # 2) Unseen Hebrew sofit-typo tokens must not be falsely split on Space or punctuated idle
        for tok in ("בןגר", "פעםים", "בןקר", "אךשר", "הםקום"):
            ds, dms = self._make_daemon("il")
            dms.process_events(_tap_keystrokes(ds, string_to_keystrokes(tok + ".", "il"), trailing_space=False))
            self.assertFalse(dms._try_idle_correction(now=dms._last_key_time + 1.0))
            dms.process_events([ds.physical_event(KEY_SPACE, 1), ds.physical_event(KEY_SPACE, 0)])
            self.assertEqual(ds.text, f"{tok}. ", f"False positive HE sofit split replay on {tok!r}")

        # 3) Real Hebrew missing-space pairs must still split cleanly on Space in Hebrew prose
        for merged, expected in (
            ("שםיש", "זה שם יש "),
            ("איךזה", "זה איך זה "),
            ("איןבעיה", "זה אין בעיה "),
            ("שלוםלך", "זה שלום לך "),
            ("שלוםעולם", "זה שלום עולם "),
        ):
            dr, dmr = self._make_daemon("il")
            dmr.process_events(_tap_keystrokes(dr, string_to_keystrokes("זה", "il"), trailing_space=True))
            dmr.process_events(_tap_keystrokes(dr, string_to_keystrokes(merged, "il"), trailing_space=True))
            self.assertEqual(dr.text, expected, f"Expected HE missing-space replay split on {merged!r}")

    def test_report1_ctrl_t_oov_hebrew_idle_and_boundary_replay(self) -> None:
        """Report #1 (Dec 11 10:30): after typing OOV Hebrew 'רינפושה' + Enter in 'il' and
        pressing Ctrl+T (shortcut_switch il->us), immediately typing 'rhbpuav' without Space
        must idle-switch cleanly to 'רינפושה' and restore 'il'. Unseen OOV Hebrew words
        ('xytrytphxyho' -> 'סטארטאפיסטים', 'bypkhexho' -> 'נטפליקסים') also switch on Space
        and idle, while mid-sentence English, Title/UPPER case, 2-edit EN typos, and
        tech/transliterated tokens stay untouched in 'us'."""
        # 1) Exact passthrough replay of Report #1: 'רינפושה' + Enter, Ctrl+T, 'rhbpuav' + idle pause
        d, dm = self._make_daemon("il")
        t_code = string_to_keystrokes("t", "us")[0].code
        evs = _tap_keystrokes(d, string_to_keystrokes("רינפושה", "il"), trailing_space=False)
        evs.extend([d.physical_event(KEY_ENTER, 1), d.physical_event(KEY_ENTER, 0)])
        # Ctrl+T switches il -> us (non-restorable tab shortcut)
        evs.extend([
            d.physical_event(KEY_LEFTCTRL, 1),
            d.physical_event(t_code, 1),
            d.physical_event(t_code, 0),
            d.physical_event(KEY_LEFTCTRL, 0),
        ])
        evs.extend(_tap_keystrokes(d, string_to_keystrokes("rhbpuav", "us"), trailing_space=False))
        dm.process_events(evs)
        self.assertEqual(d.layout, "us")
        self.assertEqual(d.text, "רינפושה\nrhbpuav")
        self.assertEqual(d.shortcuts_seen, [(frozenset({KEY_LEFTCTRL}), False, "t", "us")])
        # After >=350ms typing pause, idle_switch recovers 'rhbpuav' -> 'רינפושה' and layout 'il'
        self.assertTrue(dm._try_idle_correction(now=dm._last_key_time + 1.0))
        self.assertEqual(d.layout, "il")
        self.assertEqual(d.text, "רינפושה\nרינפושה")
        self.assertEqual(d._uinput_held, set())

        # 2) Unseen OOV Hebrew words typed in 'us' switch cleanly on Space/Enter
        for us_typed, expected_he in (
            ("xytrytphxyho", "סטארטאפיסטים"),
            ("bypkhexho", "נטפליקסים"),
        ):
            d2, dm2 = self._make_daemon("us")
            dm2.process_events(_tap_keystrokes(d2, string_to_keystrokes(us_typed, "us"), trailing_space=True))
            self.assertEqual(d2.layout, "il")
            self.assertEqual(d2.text, f"{expected_he} ")

        # 3) Safety: mid-sentence English ('the rhbpuav ') stays in 'us'
        d_mid, dm_mid = self._make_daemon("us")
        dm_mid.process_events(_tap_keystrokes(d_mid, string_to_keystrokes("the", "us"), trailing_space=True))
        dm_mid.process_events(_tap_keystrokes(d_mid, string_to_keystrokes("rhbpuav", "us"), trailing_space=False))
        self.assertFalse(dm_mid._try_idle_correction(now=dm_mid._last_key_time + 1.0))
        dm_mid.process_events([d_mid.physical_event(KEY_SPACE, 1), d_mid.physical_event(KEY_SPACE, 0)])
        self.assertEqual(d_mid.layout, "us")
        self.assertEqual(d_mid.text, "the rhbpuav ")

        # 4) Safety: Title/UPPER case, 2-edit EN typos, German word, and tech/transliterated tokens stay in 'us'
        for safe in ("Rhbpuav", "RHBPUAV", "cauhghr", "vfugnus", "abfahrt", "rinpoche", "polymarket", "kubectl"):
            ds, dms = self._make_daemon("us")
            dms.process_events(_tap_keystrokes(ds, string_to_keystrokes(safe, "us"), trailing_space=False))
            self.assertFalse(dms._try_idle_correction(now=dms._last_key_time + 1.0))
            dms.process_events([ds.physical_event(KEY_SPACE, 1), ds.physical_event(KEY_SPACE, 0)])
            self.assertEqual(ds.layout, "us", f"False positive layout switch replay on {safe!r}")
            self.assertEqual(ds.text, f"{safe} ", f"False positive replay on {safe!r}")

        # 5) Safety: fixable 2-edit EN typo 'keybprd' fixes to 'keyboard' in 'us' (never switches to IL)
        dk, dmk = self._make_daemon("us")
        dmk.process_events(_tap_keystrokes(dk, string_to_keystrokes("keybprd", "us"), trailing_space=True))
        self.assertEqual(dk.layout, "us")
        self.assertEqual(dk.text, "keyboard ")

    def test_report1_ptalon_acronym_missing_space_passthrough_replay(self) -> None:
        """Report #1 (Dec 11 10:51): exact passthrough replay of '/new<Enter>ptalon ' must split
        'ptalon ' -> 'ptal on ' on Space boundary, generalize to unseen acronym merges
        ('ptalthis ', 'lgtmthanks ', 'tldris ') and punctuated idle pause ('ptalon:'), while
        leaving bare idle 'ptalon', Title/UPPER case, 1-edit real-word rivals ('ptalin',
        'ptalking'), and real words ('talon', 'septal') untouched."""
        # 1) Exact Report #1 Space-boundary replay: '/new\nptalon ' -> '/new\nptal on '
        d1, dm1 = self._make_daemon("us")
        dm1.process_events(_tap_keystrokes(d1, string_to_keystrokes("/new", "us"), trailing_space=False))
        dm1.process_events([d1.physical_event(KEY_ENTER, 1), d1.physical_event(KEY_ENTER, 0)])
        dm1.process_events(_tap_keystrokes(d1, string_to_keystrokes("ptalon", "us"), trailing_space=True))
        self.assertEqual(d1.layout, "us")
        self.assertEqual(d1.text, "/new\nptal on ")
        self.assertEqual(d1._uinput_held, set())

        # 2) Unseen generalizations on Space boundary
        for merged, expected in (
            ("ptalthis", "ptal this "),
            ("ptalplease", "ptal please "),
            ("lgtmthanks", "lgtm thanks "),
            ("tldris", "tldr is "),
        ):
            dg, dmg = self._make_daemon("us")
            dmg.process_events(_tap_keystrokes(dg, string_to_keystrokes(merged, "us"), trailing_space=True))
            self.assertEqual(dg.text, expected, f"Expected acronym split replay for {merged!r}")

        # 3) Punctuated idle pause ('ptalon:') splits, bare unfinished idle ('ptalon') stays untouched
        d_punct, dm_punct = self._make_daemon("us")
        dm_punct.process_events(_tap_keystrokes(d_punct, string_to_keystrokes("ptalon:", "us"), trailing_space=False))
        self.assertTrue(dm_punct._try_idle_correction(now=dm_punct._last_key_time + 1.0))
        self.assertEqual(d_punct.text, "ptal on:")

        d_bare, dm_bare = self._make_daemon("us")
        dm_bare.process_events(_tap_keystrokes(d_bare, string_to_keystrokes("ptalon", "us"), trailing_space=False))
        self.assertFalse(dm_bare._try_idle_correction(now=dm_bare._last_key_time + 1.0))
        self.assertEqual(d_bare.text, "ptalon")

        # 4) Safety replays on Space boundary
        for safe in ("Ptalon", "PTALON", "ptalOn", "ptalin", "ptalking", "talon", "septal", "ptalon2"):
            ds, dms = self._make_daemon("us")
            dms.process_events(_tap_keystrokes(ds, string_to_keystrokes(safe, "us"), trailing_space=True))
            self.assertEqual(ds.text, f"{safe} ", f"False positive replay on {safe!r}")

    def test_report1_github_toiken_sandwich_mash_passthrough_replay_and_safety(self) -> None:
        """End-to-end passthrough replay for Report #1 (Dec 11 11:13):
        - Exact captured RightShift-held timing for 'GITHUB_TOIKEN' (O->I +23ms, I->K +1ms,
          I hold 25ms) -> 'GITHUB_TOKEN' on idle pause and on Space boundary.
        - Unseen generalizations: 'STRIPE_SECRERT' -> 'STRIPE_SECRET', 'github_toiken' ->
          'github_token', 'TOIKEN' -> 'TOKEN' when hardware sandwich-mashed.
        - Safety: deliberate non-mashed 'GITHUB_TOIKEN' (idle & Space), single-side overlap,
          and code identifiers ('FUSE_STATFS', 'KEY_CLOSECD', 'strtoll_l', 'GitHub_Toiken',
          'GITHUB_TOIKEN2') stay untouched."""
        import dataclasses

        def pe(desk: SimulatedPassthroughDesktop, code: int, val: int, ts: float) -> RawKeyEvent:
            return dataclasses.replace(desk.physical_event(code, val), timestamp=ts)

        def type_sandwich_word(
            desk: SimulatedPassthroughDesktop,
            dm: RetypeDaemon,
            word: str,
            sand_idx: int,
            hold_shift: bool = False,
            trailing_space: bool = False,
        ) -> None:
            ks_list = string_to_keystrokes(word, "us")
            self.assertIsNotNone(ks_list)
            t = time.monotonic()
            evs: List[RawKeyEvent] = []
            if hold_shift:
                evs.append(pe(desk, KEY_RIGHTSHIFT, 1, t))
                t += 0.060
            i = 0
            while i < len(ks_list):
                if i == sand_idx - 1:
                    k_prev, k_mid, k_next = ks_list[i], ks_list[i + 1], ks_list[i + 2]
                    triple_shift = not hold_shift and (k_prev.shift or k_mid.shift or k_next.shift)
                    if triple_shift:
                        evs.append(pe(desk, KEY_LEFTSHIFT, 1, t))
                        t += 0.010
                    # 23ms prev->mid overlap, 1ms mid->next overlap, 25ms mid hold (Report #1 physics)
                    evs.extend([
                        pe(desk, k_prev.code, 1, t),
                        pe(desk, k_mid.code, 1, t + 0.023),
                        pe(desk, k_next.code, 1, t + 0.024),
                        pe(desk, k_mid.code, 0, t + 0.048),
                        pe(desk, k_prev.code, 0, t + 0.097),
                        pe(desk, k_next.code, 0, t + 0.121),
                    ])
                    t += 0.145
                    if triple_shift:
                        evs.append(pe(desk, KEY_LEFTSHIFT, 0, t))
                        t += 0.010
                    i += 3
                else:
                    ks = ks_list[i]
                    if not hold_shift and ks.shift:
                        evs.append(pe(desk, KEY_LEFTSHIFT, 1, t))
                        t += 0.010
                    evs.append(pe(desk, ks.code, 1, t))
                    evs.append(pe(desk, ks.code, 0, t + 0.080))
                    t += 0.120
                    if not hold_shift and ks.shift:
                        evs.append(pe(desk, KEY_LEFTSHIFT, 0, t))
                        t += 0.010
                    i += 1
            if hold_shift:
                evs.append(pe(desk, KEY_RIGHTSHIFT, 0, t + 0.030))
                t += 0.060
            if trailing_space:
                evs.append(pe(desk, KEY_SPACE, 1, t + 0.050))
                evs.append(pe(desk, KEY_SPACE, 0, t + 0.110))
            dm.process_events(evs)

        # 1) Exact Report #1 idle-pause replay: RightShift-held 'GITHUB_TOIKEN' -> 'GITHUB_TOKEN'
        d1, dm1 = self._make_daemon("us")
        type_sandwich_word(d1, dm1, "GITHUB_TOIKEN", sand_idx=9, hold_shift=True, trailing_space=False)
        self.assertEqual(d1.text, "GITHUB_TOIKEN")
        self.assertIn((8, 9), dm1._word_mash_pairs)
        self.assertIn((9, 10), dm1._word_mash_pairs)
        self.assertTrue(dm1._try_idle_correction(now=dm1._last_key_time + 1.737))
        self.assertEqual(d1.text, "GITHUB_TOKEN")
        self.assertEqual(d1._uinput_held, set())

        # 2) Space-boundary replay for 'GITHUB_TOIKEN ' -> 'GITHUB_TOKEN '
        d2, dm2 = self._make_daemon("us")
        type_sandwich_word(d2, dm2, "GITHUB_TOIKEN", sand_idx=9, hold_shift=True, trailing_space=True)
        self.assertEqual(d2.text, "GITHUB_TOKEN ")

        # 3) Unseen generalizations on idle pause
        for word, sidx, hold_sh, exp in (
            ("STRIPE_SECRERT", 12, True, "STRIPE_SECRET"),
            ("github_toiken", 9, False, "github_token"),
            ("TOIKEN", 2, True, "TOKEN"),
        ):
            dg, dmg = self._make_daemon("us")
            type_sandwich_word(dg, dmg, word, sand_idx=sidx, hold_shift=hold_sh, trailing_space=False)
            self.assertTrue(dmg._try_idle_correction(now=dmg._last_key_time + 0.60), f"Expected idle fix for {word!r}")
            self.assertEqual(dg.text, exp)

        # 4) Safety: deliberate non-mashed 'GITHUB_TOIKEN' stays untouched on both idle & Space
        d_slow, dm_slow = self._make_daemon("us")
        dm_slow.process_events(_tap_keystrokes(d_slow, string_to_keystrokes("GITHUB_TOIKEN", "us"), trailing_space=False))
        self.assertFalse(dm_slow._try_idle_correction(now=dm_slow._last_key_time + 1.5))
        self.assertEqual(d_slow.text, "GITHUB_TOIKEN")
        dm_slow.process_events([d_slow.physical_event(KEY_SPACE, 1), d_slow.physical_event(KEY_SPACE, 0)])
        self.assertEqual(d_slow.text, "GITHUB_TOIKEN ")

        # 5) Safety: real code identifiers / mixed-case / alnum stay untouched even with overlapping timing
        for safe_w, sidx, hold_sh in (
            ("FUSE_STATFS", 9, True),
            ("KEY_CLOSECD", 9, True),
            ("strtoll_l", 3, False),
            ("GitHub_Toiken", 9, False),
            ("GITHUB_TOIKEN2", 9, False),
        ):
            ds, dms = self._make_daemon("us")
            type_sandwich_word(ds, dms, safe_w, sand_idx=sidx, hold_shift=hold_sh, trailing_space=False)
            self.assertFalse(dms._try_idle_correction(now=dms._last_key_time + 0.60), f"False positive idle fix on {safe_w!r}")
            self.assertEqual(ds.text, safe_w)

    def test_report4_teh_space_held_econtextual_replay_and_safety(self) -> None:
        """Report #4 (Dec 11): when a final-2-char swap ('teh' -> 'the') is followed by a
        Space-held leaked echo of the corrected final key ('e' pressed 65ms after Space down,
        held 72ms while Space is still held) at the start of an OOV word ('econtextual'),
        strip the leaked leading key on Space and idle pause. Normal 'the', released-Space
        typing, code prefixes ('eheader', 'econsent'), real words, and mismatched chars stay safe."""

        def _build_swap_echo_events(
            prev_word: str,
            first_ch: str,
            rest_word: str,
            *,
            space_held_during_first: bool,
            first_hold_s: float = 0.072,
            space_to_first_s: float = 0.065,
            trailing_space: bool = True,
        ) -> List[RawKeyEvent]:
            evs: List[RawKeyEvent] = []
            ts = 200.0
            for ch in prev_word:
                ks = string_to_keystrokes(ch, "us")[0]
                evs.append(RawKeyEvent(code=ks.code, value=1, timestamp=ts, is_pointer=False, device_name="sim"))
                evs.append(RawKeyEvent(code=ks.code, value=0, timestamp=ts + 0.08, is_pointer=False, device_name="sim"))
                ts += 0.09
            sp_down = ts
            evs.append(RawKeyEvent(code=KEY_SPACE, value=1, timestamp=sp_down, is_pointer=False, device_name="sim"))
            ks_first = string_to_keystrokes(first_ch, "us")[0]
            if space_held_during_first:
                first_down = sp_down + space_to_first_s
                sp_up = first_down + 0.029
                first_up = first_down + first_hold_s
                evs.append(RawKeyEvent(code=ks_first.code, value=1, timestamp=first_down, is_pointer=False, device_name="sim"))
                evs.append(RawKeyEvent(code=KEY_SPACE, value=0, timestamp=sp_up, is_pointer=False, device_name="sim"))
                evs.append(RawKeyEvent(code=ks_first.code, value=0, timestamp=first_up, is_pointer=False, device_name="sim"))
                ts = first_up + 0.052
            else:
                sp_up = sp_down + 0.060
                evs.append(RawKeyEvent(code=KEY_SPACE, value=0, timestamp=sp_up, is_pointer=False, device_name="sim"))
                first_down = sp_up + 0.030
                first_up = first_down + first_hold_s
                evs.append(RawKeyEvent(code=ks_first.code, value=1, timestamp=first_down, is_pointer=False, device_name="sim"))
                evs.append(RawKeyEvent(code=ks_first.code, value=0, timestamp=first_up, is_pointer=False, device_name="sim"))
                ts = first_up + 0.040
            for ch in rest_word:
                ks = string_to_keystrokes(ch, "us")[0]
                evs.append(RawKeyEvent(code=ks.code, value=1, timestamp=ts, is_pointer=False, device_name="sim"))
                evs.append(RawKeyEvent(code=ks.code, value=0, timestamp=ts + 0.07, is_pointer=False, device_name="sim"))
                ts += 0.09
            if trailing_space:
                evs.append(RawKeyEvent(code=KEY_SPACE, value=1, timestamp=ts, is_pointer=False, device_name="sim"))
                evs.append(RawKeyEvent(code=KEY_SPACE, value=0, timestamp=ts + 0.05, is_pointer=False, device_name="sim"))
            return evs

        # 1) Exact Report #4 passthrough replay on Space: 'teh' + Space-held 'e' + 'contextual '
        d1, dm1 = self._make_daemon("us")
        dm1.process_events(
            _build_swap_echo_events("teh", "e", "contextual", space_held_during_first=True, trailing_space=True)
        )
        self.assertEqual(d1.text, "the contextual ")

        # 2) Also fixes on idle pause without trailing Space
        d2, dm2 = self._make_daemon("us")
        dm2.process_events(
            _build_swap_echo_events("teh", "e", "contextual", space_held_during_first=True, trailing_space=False)
        )
        self.assertEqual(d2.text, "the econtextual")
        self.assertTrue(dm2._try_idle_correction(now=dm2._last_key_time + 0.45))
        self.assertEqual(d2.text, "the contextual")

        # 3) Generalization: 'wiht' -> 'with' + Space-held 'h' + 'problem ' -> 'with problem '
        d3, dm3 = self._make_daemon("us")
        dm3.process_events(
            _build_swap_echo_events("wiht", "h", "problem", space_held_during_first=True, trailing_space=True)
        )
        self.assertEqual(d3.text, "with problem ")

        # 4) Safety: normal 'the' (not swapped), Space released before 'e', code prefixes, real words
        for prev_w, ch, rest_w, sp_held, exp in [
            ("the", "e", "contextual", True, "the econtextual "),
            ("teh", "e", "contextual", False, "the econtextual "),
            ("teh", "e", "header", True, "the eheader "),
            ("teh", "e", "consent", True, "the econsent "),
            ("teh", "e", "xample", True, "the example "),
            ("teh", "s", "contextual", True, "the scontextual "),
        ]:
            ds, dms = self._make_daemon("us")
            dms.process_events(
                _build_swap_echo_events(prev_w, ch, rest_w, space_held_during_first=sp_held, trailing_space=True)
            )
            self.assertEqual(
                ds.text,
                exp,
                f"Unexpected swap-lead-echo behavior for ({prev_w!r}, {ch!r}+{rest_w!r}, sp_held={sp_held})",
            )

    def test_report5_ctrl_backspace_rephrase_and_autnomously_idle_replay(self) -> None:
        """Report #5 (Dec 11):
        1) Ctrl+Backspace after a typo fix ('reoslved' -> 'resolved') to rephrase a sentence
           must NOT permanently suppress future fixes of 'reoslved' when the user types
           different words next; immediately retyping 'reoslved' after Ctrl+Backspace still
           suppresses it for the session (and Ctrl+Z still suppresses immediately).
        2) 10+ char lowercase strictly-OOV deep-internal omissions ('autnomously' -> 'autonomously')
           fix cleanly on both idle pause and Space, while protecting Title/UPPER, deep prefixes,
           and missing-space/compound forms ('corespondents')."""
        # 1a) Rephrasing after Ctrl+Backspace (even with extra Backspaces) must NOT suppress 'reoslved'
        d1, dm1 = self._make_daemon("us")
        dm1.process_events(_tap_keystrokes(d1, string_to_keystrokes("reoslved", "us"), trailing_space=True))
        self.assertEqual(d1.text, "resolved ")
        dm1.process_events([
            d1.physical_event(KEY_LEFTCTRL, 1),
            d1.physical_event(KEY_BACKSPACE, 1),
            d1.physical_event(KEY_BACKSPACE, 0),
            d1.physical_event(KEY_LEFTCTRL, 0),
            d1.physical_event(KEY_BACKSPACE, 1),
            d1.physical_event(KEY_BACKSPACE, 0),
            d1.physical_event(KEY_BACKSPACE, 1),
            d1.physical_event(KEY_BACKSPACE, 0),
        ])
        d1.text = ""
        for w in ("whereas", "the", "issue", "is", "taken", "and", "reoslved"):
            dm1.process_events(_tap_keystrokes(d1, string_to_keystrokes(w, "us"), trailing_space=True))
        self.assertEqual(d1.text, "whereas the issue is taken and resolved ")

        # 1b) Immediately retyping 'reoslved' after Ctrl+Backspace DOES suppress it for the session
        d2, dm2 = self._make_daemon("us")
        dm2.process_events(_tap_keystrokes(d2, string_to_keystrokes("reoslved", "us"), trailing_space=True))
        self.assertEqual(d2.text, "resolved ")
        dm2.process_events([
            d2.physical_event(KEY_LEFTCTRL, 1),
            d2.physical_event(KEY_BACKSPACE, 1),
            d2.physical_event(KEY_BACKSPACE, 0),
            d2.physical_event(KEY_LEFTCTRL, 0),
        ])
        d2.text = ""
        dm2.process_events(_tap_keystrokes(d2, string_to_keystrokes("reoslved", "us"), trailing_space=True))
        dm2.process_events(_tap_keystrokes(d2, string_to_keystrokes("and", "us"), trailing_space=True))
        dm2.process_events(_tap_keystrokes(d2, string_to_keystrokes("reoslved", "us"), trailing_space=True))
        self.assertEqual(d2.text, "reoslved and reoslved ")

        # 2a) Report #5 idle-pause replay: 'taken and reoslved autnomously' -> 'taken and resolved autonomously'
        d3, dm3 = self._make_daemon("us")
        for w in ("taken", "and", "reoslved"):
            dm3.process_events(_tap_keystrokes(d3, string_to_keystrokes(w, "us"), trailing_space=True))
        dm3.process_events(_tap_keystrokes(d3, string_to_keystrokes("autnomously", "us"), trailing_space=False))
        self.assertEqual(d3.text, "taken and resolved autnomously")
        self.assertTrue(dm3._try_idle_correction(now=dm3._last_key_time + 0.876))
        self.assertEqual(d3.text, "taken and resolved autonomously")

        # 2b) Safety: Title/UPPER, deep prefixes, and missing-space split 'corespondents' do not idle-fix
        for safe_idle in ("Autnomously", "AUTNOMOUSLY", "autonomou", "corespondents"):
            d4, dm4 = self._make_daemon("us")
            dm4.process_events(_tap_keystrokes(d4, string_to_keystrokes(safe_idle, "us"), trailing_space=False))
            self.assertFalse(
                dm4._try_idle_correction(now=dm4._last_key_time + 0.876),
                f"Unexpected idle deep-internal omit fix on {safe_idle!r}",
            )
            self.assertEqual(d4.text, safe_idle)

    def test_reports1_to_3_dec11_passthrough_replays_and_safety(self) -> None:
        """End-to-end passthrough replays for Reports #1-#3 (Dec 11 13:48-14:11):
        - #1: 'yes for usure<Enter>' with 20ms overlapping u+s rollover -> 'yes for sure\\n'
        - #2a: 'about theq uota ' -> 'about the quota '
        - #2b: 'qutoa ' with 10ms overlapping t+o rollover -> 'quota '
        - #2c: idle pause after '(first ofc implementit)' -> '(first ofc implement it)'
        - #3a: 'sory i wasn't here.' -> 'sorry i wasn't here.'
        - #3b safety: 'do it again for em plz' leaves real word 'em' untouched."""
        from retype.keycodes import (
            KEY_A,
            KEY_E,
            KEY_ENTER,
            KEY_O,
            KEY_Q,
            KEY_R,
            KEY_S,
            KEY_SPACE,
            KEY_T,
            KEY_U,
        )

        def _ev(code: int, value: int, ts: float) -> RawKeyEvent:
            return RawKeyEvent(code=code, value=value, is_pointer=False, device_name="SimPassthroughKbd", timestamp=ts)

        # #1: 'yes for usure<Enter>' with exact 20ms overlapping u+s rollover
        d1, dm1 = self._make_daemon("us")
        for w in ("yes", "for"):
            dm1.process_events(_tap_keystrokes(d1, string_to_keystrokes(w, "us"), trailing_space=True))
        t = dm1._last_key_time + 0.12
        dm1.process_events([
            _ev(KEY_U, 1, t),
            _ev(KEY_S, 1, t + 0.020),
            _ev(KEY_U, 0, t + 0.138),
            _ev(KEY_S, 0, t + 0.157),
            _ev(KEY_U, 1, t + 0.191),
            _ev(KEY_R, 1, t + 0.322),
            _ev(KEY_U, 0, t + 0.351),
            _ev(KEY_E, 1, t + 0.373),
            _ev(KEY_R, 0, t + 0.485),
            _ev(KEY_E, 0, t + 0.531),
            _ev(KEY_ENTER, 1, t + 0.650),
            _ev(KEY_ENTER, 0, t + 0.700),
        ])
        self.assertEqual(d1.text, "yes for sure\n")

        # #2a: 'about theq uota ' -> 'about the quota '
        d2a, dm2a = self._make_daemon("us")
        for w in ("about", "theq", "uota"):
            dm2a.process_events(_tap_keystrokes(d2a, string_to_keystrokes(w, "us"), trailing_space=True))
        self.assertEqual(d2a.text, "about the quota ")

        # #2b: 'qutoa ' with exact 10ms overlapping t+o rollover -> 'quota '
        d2b, dm2b = self._make_daemon("us")
        t2 = 200.0
        dm2b.process_events([
            _ev(KEY_Q, 1, t2),
            _ev(KEY_Q, 0, t2 + 0.116),
            _ev(KEY_U, 1, t2 + 0.174),
            _ev(KEY_T, 1, t2 + 0.241),
            _ev(KEY_O, 1, t2 + 0.251),
            _ev(KEY_U, 0, t2 + 0.294),
            _ev(KEY_A, 1, t2 + 0.335),
            _ev(KEY_O, 0, t2 + 0.348),
            _ev(KEY_T, 0, t2 + 0.369),
            _ev(KEY_A, 0, t2 + 0.476),
            _ev(KEY_SPACE, 1, t2 + 0.576),
            _ev(KEY_SPACE, 0, t2 + 0.610),
        ])
        self.assertEqual(d2b.text, "quota ")

        # #2c: idle pause after '(first ofc implementit)' -> '(first ofc implement it)'
        d2c, dm2c = self._make_daemon("us")
        for w in ("(first", "ofc"):
            dm2c.process_events(_tap_keystrokes(d2c, string_to_keystrokes(w, "us"), trailing_space=True))
        dm2c.process_events(_tap_keystrokes(d2c, string_to_keystrokes("implementit)", "us"), trailing_space=False))
        self.assertEqual(d2c.text, "(first ofc implementit)")
        self.assertTrue(dm2c._try_idle_correction(now=dm2c._last_key_time + 0.85))
        self.assertEqual(d2c.text, "(first ofc implement it)")

        # #3a + #3b safety: 'sory i wasn't here. do it again for em plz '
        d3, dm3 = self._make_daemon("us")
        for w in ("sory", "i", "wasn't", "here.", "do", "it", "again", "for", "em", "plz"):
            dm3.process_events(_tap_keystrokes(d3, string_to_keystrokes(w, "us"), trailing_space=True))
        self.assertEqual(d3.text, "sorry i wasn't here. do it again for em plz ")

    def test_attested_ie_ei_swap_passthrough_synthetic_sentences(self) -> None:
        """End-to-end passthrough replay for web-attested English ie<->ei vowel-transposition
        typos using clean synthetic sentences, while leaving real pairs untouched."""
        d1, dm1 = self._make_daemon("us")
        for w in ("some", "peices", "of", "the", "puzzle", "are", "missing"):
            dm1.process_events(_tap_keystrokes(d1, string_to_keystrokes(w, "us"), trailing_space=True))
        self.assertEqual(d1.text, "some pieces of the puzzle are missing ")

        d2, dm2 = self._make_daemon("us")
        for w in ("i", "beleive", "my", "freinds", "can", "acheive", "this"):
            dm2.process_events(_tap_keystrokes(d2, string_to_keystrokes(w, "us"), trailing_space=True))
        self.assertEqual(d2.text, "i believe my friends can achieve this ")

        # Real word pairs and Title-Case names stay untouched
        d3, dm3 = self._make_daemon("us")
        for w in ("weird", "wired", "quiet", "quite", "filed", "field", "Peice", "Feild"):
            dm3.process_events(_tap_keystrokes(d3, string_to_keystrokes(w, "us"), trailing_space=True))
        self.assertEqual(d3.text, "weird wired quiet quite filed field Peice Feild ")

    def test_hebrew_plural_icm_swap_passthrough_synthetic_sentences(self) -> None:
        """End-to-end passthrough replay for 6+ char OOV Hebrew masculine-plural rollover
        typos ('-יCם' -> '-Cים') using clean synthetic sentences, while leaving real Hebrew
        words, morphological forms, names, and loanwords untouched."""
        d1, dm1 = self._make_daemon("il")
        for w in ("צריך", "לחסוך", "הרבה", "טוקינם", "בעבודה"):
            dm1.process_events(_tap_keystrokes(d1, string_to_keystrokes(w, "il"), trailing_space=True))
        self.assertEqual(d1.text, "צריך לחסוך הרבה טוקנים בעבודה ")

        d2, dm2 = self._make_daemon("il")
        for w in ("הקלייניטם", "שלחו", "בטוקינם", "ובדקו", "פילטירם"):
            dm2.process_events(_tap_keystrokes(d2, string_to_keystrokes(w, "il"), trailing_space=True))
        self.assertEqual(d2.text, "הקליינטים שלחו בטוקנים ובדקו פילטרים ")

        # Real Hebrew words, '-יתם'/'-יהם'/'-יכם', possessives, names, and loanwords stay untouched
        d3, dm3 = self._make_daemon("il")
        for w in ("ראיתם", "עליהם", "שריתם", "הגדירם", "מבינם", "לאבירם", "פולירם", "מדיום"):
            dm3.process_events(_tap_keystrokes(d3, string_to_keystrokes(w, "il"), trailing_space=True))
        self.assertEqual(d3.text, "ראיתם עליהם שריתם הגדירם מבינם לאבירם פולירם מדיום ")

    def test_anchored_swap_plus_omit_passthrough_synthetic_sentences(self) -> None:
        """End-to-end passthrough replay for 6+ char OOV English anchored swap+omit typos
        (e.g. 'referh' -> 'refresh', 'agasnt' -> 'against', 'insetd' -> 'instead') using
        clean synthetic sentences, while leaving real words, code, TitleCase, filenames,
        and foreign words untouched."""
        for typed_sentence, expected in [
            ("please referh the page", "please refresh the page "),
            ("can you referh this", "can you refresh this "),
            ("we are agasnt it insetd", "we are against it instead "),
            (
                "please refer to the referee and prefer href or defer in referh.txt",
                "please refer to the referee and prefer href or defer in referh.txt ",
            ),
            (
                "Referh and ensrud visited orgnac and desvres",
                "Referh and ensrud visited orgnac and desvres ",
            ),
        ]:
            with self.subTest(sentence=typed_sentence):
                d, dm = self._make_daemon("us")
                for w in typed_sentence.split(" "):
                    dm.process_events(
                        _tap_keystrokes(d, string_to_keystrokes(w, "us"), trailing_space=True)
                    )
                self.assertEqual(d.text, expected)


class TestEnglishOnlyMode(unittest.TestCase):
    """Single-layout English-only mode (['us']): local typo correction with zero layout switches."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.shared_detector = LanguageDetector(min_word_length=2)

    def _make_single_layout_daemon(self, passthrough: bool = False):
        desktop = (
            SimulatedPassthroughDesktop(initial_layout="us")
            if passthrough
            else SimulatedDesktop(initial_layout="us")
        )
        desktop.sources = ["us"]
        cfg = Config(
            enabled=True,
            layouts=["us", "il"],
            min_word_length=2,
            key_delay_ms=0.0,
            pre_delete_settle_ms=0.0,
            switch_settle_ms=0.0,
            switch_timeout_ms=100.0,
        )
        self.shared_detector.ignore_words = set()
        daemon = RetypeDaemon(
            config=cfg,
            layout_mgr=desktop,
            detector=self.shared_detector,
            monitor=desktop,
            vkbd=desktop,
        )
        return desktop, daemon

    def test_single_layout_fixes_english_typos_passive_and_passthrough(self) -> None:
        """Both passive (macOS/Windows) and pass-through (Linux) modes fix English typos
        including 'yuo' -> 'you', 'teh' -> 'the', 'wroks' -> 'works', 'definately' -> 'definitely',
        and Hebrew-colliding 'actnmg' -> 'acting' with zero layout switches."""
        cases = [
            ("yuo", "you "),
            ("teh", "the "),
            ("wroks", "works "),
            ("definately", "definitely "),
            ("actnmg", "acting "),
        ]
        for passthrough in (False, True):
            mode_label = "passthrough" if passthrough else "passive"
            for typed, expected in cases:
                with self.subTest(mode=mode_label, typed=typed):
                    d, dm = self._make_single_layout_daemon(passthrough=passthrough)
                    dm.process_events(
                        _tap_keystrokes(d, string_to_keystrokes(typed, "us"), trailing_space=True)
                    )
                    self.assertEqual(d.text, expected)
                    self.assertEqual(d.layout, "us")
                    self.assertEqual(d.switch_calls, 0)

            # Multi-word natural English sentence
            with self.subTest(mode=mode_label, sentence="this wroks for yuo"):
                d, dm = self._make_single_layout_daemon(passthrough=passthrough)
                for w in ("this", "wroks", "for", "yuo"):
                    dm.process_events(
                        _tap_keystrokes(d, string_to_keystrokes(w, "us"), trailing_space=True)
                    )
                self.assertEqual(d.text, "this works for you ")
                self.assertEqual(d.layout, "us")
                self.assertEqual(d.switch_calls, 0)

    def test_single_layout_zero_false_positives_and_no_hebrew_switch(self) -> None:
        """Real English words, slang ('tbh', 'lol', 'idk'), code identifiers
        ('func_name', 'const_val'), and Hebrew-keystroke strings ('akuo', 'cuer')
        must stay completely untouched when only ['us'] is installed."""
        safe_tokens = [
            "hello",
            "keyboard",
            "tbh",
            "lol",
            "idk",
            "func_name",
            "const_val",
            "akuo",
            "cuer",
        ]
        for passthrough in (False, True):
            mode_label = "passthrough" if passthrough else "passive"
            for tok in safe_tokens:
                with self.subTest(mode=mode_label, token=tok):
                    d, dm = self._make_single_layout_daemon(passthrough=passthrough)
                    dm.process_events(
                        _tap_keystrokes(d, string_to_keystrokes(tok, "us"), trailing_space=False)
                    )
                    # Idle timer must never switch layout or corrupt safe/Hebrew-keystroke tokens
                    self.assertFalse(dm._try_idle_correction(now=dm._last_key_time + 1.0))
                    dm.process_events([d.physical_event(KEY_SPACE, 1), d.physical_event(KEY_SPACE, 0)])
                    self.assertEqual(d.text, f"{tok} ")
                    self.assertEqual(d.layout, "us")
                    self.assertEqual(d.switch_calls, 0)

    def test_suggest_minor_typo_check_other_layout_flag(self) -> None:
        """check_other_layout=False disables Hebrew collision suppression so English-only
        typos that collide with a Hebrew word ('actnmg' <-> 'שבאמצע') still fix cleanly,
        while check_other_layout=True defers to the other layout."""
        det = self.shared_detector
        # 'actnmg' maps to Hebrew 'שבאמצע' (Zipf ~3.37): suppressed when check_other_layout=True,
        # fixed to 'acting' when check_other_layout=False.
        ks_collide = string_to_keystrokes("actnmg", "us")
        self.assertIsNone(det.suggest_minor_typo(ks_collide, "us", check_other_layout=True))
        dec_en_only = det.suggest_minor_typo(ks_collide, "us", check_other_layout=False)
        self.assertIsNotNone(dec_en_only)
        assert dec_en_only is not None
        self.assertEqual(dec_en_only.to_text, "acting")

        # Common English typos still resolve cleanly with check_other_layout=False
        for typo_word, expected in (("yuo", "you"), ("teh", "the"), ("wroks", "works")):
            dec = det.suggest_minor_typo(
                string_to_keystrokes(typo_word, "us"), "us", check_other_layout=False
            )
            self.assertIsNotNone(dec, typo_word)
            assert dec is not None
            self.assertEqual(dec.to_text, expected)

        # Slang, code identifiers, and Hebrew-keystroke strings remain untouched
        for safe in ("tbh", "lol", "idk", "func_name", "const_val", "akuo", "cuer"):
            self.assertIsNone(
                det.suggest_minor_typo(
                    string_to_keystrokes(safe, "us"), "us", check_other_layout=False
                ),
                safe,
            )

    def test_cli_test_command_reports_english_typos_offline(self) -> None:
        """`retype test` reports offline English typo suggestions cleanly."""
        import contextlib
        import io
        from retype.cli import main as cli_main

        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = cli_main(["test", "definately wroks teh yuo tbh"])
        out = buf.getvalue()
        self.assertEqual(rc, 0)
        self.assertIn("'definately'", out)
        self.assertIn("-> 'definitely'", out)
        self.assertIn("'wroks'", out)
        self.assertIn("-> 'works'", out)
        self.assertIn("'teh'", out)
        self.assertIn("-> 'the'", out)
        self.assertIn("'yuo'", out)
        self.assertIn("-> 'you'", out)
        self.assertIn("[us typo:", out)

    def test_three_char_reversal_rollover_daemon_replay_and_safety(self) -> None:
        """End-to-end daemon replay for 3-char reversal rollovers (abc -> cba) using
        clean synthetic sentences, while preserving TitleCase, slang, and filenames."""
        for typed_sentence, expected in [
            ("this new plan ohsuld work cleanly", "this new plan should work cleanly "),
            ("we uowld fix this orpblem fast", "we would fix this problem fast "),
            ("Ohsuld and sababa stay in ohsuld.py", "Ohsuld and sababa stay in ohsuld.py "),
        ]:
            with self.subTest(sentence=typed_sentence):
                d, dm = self._make_single_layout_daemon(passthrough=True)
                for w in typed_sentence.split(" "):
                    dm.process_events(
                        _tap_keystrokes(d, string_to_keystrokes(w, "us"), trailing_space=True)
                    )
                self.assertEqual(d.text, expected)

    def test_context_gated_short_3char_transpositions_daemon_replay(self) -> None:
        """End-to-end daemon replay for context-gated 3-char adjacent-swap typos like
        'seh' -> 'she' in both mid-sentence and sentence-start prose, while preserving
        uppercase/Title-Case SEH, standalone 'seh', Windows SEH, code identifiers, and
        foreign phrases."""
        for typed_sentence, expected in [
            ("I think seh will come tomorrow", "I think she will come tomorrow "),
            ("seh said hello to everyone", "she said hello to everyone "),
            ("okay. seh told me yesterday", "okay. she told me yesterday "),
            ("because seh wants to help", "because she wants to help "),
            ("we will gte there soon", "we will get there soon "),
            # Safety: uppercase SEH, Title-Case Seh, standalone, Windows SEH, code, foreign
            ("SEH said hello", "SEH said hello "),
            ("Seh said hello", "Seh said hello "),
            ("seh", "seh "),
            ("windows seh handler works", "windows seh handler works "),
            ("use seh for exception handling", "use seh for exception handling "),
            ("win32 seh will catch it", "win32 seh will catch it "),
            ("ich seh das nicht", "ich seh das nicht "),
            ("use aws for the cli tool", "use aws for the cli tool "),
        ]:
            with self.subTest(sentence=typed_sentence):
                d, dm = self._make_single_layout_daemon(passthrough=True)
                for w in typed_sentence.split(" "):
                    dm.process_events(
                        _tap_keystrokes(d, string_to_keystrokes(w, "us"), trailing_space=True)
                    )
                self.assertEqual(d.text, expected)

    def test_long_trailing_extra_letter_daemon_replay_and_safety(self) -> None:
        """End-to-end daemon replay for long trailing non-adjacent extra-letter typos
        using clean synthetic sentences, while preserving TitleCase, Unix daemons,
        foreign words, and filenames."""
        for typed_sentence, expected in [
            (
                "we noticed somethinge was differentd today",
                "we noticed something was different today ",
            ),
            (
                "everythinge is workinge and probablye ready",
                "everything is working and probably ready ",
            ),
            (
                "Somethinge and journald stay in somethinge.py",
                "Somethinge and journald stay in somethinge.py ",
            ),
            (
                "differente and nationalt stay untouched",
                "differente and nationalt stay untouched ",
            ),
        ]:
            with self.subTest(sentence=typed_sentence):
                d, dm = self._make_single_layout_daemon(passthrough=True)
                for w in typed_sentence.split(" "):
                    dm.process_events(
                        _tap_keystrokes(d, string_to_keystrokes(w, "us"), trailing_space=True)
                    )
                self.assertEqual(d.text, expected)

    def test_space_before_comma_daemon_replay_undo_and_safety(self) -> None:
        """End-to-end daemon replay for misplaced space-before-comma typos
        ('we can go ,but wait' -> 'we can go, but wait') across passthrough/passive,
        bilingual US+IL and English-only modes, chained commas, Enter/!/? triggers,
        idle-pause safety, Backspace undo suppression, and code/SQL/CLI/Lisp/Hebrew safety."""
        def _make_bilingual(initial_layout: str = "us", passthrough: bool = True):
            desktop = (
                SimulatedPassthroughDesktop(initial_layout=initial_layout)
                if passthrough
                else SimulatedDesktop(initial_layout=initial_layout)
            )
            cfg = Config(
                enabled=True,
                layouts=["us", "il"],
                min_word_length=2,
                key_delay_ms=0.0,
                pre_delete_settle_ms=0.0,
                switch_settle_ms=0.0,
                switch_timeout_ms=100.0,
            )
            self.shared_detector.ignore_words = set()
            daemon = RetypeDaemon(
                config=cfg,
                layout_mgr=desktop,
                detector=self.shared_detector,
                monitor=desktop,
                vkbd=desktop,
            )
            return desktop, daemon

        # 1) Bilingual US prose (passthrough & passive) + chained commas
        for passthrough in (True, False):
            for typed_sentence, expected in [
                ("we can go ,but wait", "we can go, but wait "),
                ("hello ,world", "hello, world "),
                ("one ,two ,three", "one, two, three "),
                ("yes, we can go ,and see", "yes, we can go, and see "),
                ("it works ,though.", "it works, though. "),
                ("wait ,don't stop", "wait, don't stop "),
                # Safety: code, SQL, CLI, Lisp, CSV, numbers, punctuation, single quotes
                ("f(foo ,bar)", "f(foo ,bar) "),
                ("x = foo ,bar", "x = foo ,bar "),
                ("SELECT name ,email", "SELECT name ,email "),
                ("import time ,json", "import time ,json "),
                ("echo hello ,world", "echo hello ,world "),
                ("`(foo bar ,and)", "`(foo bar ,and) "),
                ("100 ,000", "100 ,000 "),
                ("hello ,,the", "hello ,,the "),
                ("hello ,,,", "hello ,,, "),
                ("hello ,1", "hello ,1 "),
                ("hello ,-a", "hello ,-a "),
                ("Alice ,Bob", "Alice ,Bob "),
                ("'hello ,world'", "'hello ,world' "),
                # Hebrew-on-US must never be corrupted into English comma-shift
                ("hello ,khv", "hello תליה "),
                ("hello ,usv", "hello תודה "),
            ]:
                with self.subTest(passthrough=passthrough, sentence=typed_sentence):
                    d, dm = _make_bilingual(initial_layout="us", passthrough=passthrough)
                    for w in typed_sentence.split(" "):
                        dm.process_events(
                            _tap_keystrokes(d, string_to_keystrokes(w, "us"), trailing_space=True)
                        )
                    self.assertEqual(d.text, expected)

        # 2) Hebrew layout prose ('שלום ,אבל ' -> 'שלום, אבל ')
        d_he, dm_he = _make_bilingual(initial_layout="il", passthrough=True)
        for w in ("שלום", ",אבל", "כן"):
            dm_he.process_events(
                _tap_keystrokes(d_he, string_to_keystrokes(w, "il"), trailing_space=True)
            )
        self.assertEqual(d_he.text, "שלום, אבל כן ")

        # 3) Leading comma after newline (SQL/Haskell style) must never cross the newline
        d_nl, dm_nl = _make_bilingual(initial_layout="us", passthrough=True)
        dm_nl.process_events(_tap_keystrokes(d_nl, string_to_keystrokes("hello", "us"), trailing_space=False))
        dm_nl.process_events([d_nl.physical_event(KEY_ENTER, 1), d_nl.physical_event(KEY_ENTER, 0)])
        dm_nl.process_events([d_nl.physical_event(KEY_SPACE, 1), d_nl.physical_event(KEY_SPACE, 0)])
        dm_nl.process_events(_tap_keystrokes(d_nl, string_to_keystrokes(",but", "us"), trailing_space=True))
        self.assertEqual(d_nl.text, "hello\n ,but ")

        # 4) Trigger keys ('!' and Enter) also fix cleanly
        d_tr, dm_tr = _make_bilingual(initial_layout="us", passthrough=True)
        dm_tr.process_events(_tap_keystrokes(d_tr, string_to_keystrokes("hello", "us"), trailing_space=True))
        dm_tr.process_events(_tap_keystrokes(d_tr, string_to_keystrokes(",world", "us"), trailing_space=False))
        dm_tr.process_events([
            d_tr.physical_event(KEY_LEFTSHIFT, 1),
            d_tr.physical_event(KEY_1, 1),
            d_tr.physical_event(KEY_1, 0),
            d_tr.physical_event(KEY_LEFTSHIFT, 0),
        ])
        self.assertEqual(d_tr.text, "hello, world!")

        # 5) Idle pause must NOT fire prematurely before token completion (protects ',foo_bar' & Hebrew prefixes)
        d_id, dm_id = _make_bilingual(initial_layout="us", passthrough=True)
        dm_id.process_events(_tap_keystrokes(d_id, string_to_keystrokes("hello", "us"), trailing_space=True))
        dm_id.process_events(_tap_keystrokes(d_id, string_to_keystrokes(",foo", "us"), trailing_space=False))
        self.assertFalse(dm_id._try_idle_correction(now=dm_id._last_key_time + 1.0))
        self.assertEqual(d_id.text, "hello ,foo")
        dm_id.process_events(_tap_keystrokes(d_id, string_to_keystrokes("_bar", "us"), trailing_space=True))
        self.assertEqual(d_id.text, "hello ,foo_bar ")

        # 6) Undo via Backspace suppresses re-fixing the same phrase
        d_un, dm_un = _make_bilingual(initial_layout="us", passthrough=True)
        for w in ("hello", ",world"):
            dm_un.process_events(_tap_keystrokes(d_un, string_to_keystrokes(w, "us"), trailing_space=True))
        self.assertEqual(d_un.text, "hello, world ")
        # Backspace twice triggers undo suppression; retyping 'hello ,world ' stays untouched
        for _ in range(len("hello, world ")):
            dm_un.process_events([d_un.physical_event(KEY_BACKSPACE, 1), d_un.physical_event(KEY_BACKSPACE, 0)])
        for w in ("hello", ",world"):
            dm_un.process_events(_tap_keystrokes(d_un, string_to_keystrokes(w, "us"), trailing_space=True))
        self.assertEqual(d_un.text, "hello ,world ")

        # 7) English-only mode: ',,but' stays untouched while ',to' / ',but' fix cleanly
        for typed_sentence, expected in [
            ("we can go ,to work", "we can go, to work "),
            ("hello ,,but", "hello ,,but "),
        ]:
            with self.subTest(en_only=typed_sentence):
                d_en, dm_en = self._make_single_layout_daemon(passthrough=True)
                for w in typed_sentence.split(" "):
                    dm_en.process_events(
                        _tap_keystrokes(d_en, string_to_keystrokes(w, "us"), trailing_space=True)
                    )
                self.assertEqual(d_en.text, expected)

    def test_short_sub_trigram_and_consecutive_typo_daemon_replay(self) -> None:
        """End-to-end daemon replay for 2-char adjacent-key function-word typos
        ('tp' -> 'to', 'pf' -> 'of', 'ww' -> 'we') including consecutive typos where
        the following word is itself corrected ('need tp rveeiw' -> 'need to review',
        'think seh wlil' -> 'think she will'), while protecting abbreviations and slang."""
        for typed_sentence, expected in [
            ("we need tp review this", "we need to review this "),
            ("we need tp rveeiw this", "we need to review this "),
            ("i want tp check it", "i want to check it "),
            ("he is one pf the best", "he is one of the best "),
            ("i think ww can help", "i think we can help "),
            ("I think seh wlil come", "I think she will come "),
            # Safety: slang, abbreviations, uppercase, code
            ("we need tp now", "we need tp now "),
            ("we are out of tp today", "we are out of tp today "),
            ("check the tp rate", "check the tp rate "),
            ("we need TP review", "we need TP review "),
        ]:
            with self.subTest(sentence=typed_sentence):
                d, dm = self._make_single_layout_daemon(passthrough=True)
                for w in typed_sentence.split(" "):
                    dm.process_events(
                        _tap_keystrokes(d, string_to_keystrokes(w, "us"), trailing_space=True)
                    )
                self.assertEqual(d.text, expected)

    def test_adjacent_semicolon_to_l_daemon_replay(self) -> None:
        """End-to-end daemon replay for adjacent-key ';' typed instead of 'l'
        (both leading and mid-word), while leaving comments, code, and trailing ';' untouched."""
        def _make_bilingual(initial_layout: str = "us", passthrough: bool = True):
            desktop = (
                SimulatedPassthroughDesktop(initial_layout=initial_layout)
                if passthrough
                else SimulatedDesktop(initial_layout=initial_layout)
            )
            cfg = Config(
                enabled=True,
                layouts=["us", "il"],
                min_word_length=2,
                key_delay_ms=0.0,
                pre_delete_settle_ms=0.0,
                switch_settle_ms=0.0,
                switch_timeout_ms=100.0,
            )
            self.shared_detector.ignore_words = set()
            daemon = RetypeDaemon(
                config=cfg,
                layout_mgr=desktop,
                detector=self.shared_detector,
                monitor=desktop,
                vkbd=desktop,
            )
            return desktop, daemon

        for typed_sentence, expected in [
            (";et's go", "let's go "),
            (";ook at this", "look at this "),
            ("check the ;ocal setup", "check the local setup "),
            ("p;ease check this", "please check this "),
            ("we are a;ready done", "we are already done "),
            ("we';l see soon", "we'll see soon "),
            # Safety: comments, code, trailing semicolons, real-word remainders
            (";end of file", ";end of file "),
            (";comment line", ";comment line "),
            ("run foo;bar now", "run foo;bar now "),
            ("return; next", "return; next "),
        ]:
            with self.subTest(en_only=typed_sentence):
                d, dm = self._make_single_layout_daemon(passthrough=True)
                for w in typed_sentence.split(" "):
                    dm.process_events(
                        _tap_keystrokes(d, string_to_keystrokes(w, "us"), trailing_space=True)
                    )
                self.assertEqual(d.text, expected)
            with self.subTest(bilingual=typed_sentence):
                d_bi, dm_bi = _make_bilingual(initial_layout="us", passthrough=True)
                for w in typed_sentence.split(" "):
                    dm_bi.process_events(
                        _tap_keystrokes(d_bi, string_to_keystrokes(w, "us"), trailing_space=True)
                    )
                self.assertEqual(d_bi.text, expected)

    def test_four_char_leading_adjacent_web_typo_daemon_replay(self) -> None:
        """End-to-end daemon replay for 4-char leading adjacent-key web-noise typos
        ('nbut' -> 'but', 'fthe' -> 'the', 'rthe' -> 'the') while preserving shifted-space
        precedence ('o fthe' -> 'of the', 'o rthe' -> 'or the', 'fo rthe' -> 'for the')
        and protecting 'qand'."""
        for typed_sentence, expected in [
            ("looks good, nbut try again", "looks good, but try again "),
            ("check rthe log", "check the log "),
            ("open fthe file", "open the file "),
            ("part o fthe plan", "part of the plan "),
            ("this o rthe other", "this or the other "),
            ("wait fo rthe signal", "wait for the signal "),
            ("word qand stays", "word qand stays "),
        ]:
            with self.subTest(sentence=typed_sentence):
                d, dm = self._make_single_layout_daemon(passthrough=True)
                for w in typed_sentence.split(" "):
                    dm.process_events(
                        _tap_keystrokes(d, string_to_keystrokes(w, "us"), trailing_space=True)
                    )
                self.assertEqual(d.text, expected)

    def test_trailing_single_consonant_space_merge_daemon_replay(self) -> None:
        """End-to-end daemon replay (Space trigger and idle pause) for trailing 1-char
        consonant space-merges ('documen t' -> 'document', 'contex t' -> 'context',
        'comman d' -> 'command', 'functio n' -> 'function', 'correc t' -> 'correct')
        while keeping initials, shortcuts, and real words untouched."""
        for typed_sentence, expected in [
            ("save the documen t now", "save the document now "),
            ("check the contex t first", "check the context first "),
            ("run the comman d again", "run the command again "),
            ("call the functio n here", "call the function here "),
            ("is this correc t today", "is this correct today "),
            ("Documen t ready", "Document ready "),
            # Negative safety cases
            ("ask John D today", "ask John D today "),
            ("pick Plan B now", "pick Plan B now "),
            ("use ctrl c here", "use ctrl c here "),
            ("check part s now", "check part s now "),
        ]:
            with self.subTest(sentence=typed_sentence):
                d, dm = self._make_single_layout_daemon(passthrough=True)
                for w in typed_sentence.split(" "):
                    dm.process_events(
                        _tap_keystrokes(d, string_to_keystrokes(w, "us"), trailing_space=True)
                    )
                self.assertEqual(d.text, expected)

        # Idle pause: unclosed single consonant ('documen t') must NOT fire prematurely
        # while the user may still be typing a word starting with 't'; closing punctuation
        # ('documen t.') merges cleanly on idle pause.
        d_id, dm_id = self._make_single_layout_daemon(passthrough=True)
        for w in ("save", "the", "documen"):
            dm_id.process_events(
                _tap_keystrokes(d_id, string_to_keystrokes(w, "us"), trailing_space=True)
            )
        dm_id.process_events(
            _tap_keystrokes(d_id, string_to_keystrokes("t", "us"), trailing_space=False)
        )
        self.assertFalse(dm_id._try_idle_correction(now=dm_id._last_key_time + 1.0))
        self.assertEqual(d_id.text, "save the documen t")
        dm_id.process_events(
            _tap_keystrokes(d_id, string_to_keystrokes(".", "us"), trailing_space=False)
        )
        self.assertTrue(dm_id._try_idle_correction(now=dm_id._last_key_time + 1.0))
        self.assertEqual(d_id.text, "save the document.")


if __name__ == "__main__":
    unittest.main(verbosity=2)