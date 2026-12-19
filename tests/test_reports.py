"""Tests for the rolling flight recorder, double-tap Right Ctrl capture, and local reports CLI."""

from __future__ import annotations

import io
import os
import stat
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from retype import cli
from retype.config import Config
from retype.daemon import RetypeDaemon
from retype.detector import LanguageDetector
from retype.keycodes import (
    KEY_BACKSPACE,
    KEY_C,
    KEY_DELETE,
    KEY_LEFT,
    KEY_LEFTSHIFT,
    KEY_PAUSE,
    KEY_RIGHT,
    KEY_RIGHTCTRL,
    KEY_RIGHTSHIFT,
    KEY_SPACE,
    KEY_UP,
    string_to_keystrokes,
)
from retype.reports import (
    FlightRecorder,
    annotate_report,
    append_report,
    clear_reports,
    format_report_detail,
    format_report_summary_line,
    load_reports,
)
from tests.test_daemon import SimulatedPassthroughDesktop, _tap_keystrokes


class TestIssueReporting(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.detector = LanguageDetector(min_word_length=2)

    def _make_daemon(
        self, initial_layout: str = "us", reports_file: Path | None = None
    ) -> tuple[SimulatedPassthroughDesktop, RetypeDaemon]:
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
        daemon = RetypeDaemon(
            cfg,
            layout_mgr=desktop,
            detector=self.detector,
            monitor=desktop,
            vkbd=desktop,
        )
        daemon._reports_path = reports_file
        return desktop, daemon

    def test_double_tap_right_ctrl_captures_report_with_decisions_and_scores(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            rpath = Path(tmp) / "reports.jsonl"
            desktop, daemon = self._make_daemon("us", reports_file=rpath)

            # Type an English word (KEEP) followed by mistyped Hebrew word (SWITCH)
            evs = _tap_keystrokes(desktop, string_to_keystrokes("hello", "us"), trailing_space=True)
            evs += _tap_keystrokes(desktop, string_to_keystrokes("akuo", "us"), trailing_space=True)
            daemon.process_events(evs)
            self.assertEqual(desktop.text, "hello שלום ")

            # Double-tap Right Ctrl to capture the issue locally
            for _ in range(2):
                daemon.process_events([
                    desktop.physical_event(KEY_RIGHTCTRL, 1),
                    desktop.physical_event(KEY_RIGHTCTRL, 0),
                ])

            # Daemon must still be enabled (toggle key is double_rshift, not double_rctrl)
            self.assertTrue(daemon.enabled)

            reports = load_reports(rpath)
            self.assertEqual(len(reports), 1)
            rep = reports[0]
            self.assertEqual(rep["id"], 1)
            self.assertEqual(rep["source"], "Double-tap Right Ctrl")
            self.assertEqual(rep["initial_layout"], "us")
            self.assertEqual(rep["current_layout"], "il")

            # Trailing Right Ctrl tap events must be stripped from captured timeline
            self.assertTrue(rep["events"])
            self.assertNotEqual(rep["events"][-1]["code"], KEY_RIGHTCTRL)

            # Both KEEP ('hello') and switch ('akuo' -> 'שלום') must be recorded with model scores
            kinds = [d["kind"] for d in rep["decisions"]]
            self.assertIn("keep", kinds)
            self.assertTrue(any(k in ("switch", "mid_word_switch") for k in kinds))
            keep_dec = next(d for d in rep["decisions"] if d["kind"] == "keep")
            self.assertEqual(keep_dec["from_text"], "hello")
            self.assertIn("scores", keep_dec)
            self.assertIn("us", keep_dec["scores"])
            self.assertIn("il", keep_dec["scores"])

            # Summary should show the recent multi-word phrase, not just a single word
            self.assertIn("hello שלום", rep["summary"])

            # Report file should be private (0o600) on POSIX systems
            if os.name == "posix":
                mode = stat.S_IMODE(os.stat(rpath).st_mode)
                self.assertEqual(mode, 0o600)

            # Replayability: replaying captured raw events from initial_layout reproduces the output
            desktop_replay, daemon_replay = self._make_daemon(
                rep["initial_layout"], reports_file=Path(tmp) / "replay.jsonl"
            )
            replay_evs = [
                desktop_replay.physical_event(e["code"], e["val"])
                for e in rep["events"]
            ]
            daemon_replay.process_events(replay_evs)
            self.assertEqual(desktop_replay.text, desktop.text)
            self.assertEqual(desktop_replay.layout, desktop.layout)

    def test_right_ctrl_chord_does_not_trigger_report_capture(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            rpath = Path(tmp) / "reports.jsonl"
            desktop, daemon = self._make_daemon("us", reports_file=rpath)

            # Pressing RightCtrl+C twice must NEVER count as double-tap Right Ctrl
            for _ in range(2):
                daemon.process_events([
                    desktop.physical_event(KEY_RIGHTCTRL, 1),
                    desktop.physical_event(KEY_C, 1),
                    desktop.physical_event(KEY_C, 0),
                    desktop.physical_event(KEY_RIGHTCTRL, 0),
                ])

            self.assertEqual(load_reports(rpath), [])

    def test_single_key_report_hotkey_disabled_and_collision_safety(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            rpath = Path(tmp) / "reports.jsonl"
            desktop, daemon = self._make_daemon("us", reports_file=rpath)

            # Configure single-key Pause as report hotkey
            daemon.set_report_hotkey("pause")
            daemon.process_events([
                desktop.physical_event(KEY_PAUSE, 1),
                desktop.physical_event(KEY_PAUSE, 0),
            ])
            self.assertEqual(len(load_reports(rpath)), 1)
            # Pause key must be swallowed, never forwarded to the focused app
            self.assertEqual(desktop.text, "")

            # If toggle_hotkey collides with report_hotkey, toggle wins and no extra report is saved
            daemon.set_toggle_hotkey("pause")
            daemon.process_events([
                desktop.physical_event(KEY_PAUSE, 1),
                desktop.physical_event(KEY_PAUSE, 0),
            ])
            self.assertFalse(daemon.enabled)
            self.assertEqual(len(load_reports(rpath)), 1)

            # Disabled report hotkey ('none') captures nothing
            daemon.set_toggle_hotkey("double_rshift")
            daemon.set_report_hotkey("none")
            for _ in range(2):
                daemon.process_events([
                    desktop.physical_event(KEY_RIGHTCTRL, 1),
                    desktop.physical_event(KEY_RIGHTCTRL, 0),
                ])
            self.assertEqual(len(load_reports(rpath)), 1)

    def test_flight_recorder_window_and_storage_helpers(self) -> None:
        rec = FlightRecorder(window_s=10.0)
        rec.record_event(KEY_C, 1, "us", False, [], timestamp=100.0)
        rec.record_event(KEY_SPACE, 1, "us", False, [], timestamp=115.0)
        snap = rec.build_snapshot(
            source="test",
            note="",
            current_layout="us",
            state={"word_buf_keys": [], "word_buf_rendered": {}},
            now=120.0,
        )
        # Event at t=100.0 is outside the 10s window (cutoff=110.0)
        self.assertEqual(len(snap["events"]), 1)
        self.assertEqual(snap["events"][0]["code"], KEY_SPACE)
        self.assertEqual(snap["events"][0]["dt_ms"], 0)

        with tempfile.TemporaryDirectory() as tmp:
            rpath = Path(tmp) / "reports.jsonl"
            r1 = append_report(snap, path=rpath)
            r2 = append_report(snap, path=rpath)
            self.assertEqual(r1["id"], 1)
            self.assertEqual(r2["id"], 2)

            updated = annotate_report("missed switch here", path=rpath)
            self.assertIsNotNone(updated)
            assert updated is not None
            self.assertEqual(updated["id"], 2)
            self.assertEqual(updated["note"], "missed switch here")

            updated1 = annotate_report("first note", report_id=1, path=rpath)
            assert updated1 is not None
            self.assertEqual(updated1["note"], "first note")

            loaded = load_reports(rpath)
            self.assertEqual(loaded[0]["note"], "first note")
            self.assertEqual(loaded[1]["note"], "missed switch here")

            # Formatters run cleanly without error
            self.assertIn("#2", format_report_summary_line(loaded[1]))
            self.assertIn("missed switch here", format_report_detail(loaded[1]))

            # Partial clear (--up-to) preserves newer reports
            removed_partial = clear_reports(path=rpath, up_to_id=1)
            self.assertEqual(removed_partial, 1)
            remaining = load_reports(rpath)
            self.assertEqual([r["id"] for r in remaining], [2])

            removed = clear_reports(path=rpath)
            self.assertEqual(removed, 1)
            self.assertEqual(load_reports(rpath), [])

    def test_cli_reports_list_show_note_clear(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            rpath = Path(tmp) / "reports.jsonl"
            for summary in ("[us] kept 'foo'", "[us] kept 'bar'"):
                append_report(
                    {
                        "captured_at": "2026-12-03T12:00:00",
                        "source": "Double-tap Right Ctrl",
                        "note": "",
                        "summary": summary,
                        "initial_layout": "us",
                        "current_layout": "us",
                        "window_s": 20.0,
                        "state": {},
                        "decisions": [],
                        "events": [],
                    },
                    path=rpath,
                )

            with patch("retype.cli.reports_path", return_value=rpath), patch(
                "retype.reports.reports_path", return_value=rpath
            ):
                buf = io.StringIO()
                with redirect_stdout(buf):
                    rc = cli.main(["reports"])
                self.assertEqual(rc, 0)
                self.assertIn("#1", buf.getvalue())
                self.assertIn("kept 'foo'", buf.getvalue())

                buf = io.StringIO()
                with redirect_stdout(buf):
                    rc = cli.main(["reports", "note", "should", "have", "switched", "--id", "1"])
                self.assertEqual(rc, 0)
                self.assertIn("should have switched", buf.getvalue())

                buf = io.StringIO()
                with redirect_stdout(buf):
                    rc = cli.main(["reports", "show", "1"])
                self.assertEqual(rc, 0)
                self.assertIn("Report #1", buf.getvalue())
                self.assertIn("should have switched", buf.getvalue())

                buf = io.StringIO()
                with redirect_stdout(buf):
                    rc = cli.main(["reports", "clear", "--up-to", "1"])
                self.assertEqual(rc, 0)
                self.assertIn("Cleared 1 report(s) up to #1 (1 remaining).", buf.getvalue())
                self.assertEqual([r["id"] for r in load_reports(rpath)], [2])

                buf = io.StringIO()
                with redirect_stdout(buf):
                    rc = cli.main(["reports", "clear"])
                self.assertEqual(rc, 0)
                self.assertIn("Cleared 1", buf.getvalue())
                self.assertEqual(load_reports(rpath), [])

    def test_report_captures_timing_cps_device_and_ml_trace(self) -> None:
        import dataclasses

        with tempfile.TemporaryDirectory() as tmp:
            rpath = Path(tmp) / "reports.jsonl"
            desktop, daemon = self._make_daemon("us", reports_file=rpath)

            # Type "personal neded" with controlled timestamps and an overlap in "neded"
            t0 = 100.0
            evs = []
            for ch in "personal":
                ks = string_to_keystrokes(ch, "us")[0]
                evs.append(dataclasses.replace(desktop.physical_event(ks.code, 1), timestamp=t0, device_name="Keychron K2"))
                evs.append(dataclasses.replace(desktop.physical_event(ks.code, 0), timestamp=t0 + 0.05, device_name="Keychron K2"))
                t0 += 0.10
            evs.append(dataclasses.replace(desktop.physical_event(KEY_SPACE, 1), timestamp=t0, device_name="Keychron K2"))
            evs.append(dataclasses.replace(desktop.physical_event(KEY_SPACE, 0), timestamp=t0 + 0.04, device_name="Keychron K2"))
            t0 += 0.12
            # Type "neded" with 15ms overlap between 'n' and 'e'
            k_n, k_e, k_d = [string_to_keystrokes(c, "us")[0].code for c in "ned"]
            evs.extend([
                dataclasses.replace(desktop.physical_event(k_n, 1), timestamp=t0, device_name="Keychron K2"),
                dataclasses.replace(desktop.physical_event(k_e, 1), timestamp=t0 + 0.015, device_name="Keychron K2"),
                dataclasses.replace(desktop.physical_event(k_n, 0), timestamp=t0 + 0.060, device_name="Keychron K2"),
                dataclasses.replace(desktop.physical_event(k_e, 0), timestamp=t0 + 0.075, device_name="Keychron K2"),
                dataclasses.replace(desktop.physical_event(k_d, 1), timestamp=t0 + 0.110, device_name="Keychron K2"),
                dataclasses.replace(desktop.physical_event(k_d, 0), timestamp=t0 + 0.155, device_name="Keychron K2"),
                dataclasses.replace(desktop.physical_event(k_e, 1), timestamp=t0 + 0.200, device_name="Keychron K2"),
                dataclasses.replace(desktop.physical_event(k_e, 0), timestamp=t0 + 0.250, device_name="Keychron K2"),
                dataclasses.replace(desktop.physical_event(k_d, 1), timestamp=t0 + 0.300, device_name="Keychron K2"),
                dataclasses.replace(desktop.physical_event(k_d, 0), timestamp=t0 + 0.350, device_name="Keychron K2"),
                dataclasses.replace(desktop.physical_event(KEY_SPACE, 1), timestamp=t0 + 0.400, device_name="Keychron K2"),
                dataclasses.replace(desktop.physical_event(KEY_SPACE, 0), timestamp=t0 + 0.440, device_name="Keychron K2"),
            ])
            # Also leave an active buffer word ("scrol") unsubmitted before capturing
            t_buf = t0 + 0.55
            for ch in "scrol":
                ks = string_to_keystrokes(ch, "us")[0]
                evs.append(dataclasses.replace(desktop.physical_event(ks.code, 1), timestamp=t_buf, device_name="Keychron K2"))
                evs.append(dataclasses.replace(desktop.physical_event(ks.code, 0), timestamp=t_buf + 0.04, device_name="Keychron K2"))
                t_buf += 0.08
            daemon.process_events(evs)

            # Capture via double-tap Right Ctrl
            for _ in range(2):
                daemon.process_events([
                    desktop.physical_event(KEY_RIGHTCTRL, 1),
                    desktop.physical_event(KEY_RIGHTCTRL, 0),
                ])

            reports = load_reports(rpath)
            self.assertEqual(len(reports), 1)
            rep = reports[0]
            self.assertIn("capture_dt_ms", rep)
            self.assertIsNotNone(rep["idle_since_last_event_ms"])
            self.assertTrue(any(e.get("device") == "Keychron K2" for e in rep["events"]))

            # Check timing & ml_trace on kept OOV word "neded"
            neded_dec = next(d for d in rep["decisions"] if d["from_text"] == "neded")
            self.assertIn("timing", neded_dec)
            t_info = neded_dec["timing"]
            self.assertEqual(t_info["n_keys"], 5)
            self.assertGreater(t_info["cps"], 5.0)
            self.assertEqual(t_info["iki_ms"][0], 15)
            self.assertEqual(t_info["overlaps"], [[0, 1, 15]])
            self.assertEqual(t_info["mash_pairs"], [[0, 1]])

            self.assertIn("ml_trace", neded_dec)
            tr = neded_dec["ml_trace"]
            self.assertEqual(tr["core"], "neded")
            self.assertIn("mlp", tr)
            self.assertIn("ctx", tr)
            self.assertEqual(tr["ctx"]["prev"], ["personal"])

            # Active in-progress buffer must also have timing + ml_trace
            st = rep["state"]
            self.assertIn("word_buf_timing", st)
            self.assertEqual(st["word_buf_timing"]["n_keys"], 5)
            self.assertIn("word_buf_ml_trace", st)
            self.assertEqual(st["word_buf_ml_trace"]["core"], "scrol")

    def test_report_hotkey_disabled_when_retype_is_off(self) -> None:
        from retype.keycodes import KEY_SCROLLLOCK

        with tempfile.TemporaryDirectory() as tmp:
            rpath = Path(tmp) / "reports.jsonl"
            desktop, daemon = self._make_daemon("us", reports_file=rpath)

            # Pause retype: double-tap Right Ctrl must NOT capture any report
            daemon.set_enabled(False, source="test")
            daemon.process_events(_tap_keystrokes(desktop, string_to_keystrokes("minsitries", "us"), trailing_space=True))
            for _ in range(2):
                daemon.process_events([
                    desktop.physical_event(KEY_RIGHTCTRL, 1),
                    desktop.physical_event(KEY_RIGHTCTRL, 0),
                ])
            self.assertEqual(load_reports(rpath), [])

            # Single-key report hotkey (Scroll Lock) must also be ignored when paused
            daemon.set_report_hotkey("scrolllock")
            daemon.process_events([
                desktop.physical_event(KEY_SCROLLLOCK, 1),
                desktop.physical_event(KEY_SCROLLLOCK, 0),
            ])
            self.assertEqual(load_reports(rpath), [])

            # Re-enabling starts with clean double-tap state (a single tap while off must not carry over)
            daemon.set_report_hotkey("double_rctrl")
            daemon.process_events([
                desktop.physical_event(KEY_RIGHTCTRL, 1),
                desktop.physical_event(KEY_RIGHTCTRL, 0),
            ])
            daemon.set_enabled(True, source="test")
            daemon.process_events([
                desktop.physical_event(KEY_RIGHTCTRL, 1),
                desktop.physical_event(KEY_RIGHTCTRL, 0),
            ])
            self.assertEqual(load_reports(rpath), [])

            # Double-tap while active captures normally
            daemon.process_events([
                desktop.physical_event(KEY_RIGHTCTRL, 1),
                desktop.physical_event(KEY_RIGHTCTRL, 0),
            ])
            self.assertEqual(len(load_reports(rpath)), 1)

    def test_auto_report_on_arrow_key_edit_opt_in_and_pii_safety(self) -> None:
        import dataclasses

        self.assertFalse(Config().auto_report_on_edit)

        def _ev(desktop, code: int, val: int, ts: float):
            return dataclasses.replace(desktop.physical_event(code, val), timestamp=ts)

        def _tap(desktop, code: int, ts: float) -> tuple[list, float]:
            return [_ev(desktop, code, 1, ts), _ev(desktop, code, 0, ts + 0.03)], ts + 0.06

        def _type_str(desktop, text: str, ts: float) -> tuple[list, float]:
            evs = []
            for ch in text:
                if ch == " ":
                    e, ts = _tap(desktop, KEY_SPACE, ts)
                    evs.extend(e)
                    continue
                ks = string_to_keystrokes(ch, "us")[0]
                if ks.shift:
                    evs.append(_ev(desktop, KEY_LEFTSHIFT, 1, ts))
                    ts += 0.01
                e, ts = _tap(desktop, ks.code, ts)
                evs.extend(e)
                if ks.shift:
                    evs.append(_ev(desktop, KEY_LEFTSHIFT, 0, ts))
                    ts += 0.01
            return evs, ts

        with tempfile.TemporaryDirectory() as tmp:
            rpath = Path(tmp) / "reports.jsonl"
            uploads = []
            desktop, daemon = self._make_daemon("us", reports_file=rpath)
            daemon._report_uploader = lambda payload, endpoint: uploads.append((payload, endpoint))
            daemon.set_report_hotkey("none")
            daemon.set_auto_report_on_edit(True)
            notifications = []
            daemon._notify = lambda msg, **kw: notifications.append(msg)

            # 1) Plain Backspace without arrow key must NOT trigger
            ts = 100.0
            evs, ts = _type_str(desktop, "hello", ts)
            e, ts = _tap(desktop, KEY_BACKSPACE, ts)
            evs.extend(e)
            e, ts = _type_str(desktop, "o ", ts)
            evs.extend(e)
            daemon.process_events(evs)
            self.assertEqual(load_reports(rpath), [])

            # 2) UP arrow + Backspace + typing must NOT trigger (conservative)
            ts += 1.0
            evs, ts = _type_str(desktop, "hello", ts)
            e, ts = _tap(desktop, KEY_UP, ts)
            evs.extend(e)
            e, ts = _tap(desktop, KEY_BACKSPACE, ts)
            evs.extend(e)
            e, ts = _type_str(desktop, "a ", ts)
            evs.extend(e)
            daemon.process_events(evs)
            self.assertEqual(load_reports(rpath), [])

            # 3) LEFT arrow + Backspace WITHOUT typing a replacement must NOT trigger
            ts += 1.0
            evs, ts = _type_str(desktop, "hello", ts)
            e, ts = _tap(desktop, KEY_LEFT, ts)
            evs.extend(e)
            e, ts = _tap(desktop, KEY_BACKSPACE, ts)
            evs.extend(e)
            e, ts = _tap(desktop, KEY_SPACE, ts)
            evs.extend(e)
            daemon.process_events(evs)
            self.assertEqual(load_reports(rpath), [])

            # 4) report_hotkey='none' disables double-tap Right Ctrl
            for _ in range(2):
                e, ts = _tap(desktop, KEY_RIGHTCTRL, ts)
                daemon.process_events(e)
            self.assertEqual(load_reports(rpath), [])

            # 5) LEFT arrow + Backspace + replacement char + Space captures report + notifies
            ts += 1.0
            evs, ts = _type_str(desktop, "the quick", ts)
            e, ts = _tap(desktop, KEY_LEFT, ts)
            evs.extend(e)
            e, ts = _tap(desktop, KEY_BACKSPACE, ts)
            evs.extend(e)
            e, ts = _type_str(desktop, "k ", ts)
            evs.extend(e)
            daemon.process_events(evs)
            saved = load_reports(rpath)
            self.assertEqual(len(saved), 1)
            self.assertEqual(saved[0]["source"], "Auto (arrow-key edit)")
            self.assertEqual(len(uploads), 1)
            self.assertEqual(len(notifications), 1)
            self.assertIn("Saved issue #1 (auto)", notifications[0])

            # 6) Cooldown blocks a second auto-report within 15s
            ts += 2.0
            evs, ts = _type_str(desktop, "again", ts)
            e, ts = _tap(desktop, KEY_LEFT, ts)
            evs.extend(e)
            e, ts = _tap(desktop, KEY_DELETE, ts)
            evs.extend(e)
            e, ts = _type_str(desktop, "n ", ts)
            evs.extend(e)
            daemon.process_events(evs)
            self.assertEqual(len(load_reports(rpath)), 1)

            # 7) After cooldown, RIGHT arrow + DELETE + replacement + Space triggers,
            #    and PII in the sentence blocks upload locally.
            ts += 20.0
            daemon._flight_recorder = FlightRecorder()
            evs, ts = _type_str(desktop, "mail user@example.com now", ts)
            e, ts = _tap(desktop, KEY_RIGHT, ts)
            evs.extend(e)
            e, ts = _tap(desktop, KEY_DELETE, ts)
            evs.extend(e)
            e, ts = _type_str(desktop, "w ", ts)
            evs.extend(e)
            daemon.process_events(evs)
            saved = load_reports(rpath)
            self.assertEqual(len(saved), 2)
            self.assertEqual(len(uploads), 1)  # blocked by local PII check!
            self.assertIn("private info detected", notifications[-1])

            # 8) Independent toast settings for manual vs auto reports
            n_before = len(notifications)
            daemon.set_report_toast(False)
            daemon.capture_issue_report(source="Double-tap Right Ctrl")
            self.assertEqual(len(notifications), n_before)
            daemon.set_report_toast(True)
            daemon.capture_issue_report(source="Double-tap Right Ctrl")
            self.assertEqual(len(notifications), n_before + 1)
            self.assertNotIn("(auto)", notifications[-1])

            daemon.set_auto_report_toast(False)
            daemon.capture_issue_report(source="Auto (arrow-key edit)")
            self.assertEqual(len(notifications), n_before + 1)
            daemon.set_auto_report_toast(True)
            daemon.capture_issue_report(source="Auto (arrow-key edit)")
            self.assertEqual(len(notifications), n_before + 2)
            self.assertIn("(auto)", notifications[-1])


class TestTrayReportDialog(unittest.TestCase):
    def test_apply_report_settings_choice_preserves_custom_hotkey(self):
        from retype.report_dialog import apply_report_settings_choice
        from retype.tray import TrayController

        calls = []
        ctrl = TrayController(
            get_state=lambda: {},
            set_enabled=lambda _v: None,
            set_minor_typo_correction=lambda _v: None,
            set_toggle_hotkey=lambda _v: None,
            request_quit=lambda: None,
            set_report_hotkey=lambda hk: calls.append(("hk", hk)),
            set_auto_report_on_edit=lambda v: calls.append(("auto", v)),
        )

        # Custom hotkey is preserved when manual remains enabled
        apply_report_settings_choice(
            ctrl,
            {"report_hotkey": "double_lctrl", "auto_report_on_edit": False},
            manual_enabled=True,
            auto_enabled=True,
        )
        self.assertEqual(calls, [("auto", True)])

        calls.clear()
        # Disabling manual sets report_hotkey to "none"
        apply_report_settings_choice(
            ctrl,
            {"report_hotkey": "double_lctrl", "auto_report_on_edit": True},
            manual_enabled=False,
            auto_enabled=True,
        )
        self.assertEqual(calls, [("hk", "none"), ("auto", True)])

        calls.clear()
        # Re-enabling manual from "none" restores "double_rctrl"
        apply_report_settings_choice(
            ctrl,
            {"report_hotkey": "none", "auto_report_on_edit": True},
            manual_enabled=True,
            auto_enabled=False,
        )
        self.assertEqual(calls, [("hk", "double_rctrl"), ("auto", False)])

    def test_linux_tray_menu_includes_issue_reporting_only_when_wired(self):
        try:
            from gi.repository import GLib
        except Exception:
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

            class _FakeGLib:
                Variant = _FakeVariant

            GLib = _FakeGLib

        from retype.tray import (
            _ID_REPORT_SETTINGS,
            _ID_ROOT,
            LinuxStatusNotifierTray,
            TrayController,
        )

        def _make_tray(with_report: bool) -> LinuxStatusNotifierTray:
            ctrl = TrayController(
                get_state=lambda: {
                    "enabled": True,
                    "minor_typo_correction": True,
                    "toggle_hotkey": "double_rshift",
                    "report_hotkey": "double_rctrl",
                    "auto_report_on_edit": False,
                    "layout": "us",
                    "autostart_supported": False,
                    "autostart_enabled": False,
                },
                set_enabled=lambda _v: None,
                set_minor_typo_correction=lambda _v: None,
                set_toggle_hotkey=lambda _v: None,
                request_quit=lambda: None,
                set_report_hotkey=(lambda _hk: None) if with_report else None,
                set_auto_report_on_edit=(lambda _v: None) if with_report else None,
            )
            tray = LinuxStatusNotifierTray(ctrl)
            tray._GLib = GLib
            return tray

        tray_with = _make_tray(True)
        items = tray_with._menu_items_dict()
        self.assertIn(_ID_REPORT_SETTINGS, items)
        self.assertEqual(items[_ID_REPORT_SETTINGS]["label"].unpack(), "Issue Reporting…")
        _, _, children = tray_with._build_layout_variant(_ID_ROOT, 1, items)
        child_ids = [c.unpack()[0] for c in children]
        self.assertIn(_ID_REPORT_SETTINGS, child_ids)

        tray_without = _make_tray(False)
        items_without = tray_without._menu_items_dict()
        _, _, children_without = tray_without._build_layout_variant(_ID_ROOT, 1, items_without)
        child_ids_without = [c.unpack()[0] for c in children_without]
        self.assertNotIn(_ID_REPORT_SETTINGS, child_ids_without)


if __name__ == "__main__":
    unittest.main()
