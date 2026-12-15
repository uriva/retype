"""Cross-platform native taskbar / system tray icon for retype (zero extra dependencies).

- Linux (GNOME / KDE / XFCE / Waybar): Native StatusNotifierItem + DBusMenu via Gio.DBus.
- macOS: Native AppKit NSStatusBar + NSMenu via ctypes Objective-C runtime (pumped on main thread).
- Windows: Native Win32 Shell_NotifyIconW + CreatePopupMenu via ctypes on a background thread.
"""

from __future__ import annotations

import logging
import math
import os
import struct
import sys
import threading
from typing import Any, Callable, Dict, List, Optional, Tuple

from .config import TOGGLE_HOTKEY_OPTIONS, toggle_hotkey_label

log = logging.getLogger("retype.tray")

_LINUX_ICON_SIZES = (16, 24, 32, 48)
_MAC_TRAY_INSTANCES: Dict[int, "MacMenuBarTray"] = {}
_MAC_TRAY_ACTION_IMP: Any = None


def _dist_seg(px: float, py: float, x1: float, y1: float, x2: float, y2: float) -> float:
    dx = x2 - x1
    dy = y2 - y1
    l2 = dx * dx + dy * dy
    if l2 == 0.0:
        return math.hypot(px - x1, py - y1)
    t = ((px - x1) * dx + (py - y1) * dy) / l2
    if t < 0.0:
        t = 0.0
    elif t > 1.0:
        t = 1.0
    return math.hypot(px - (x1 + t * dx), py - (y1 + t * dy))


def _sdf_coverage(dist: float, aa: float) -> float:
    v = 0.5 - dist / aa
    if v <= 0.0:
        return 0.0
    if v >= 1.0:
        return 1.0
    return v


def _blend_gray_over(
    dst: Tuple[float, float], src_luma: float, src_alpha: float
) -> Tuple[float, float]:
    """Alpha-composite a monochrome (luma in 0..255, alpha in 0..1) sample over dst."""
    dl, da = dst
    out_a = src_alpha + da * (1.0 - src_alpha)
    if out_a <= 1e-6:
        return (0.0, 0.0)
    out_l = (src_luma * src_alpha + dl * da * (1.0 - src_alpha)) / out_a
    return (out_l, out_a)


def _render_icon_rgba(active: bool, size: int = 24) -> bytearray:
    """Render a crisp, minimal white/black swap-arrows ('⇄') RGBA icon in pure Python.

    Active: clean white opposite swap arrows with a subtle black keyline so it reads
            natively on dark toolbars and stays legible on light panels.
    Paused: dimmed swap arrows with a crisp diagonal slash ('\\')."""
    buf = bytearray(size * size * 4)
    px = 1.0 / size
    aa = 1.15 * px

    # Opposite horizontal swap arrows matching the retype mark (⇄),
    # with clear vertical separation so small 16px icons stay crisp.
    arrow_segs = (
        # Top arrow pointing right
        (0.18, 0.31, 0.80, 0.31),
        (0.64, 0.165, 0.80, 0.31),
        (0.64, 0.455, 0.80, 0.31),
        # Bottom arrow pointing left
        (0.82, 0.69, 0.20, 0.69),
        (0.36, 0.545, 0.20, 0.69),
        (0.36, 0.835, 0.20, 0.69),
    )

    stroke_r = max(0.052, 0.78 * px)
    outline_w = max(0.038, 0.85 * px)
    slash_r = max(0.044, 0.68 * px)
    slash_gap = max(0.052, 1.0 * px)

    for y in range(size):
        uy = (y + 0.5) * px
        row_off = y * size * 4
        for x in range(size):
            ux = (x + 0.5) * px
            d_raw = min(_dist_seg(ux, uy, x1, y1, x2, y2) for x1, y1, x2, y2 in arrow_segs)
            d_fg = d_raw - stroke_r
            d_bg = d_fg - outline_w

            sample = (0.0, 0.0)
            if active:
                a_out = _sdf_coverage(d_bg, aa) * 0.85
                if a_out > 0.0:
                    sample = _blend_gray_over(sample, 0.0, a_out)
                a_fg = _sdf_coverage(d_fg, aa)
                if a_fg > 0.0:
                    sample = _blend_gray_over(sample, 255.0, a_fg)
            else:
                d_slash = _dist_seg(ux, uy, 0.17, 0.17, 0.83, 0.83) - slash_r
                cut_mask = 1.0 - _sdf_coverage(d_slash - slash_gap, aa)

                a_out = _sdf_coverage(d_bg, aa) * 0.55 * cut_mask
                if a_out > 0.0:
                    sample = _blend_gray_over(sample, 0.0, a_out)
                a_fg = _sdf_coverage(d_fg, aa) * 0.55 * cut_mask
                if a_fg > 0.0:
                    sample = _blend_gray_over(sample, 255.0, a_fg)

                a_so = _sdf_coverage(d_slash - outline_w, aa) * 0.85
                if a_so > 0.0:
                    sample = _blend_gray_over(sample, 0.0, a_so)
                a_sf = _sdf_coverage(d_slash, aa) * 0.95
                if a_sf > 0.0:
                    sample = _blend_gray_over(sample, 255.0, a_sf)

            luma = min(255, int(round(sample[0])))
            alpha = min(255, int(round(sample[1] * 255.0)))
            off = row_off + x * 4
            buf[off] = luma
            buf[off + 1] = luma
            buf[off + 2] = luma
            buf[off + 3] = alpha

    return buf


def _rgba_to_argb_network(rgba: bytearray) -> bytes:
    """Convert RGBA byte buffer to big-endian ARGB32 (StatusNotifierItem IconPixmap format)."""
    out = bytearray(len(rgba))
    for i in range(0, len(rgba), 4):
        out[i] = rgba[i + 3]      # A
        out[i + 1] = rgba[i]      # R
        out[i + 2] = rgba[i + 1]  # G
        out[i + 3] = rgba[i + 2]  # B
    return bytes(out)


class TrayController:
    """Callbacks passed from RetypeDaemon to the platform tray icon."""

    def __init__(
        self,
        get_state: Callable[[], dict],
        set_enabled: Callable[[bool], None],
        set_minor_typo_correction: Callable[[bool], None],
        set_toggle_hotkey: Callable[[str], None],
        request_quit: Callable[[], None],
        set_autostart: Optional[Callable[[bool], Any]] = None,
        open_accessibility_settings: Optional[Callable[[], None]] = None,
    ) -> None:
        self.get_state = get_state
        self.set_enabled = set_enabled
        self.set_minor_typo_correction = set_minor_typo_correction
        self.set_toggle_hotkey = set_toggle_hotkey
        self.request_quit = request_quit
        self.set_autostart = set_autostart
        self.open_accessibility_settings = open_accessibility_settings


class BaseTray:
    def start(self) -> bool:
        return False

    def refresh(self) -> None:
        pass

    def show_notification(self, title: str, message: str) -> bool:
        return False

    def pump(self) -> None:
        pass

    def stop(self) -> None:
        pass


# ==============================================================================
# Linux: Native StatusNotifierItem + DBusMenu via Gio.DBus (zero extra packages)
# ==============================================================================
_SNI_XML = """
<node>
  <interface name="org.kde.StatusNotifierItem">
    <property name="Category" type="s" access="read"/>
    <property name="Id" type="s" access="read"/>
    <property name="Title" type="s" access="read"/>
    <property name="Status" type="s" access="read"/>
    <property name="WindowId" type="i" access="read"/>
    <property name="IconName" type="s" access="read"/>
    <property name="IconPixmap" type="a(iiay)" access="read"/>
    <property name="AttentionIconName" type="s" access="read"/>
    <property name="OverlayIconName" type="s" access="read"/>
    <property name="Menu" type="o" access="read"/>
    <property name="ItemIsMenu" type="b" access="read"/>
    <property name="ToolTip" type="(sa(iiay)ss)" access="read"/>
    <method name="Activate">
      <arg name="x" type="i" direction="in"/>
      <arg name="y" type="i" direction="in"/>
    </method>
    <method name="SecondaryActivate">
      <arg name="x" type="i" direction="in"/>
      <arg name="y" type="i" direction="in"/>
    </method>
    <method name="ContextMenu">
      <arg name="x" type="i" direction="in"/>
      <arg name="y" type="i" direction="in"/>
    </method>
    <signal name="NewIcon"/>
    <signal name="NewToolTip"/>
    <signal name="NewStatus">
      <arg name="status" type="s"/>
    </signal>
  </interface>
</node>
"""

_DBUSMENU_XML = """
<node>
  <interface name="com.canonical.dbusmenu">
    <property name="Version" type="u" access="read"/>
    <property name="Status" type="s" access="read"/>
    <property name="TextDirection" type="s" access="read"/>
    <method name="GetLayout">
      <arg name="parentId" type="i" direction="in"/>
      <arg name="recursionDepth" type="i" direction="in"/>
      <arg name="propertyNames" type="as" direction="in"/>
      <arg name="revision" type="u" direction="out"/>
      <arg name="layout" type="(ia{sv}av)" direction="out"/>
    </method>
    <method name="GetGroupProperties">
      <arg name="ids" type="ai" direction="in"/>
      <arg name="propertyNames" type="as" direction="in"/>
      <arg name="properties" type="a(ia{sv})" direction="out"/>
    </method>
    <method name="GetProperty">
      <arg name="id" type="i" direction="in"/>
      <arg name="name" type="s" direction="in"/>
      <arg name="value" type="v" direction="out"/>
    </method>
    <method name="Event">
      <arg name="id" type="i" direction="in"/>
      <arg name="eventId" type="s" direction="in"/>
      <arg name="data" type="v" direction="in"/>
      <arg name="timestamp" type="u" direction="in"/>
    </method>
    <method name="EventGroup">
      <arg name="events" type="a(isvu)" direction="in"/>
      <arg name="idErrors" type="ai" direction="out"/>
    </method>
    <method name="AboutToShow">
      <arg name="id" type="i" direction="in"/>
      <arg name="needUpdate" type="b" direction="out"/>
    </method>
    <method name="AboutToShowGroup">
      <arg name="ids" type="ai" direction="in"/>
      <arg name="updatesNeeded" type="ai" direction="out"/>
      <arg name="idErrors" type="ai" direction="out"/>
    </method>
    <signal name="LayoutUpdated">
      <arg name="revision" type="u"/>
      <arg name="parent" type="i"/>
    </signal>
    <signal name="ItemsPropertiesUpdated">
      <arg name="updatedProps" type="a(ia{sv})"/>
      <arg name="removedProps" type="a(ias)"/>
    </signal>
  </interface>
</node>
"""

# Menu item IDs shared across platforms
_ID_ROOT = 0
_ID_STATUS = 1
_ID_TOGGLE_ENABLED = 2
_ID_SEP1 = 3
_ID_TYPOS = 4
_ID_HOTKEY_MENU = 5
_ID_SEP2 = 6
_ID_QUIT = 7
_ID_AUTOSTART = 8
_ID_OPEN_ACCESSIBILITY = 9
_ID_HOTKEY_BASE = 100  # 100 + index in TOGGLE_HOTKEY_OPTIONS


class LinuxStatusNotifierTray(BaseTray):
    """Zero-dependency Linux system tray via org.kde.StatusNotifierItem + com.canonical.dbusmenu."""

    def __init__(self, ctrl: TrayController) -> None:
        self._ctrl = ctrl
        self._loop = None
        self._thread: Optional[threading.Thread] = None
        self._conn = None
        self._bus_name = f"org.kde.StatusNotifierItem-{os.getpid()}-1"
        self._own_id = 0
        self._watch_id = 0
        self._sni_reg_id = 0
        self._menu_reg_id = 0
        self._revision = 1
        self._icons_active = [
            (sz, sz, _rgba_to_argb_network(_render_icon_rgba(True, sz)))
            for sz in _LINUX_ICON_SIZES
        ]
        self._icons_paused = [
            (sz, sz, _rgba_to_argb_network(_render_icon_rgba(False, sz)))
            for sz in _LINUX_ICON_SIZES
        ]
        self._GLib = None
        self._Gio = None

    def start(self) -> bool:
        if not os.environ.get("DBUS_SESSION_BUS_ADDRESS"):
            return False
        try:
            from gi.repository import Gio, GLib  # type: ignore

            self._GLib = GLib
            self._Gio = Gio
        except Exception as exc:
            log.debug("Linux tray unavailable (PyGObject Gio missing): %s", exc)
            return False

        ready = threading.Event()
        ok_box = [False]

        def _worker() -> None:
            try:
                Gio = self._Gio
                GLib = self._GLib
                conn = Gio.bus_get_sync(Gio.BusType.SESSION, None)
                self._conn = conn

                sni_info = Gio.DBusNodeInfo.new_for_xml(_SNI_XML)
                menu_info = Gio.DBusNodeInfo.new_for_xml(_DBUSMENU_XML)

                self._sni_reg_id = conn.register_object(
                    "/StatusNotifierItem",
                    sni_info.interfaces[0],
                    self._on_sni_call,
                    self._on_sni_get_prop,
                    None,
                )
                self._menu_reg_id = conn.register_object(
                    "/MenuBar",
                    menu_info.interfaces[0],
                    self._on_menu_call,
                    self._on_menu_get_prop,
                    None,
                )
                self._own_id = Gio.bus_own_name_on_connection(
                    conn,
                    self._bus_name,
                    Gio.BusNameOwnerFlags.NONE,
                    lambda *_a: self._register_with_watcher(),
                    None,
                )
                self._watch_id = Gio.bus_watch_name_on_connection(
                    conn,
                    "org.kde.StatusNotifierWatcher",
                    Gio.BusNameWatcherFlags.NONE,
                    lambda *_a: self._register_with_watcher(),
                    None,
                )
                self._loop = GLib.MainLoop()
                ok_box[0] = True
                ready.set()
                self._loop.run()
            except Exception as exc:
                log.debug("Linux tray init failed: %s", exc)
                ready.set()

        self._thread = threading.Thread(target=_worker, name="retype-tray", daemon=True)
        self._thread.start()
        ready.wait(timeout=2.0)
        return ok_box[0]

    def _register_with_watcher(self) -> None:
        if self._conn is None or self._Gio is None or self._GLib is None:
            return
        try:
            self._conn.call(
                "org.kde.StatusNotifierWatcher",
                "/StatusNotifierWatcher",
                "org.kde.StatusNotifierWatcher",
                "RegisterStatusNotifierItem",
                self._GLib.Variant("(s)", (self._bus_name,)),
                None,
                self._Gio.DBusCallFlags.NONE,
                1500,
                None,
                None,
            )
        except Exception:
            pass

    def _menu_items_dict(self) -> Dict[int, Dict[str, Any]]:
        GLib = self._GLib
        st = self._ctrl.get_state()
        enabled = bool(st.get("enabled", True))
        typos = bool(st.get("minor_typo_correction", True))
        hotkey = str(st.get("toggle_hotkey", "double_rshift"))
        layout = str(st.get("layout") or "?")

        status_label = f"retype — {'Active' if enabled else 'Paused'} ({layout})"
        toggle_label = "Pause retype" if enabled else "Resume retype"

        items: Dict[int, Dict[str, Any]] = {
            _ID_ROOT: {"children-display": GLib.Variant("s", "submenu")},
            _ID_STATUS: {
                "label": GLib.Variant("s", status_label),
                "enabled": GLib.Variant("b", False),
            },
            _ID_TOGGLE_ENABLED: {
                "label": GLib.Variant("s", toggle_label),
                "enabled": GLib.Variant("b", True),
            },
            _ID_SEP1: {"type": GLib.Variant("s", "separator")},
            _ID_TYPOS: {
                "label": GLib.Variant("s", "Minor Typo Fixes"),
                "toggle-type": GLib.Variant("s", "checkmark"),
                "toggle-state": GLib.Variant("i", 1 if typos else 0),
                "enabled": GLib.Variant("b", True),
            },
            _ID_HOTKEY_MENU: {
                "label": GLib.Variant("s", f"Toggle Key ({toggle_hotkey_label(hotkey)})"),
                "children-display": GLib.Variant("s", "submenu"),
                "enabled": GLib.Variant("b", True),
            },
            _ID_AUTOSTART: {
                "label": GLib.Variant("s", "Start at Login"),
                "toggle-type": GLib.Variant("s", "checkmark"),
                "toggle-state": GLib.Variant("i", 1 if st.get("autostart_enabled", False) else 0),
                "enabled": GLib.Variant("b", True),
            },
            _ID_SEP2: {"type": GLib.Variant("s", "separator")},
            _ID_QUIT: {
                "label": GLib.Variant("s", "Quit retype"),
                "enabled": GLib.Variant("b", True),
            },
        }
        for idx, (hk_id, hk_label) in enumerate(TOGGLE_HOTKEY_OPTIONS):
            items[_ID_HOTKEY_BASE + idx] = {
                "label": GLib.Variant("s", hk_label),
                "toggle-type": GLib.Variant("s", "radio"),
                "toggle-state": GLib.Variant("i", 1 if hk_id == hotkey else 0),
                "enabled": GLib.Variant("b", True),
            }
        return items

    def _build_layout_variant(self, item_id: int, depth: int, items: Dict[int, Dict[str, Any]]):
        GLib = self._GLib
        props = items.get(item_id, {})
        children: List[Any] = []
        if depth != 0:
            next_depth = depth - 1 if depth > 0 else -1
            if item_id == _ID_ROOT:
                st = self._ctrl.get_state()
                child_ids = [
                    _ID_STATUS,
                    _ID_TOGGLE_ENABLED,
                    _ID_SEP1,
                    _ID_TYPOS,
                    _ID_HOTKEY_MENU,
                ]
                if self._ctrl.set_autostart is not None and st.get("autostart_supported"):
                    child_ids.append(_ID_AUTOSTART)
                child_ids.extend([_ID_SEP2, _ID_QUIT])
                children = [
                    GLib.Variant("(ia{sv}av)", self._build_layout_variant(cid, next_depth, items))
                    for cid in child_ids
                ]
            elif item_id == _ID_HOTKEY_MENU:
                children = [
                    GLib.Variant(
                        "(ia{sv}av)",
                        self._build_layout_variant(_ID_HOTKEY_BASE + idx, next_depth, items),
                    )
                    for idx in range(len(TOGGLE_HOTKEY_OPTIONS))
                ]
        return (item_id, props, children)

    def _on_sni_get_prop(self, _conn, _sender, _path, _iface, prop_name):
        GLib = self._GLib
        st = self._ctrl.get_state()
        enabled = bool(st.get("enabled", True))
        hotkey = str(st.get("toggle_hotkey", "double_rshift"))
        if prop_name == "Category":
            return GLib.Variant("s", "ApplicationStatus")
        if prop_name == "Id":
            return GLib.Variant("s", "retype")
        if prop_name == "Title":
            return GLib.Variant("s", "retype")
        if prop_name == "Status":
            return GLib.Variant("s", "Active")
        if prop_name == "WindowId":
            return GLib.Variant("i", 0)
        if prop_name in ("IconName", "AttentionIconName", "OverlayIconName"):
            return GLib.Variant("s", "")
        if prop_name == "IconPixmap":
            pixmaps = self._icons_active if enabled else self._icons_paused
            return GLib.Variant("a(iiay)", pixmaps)
        if prop_name == "Menu":
            return GLib.Variant("o", "/MenuBar")
        if prop_name == "ItemIsMenu":
            return GLib.Variant("b", True)
        if prop_name == "ToolTip":
            sub = f"{'Active' if enabled else 'Paused'} · {toggle_hotkey_label(hotkey)}"
            return GLib.Variant("(sa(iiay)ss)", ("", [], "retype", sub))
        return None

    def _on_sni_call(self, _conn, _sender, _path, _iface, method, _params, inv):
        if method in ("Activate", "SecondaryActivate"):
            st = self._ctrl.get_state()
            self._ctrl.set_enabled(not bool(st.get("enabled", True)))
            self.refresh()
        inv.return_value(None)

    def _on_menu_get_prop(self, _conn, _sender, _path, _iface, prop_name):
        GLib = self._GLib
        if prop_name == "Version":
            return GLib.Variant("u", 3)
        if prop_name == "Status":
            return GLib.Variant("s", "normal")
        if prop_name == "TextDirection":
            return GLib.Variant("s", "ltr")
        return None

    def _handle_menu_click(self, item_id: int) -> None:
        st = self._ctrl.get_state()
        if item_id == _ID_TOGGLE_ENABLED:
            self._ctrl.set_enabled(not bool(st.get("enabled", True)))
            self.refresh()
        elif item_id == _ID_TYPOS:
            self._ctrl.set_minor_typo_correction(not bool(st.get("minor_typo_correction", True)))
            self.refresh()
        elif item_id == _ID_AUTOSTART and self._ctrl.set_autostart is not None:
            self._ctrl.set_autostart(not bool(st.get("autostart_enabled", False)))
            self.refresh()
        elif item_id == _ID_QUIT:
            self._ctrl.request_quit()
        elif _ID_HOTKEY_BASE <= item_id < _ID_HOTKEY_BASE + len(TOGGLE_HOTKEY_OPTIONS):
            hk_id = TOGGLE_HOTKEY_OPTIONS[item_id - _ID_HOTKEY_BASE][0]
            self._ctrl.set_toggle_hotkey(hk_id)
            self.refresh()

    def _on_menu_call(self, _conn, _sender, _path, _iface, method, params, inv):
        GLib = self._GLib
        if method == "GetLayout":
            parent_id, depth, _prop_names = params.unpack()
            items = self._menu_items_dict()
            layout = self._build_layout_variant(parent_id, depth, items)
            inv.return_value(GLib.Variant("(u(ia{sv}av))", (self._revision, layout)))
        elif method == "GetGroupProperties":
            ids, _prop_names = params.unpack()
            items = self._menu_items_dict()
            res = [(i, items.get(i, {})) for i in ids if i in items]
            inv.return_value(GLib.Variant("(a(ia{sv}))", (res,)))
        elif method == "GetProperty":
            item_id, name = params.unpack()
            val = self._menu_items_dict().get(item_id, {}).get(name, GLib.Variant("s", ""))
            inv.return_value(GLib.Variant("(v)", (val,)))
        elif method == "Event":
            item_id, event_id, _data, _ts = params.unpack()
            if event_id == "clicked":
                self._handle_menu_click(item_id)
            inv.return_value(None)
        elif method == "EventGroup":
            events = params.unpack()[0]
            for item_id, event_id, _data, _ts in events:
                if event_id == "clicked":
                    self._handle_menu_click(item_id)
            inv.return_value(GLib.Variant("(ai)", ([],)))
        elif method == "AboutToShow":
            inv.return_value(GLib.Variant("(b)", (False,)))
        elif method == "AboutToShowGroup":
            inv.return_value(GLib.Variant("(aiai)", ([], [])))
        else:
            inv.return_value(None)

    def refresh(self) -> None:
        if self._GLib is None or self._conn is None:
            return

        def _emit() -> bool:
            if self._conn is None:
                return False
            self._revision += 1
            try:
                self._conn.emit_signal(
                    None, "/StatusNotifierItem", "org.kde.StatusNotifierItem", "NewIcon", None
                )
                self._conn.emit_signal(
                    None, "/StatusNotifierItem", "org.kde.StatusNotifierItem", "NewToolTip", None
                )
                self._conn.emit_signal(
                    None,
                    "/MenuBar",
                    "com.canonical.dbusmenu",
                    "LayoutUpdated",
                    self._GLib.Variant("(ui)", (self._revision, 0)),
                )
            except Exception:
                pass
            return False

        self._GLib.idle_add(_emit)

    def stop(self) -> None:
        if self._GLib is None:
            return

        def _shutdown() -> bool:
            try:
                if self._watch_id:
                    self._Gio.bus_unwatch_name(self._watch_id)
                    self._watch_id = 0
                if self._own_id:
                    self._Gio.bus_unown_name(self._own_id)
                    self._own_id = 0
                if self._conn is not None:
                    if self._sni_reg_id:
                        self._conn.unregister_object(self._sni_reg_id)
                        self._sni_reg_id = 0
                    if self._menu_reg_id:
                        self._conn.unregister_object(self._menu_reg_id)
                        self._menu_reg_id = 0
            except Exception:
                pass
            if self._loop is not None:
                self._loop.quit()
            return False

        try:
            self._GLib.idle_add(_shutdown)
        except Exception:
            pass


# ==============================================================================
# macOS: Native AppKit NSStatusBar + NSMenu via ctypes (zero extra packages)
# ==============================================================================
class MacMenuBarTray(BaseTray):
    """Native macOS menu bar icon using AppKit NSStatusBar + NSMenu via ctypes Objective-C."""

    def __init__(self, ctrl: TrayController) -> None:
        self._ctrl = ctrl
        self._objc = None
        self._app = None
        self._status_item = None
        self._menu = None
        self._target = None
        self._items: Dict[int, int] = {}
        self._action_cb = None
        self._started = False

    def start(self) -> bool:
        if sys.platform != "darwin":
            return False
        try:
            import ctypes

            objc = ctypes.CDLL("/usr/lib/libobjc.A.dylib")
            ctypes.CDLL("/System/Library/Frameworks/AppKit.framework/AppKit")
            ctypes.CDLL("/System/Library/Frameworks/Foundation.framework/Foundation")
            self._objc = objc

            objc.objc_getClass.argtypes = [ctypes.c_char_p]
            objc.objc_getClass.restype = ctypes.c_void_p
            objc.sel_registerName.argtypes = [ctypes.c_char_p]
            objc.sel_registerName.restype = ctypes.c_void_p
            objc.objc_allocateClassPair.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_size_t]
            objc.objc_allocateClassPair.restype = ctypes.c_void_p
            objc.class_addMethod.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_char_p]
            objc.class_addMethod.restype = ctypes.c_bool
            objc.objc_registerClassPair.argtypes = [ctypes.c_void_p]

            def sel(name: bytes) -> int:
                return objc.sel_registerName(name)

            def msg(obj, name: bytes, *args, restype=ctypes.c_void_p, argtypes=()):
                fn = ctypes.CFUNCTYPE(restype, ctypes.c_void_p, ctypes.c_void_p, *argtypes)(
                    ("objc_msgSend", objc)
                )
                return fn(obj, sel(name), *args)

            def nsstr(s: str) -> int:
                NSString = objc.objc_getClass(b"NSString")
                return msg(NSString, b"stringWithUTF8String:", s.encode("utf-8"), argtypes=(ctypes.c_char_p,))

            self._msg = msg
            self._nsstr = nsstr
            self._sel = sel
            self._ctypes = ctypes

            # Initialize NSApplication in Accessory mode (menu bar only, no Dock icon)
            NSApplication = objc.objc_getClass(b"NSApplication")
            self._app = msg(NSApplication, b"sharedApplication")
            msg(self._app, b"setActivationPolicy:", 1, restype=ctypes.c_bool, argtypes=(ctypes.c_long,))

            # Create ObjC target class once per process; dispatch via _MAC_TRAY_INSTANCES
            # so sequential tray instances (e.g. Accessibility onboarding -> daemon) never
            # invoke a stale or GC'd ctypes callback.
            NSObject = objc.objc_getClass(b"NSObject")
            cls_name = b"RetypeTrayTarget"
            target_cls = objc.objc_getClass(cls_name)
            if not target_cls:
                global _MAC_TRAY_ACTION_IMP
                target_cls = objc.objc_allocateClassPair(NSObject, cls_name, 0)
                ActionIMP = ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p)

                def _on_action(objc_self, _cmd, sender):
                    tray_inst = _MAC_TRAY_INSTANCES.get(int(objc_self))
                    if tray_inst is not None:
                        tag = int(tray_inst._msg(sender, b"tag", restype=ctypes.c_long))
                        tray_inst._handle_action(tag)

                _MAC_TRAY_ACTION_IMP = ActionIMP(_on_action)
                objc.class_addMethod(
                    target_cls,
                    sel(b"onMenuAction:"),
                    ctypes.cast(_MAC_TRAY_ACTION_IMP, ctypes.c_void_p),
                    b"v@:@",
                )
                objc.objc_registerClassPair(target_cls)
            self._target = msg(msg(target_cls, b"alloc"), b"init")
            _MAC_TRAY_INSTANCES[int(self._target)] = self

            # Create NSStatusItem in system status bar
            NSStatusBar = objc.objc_getClass(b"NSStatusBar")
            bar = msg(NSStatusBar, b"systemStatusBar")
            self._status_item = msg(bar, b"statusItemWithLength:", -1.0, argtypes=(ctypes.c_double,))
            msg(self._status_item, b"retain")

            # Build NSMenu
            NSMenu = objc.objc_getClass(b"NSMenu")
            NSMenuItem = objc.objc_getClass(b"NSMenuItem")
            menu = msg(msg(NSMenu, b"alloc"), b"init")
            msg(menu, b"setAutoenablesItems:", False, restype=None, argtypes=(ctypes.c_bool,))

            def add_item(tag: int, title: str, parent_menu: int, clickable: bool = True) -> int:
                action_sel = sel(b"onMenuAction:") if clickable else None
                item = msg(
                    msg(NSMenuItem, b"alloc"),
                    b"initWithTitle:action:keyEquivalent:",
                    nsstr(title),
                    action_sel,
                    nsstr(""),
                    argtypes=(ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p),
                )
                msg(item, b"setTag:", tag, restype=None, argtypes=(ctypes.c_long,))
                if clickable:
                    msg(item, b"setTarget:", self._target, restype=None, argtypes=(ctypes.c_void_p,))
                else:
                    msg(item, b"setEnabled:", False, restype=None, argtypes=(ctypes.c_bool,))
                msg(parent_menu, b"addItem:", item, restype=None, argtypes=(ctypes.c_void_p,))
                self._items[tag] = item
                return item

            def add_sep(parent_menu: int) -> None:
                sep = msg(NSMenuItem, b"separatorItem")
                msg(parent_menu, b"addItem:", sep, restype=None, argtypes=(ctypes.c_void_p,))

            initial_state = self._ctrl.get_state()
            needs_acc = bool(initial_state.get("needs_accessibility", False))

            if needs_acc:
                add_item(_ID_STATUS, "retype — Accessibility permission needed", menu, clickable=False)
                add_item(_ID_OPEN_ACCESSIBILITY, "Open Accessibility Settings…", menu)
                add_sep(menu)
                add_item(_ID_QUIT, "Quit retype", menu)
            else:
                add_item(_ID_STATUS, "retype — Active", menu, clickable=False)
                add_item(_ID_TOGGLE_ENABLED, "Pause retype", menu)
                add_sep(menu)
                add_item(_ID_TYPOS, "Minor Typo Fixes", menu)

                hk_parent = add_item(_ID_HOTKEY_MENU, "Toggle Key", menu, clickable=False)
                msg(hk_parent, b"setEnabled:", True, restype=None, argtypes=(ctypes.c_bool,))
                submenu = msg(msg(NSMenu, b"alloc"), b"init")
                msg(submenu, b"setAutoenablesItems:", False, restype=None, argtypes=(ctypes.c_bool,))
                for idx, (_hk_id, hk_label) in enumerate(TOGGLE_HOTKEY_OPTIONS):
                    add_item(_ID_HOTKEY_BASE + idx, hk_label, submenu)
                msg(hk_parent, b"setSubmenu:", submenu, restype=None, argtypes=(ctypes.c_void_p,))

                if self._ctrl.set_autostart is not None and initial_state.get("autostart_supported"):
                    add_item(_ID_AUTOSTART, "Start at Login", menu)

                add_sep(menu)
                add_item(_ID_QUIT, "Quit retype", menu)

            msg(self._status_item, b"setMenu:", menu, restype=None, argtypes=(ctypes.c_void_p,))
            self._menu = menu
            self._started = True
            self.refresh()
            self.pump()
            return True
        except Exception as exc:
            log.debug("macOS menu bar tray unavailable: %s", exc)
            return False

    def _handle_action(self, tag: int) -> None:
        st = self._ctrl.get_state()
        if tag == _ID_OPEN_ACCESSIBILITY and self._ctrl.open_accessibility_settings is not None:
            self._ctrl.open_accessibility_settings()
        elif tag == _ID_TOGGLE_ENABLED:
            self._ctrl.set_enabled(not bool(st.get("enabled", True)))
            self.refresh()
        elif tag == _ID_TYPOS:
            self._ctrl.set_minor_typo_correction(not bool(st.get("minor_typo_correction", True)))
            self.refresh()
        elif tag == _ID_AUTOSTART and self._ctrl.set_autostart is not None:
            self._ctrl.set_autostart(not bool(st.get("autostart_enabled", False)))
            self.refresh()
        elif tag == _ID_QUIT:
            self._ctrl.request_quit()
        elif _ID_HOTKEY_BASE <= tag < _ID_HOTKEY_BASE + len(TOGGLE_HOTKEY_OPTIONS):
            hk_id = TOGGLE_HOTKEY_OPTIONS[tag - _ID_HOTKEY_BASE][0]
            self._ctrl.set_toggle_hotkey(hk_id)
            self.refresh()

    def refresh(self) -> None:
        if not self._started:
            return
        ctypes = self._ctypes
        msg = self._msg
        nsstr = self._nsstr
        st = self._ctrl.get_state()
        button = msg(self._status_item, b"button")
        if st.get("needs_accessibility"):
            if button:
                msg(button, b"setTitle:", nsstr("אA !"), restype=None, argtypes=(ctypes.c_void_p,))
            return
        enabled = bool(st.get("enabled", True))
        typos = bool(st.get("minor_typo_correction", True))
        hotkey = str(st.get("toggle_hotkey", "double_rshift"))
        layout = str(st.get("layout") or "?")

        if button:
            title = "אA" if enabled else "⏸ אA"
            msg(button, b"setTitle:", nsstr(title), restype=None, argtypes=(ctypes.c_void_p,))
        msg(
            self._items[_ID_STATUS],
            b"setTitle:",
            nsstr(f"retype — {'Active' if enabled else 'Paused'} ({layout})"),
            restype=None,
            argtypes=(ctypes.c_void_p,),
        )
        msg(
            self._items[_ID_TOGGLE_ENABLED],
            b"setTitle:",
            nsstr("Pause retype" if enabled else "Resume retype"),
            restype=None,
            argtypes=(ctypes.c_void_p,),
        )
        msg(
            self._items[_ID_TYPOS],
            b"setState:",
            1 if typos else 0,
            restype=None,
            argtypes=(ctypes.c_long,),
        )
        msg(
            self._items[_ID_HOTKEY_MENU],
            b"setTitle:",
            nsstr(f"Toggle Key ({toggle_hotkey_label(hotkey)})"),
            restype=None,
            argtypes=(ctypes.c_void_p,),
        )
        if _ID_AUTOSTART in self._items:
            msg(
                self._items[_ID_AUTOSTART],
                b"setState:",
                1 if st.get("autostart_enabled", False) else 0,
                restype=None,
                argtypes=(ctypes.c_long,),
            )
        for idx, (hk_id, _hk_label) in enumerate(TOGGLE_HOTKEY_OPTIONS):
            msg(
                self._items[_ID_HOTKEY_BASE + idx],
                b"setState:",
                1 if hk_id == hotkey else 0,
                restype=None,
                argtypes=(ctypes.c_long,),
            )

    def pump(self) -> None:
        """Non-blocking pump of AppKit UI events on the main thread."""
        if not self._started or not self._app:
            return
        ctypes = self._ctypes
        msg = self._msg
        objc = self._objc
        NSDate = objc.objc_getClass(b"NSDate")
        distant_past = msg(NSDate, b"distantPast")
        mode = self._nsstr("kCFRunLoopDefaultMode")
        while True:
            ev = msg(
                self._app,
                b"nextEventMatchingMask:untilDate:inMode:dequeue:",
                0xFFFFFFFFFFFFFFFF,
                distant_past,
                mode,
                True,
                argtypes=(ctypes.c_uint64, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_bool),
            )
            if not ev:
                break
            msg(self._app, b"sendEvent:", ev, restype=None, argtypes=(ctypes.c_void_p,))

    def stop(self) -> None:
        if self._target:
            _MAC_TRAY_INSTANCES.pop(int(self._target), None)
        if not self._started:
            return
        try:
            NSStatusBar = self._objc.objc_getClass(b"NSStatusBar")
            bar = self._msg(NSStatusBar, b"systemStatusBar")
            self._msg(
                bar,
                b"removeStatusItem:",
                self._status_item,
                restype=None,
                argtypes=(self._ctypes.c_void_p,),
            )
        except Exception:
            pass
        self._started = False


# ==============================================================================
# Windows: Native Win32 Shell_NotifyIconW + CreatePopupMenu via ctypes
# ==============================================================================
class WindowsSystemTray(BaseTray):
    """Zero-dependency Windows taskbar notification icon via Win32 Shell_NotifyIconW."""

    def __init__(self, ctrl: TrayController) -> None:
        self._ctrl = ctrl
        self._hwnd = 0
        self._thread: Optional[threading.Thread] = None
        self._stopping = False
        self._WM_TRAY = 0x0400 + 20
        self._WM_REFRESH = 0x0400 + 21
        self._WM_NOTIFY = 0x0400 + 22
        self._pending_notification: Optional[tuple[str, str]] = None

    def start(self) -> bool:
        if sys.platform != "win32":
            return False
        ready = threading.Event()
        ok_box = [False]

        def _worker() -> None:
            try:
                import ctypes
                from ctypes import wintypes

                user32 = ctypes.windll.user32
                shell32 = ctypes.windll.shell32
                kernel32 = ctypes.windll.kernel32
                gdi32 = ctypes.windll.gdi32

                WNDPROC = ctypes.WINFUNCTYPE(
                    ctypes.c_ssize_t, wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM
                )

                class WNDCLASSEXW(ctypes.Structure):
                    _fields_ = [
                        ("cbSize", wintypes.UINT),
                        ("style", wintypes.UINT),
                        ("lpfnWndProc", WNDPROC),
                        ("cbClsExtra", ctypes.c_int),
                        ("cbWndExtra", ctypes.c_int),
                        ("hInstance", wintypes.HINSTANCE),
                        ("hIcon", wintypes.HICON),
                        ("hCursor", wintypes.HICON),
                        ("hbrBackground", wintypes.HBRUSH),
                        ("lpszMenuName", wintypes.LPCWSTR),
                        ("lpszClassName", wintypes.LPCWSTR),
                        ("hIconSm", wintypes.HICON),
                    ]

                class NOTIFYICONDATAW(ctypes.Structure):
                    _fields_ = [
                        ("cbSize", wintypes.DWORD),
                        ("hWnd", wintypes.HWND),
                        ("uID", wintypes.UINT),
                        ("uFlags", wintypes.UINT),
                        ("uCallbackMessage", wintypes.UINT),
                        ("hIcon", wintypes.HICON),
                        ("szTip", wintypes.WCHAR * 128),
                        ("dwState", wintypes.DWORD),
                        ("dwStateMask", wintypes.DWORD),
                        ("szInfo", wintypes.WCHAR * 256),
                        ("uTimeoutOrVersion", wintypes.UINT),
                        ("szInfoTitle", wintypes.WCHAR * 64),
                        ("dwInfoFlags", wintypes.DWORD),
                    ]

                class ICONINFO(ctypes.Structure):
                    _fields_ = [
                        ("fIcon", wintypes.BOOL),
                        ("xHotspot", wintypes.DWORD),
                        ("yHotspot", wintypes.DWORD),
                        ("hbmMask", wintypes.HBITMAP),
                        ("hbmColor", wintypes.HBITMAP),
                    ]

                def make_hicon(active: bool) -> int:
                    size = 24
                    rgba = _render_icon_rgba(active, size)
                    # Convert RGBA -> BGRA for Win32 32bpp DIB
                    bgra = bytearray(len(rgba))
                    for i in range(0, len(rgba), 4):
                        bgra[i] = rgba[i + 2]
                        bgra[i + 1] = rgba[i + 1]
                        bgra[i + 2] = rgba[i]
                        bgra[i + 3] = rgba[i + 3]
                    hbm_color = gdi32.CreateBitmap(size, size, 1, 32, bytes(bgra))
                    hbm_mask = gdi32.CreateBitmap(size, size, 1, 1, bytes(size * size // 8))
                    ii = ICONINFO(True, 0, 0, hbm_mask, hbm_color)
                    hicon = user32.CreateIconIndirect(ctypes.byref(ii))
                    gdi32.DeleteObject(hbm_color)
                    gdi32.DeleteObject(hbm_mask)
                    return hicon or user32.LoadIconW(None, 32512)

                hicon_active = make_hicon(True)
                hicon_paused = make_hicon(False)

                NIM_ADD = 0x00000000
                NIM_MODIFY = 0x00000001
                NIM_DELETE = 0x00000002
                NIF_MESSAGE = 0x00000001
                NIF_ICON = 0x00000002
                NIF_TIP = 0x00000004
                NIF_INFO = 0x00000010
                NIIF_INFO = 0x00000001
                WM_RBUTTONUP = 0x0205
                WM_LBUTTONUP = 0x0202
                WM_DESTROY = 0x0002
                WM_CLOSE = 0x0010
                WM_QUERYENDSESSION = 0x0011
                WM_ENDSESSION = 0x0016
                MF_STRING = 0x0000
                MF_SEPARATOR = 0x0800
                MF_GRAYED = 0x0001
                MF_CHECKED = 0x0008
                MF_POPUP = 0x0010
                TPM_LEFTALIGN = 0x0000
                TPM_BOTTOMALIGN = 0x0020
                TPM_RETURNCMD = 0x0100

                def update_nid(hwnd: int, action: int) -> None:
                    st = self._ctrl.get_state()
                    enabled = bool(st.get("enabled", True))
                    hk = toggle_hotkey_label(str(st.get("toggle_hotkey", "double_rshift")))
                    nid = NOTIFYICONDATAW()
                    nid.cbSize = ctypes.sizeof(NOTIFYICONDATAW)
                    nid.hWnd = hwnd
                    nid.uID = 1
                    nid.uFlags = NIF_MESSAGE | NIF_ICON | NIF_TIP
                    nid.uCallbackMessage = self._WM_TRAY
                    nid.hIcon = hicon_active if enabled else hicon_paused
                    nid.szTip = f"retype ({'Active' if enabled else 'Paused'} · {hk})"[:127]
                    shell32.Shell_NotifyIconW(action, ctypes.byref(nid))

                def show_balloon(hwnd: int) -> None:
                    pending = self._pending_notification
                    if not pending:
                        return
                    self._pending_notification = None
                    title, message = pending
                    nid = NOTIFYICONDATAW()
                    nid.cbSize = ctypes.sizeof(NOTIFYICONDATAW)
                    nid.hWnd = hwnd
                    nid.uID = 1
                    nid.uFlags = NIF_INFO
                    nid.szInfoTitle = str(title)[:63]
                    nid.szInfo = str(message)[:255]
                    nid.dwInfoFlags = NIIF_INFO
                    shell32.Shell_NotifyIconW(NIM_MODIFY, ctypes.byref(nid))

                def show_menu(hwnd: int) -> None:
                    st = self._ctrl.get_state()
                    enabled = bool(st.get("enabled", True))
                    typos = bool(st.get("minor_typo_correction", True))
                    hotkey = str(st.get("toggle_hotkey", "double_rshift"))
                    layout = str(st.get("layout") or "?")

                    hmenu = user32.CreatePopupMenu()
                    hsub = user32.CreatePopupMenu()
                    for idx, (hk_id, hk_label) in enumerate(TOGGLE_HOTKEY_OPTIONS):
                        flags = MF_STRING | (MF_CHECKED if hk_id == hotkey else 0)
                        user32.AppendMenuW(hsub, flags, _ID_HOTKEY_BASE + idx, hk_label)

                    user32.AppendMenuW(
                        hmenu,
                        MF_STRING | MF_GRAYED,
                        _ID_STATUS,
                        f"retype — {'Active' if enabled else 'Paused'} ({layout})",
                    )
                    user32.AppendMenuW(
                        hmenu,
                        MF_STRING,
                        _ID_TOGGLE_ENABLED,
                        "Pause retype" if enabled else "Resume retype",
                    )
                    user32.AppendMenuW(hmenu, MF_SEPARATOR, 0, None)
                    user32.AppendMenuW(
                        hmenu,
                        MF_STRING | (MF_CHECKED if typos else 0),
                        _ID_TYPOS,
                        "Minor Typo Fixes",
                    )
                    user32.AppendMenuW(
                        hmenu,
                        MF_POPUP,
                        hsub,
                        f"Toggle Key ({toggle_hotkey_label(hotkey)})",
                    )
                    if self._ctrl.set_autostart is not None and st.get("autostart_supported"):
                        user32.AppendMenuW(
                            hmenu,
                            MF_STRING | (MF_CHECKED if st.get("autostart_enabled", False) else 0),
                            _ID_AUTOSTART,
                            "Start at Login",
                        )
                    user32.AppendMenuW(hmenu, MF_SEPARATOR, 0, None)
                    user32.AppendMenuW(hmenu, MF_STRING, _ID_QUIT, "Quit retype")

                    pt = wintypes.POINT()
                    user32.GetCursorPos(ctypes.byref(pt))
                    user32.SetForegroundWindow(hwnd)
                    cmd = user32.TrackPopupMenu(
                        hmenu, TPM_LEFTALIGN | TPM_BOTTOMALIGN | TPM_RETURNCMD, pt.x, pt.y, 0, hwnd, None
                    )
                    user32.DestroyMenu(hsub)
                    user32.DestroyMenu(hmenu)

                    if cmd == _ID_TOGGLE_ENABLED:
                        self._ctrl.set_enabled(not enabled)
                        update_nid(hwnd, NIM_MODIFY)
                    elif cmd == _ID_TYPOS:
                        self._ctrl.set_minor_typo_correction(not typos)
                        update_nid(hwnd, NIM_MODIFY)
                    elif cmd == _ID_AUTOSTART and self._ctrl.set_autostart is not None:
                        self._ctrl.set_autostart(not bool(st.get("autostart_enabled", False)))
                        update_nid(hwnd, NIM_MODIFY)
                    elif cmd == _ID_QUIT:
                        self._ctrl.request_quit()
                    elif _ID_HOTKEY_BASE <= cmd < _ID_HOTKEY_BASE + len(TOGGLE_HOTKEY_OPTIONS):
                        self._ctrl.set_toggle_hotkey(TOGGLE_HOTKEY_OPTIONS[cmd - _ID_HOTKEY_BASE][0])
                        update_nid(hwnd, NIM_MODIFY)

                def _wndproc(hwnd, msg_id, wparam, lparam):
                    if msg_id == self._WM_TRAY and lparam in (WM_RBUTTONUP, WM_LBUTTONUP):
                        show_menu(hwnd)
                        return 0
                    if msg_id == self._WM_REFRESH:
                        update_nid(hwnd, NIM_MODIFY)
                        return 0
                    if msg_id == self._WM_NOTIFY:
                        show_balloon(hwnd)
                        return 0
                    if msg_id == WM_QUERYENDSESSION:
                        return 1
                    if msg_id == WM_ENDSESSION:
                        if wparam:
                            self._ctrl.request_quit()
                        return 0
                    if msg_id == WM_CLOSE:
                        if not self._stopping:
                            self._ctrl.request_quit()
                        user32.DestroyWindow(hwnd)
                        return 0
                    if msg_id == WM_DESTROY:
                        nid = NOTIFYICONDATAW()
                        nid.cbSize = ctypes.sizeof(NOTIFYICONDATAW)
                        nid.hWnd = hwnd
                        nid.uID = 1
                        shell32.Shell_NotifyIconW(NIM_DELETE, ctypes.byref(nid))
                        user32.PostQuitMessage(0)
                        return 0
                    return user32.DefWindowProcW(hwnd, msg_id, wparam, lparam)

                wndproc_cb = WNDPROC(_wndproc)
                hinst = kernel32.GetModuleHandleW(None)
                cls_name = f"RetypeTrayWnd_{os.getpid()}"
                wc = WNDCLASSEXW()
                wc.cbSize = ctypes.sizeof(WNDCLASSEXW)
                wc.lpfnWndProc = wndproc_cb
                wc.hInstance = hinst
                wc.lpszClassName = cls_name
                user32.RegisterClassExW(ctypes.byref(wc))

                hwnd = user32.CreateWindowExW(
                    0, cls_name, "retype", 0, 0, 0, 0, 0, 0, 0, hinst, None
                )
                if not hwnd:
                    ready.set()
                    return
                self._hwnd = hwnd
                update_nid(hwnd, NIM_ADD)
                ok_box[0] = True
                ready.set()

                msg = wintypes.MSG()
                while user32.GetMessageW(ctypes.byref(msg), None, 0, 0) > 0:
                    user32.TranslateMessage(ctypes.byref(msg))
                    user32.DispatchMessageW(ctypes.byref(msg))
            except Exception as exc:
                log.debug("Windows tray init failed: %s", exc)
                ready.set()

        self._thread = threading.Thread(target=_worker, name="retype-tray", daemon=True)
        self._thread.start()
        ready.wait(timeout=2.0)
        return ok_box[0]

    def refresh(self) -> None:
        if self._hwnd and sys.platform == "win32":
            try:
                import ctypes

                ctypes.windll.user32.PostMessageW(self._hwnd, self._WM_REFRESH, 0, 0)
            except Exception:
                pass

    def show_notification(self, title: str, message: str) -> bool:
        if self._hwnd and sys.platform == "win32":
            try:
                import ctypes

                self._pending_notification = (title, message)
                ctypes.windll.user32.PostMessageW(self._hwnd, self._WM_NOTIFY, 0, 0)
                return True
            except Exception:
                pass
        return False

    def stop(self) -> None:
        if self._hwnd and sys.platform == "win32":
            self._stopping = True
            try:
                import ctypes

                ctypes.windll.user32.PostMessageW(self._hwnd, 0x0010, 0, 0)  # WM_CLOSE
            except Exception:
                pass


def create_tray(ctrl: TrayController) -> BaseTray:
    """Create the native taskbar/menu bar tray icon for the current OS."""
    if sys.platform.startswith("linux"):
        return LinuxStatusNotifierTray(ctrl)
    if sys.platform == "darwin":
        return MacMenuBarTray(ctrl)
    if sys.platform == "win32":
        return WindowsSystemTray(ctrl)
    return BaseTray()
