use super::*;
use std::sync::mpsc::{self, Receiver, Sender};

#[cfg(target_os = "macos")]
fn open_macos_accessibility_settings() {
    use std::process::{Command, Stdio};
    let _ = Command::new("open")
        .arg("x-apple.systempreferences:com.apple.preference.security?Privacy_Accessibility")
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn();
}

/// Compute whether the menu bar should show the Accessibility warning (`⇄ !`).
///
/// On macOS, requires both TCC trust (`ax_trusted`) and a live `CGEventTap` (`tap_active`),
/// because after an app upgrade macOS can return a stale `AXIsProcessTrusted() == true`
/// while `CGEventTapCreate` still returns `NULL` until the user toggles Retype off & on.
fn needs_accessibility_state(ax_trusted: bool, tap_active: bool) -> bool {
    !ax_trusted || !tap_active
}

pub(super) struct Desktop {
    tray: TrayHandle,
    state: Arc<Mutex<TrayState>>,
    actions: Receiver<String>,
    messages: Receiver<String>,
    /// Start-at-Login as last read from the system (read at startup and after each toggle).
    autostart_supported: bool,
    running_from_dmg: bool,
    autostart_enabled: Arc<AtomicBool>,
    last_switch_count: u64,
    last_report_hint_shown: bool,
}

impl RetypeDaemon {
    fn tray_state(&self, layout: Layout, tap_active: bool) -> TrayState {
        let usage = self.usage_state.lock().unwrap();
        let latest = &usage.latest_known_version;
        #[cfg(target_os = "macos")]
        let ax_trusted = crate::platform_mac::is_accessibility_trusted(false);
        #[cfg(not(target_os = "macos"))]
        let ax_trusted = true;
        let needs_accessibility = needs_accessibility_state(ax_trusted, tap_active);
        TrayState {
            enabled: self.enabled,
            layout_switching: self.config.layout_switching,
            minor_typo_correction: self.config.minor_typo_correction,
            toggle_hotkey: self.config.toggle_hotkey.clone(),
            layout: layout.as_str().to_uppercase(),
            correction_count: usage.correction_count,
            needs_accessibility,
            report_hotkey: self.config.report_hotkey.clone(),
            undo_hotkey: self.config.undo_hotkey.clone(),
            auto_report_on_edit: self.config.auto_report_on_edit,
            update_available: !latest.is_empty() && is_newer_version(latest, Some(VERSION)),
            latest_version: latest.clone(),
            ..Default::default()
        }
    }
}

impl Desktop {
    fn build_controller(
        state: Arc<Mutex<TrayState>>,
        usage: Arc<Mutex<UsageState>>,
        autostart_supported: bool,
        autostart_enabled: Arc<AtomicBool>,
        actions_tx: Sender<String>,
        notify_tx: Sender<String>,
    ) -> TrayController {
        let toggle = actions_tx.clone();
        let switching = actions_tx.clone();
        let typos = actions_tx.clone();
        let hotkey = actions_tx.clone();
        let report_hotkey = actions_tx.clone();
        let auto_report = actions_tx.clone();
        let quit = actions_tx;
        let auto_report_notify = notify_tx.clone();
        let updates = usage.clone();
        let snapshot = state;
        let autostart = autostart_enabled;

        #[cfg(target_os = "macos")]
        let open_accessibility_settings: Option<Arc<dyn Fn() + Send + Sync>> =
            Some(Arc::new(open_macos_accessibility_settings));
        #[cfg(not(target_os = "macos"))]
        let open_accessibility_settings: Option<Arc<dyn Fn() + Send + Sync>> = None;

        TrayController {
            get_state: Arc::new(move || snapshot.lock().unwrap().clone()),
            set_enabled: Arc::new(move |v| {
                let _ = toggle.send(if v { "resume" } else { "pause" }.into());
            }),
            set_layout_switching: Arc::new(move |v| {
                let _ = switching.send(if v { "switching on" } else { "switching off" }.into());
            }),
            set_minor_typo_correction: Arc::new(move |v| {
                let _ = typos.send(if v { "typos on" } else { "typos off" }.into());
            }),
            set_toggle_hotkey: Arc::new(move |hk| {
                let _ = hotkey.send(format!("hotkey {hk}"));
            }),
            request_quit: Arc::new(move || {
                let _ = quit.send("quit".into());
            }),
            set_autostart: autostart_supported.then(|| -> Arc<dyn Fn(bool) + Send + Sync> {
                Arc::new(move |v| {
                    if !crate::autostart::set_autostart(v) {
                        eprintln!(
                            "[WARN] Could not turn Start at Login {}",
                            if v { "on" } else { "off" }
                        );
                    }
                    autostart.store(crate::autostart::is_autostart_enabled(), Ordering::SeqCst);
                })
            }),
            open_accessibility_settings,
            set_report_hotkey: Some(Arc::new(move |hk| {
                let _ = report_hotkey.send(format!("report_hotkey {hk}"));
            })),
            set_auto_report_on_edit: Some(Arc::new(move |v| {
                let _ = auto_report.send(
                    if v {
                        "auto_report_on_edit on"
                    } else {
                        "auto_report_on_edit off"
                    }
                    .into(),
                );
                let _ = auto_report_notify.send(format!(
                    "Auto-report on edit: {}",
                    if v { "ON" } else { "OFF" }
                ));
            })),
            open_update_url: Some(Arc::new(move || {
                let url = usage.lock().unwrap().latest_download_url.clone();
                open_download_url((!url.is_empty()).then_some(url.as_str()));
            })),
            check_for_updates: Some(Arc::new(move || {
                let state = updates.clone();
                let notify = notify_tx.clone();
                thread::spawn(move || {
                    let res = fetch_latest_version(None, 5.0, None);
                    let msg = if res.ok {
                        let mut st = state.lock().unwrap();
                        st.latest_known_version = res.latest_version.clone();
                        st.latest_download_url = res.download_url;
                        let _ = st.save(None);
                        if res.update_available {
                            format_update_toast(&res.latest_version, Some(VERSION), None, None)
                        } else {
                            format!("Retype v{VERSION} is up to date.")
                        }
                    } else {
                        "Could not check for updates.".into()
                    };
                    let _ = notify.send(msg);
                });
            })),
            open_github_url: Some(Arc::new(|| {
                open_download_url(Some(GITHUB_REPO_URL));
            })),
        }
    }

    pub(super) fn new(daemon: &RetypeDaemon, layout: Layout, tap_active: bool) -> Self {
        let running_from_dmg = crate::autostart::is_running_from_dmg();
        let autostart_supported = crate::autostart::is_autostart_supported();
        let autostart_enabled = Arc::new(AtomicBool::new(
            autostart_supported && crate::autostart::is_autostart_enabled(),
        ));
        let mut initial = daemon.tray_state(layout, tap_active);
        initial.autostart_supported = autostart_supported;
        initial.running_from_dmg = running_from_dmg;
        initial.autostart_enabled = autostart_enabled.load(Ordering::SeqCst);
        let state = Arc::new(Mutex::new(initial));
        let (actions_tx, actions) = mpsc::channel();
        let (notify_tx, messages) = mpsc::channel();
        let ctrl = Self::build_controller(
            state.clone(),
            daemon.usage_state.clone(),
            autostart_supported,
            autostart_enabled.clone(),
            actions_tx,
            notify_tx,
        );
        let mut tray = TrayHandle::disabled();
        if daemon.config.tray_enabled {
            let mut handle = TrayHandle::new(Arc::new(ctrl));
            if handle.start() {
                eprintln!("[INFO] Taskbar tray icon active");
                tray = handle;
            }
        }
        let last_report_hint_shown = daemon.usage_state.lock().unwrap().report_hint_shown;
        Self {
            tray,
            state,
            actions,
            messages,
            autostart_supported,
            running_from_dmg,
            autostart_enabled,
            last_switch_count: daemon.switch_count,
            last_report_hint_shown,
        }
    }

    pub(super) fn tick(&mut self, daemon: &mut RetypeDaemon, layout: Layout, tap_active: bool) {
        self.tray.pump();
        for action in self.actions.try_iter() {
            daemon.apply_command(&action);
        }
        let mut showed_toast = false;
        for msg in self.messages.try_iter() {
            self.tray.show_notification("Retype", &msg);
            showed_toast = true;
        }
        let cur_report_hint_shown = daemon.usage_state.lock().unwrap().report_hint_shown;
        let report_hint_fired = !self.last_report_hint_shown && cur_report_hint_shown;
        self.last_report_hint_shown = cur_report_hint_shown;
        if daemon.switch_count != self.last_switch_count {
            self.last_switch_count = daemon.switch_count;
            daemon.maybe_trigger_star_hint(report_hint_fired || showed_toast);
        }
        while let Some(msg) = daemon.pending_notifications.pop_front() {
            self.tray.show_notification("Retype", &msg);
        }
        if std::mem::take(&mut daemon.pending_tray_shake) {
            self.tray.shake();
        }
        let mut next = daemon.tray_state(layout, tap_active);
        next.autostart_supported = self.autostart_supported;
        next.running_from_dmg = self.running_from_dmg;
        next.autostart_enabled = self.autostart_enabled.load(Ordering::SeqCst);
        let mut state = self.state.lock().unwrap();
        if *state != next {
            *state = next;
            drop(state);
            self.tray.refresh();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn desktop_controller_wires_report_hotkey_and_auto_report() {
        let mut daemon = RetypeDaemon::new(Config::default()).unwrap();
        let state = Arc::new(Mutex::new(daemon.tray_state(Layout::Us, true)));
        let (actions_tx, actions_rx) = mpsc::channel();
        let (notify_tx, notify_rx) = mpsc::channel();
        let ctrl = Desktop::build_controller(
            state.clone(),
            daemon.usage_state.clone(),
            false,
            Arc::new(AtomicBool::new(false)),
            actions_tx,
            notify_tx,
        );

        assert!(ctrl.has_report_settings());
        assert_eq!(
            ctrl.open_accessibility_settings.is_some(),
            cfg!(target_os = "macos")
        );

        (ctrl.set_report_hotkey.as_ref().unwrap())("pause");
        (ctrl.set_auto_report_on_edit.as_ref().unwrap())(true);

        for action in actions_rx.try_iter() {
            daemon.apply_command(&action);
        }
        assert_eq!(daemon.config.report_hotkey, "pause");
        assert!(daemon.config.auto_report_on_edit);

        let refreshed = daemon.tray_state(Layout::Us, true);
        assert_eq!(refreshed.report_hotkey, "pause");
        assert_eq!(refreshed.undo_hotkey, "double_ralt");
        assert!(refreshed.auto_report_on_edit);
        assert_eq!(notify_rx.try_recv().unwrap(), "Auto-report on edit: ON");
        assert!(ctrl.open_github_url.is_some());
    }

    #[test]
    fn failed_event_tap_marks_needs_accessibility() {
        assert!(!needs_accessibility_state(true, true));
        assert!(needs_accessibility_state(true, false));
        assert!(needs_accessibility_state(false, true));
        assert!(needs_accessibility_state(false, false));

        let cfg = Config {
            tray_enabled: false,
            ..Config::default()
        };
        let daemon = RetypeDaemon::new(cfg).unwrap();

        let failed = daemon.tray_state(Layout::Us, false);
        assert!(failed.needs_accessibility);

        let active = daemon.tray_state(Layout::Us, true);
        let expected_when_active =
            cfg!(target_os = "macos") && !crate::platform_mac::is_accessibility_trusted(false);
        assert_eq!(active.needs_accessibility, expected_when_active);

        let desktop = Desktop::new(&daemon, Layout::Us, false);
        assert!(desktop.state.lock().unwrap().needs_accessibility);
    }

    #[test]
    fn star_hint_fires_once_at_25_and_skips_same_tick_as_report_hint() {
        let cfg = Config {
            tray_enabled: false,
            ..Config::default()
        };
        let mut daemon = RetypeDaemon::new(cfg).unwrap();
        {
            let mut st = daemon.usage_state.lock().unwrap();
            st.correction_count = 24;
            st.report_hint_shown = false;
            st.star_hint_shown = false;
        }
        let mut desktop = Desktop::new(&daemon, Layout::Us, true);

        // Correction #25 happens on the same tick as report_hint_shown -> defer star hint.
        daemon.switch_count += 1;
        {
            let mut st = daemon.usage_state.lock().unwrap();
            st.correction_count = 25;
            st.report_hint_shown = true;
        }
        desktop.tick(&mut daemon, Layout::Us, true);
        assert!(!daemon.usage_state.lock().unwrap().star_hint_shown);

        // Idle tick without a new correction does not fire it immediately.
        desktop.tick(&mut daemon, Layout::Us, true);
        assert!(!daemon.usage_state.lock().unwrap().star_hint_shown);

        // Next correction triggers the one-time star milestone hint.
        daemon.switch_count += 1;
        daemon.usage_state.lock().unwrap().correction_count = 26;
        desktop.tick(&mut daemon, Layout::Us, true);
        assert!(daemon.usage_state.lock().unwrap().star_hint_shown);

        // Further corrections never re-queue the notification.
        daemon.switch_count += 1;
        daemon.usage_state.lock().unwrap().correction_count = 27;
        assert!(!daemon.maybe_trigger_star_hint(false));
        assert!(daemon.pending_notifications.is_empty());
    }
}
