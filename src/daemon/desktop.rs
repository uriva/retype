use super::*;
use std::sync::mpsc::{self, Receiver};

pub(super) struct Desktop {
    tray: TrayHandle,
    state: Arc<Mutex<TrayState>>,
    actions: Receiver<String>,
    messages: Receiver<String>,
    /// Start-at-Login as last read from the system (read at startup and after each toggle).
    autostart_supported: bool,
    autostart_enabled: Arc<AtomicBool>,
}

impl RetypeDaemon {
    fn tray_state(&self, layout: Layout) -> TrayState {
        let usage = self.usage_state.lock().unwrap();
        let latest = &usage.latest_known_version;
        TrayState {
            enabled: self.enabled,
            layout_switching: self.config.layout_switching,
            minor_typo_correction: self.config.minor_typo_correction,
            toggle_hotkey: self.config.toggle_hotkey.clone(),
            layout: layout.as_str().to_uppercase(),
            correction_count: usage.correction_count,
            update_available: !latest.is_empty() && is_newer_version(latest, Some(VERSION)),
            latest_version: latest.clone(),
            ..Default::default()
        }
    }
}

impl Desktop {
    pub(super) fn new(daemon: &RetypeDaemon, layout: Layout) -> Self {
        let autostart_supported = crate::autostart::is_autostart_supported();
        let autostart_enabled = Arc::new(AtomicBool::new(
            autostart_supported && crate::autostart::is_autostart_enabled(),
        ));
        let mut initial = daemon.tray_state(layout);
        initial.autostart_supported = autostart_supported;
        initial.autostart_enabled = autostart_enabled.load(Ordering::SeqCst);
        let state = Arc::new(Mutex::new(initial));
        let autostart = autostart_enabled.clone();
        let snapshot = state.clone();
        let (toggle, actions) = mpsc::channel();
        let switching = toggle.clone();
        let typos = toggle.clone();
        let hotkey = toggle.clone();
        let quit = toggle.clone();
        let usage = daemon.usage_state.clone();
        let updates = usage.clone();
        let (notify, messages) = mpsc::channel();
        let ctrl = TrayController {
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
            open_accessibility_settings: None,
            set_report_hotkey: None,
            set_auto_report_on_edit: None,
            open_update_url: Some(Arc::new(move || {
                let url = usage.lock().unwrap().latest_download_url.clone();
                open_download_url((!url.is_empty()).then_some(url.as_str()));
            })),
            check_for_updates: Some(Arc::new(move || {
                let state = updates.clone();
                let notify = notify.clone();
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
        };
        let mut tray = TrayHandle::disabled();
        if daemon.config.tray_enabled {
            let mut handle = TrayHandle::new(Arc::new(ctrl));
            if handle.start() {
                eprintln!("[INFO] Taskbar tray icon active");
                tray = handle;
            }
        }
        Self {
            tray,
            state,
            actions,
            messages,
            autostart_supported,
            autostart_enabled,
        }
    }

    pub(super) fn tick(&mut self, daemon: &mut RetypeDaemon, layout: Layout) {
        self.tray.pump();
        for action in self.actions.try_iter() {
            daemon.apply_command(&action);
        }
        for msg in self.messages.try_iter() {
            self.tray.show_notification("Retype", &msg);
        }
        if std::mem::take(&mut daemon.pending_tray_shake) {
            self.tray.shake();
        }
        let mut next = daemon.tray_state(layout);
        next.autostart_supported = self.autostart_supported;
        next.autostart_enabled = self.autostart_enabled.load(Ordering::SeqCst);
        let mut state = self.state.lock().unwrap();
        if *state != next {
            *state = next;
            drop(state);
            self.tray.refresh();
        }
    }
}
