use camface_core::NotificationConfig;
use log::{debug, info, warn};
use std::collections::HashMap;
use std::env;
use std::fs;
use std::path::Path;
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

pub struct Notifier {
    cooldown: Duration,
    last_sent: HashMap<String, Instant>,
    enabled: bool,
    min_confidence: f32,
    notify_unknown: bool,
    expire_ms: u32,
}

impl Notifier {
    pub fn new(cfg: &NotificationConfig) -> Self {
        Self {
            cooldown: Duration::from_secs(cfg.cooldown_secs),
            last_sent: HashMap::new(),
            enabled: cfg.enabled,
            min_confidence: cfg.min_confidence,
            notify_unknown: cfg.notify_unknown,
            expire_ms: cfg.expire_ms,
        }
    }

    pub fn can_notify(&mut self, key: &str, now: Instant) -> bool {
        match self.last_sent.get(key) {
            Some(&prev) if now.duration_since(prev) < self.cooldown => false,
            _ => {
                self.last_sent.insert(key.to_string(), now);
                true
            }
        }
    }

    pub fn notify_person(
        &mut self,
        name: &str,
        similarity: f32,
        camera_name: &str,
        emotion: Option<(&str, f32)>,
        crop_abs_path: Option<&Path>,
    ) {
        if !self.enabled || similarity < self.min_confidence {
            return;
        }
        let now = Instant::now();
        let key = format!("person:{name}");
        if !self.can_notify(&key, now) {
            debug!("notification suppressed by cooldown for '{name}'");
            return;
        }
        let summary = format!("Person Identified: {name}");
        let body = format_person_body(similarity, camera_name, emotion);
        send_desktop_notification(&summary, &body, crop_abs_path, self.expire_ms);
    }

    pub fn notify_unknown(&mut self, cluster_id: i64, camera_name: &str, crop_abs_path: Option<&Path>) {
        if !self.enabled || !self.notify_unknown {
            return;
        }
        let now = Instant::now();
        let key = format!("cluster:{cluster_id}");
        if !self.can_notify(&key, now) {
            return;
        }
        let summary = format!("New Unknown Face (Cluster #{cluster_id})");
        let body = format!("Captured on {camera_name} · Open CaM UI to label");
        send_desktop_notification(&summary, &body, crop_abs_path, self.expire_ms);
    }
}

pub fn send_desktop_notification(
    summary: &str,
    body: &str,
    icon_path: Option<&Path>,
    expire_ms: u32,
) {
    let summary = summary.to_string();
    let body = body.to_string();
    // Notification daemons often ignore relative paths; canonicalize to an absolute path.
    let icon = icon_path
        .filter(|p| p.exists())
        .map(|p| fs::canonicalize(p).unwrap_or_else(|_| p.to_path_buf()));

    // Spawn on a tiny detached thread and wait() so notify-send never stalls capture and leaves no zombies.
    std::thread::spawn(move || {
        let mut cmd = Command::new("notify-send");
        cmd.arg("--app-name=CaM")
            .arg(format!("--expire-time={expire_ms}"))
            .arg("--urgency=normal");
        if let Some(ref ic) = icon {
            cmd.arg("--icon").arg(ic);
        }
        cmd.arg(&summary)
            .arg(&body)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::piped());

        // When launched via systemd --user without imported graphical env, locate the user DBus socket.
        if env::var_os("DBUS_SESSION_BUS_ADDRESS").is_none() {
            let xdg = env::var("XDG_RUNTIME_DIR").unwrap_or_else(|_| {
                let uid = current_uid();
                format!("/run/user/{uid}")
            });
            let bus = format!("{xdg}/bus");
            if Path::new(&bus).exists() {
                cmd.env("XDG_RUNTIME_DIR", &xdg);
                cmd.env("DBUS_SESSION_BUS_ADDRESS", format!("unix:path={bus}"));
            }
        }
        if env::var_os("DISPLAY").is_none()
            && env::var_os("WAYLAND_DISPLAY").is_none()
            && Path::new("/tmp/.X11-unix/X0").exists()
        {
            cmd.env("DISPLAY", ":0");
        }

        match cmd.output() {
            Ok(out) if out.status.success() => {
                info!("notification sent: {summary}");
            }
            Ok(out) => {
                let stderr = String::from_utf8_lossy(&out.stderr);
                warn!(
                    "notify-send failed ({}): {}",
                    out.status,
                    stderr.trim()
                );
            }
            Err(e) => warn!("failed to run notify-send: {e}"),
        }
    });
}

pub fn format_person_body(
    similarity: f32,
    camera_name: &str,
    emotion: Option<(&str, f32)>,
) -> String {
    let pct = (similarity * 100.0).clamp(0.0, 100.0);
    match emotion {
        Some((label, score)) => {
            let epct = (score * 100.0).clamp(0.0, 100.0);
            format!("Match: {pct:.0}% · {label} ({epct:.0}%) · Seen on {camera_name}")
        }
        None => format!("Match: {pct:.0}% · Seen on {camera_name}"),
    }
}

fn current_uid() -> u32 {
    unsafe extern "C" {
        fn getuid() -> u32;
    }
    unsafe { getuid() }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cooldown_suppresses_repeat_alerts() {
        let cfg = NotificationConfig {
            cooldown_secs: 60,
            ..Default::default()
        };
        let mut n = Notifier::new(&cfg);
        let t0 = Instant::now();
        assert!(n.can_notify("person:Alice", t0));
        assert!(!n.can_notify("person:Alice", t0 + Duration::from_secs(30)));
        assert!(n.can_notify("person:Alice", t0 + Duration::from_secs(61)));
        assert!(n.can_notify("person:Bob", t0 + Duration::from_secs(10)));
    }

    #[test]
    fn format_person_body_includes_emotion_when_present() {
        let with = format_person_body(0.84, "W100", Some(("Happiness", 0.78)));
        assert_eq!(with, "Match: 84% · Happiness (78%) · Seen on W100");
        let without = format_person_body(0.84, "W100", None);
        assert_eq!(without, "Match: 84% · Seen on W100");
    }
}
