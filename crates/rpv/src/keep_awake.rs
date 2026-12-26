//! Display and system sleep inhibition while actively playing media.
//!
//! On Windows, uses `PowerCreateRequest` / `PowerSetRequest` / `PowerClearRequest` (with a
//! `SetThreadExecutionState` fallback if request creation fails) so playback prevents idle screen
//! blanking and system sleep even on an unfocused secondary monitor or audio-only playback. On
//! other platforms this is a lightweight state tracker.

/// Requested power-inhibition level for the current player state.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum KeepAwakeLevel {
    /// Allow both display idle timeout and system sleep.
    #[default]
    None,
    /// Prevent system sleep while allowing the display to turn off (minimized or audio-only).
    System,
    /// Keep both display and system awake (visible video playback or active open).
    DisplayAndSystem,
}

/// Computes the sleep-inhibition level required by the player's current state.
#[allow(clippy::too_many_arguments)]
pub fn desired_keep_awake(
    automated: bool,
    on_home: bool,
    pending_open: bool,
    has_playback: bool,
    audio_only: bool,
    paused: bool,
    stopped_at_end: bool,
    minimized: bool,
) -> KeepAwakeLevel {
    if automated || on_home {
        return KeepAwakeLevel::None;
    }
    if pending_open {
        return if minimized {
            KeepAwakeLevel::System
        } else {
            KeepAwakeLevel::DisplayAndSystem
        };
    }
    if !has_playback || paused || stopped_at_end {
        return KeepAwakeLevel::None;
    }
    if minimized || audio_only {
        return KeepAwakeLevel::System;
    }
    KeepAwakeLevel::DisplayAndSystem
}

/// Manages OS sleep-inhibition state across playback transitions and cleans up on drop.
#[derive(Default)]
pub struct KeepAwake {
    level: KeepAwakeLevel,
    #[cfg(windows)]
    win: win::HandleState,
    #[cfg(target_os = "linux")]
    linux: linux::HandleState,
}

impl KeepAwake {
    /// Creates a sleep inhibitor starting in [`KeepAwakeLevel::None`].
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns the currently applied inhibition level.
    pub fn level(&self) -> KeepAwakeLevel {
        self.level
    }

    /// Updates the OS sleep-inhibition level when it differs from the current level.
    pub fn set(&mut self, level: KeepAwakeLevel) {
        if self.level == level {
            return;
        }
        self.level = level;
        eprintln!("rpv: energia={level:?}");
        #[cfg(windows)]
        self.win.apply(level);
        #[cfg(target_os = "linux")]
        self.linux.apply(level);
    }
}

impl Drop for KeepAwake {
    fn drop(&mut self) {
        #[cfg(windows)]
        self.win.cleanup();
        #[cfg(target_os = "linux")]
        self.linux.cleanup();
    }
}

#[cfg(target_os = "linux")]
mod linux {
    use super::KeepAwakeLevel;
    use crate::dbus::{self, Decoder, Encoder, MSG_ERROR, MSG_METHOD_RETURN};
    use std::{
        io::Write,
        os::unix::net::UnixStream,
        sync::mpsc,
        thread::JoinHandle,
        time::Duration,
    };

    pub(super) enum Cmd {
        Set(KeepAwakeLevel),
        Stop,
    }

    #[derive(Default)]
    pub(super) struct HandleState {
        tx: Option<mpsc::Sender<Cmd>>,
        thread: Option<JoinHandle<()>>,
    }

    impl HandleState {
        pub(super) fn apply(&mut self, level: KeepAwakeLevel) {
            // Lazy spawn: automated runs and idle sessions never touch D-Bus.
            if self.tx.is_none() {
                if level == KeepAwakeLevel::None {
                    return;
                }
                let (tx, rx) = mpsc::channel();
                let sock_override = dbus::session_bus_path();
                if let Ok(handle) = std::thread::Builder::new()
                    .name("rpv-keep-awake".into())
                    .spawn(move || worker_loop(rx, sock_override))
                {
                    self.tx = Some(tx);
                    self.thread = Some(handle);
                }
            }
            if let Some(tx) = &self.tx {
                let _ = tx.send(Cmd::Set(level));
            }
        }

        pub(super) fn cleanup(&mut self) {
            if let Some(tx) = self.tx.take() {
                let _ = tx.send(Cmd::Stop);
            }
            if let Some(handle) = self.thread.take() {
                let _ = handle.join();
            }
        }
    }

    enum ActiveHold {
        Portal(String),
        ScreenSaver(u32),
    }

    #[allow(clippy::too_many_arguments)]
    fn call_wait_reply(
        stream: &mut UnixStream,
        serial: &mut u32,
        dest: &str,
        path: &str,
        iface: &str,
        member: &str,
        body_sig: Option<&str>,
        body: &[u8],
    ) -> Option<dbus::Message> {
        let s = *serial;
        *serial = serial.wrapping_add(1).max(1);
        let msg = dbus::build_method_call(s, dest, path, iface, member, body_sig, body);
        stream.write_all(&msg).ok()?;
        stream.flush().ok()?;
        for _ in 0..8 {
            let reply = dbus::read_message(stream).ok()?;
            if reply.reply_serial == Some(s) {
                return Some(reply);
            }
        }
        None
    }

    fn acquire_portal(
        stream: &mut UnixStream,
        serial: &mut u32,
        level: KeepAwakeLevel,
    ) -> Option<ActiveHold> {
        let flags: u32 = match level {
            KeepAwakeLevel::None => return None,
            KeepAwakeLevel::System => 4,           // Suspend
            KeepAwakeLevel::DisplayAndSystem => 12, // Suspend | Idle
        };
        let mut body = Encoder::new();
        body.string(""); // parent_window
        body.u32(flags);
        body.array(8, |a| {
            a.pad(8);
            a.string("reason");
            a.variant("s", |v| v.string("Playing media in rpv"));
        });
        let reply = call_wait_reply(
            stream,
            serial,
            "org.freedesktop.portal.Desktop",
            "/org/freedesktop/portal/desktop",
            "org.freedesktop.portal.Inhibit",
            "Inhibit",
            Some("sua{sv}"),
            &body.buf,
        )?;
        if reply.msg_type == MSG_ERROR || reply.msg_type != MSG_METHOD_RETURN {
            return None;
        }
        let mut d = Decoder::new(&reply.body, reply.le);
        let handle = d.string()?.to_owned();
        Some(ActiveHold::Portal(handle))
    }

    fn acquire_screensaver(
        stream: &mut UnixStream,
        serial: &mut u32,
    ) -> Option<ActiveHold> {
        let mut body = Encoder::new();
        body.string("rpv");
        body.string("Playing media in rpv");
        let reply = call_wait_reply(
            stream,
            serial,
            "org.freedesktop.ScreenSaver",
            "/org/freedesktop/ScreenSaver",
            "org.freedesktop.ScreenSaver",
            "Inhibit",
            Some("ss"),
            &body.buf,
        )?;
        if reply.msg_type == MSG_ERROR || reply.msg_type != MSG_METHOD_RETURN {
            return None;
        }
        let mut d = Decoder::new(&reply.body, reply.le);
        let cookie = d.u32()?;
        Some(ActiveHold::ScreenSaver(cookie))
    }

    fn release_hold(stream: &mut UnixStream, serial: &mut u32, hold: ActiveHold) {
        match hold {
            ActiveHold::Portal(handle) => {
                let _ = call_wait_reply(
                    stream,
                    serial,
                    "org.freedesktop.portal.Desktop",
                    &handle,
                    "org.freedesktop.portal.Request",
                    "Close",
                    None,
                    &[],
                );
            }
            ActiveHold::ScreenSaver(cookie) => {
                let mut body = Encoder::new();
                body.u32(cookie);
                let _ = call_wait_reply(
                    stream,
                    serial,
                    "org.freedesktop.ScreenSaver",
                    "/org/freedesktop/ScreenSaver",
                    "org.freedesktop.ScreenSaver",
                    "UnInhibit",
                    Some("u"),
                    &body.buf,
                );
            }
        }
    }

    pub(super) fn worker_loop(rx: mpsc::Receiver<Cmd>, sock_path: Option<String>) {
        let Some(path) = sock_path else {
            return;
        };
        let Ok(mut stream) = dbus::connect_unix_bus(&path, Duration::from_millis(200)) else {
            return;
        };
        let mut serial = 1u32;
        let _ = call_wait_reply(
            &mut stream,
            &mut serial,
            "org.freedesktop.DBus",
            "/org/freedesktop/DBus",
            "org.freedesktop.DBus",
            "Hello",
            None,
            &[],
        );

        let mut active: Option<ActiveHold> = None;
        let mut current_level = KeepAwakeLevel::None;
        while let Ok(first) = rx.recv() {
            let mut next = match first {
                Cmd::Stop => break,
                Cmd::Set(level) => level,
            };
            let mut stop_after = false;
            while let Ok(more) = rx.try_recv() {
                match more {
                    Cmd::Stop => {
                        stop_after = true;
                        break;
                    }
                    Cmd::Set(level) => next = level,
                }
            }
            if stop_after {
                break;
            }
            if next == current_level {
                continue;
            }
            if let Some(prev) = active.take() {
                release_hold(&mut stream, &mut serial, prev);
            }
            if next != KeepAwakeLevel::None {
                active = acquire_portal(&mut stream, &mut serial, next)
                    .or_else(|| acquire_screensaver(&mut stream, &mut serial));
            }
            current_level = next;
        }
        if let Some(prev) = active.take() {
            release_hold(&mut stream, &mut serial, prev);
        }
    }
}

#[cfg(windows)]
mod win {
    use super::KeepAwakeLevel;
    use std::ffi::c_void;

    type Handle = *mut c_void;
    type Bool = i32;

    const INVALID_HANDLE_VALUE: Handle = -1isize as Handle;
    const POWER_REQUEST_CONTEXT_VERSION: u32 = 0;
    const POWER_REQUEST_CONTEXT_SIMPLE_STRING: u32 = 1;

    const POWER_REQUEST_DISPLAY_REQUIRED: i32 = 0;
    const POWER_REQUEST_SYSTEM_REQUIRED: i32 = 1;
    const POWER_REQUEST_EXECUTION_REQUIRED: i32 = 3;

    const ES_SYSTEM_REQUIRED: u32 = 0x0000_0001;
    const ES_DISPLAY_REQUIRED: u32 = 0x0000_0002;
    const ES_CONTINUOUS: u32 = 0x8000_0000;

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct DetailedReason {
        localized_reason_module: *mut c_void,
        localized_reason_id: u32,
        reason_string_count: u32,
        reason_strings: *mut *mut u16,
    }

    #[repr(C)]
    union ReasonUnion {
        simple: *mut u16,
        detailed: DetailedReason,
    }

    #[repr(C)]
    struct ReasonContext {
        version: u32,
        flags: u32,
        reason: ReasonUnion,
    }

    const _: () = assert!(
        std::mem::size_of::<ReasonContext>() == 32 && std::mem::align_of::<ReasonContext>() == 8
    );

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn PowerCreateRequest(context: *const ReasonContext) -> Handle;
        fn PowerSetRequest(power_request: Handle, request_type: i32) -> Bool;
        fn PowerClearRequest(power_request: Handle, request_type: i32) -> Bool;
        fn CloseHandle(object: Handle) -> Bool;
        fn SetThreadExecutionState(es_flags: u32) -> u32;
    }

    fn valid_handle(handle: Handle) -> bool {
        !handle.is_null() && handle != INVALID_HANDLE_VALUE
    }

    pub(super) struct HandleState {
        handle: Handle,
        attempted: bool,
        display_set: bool,
        system_set: bool,
        execution_set: bool,
        fallback_active: bool,
    }

    impl Default for HandleState {
        fn default() -> Self {
            Self {
                handle: std::ptr::null_mut(),
                attempted: false,
                display_set: false,
                system_set: false,
                execution_set: false,
                fallback_active: false,
            }
        }
    }

    impl HandleState {
        fn ensure_handle(&mut self) -> Option<Handle> {
            if valid_handle(self.handle) {
                return Some(self.handle);
            }
            if self.attempted {
                return None;
            }
            self.attempted = true;
            let mut reason: Vec<u16> = "Playing media in rpv\0".encode_utf16().collect();
            let context = ReasonContext {
                version: POWER_REQUEST_CONTEXT_VERSION,
                flags: POWER_REQUEST_CONTEXT_SIMPLE_STRING,
                reason: ReasonUnion {
                    simple: reason.as_mut_ptr(),
                },
            };
            // SAFETY: `context` matches Windows x86_64 `REASON_CONTEXT` layout and `reason` is
            // NUL-terminated UTF-16 valid for the duration of the call.
            let handle = unsafe { PowerCreateRequest(&context) };
            if valid_handle(handle) {
                self.handle = handle;
                Some(handle)
            } else {
                None
            }
        }

        pub(super) fn apply(&mut self, level: KeepAwakeLevel) {
            let (want_display, want_system, want_execution) = match level {
                KeepAwakeLevel::None => (false, false, false),
                KeepAwakeLevel::System => (false, true, true),
                KeepAwakeLevel::DisplayAndSystem => (true, true, true),
            };

            if level == KeepAwakeLevel::None && !valid_handle(self.handle) {
                if self.fallback_active {
                    // SAFETY: clears thread execution state back to continuous baseline.
                    unsafe {
                        SetThreadExecutionState(ES_CONTINUOUS);
                    }
                    self.fallback_active = false;
                }
                return;
            }

            if let Some(handle) = self.ensure_handle() {
                if want_display && !self.display_set {
                    // SAFETY: `handle` is a valid power request handle and request type is valid.
                    if unsafe { PowerSetRequest(handle, POWER_REQUEST_DISPLAY_REQUIRED) } != 0 {
                        self.display_set = true;
                    }
                }
                if want_system && !self.system_set {
                    // SAFETY: `handle` is a valid power request handle.
                    if unsafe { PowerSetRequest(handle, POWER_REQUEST_SYSTEM_REQUIRED) } != 0 {
                        self.system_set = true;
                    }
                }
                if want_execution && !self.execution_set {
                    // `PowerRequestExecutionRequired` can fail on older Windows SKUs; non-fatal.
                    // SAFETY: `handle` is a valid power request handle.
                    if unsafe { PowerSetRequest(handle, POWER_REQUEST_EXECUTION_REQUIRED) } != 0 {
                        self.execution_set = true;
                    }
                }

                if !want_display && self.display_set {
                    // SAFETY: clears only a request type previously set on `handle`.
                    if unsafe { PowerClearRequest(handle, POWER_REQUEST_DISPLAY_REQUIRED) } != 0 {
                        self.display_set = false;
                    }
                }
                if !want_system && self.system_set {
                    // SAFETY: clears only a request type previously set on `handle`.
                    if unsafe { PowerClearRequest(handle, POWER_REQUEST_SYSTEM_REQUIRED) } != 0 {
                        self.system_set = false;
                    }
                }
                if !want_execution && self.execution_set {
                    // SAFETY: clears only a request type previously set on `handle`.
                    if unsafe { PowerClearRequest(handle, POWER_REQUEST_EXECUTION_REQUIRED) } != 0 {
                        self.execution_set = false;
                    }
                }
                return;
            }

            let flags = match level {
                KeepAwakeLevel::None => ES_CONTINUOUS,
                KeepAwakeLevel::System => ES_CONTINUOUS | ES_SYSTEM_REQUIRED,
                KeepAwakeLevel::DisplayAndSystem => {
                    ES_CONTINUOUS | ES_SYSTEM_REQUIRED | ES_DISPLAY_REQUIRED
                }
            };
            // SAFETY: updates the calling UI thread's execution state flags.
            unsafe {
                SetThreadExecutionState(flags);
            }
            self.fallback_active = level != KeepAwakeLevel::None;
        }

        pub(super) fn cleanup(&mut self) {
            if valid_handle(self.handle) {
                if self.display_set {
                    // SAFETY: clears active request before closing `handle`.
                    unsafe { PowerClearRequest(self.handle, POWER_REQUEST_DISPLAY_REQUIRED) };
                    self.display_set = false;
                }
                if self.system_set {
                    // SAFETY: clears active request before closing `handle`.
                    unsafe { PowerClearRequest(self.handle, POWER_REQUEST_SYSTEM_REQUIRED) };
                    self.system_set = false;
                }
                if self.execution_set {
                    // SAFETY: clears active request before closing `handle`.
                    unsafe { PowerClearRequest(self.handle, POWER_REQUEST_EXECUTION_REQUIRED) };
                    self.execution_set = false;
                }
                // SAFETY: `self.handle` is valid and owned exclusively by `HandleState`.
                unsafe { CloseHandle(self.handle) };
                self.handle = std::ptr::null_mut();
            }
            if self.fallback_active {
                // SAFETY: resets thread execution state on teardown.
                unsafe {
                    SetThreadExecutionState(ES_CONTINUOUS);
                }
                self.fallback_active = false;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn desired_keep_awake_covers_all_player_states() {
        // Automated runs and the home screen never inhibit sleep.
        assert_eq!(
            desired_keep_awake(true, false, false, true, false, false, false, false),
            KeepAwakeLevel::None
        );
        assert_eq!(
            desired_keep_awake(true, false, true, false, false, false, false, false),
            KeepAwakeLevel::None
        );
        assert_eq!(
            desired_keep_awake(false, true, false, true, false, false, false, false),
            KeepAwakeLevel::None
        );
        // Even if open_from_home left paused=true briefly during pending_open, keep awake.
        assert_eq!(
            desired_keep_awake(false, false, true, true, false, true, false, false),
            KeepAwakeLevel::DisplayAndSystem
        );
        assert_eq!(
            desired_keep_awake(false, false, true, false, false, false, false, true),
            KeepAwakeLevel::System
        );
        // No playback, paused, or stopped at end releases sleep inhibition.
        assert_eq!(
            desired_keep_awake(false, false, false, false, false, false, false, false),
            KeepAwakeLevel::None
        );
        assert_eq!(
            desired_keep_awake(false, false, false, true, false, true, false, false),
            KeepAwakeLevel::None
        );
        assert_eq!(
            desired_keep_awake(false, false, false, true, false, false, true, false),
            KeepAwakeLevel::None
        );
        // Minimized or audio-only keeps system awake without forcing the display on.
        assert_eq!(
            desired_keep_awake(false, false, false, true, false, false, false, true),
            KeepAwakeLevel::System
        );
        assert_eq!(
            desired_keep_awake(false, false, false, true, true, false, false, false),
            KeepAwakeLevel::System
        );
        assert_eq!(
            desired_keep_awake(false, false, false, true, true, false, false, true),
            KeepAwakeLevel::System
        );
        // Playing visible video (including unfocused on 2nd monitor or during ui.next)
        // keeps both display and system awake.
        assert_eq!(
            desired_keep_awake(false, false, false, true, false, false, false, false),
            KeepAwakeLevel::DisplayAndSystem
        );
    }

    #[test]
    fn keep_awake_tracks_level_transitions_cleanly() {
        let mut ka = KeepAwake::new();
        assert_eq!(ka.level(), KeepAwakeLevel::None);
        ka.set(KeepAwakeLevel::DisplayAndSystem);
        assert_eq!(ka.level(), KeepAwakeLevel::DisplayAndSystem);
        ka.set(KeepAwakeLevel::System);
        assert_eq!(ka.level(), KeepAwakeLevel::System);
        ka.set(KeepAwakeLevel::None);
        assert_eq!(ka.level(), KeepAwakeLevel::None);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn linux_keep_awake_sends_portal_inhibit_and_closes_on_drop() {
        use crate::dbus;
        use std::io::Write;
        use std::os::unix::net::UnixListener;
        use std::sync::{Arc, Mutex};

        let dir = std::env::temp_dir().join(format!(
            "rpv-ka-test-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let sock = dir.join("bus");
        let listener = UnixListener::bind(&sock).unwrap();
        type SeenCall = (Option<String>, Option<String>, Option<u32>);
        let seen: Arc<Mutex<Vec<SeenCall>>> = Arc::new(Mutex::new(Vec::new()));
        let seen_bg = seen.clone();

        let server = std::thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            let _ = dbus::read_line(&mut stream).unwrap();
            stream.write_all(b"OK 0123456789abcdef\r\n").unwrap();
            let _ = dbus::read_line(&mut stream).unwrap();
            let mut reply_serial = 100u32;
            while let Ok(msg) = dbus::read_message(&mut stream) {
                let mut flags = None;
                if msg.member.as_deref() == Some("Inhibit") {
                    let mut d = dbus::Decoder::new(&msg.body, msg.le);
                    let _ = d.string();
                    flags = d.u32();
                }
                seen_bg
                    .lock()
                    .unwrap()
                    .push((msg.iface.clone(), msg.member.clone(), flags));
                match msg.member.as_deref() {
                    Some("Hello") => {
                        let mut b = dbus::Encoder::new();
                        b.string(":1.42");
                        let r = dbus::build_method_return(
                            reply_serial,
                            msg.serial,
                            None,
                            Some("s"),
                            &b.buf,
                        );
                        let _ = stream.write_all(&r);
                    }
                    Some("Inhibit") => {
                        let mut b = dbus::Encoder::new();
                        b.object_path("/org/freedesktop/portal/desktop/request/1_42/t1");
                        let r = dbus::build_method_return(
                            reply_serial,
                            msg.serial,
                            None,
                            Some("o"),
                            &b.buf,
                        );
                        let _ = stream.write_all(&r);
                    }
                    Some("Close") => {
                        let r = dbus::build_method_return(
                            reply_serial,
                            msg.serial,
                            None,
                            None,
                            &[],
                        );
                        let _ = stream.write_all(&r);
                        break;
                    }
                    _ => {}
                }
                reply_serial += 1;
            }
        });

        let (tx, rx) = std::sync::mpsc::channel();
        let sock_str = sock.to_string_lossy().into_owned();
        let worker = std::thread::spawn(move || linux::worker_loop(rx, Some(sock_str)));
        tx.send(linux::Cmd::Set(KeepAwakeLevel::System)).unwrap();
        std::thread::sleep(std::time::Duration::from_millis(50));
        drop(tx);
        worker.join().unwrap();
        server.join().unwrap();

        let log = seen.lock().unwrap();
        assert!(log.iter().any(|(i, m, f)| {
            i.as_deref() == Some("org.freedesktop.portal.Inhibit")
                && m.as_deref() == Some("Inhibit")
                && *f == Some(4)
        }));
        assert!(log.iter().any(|(i, m, _)| {
            i.as_deref() == Some("org.freedesktop.portal.Request") && m.as_deref() == Some("Close")
        }));
        let _ = std::fs::remove_dir_all(&dir);
    }
}
