//! Pure-Rust MPRIS2 D-Bus service (`org.mpris.MediaPlayer2.rpv`) built over [`crate::dbus`].

use crate::dbus::{self, Decoder, Encoder, MSG_ERROR, MSG_METHOD_CALL, MSG_METHOD_RETURN, Message};
use crate::media_control::{MediaCommand, MediaSnapshot};
use std::{
    io::{self, Write},
    os::unix::{
        io::{AsRawFd, FromRawFd, OwnedFd},
        net::UnixStream,
    },
    sync::{Arc, Mutex},
    thread::JoinHandle,
    time::Duration,
};

const OBJECT_PATH: &str = "/org/mpris/MediaPlayer2";
const IFACE_ROOT: &str = "org.mpris.MediaPlayer2";
const IFACE_PLAYER: &str = "org.mpris.MediaPlayer2.Player";
const IFACE_PROPS: &str = "org.freedesktop.DBus.Properties";
const IFACE_INTROSPECT: &str = "org.freedesktop.DBus.Introspectable";
const PRIMARY_NAME: &str = "org.mpris.MediaPlayer2.rpv";

const INTROSPECT_XML: &str = r#"<!DOCTYPE node PUBLIC "-//freedesktop//DTD D-BUS Object Introspection 1.0//EN"
 "http://www.freedesktop.org/standards/dbus/1.0/introspect.dtd">
<node>
  <interface name="org.freedesktop.DBus.Introspectable">
    <method name="Introspect"><arg name="data" type="s" direction="out"/></method>
  </interface>
  <interface name="org.freedesktop.DBus.Properties">
    <method name="Get">
      <arg name="interface" type="s" direction="in"/>
      <arg name="property" type="s" direction="in"/>
      <arg name="value" type="v" direction="out"/>
    </method>
    <method name="GetAll">
      <arg name="interface" type="s" direction="in"/>
      <arg name="properties" type="a{sv}" direction="out"/>
    </method>
    <method name="Set">
      <arg name="interface" type="s" direction="in"/>
      <arg name="property" type="s" direction="in"/>
      <arg name="value" type="v" direction="in"/>
    </method>
    <signal name="PropertiesChanged">
      <arg name="interface" type="s"/>
      <arg name="changed" type="a{sv}"/>
      <arg name="invalidated" type="as"/>
    </signal>
  </interface>
  <interface name="org.mpris.MediaPlayer2">
    <method name="Raise"/>
    <method name="Quit"/>
    <property name="CanQuit" type="b" access="read"/>
    <property name="CanRaise" type="b" access="read"/>
    <property name="HasTrackList" type="b" access="read"/>
    <property name="Identity" type="s" access="read"/>
    <property name="DesktopEntry" type="s" access="read"/>
    <property name="SupportedUriSchemes" type="as" access="read"/>
    <property name="SupportedMimeTypes" type="as" access="read"/>
  </interface>
  <interface name="org.mpris.MediaPlayer2.Player">
    <method name="Next"/>
    <method name="Previous"/>
    <method name="Pause"/>
    <method name="PlayPause"/>
    <method name="Stop"/>
    <method name="Play"/>
    <method name="Seek"><arg name="Offset" type="x" direction="in"/></method>
    <method name="SetPosition">
      <arg name="TrackId" type="o" direction="in"/>
      <arg name="Position" type="x" direction="in"/>
    </method>
    <signal name="Seeked"><arg name="Position" type="x"/></signal>
    <property name="PlaybackStatus" type="s" access="read"/>
    <property name="Rate" type="d" access="readwrite"/>
    <property name="Metadata" type="a{sv}" access="read"/>
    <property name="Volume" type="d" access="readwrite"/>
    <property name="Position" type="x" access="read"/>
    <property name="MinimumRate" type="d" access="read"/>
    <property name="MaximumRate" type="d" access="read"/>
    <property name="CanGoNext" type="b" access="read"/>
    <property name="CanGoPrevious" type="b" access="read"/>
    <property name="CanPlay" type="b" access="read"/>
    <property name="CanPause" type="b" access="read"/>
    <property name="CanSeek" type="b" access="read"/>
    <property name="CanControl" type="b" access="read"/>
  </interface>
</node>"#;

struct Shared {
    snapshot: MediaSnapshot,
    dirty: bool,
    pending_seek: Option<i64>,
    stop: bool,
}

/// Active MPRIS2 D-Bus server thread. Dropping shuts down promptly (`< 50 ms`).
pub struct MprisServer {
    shared: Arc<Mutex<Shared>>,
    wake_w: OwnedFd,
    thread: Option<JoinHandle<()>>,
}

impl MprisServer {
    pub fn start(on_command: impl Fn(MediaCommand) + Send + Sync + 'static) -> io::Result<Self> {
        let sock_path = dbus::session_bus_path().ok_or_else(|| {
            io::Error::new(io::ErrorKind::NotFound, "session D-Bus address not found")
        })?;
        Self::start_on_bus(sock_path, on_command)
    }

    pub fn start_on_bus(
        sock_path: String,
        on_command: impl Fn(MediaCommand) + Send + Sync + 'static,
    ) -> io::Result<Self> {
        let mut fds = [0; 2];
        // SAFETY: valid 2-element fd array passed to pipe().
        if unsafe { libc::pipe(fds.as_mut_ptr()) } != 0 {
            return Err(io::Error::last_os_error());
        }
        // SAFETY: pipe returned two valid owned descriptors.
        let wake_r = unsafe { OwnedFd::from_raw_fd(fds[0]) };
        let wake_w = unsafe { OwnedFd::from_raw_fd(fds[1]) };

        let shared = Arc::new(Mutex::new(Shared {
            snapshot: MediaSnapshot::default(),
            dirty: false,
            pending_seek: None,
            stop: false,
        }));
        let shared_bg = shared.clone();

        let thread = std::thread::Builder::new()
            .name("rpv-mpris".into())
            .spawn(move || run_loop(sock_path, shared_bg, wake_r, on_command))?;

        Ok(Self {
            shared,
            wake_w,
            thread: Some(thread),
        })
    }

    pub fn update(&self, snapshot: &MediaSnapshot) {
        let notify = {
            let mut s = self.shared.lock().unwrap_or_else(|e| e.into_inner());
            let changed_meta = s.snapshot.status != snapshot.status
                || s.snapshot.title != snapshot.title
                || s.snapshot.subtitle != snapshot.subtitle
                || s.snapshot.track_id != snapshot.track_id
                || s.snapshot.duration_us != snapshot.duration_us
                || (s.snapshot.volume - snapshot.volume).abs() > 0.005
                || (s.snapshot.rate - snapshot.rate).abs() > 0.005
                || s.snapshot.can_go_next != snapshot.can_go_next
                || s.snapshot.can_go_previous != snapshot.can_go_previous
                || s.snapshot.can_seek != snapshot.can_seek;
            s.snapshot = snapshot.clone();
            if changed_meta {
                s.dirty = true;
            }
            changed_meta
        };
        if notify {
            self.poke();
        }
    }

    pub fn emit_seeked(&self, position_us: i64) {
        {
            let mut s = self.shared.lock().unwrap_or_else(|e| e.into_inner());
            s.snapshot.position_us = position_us;
            s.pending_seek = Some(position_us);
        }
        self.poke();
    }

    fn poke(&self) {
        let b = [1u8; 1];
        // SAFETY: writing one byte to the live pipe fd wakes the poll loop.
        unsafe {
            libc::write(self.wake_w.as_raw_fd(), b.as_ptr().cast(), 1);
        }
    }
}

impl Drop for MprisServer {
    fn drop(&mut self) {
        {
            let mut s = self.shared.lock().unwrap_or_else(|e| e.into_inner());
            s.stop = true;
        }
        self.poke();
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn send_and_wait(
    stream: &mut UnixStream,
    serial: &mut u32,
    dest: &str,
    path: &str,
    iface: &str,
    member: &str,
    sig: Option<&str>,
    body: &[u8],
) -> Option<Message> {
    let s = *serial;
    *serial = serial.wrapping_add(1).max(1);
    let wire = dbus::build_method_call(s, dest, path, iface, member, sig, body);
    stream.write_all(&wire).ok()?;
    stream.flush().ok()?;
    for _ in 0..8 {
        let msg = dbus::read_message(stream).ok()?;
        if msg.reply_serial == Some(s) {
            return Some(msg);
        }
    }
    None
}

fn request_bus_name(stream: &mut UnixStream, serial: &mut u32, name: &str) -> bool {
    let mut body = Encoder::new();
    body.string(name);
    body.u32(4); // DBUS_NAME_FLAG_DO_NOT_QUEUE
    let Some(reply) = send_and_wait(
        stream,
        serial,
        "org.freedesktop.DBus",
        "/org/freedesktop/DBus",
        "org.freedesktop.DBus",
        "RequestName",
        Some("su"),
        &body.buf,
    ) else {
        return false;
    };
    if reply.msg_type != MSG_METHOD_RETURN || reply.msg_type == MSG_ERROR {
        return false;
    }
    let mut d = Decoder::new(&reply.body, reply.le);
    d.u32() == Some(1) // PRIMARY_OWNER
}

fn write_metadata(e: &mut Encoder, snap: &MediaSnapshot) {
    e.array(8, |a| {
        a.struct_8(|d| {
            d.string("mpris:trackid");
            d.variant("o", |v| v.object_path(&snap.track_id));
        });
        if snap.duration_us > 0 {
            a.struct_8(|d| {
                d.string("mpris:length");
                d.variant("x", |v| v.i64(snap.duration_us));
            });
        }
        if !snap.title.is_empty() {
            a.struct_8(|d| {
                d.string("xesam:title");
                d.variant("s", |v| v.string(&snap.title));
            });
        }
        if let Some(sub) = &snap.subtitle
            && !sub.is_empty()
        {
            a.struct_8(|d| {
                d.string("xesam:artist");
                d.variant("as", |v| {
                    v.array(4, |arr| arr.string(sub));
                });
            });
        }
    });
}

fn write_root_prop(e: &mut Encoder, prop: &str) -> bool {
    match prop {
        "CanQuit" | "CanRaise" => e.variant("b", |v| v.bool_u32(true)),
        "HasTrackList" => e.variant("b", |v| v.bool_u32(false)),
        "Identity" => e.variant("s", |v| v.string("RPV")),
        "DesktopEntry" => e.variant("s", |v| v.string("rpv")),
        "SupportedUriSchemes" => e.variant("as", |v| v.array(4, |a| a.string("file"))),
        "SupportedMimeTypes" => e.variant("as", |v| {
            v.array(4, |a| {
                for m in ["video/x-matroska", "video/mp4", "audio/flac", "audio/mpeg"] {
                    a.string(m);
                }
            });
        }),
        _ => return false,
    }
    true
}

fn write_player_prop(e: &mut Encoder, prop: &str, snap: &MediaSnapshot) -> bool {
    match prop {
        "PlaybackStatus" => e.variant("s", |v| v.string(snap.status.as_mpris())),
        "Rate" => e.variant("d", |v| v.f64(snap.rate)),
        "Metadata" => e.variant("a{sv}", |v| write_metadata(v, snap)),
        "Volume" => e.variant("d", |v| v.f64(snap.volume)),
        "Position" => e.variant("x", |v| v.i64(snap.position_us)),
        "MinimumRate" => e.variant("d", |v| v.f64(0.25)),
        "MaximumRate" => e.variant("d", |v| v.f64(4.0)),
        "CanGoNext" => e.variant("b", |v| v.bool_u32(snap.can_go_next)),
        "CanGoPrevious" => e.variant("b", |v| v.bool_u32(snap.can_go_previous)),
        "CanPlay" | "CanPause" | "CanControl" => e.variant("b", |v| v.bool_u32(true)),
        "CanSeek" => e.variant("b", |v| v.bool_u32(snap.can_seek)),
        _ => return false,
    }
    true
}

fn write_props_changed(
    stream: &mut UnixStream,
    serial: &mut u32,
    snap: &MediaSnapshot,
) -> io::Result<()> {
    let mut body = Encoder::new();
    body.string(IFACE_PLAYER);
    body.array(8, |a| {
        for prop in [
            "PlaybackStatus",
            "Rate",
            "Metadata",
            "Volume",
            "CanGoNext",
            "CanGoPrevious",
            "CanSeek",
        ] {
            a.struct_8(|d| {
                d.string(prop);
                let _ = write_player_prop(d, prop, snap);
            });
        }
    });
    body.array(4, |_| {});
    let s = *serial;
    *serial = serial.wrapping_add(1).max(1);
    let wire = dbus::build_signal(
        s,
        OBJECT_PATH,
        IFACE_PROPS,
        "PropertiesChanged",
        Some("sa{sv}as"),
        &body.buf,
    );
    stream.write_all(&wire)?;
    stream.flush()
}

fn handle_call(
    stream: &mut UnixStream,
    serial: &mut u32,
    msg: &Message,
    shared: &Arc<Mutex<Shared>>,
    on_command: &(impl Fn(MediaCommand) + Send + Sync + 'static),
) {
    let dest = msg.sender.as_deref();
    let reply_empty = |stream: &mut UnixStream, serial: &mut u32| {
        let s = *serial;
        *serial = serial.wrapping_add(1).max(1);
        let wire = dbus::build_method_return(s, msg.serial, dest, None, &[]);
        let _ = stream.write_all(&wire);
        let _ = stream.flush();
    };
    let reply_err = |stream: &mut UnixStream, serial: &mut u32, name: &str, text: &str| {
        let s = *serial;
        *serial = serial.wrapping_add(1).max(1);
        let wire = dbus::build_error(s, msg.serial, dest, name, text);
        let _ = stream.write_all(&wire);
        let _ = stream.flush();
    };

    if msg.path.as_deref() != Some(OBJECT_PATH) {
        reply_err(
            stream,
            serial,
            "org.freedesktop.DBus.Error.UnknownObject",
            "unknown object path",
        );
        return;
    }

    match (msg.iface.as_deref(), msg.member.as_deref()) {
        (Some(IFACE_INTROSPECT), Some("Introspect")) => {
            let mut body = Encoder::new();
            body.string(INTROSPECT_XML);
            let s = *serial;
            *serial = serial.wrapping_add(1).max(1);
            let wire = dbus::build_method_return(s, msg.serial, dest, Some("s"), &body.buf);
            let _ = stream.write_all(&wire);
            let _ = stream.flush();
        }
        (Some(IFACE_PROPS), Some("Get")) => {
            let mut d = Decoder::new(&msg.body, msg.le);
            let (Some(iface), Some(prop)) = (d.string(), d.string()) else {
                reply_err(
                    stream,
                    serial,
                    "org.freedesktop.DBus.Error.InvalidArgs",
                    "expected (ss)",
                );
                return;
            };
            let snap = shared
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .snapshot
                .clone();
            let mut body = Encoder::new();
            let ok = match iface {
                IFACE_ROOT => write_root_prop(&mut body, prop),
                IFACE_PLAYER => write_player_prop(&mut body, prop, &snap),
                _ => false,
            };
            if ok {
                let s = *serial;
                *serial = serial.wrapping_add(1).max(1);
                let wire = dbus::build_method_return(s, msg.serial, dest, Some("v"), &body.buf);
                let _ = stream.write_all(&wire);
                let _ = stream.flush();
            } else {
                reply_err(
                    stream,
                    serial,
                    "org.freedesktop.DBus.Error.UnknownProperty",
                    prop,
                );
            }
        }
        (Some(IFACE_PROPS), Some("GetAll")) => {
            let mut d = Decoder::new(&msg.body, msg.le);
            let Some(iface) = d.string() else {
                reply_err(
                    stream,
                    serial,
                    "org.freedesktop.DBus.Error.InvalidArgs",
                    "expected (s)",
                );
                return;
            };
            let snap = shared
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .snapshot
                .clone();
            let mut body = Encoder::new();
            match iface {
                IFACE_ROOT => body.array(8, |a| {
                    for prop in [
                        "CanQuit",
                        "CanRaise",
                        "HasTrackList",
                        "Identity",
                        "DesktopEntry",
                        "SupportedUriSchemes",
                        "SupportedMimeTypes",
                    ] {
                        a.struct_8(|e| {
                            e.string(prop);
                            let _ = write_root_prop(e, prop);
                        });
                    }
                }),
                IFACE_PLAYER => body.array(8, |a| {
                    for prop in [
                        "PlaybackStatus",
                        "Rate",
                        "Metadata",
                        "Volume",
                        "Position",
                        "MinimumRate",
                        "MaximumRate",
                        "CanGoNext",
                        "CanGoPrevious",
                        "CanPlay",
                        "CanPause",
                        "CanSeek",
                        "CanControl",
                    ] {
                        a.struct_8(|e| {
                            e.string(prop);
                            let _ = write_player_prop(e, prop, &snap);
                        });
                    }
                }),
                _ => body.array(8, |_| {}),
            }
            let s = *serial;
            *serial = serial.wrapping_add(1).max(1);
            let wire = dbus::build_method_return(s, msg.serial, dest, Some("a{sv}"), &body.buf);
            let _ = stream.write_all(&wire);
            let _ = stream.flush();
        }
        (Some(IFACE_PROPS), Some("Set")) => {
            let mut d = Decoder::new(&msg.body, msg.le);
            let (Some(iface), Some(prop), Some(sig)) = (d.string(), d.string(), d.signature())
            else {
                reply_err(
                    stream,
                    serial,
                    "org.freedesktop.DBus.Error.InvalidArgs",
                    "expected (ssv)",
                );
                return;
            };
            if iface == IFACE_PLAYER
                && sig == "d"
                && let Some(val) = d.f64()
                && val.is_finite()
            {
                match prop {
                    "Volume" => on_command(MediaCommand::SetVolume(val.clamp(0.0, 1.5))),
                    "Rate" => on_command(MediaCommand::SetRate(val.clamp(0.25, 4.0))),
                    _ => {}
                }
            }
            reply_empty(stream, serial);
        }
        (Some(IFACE_ROOT), Some("Raise")) => {
            on_command(MediaCommand::Raise);
            reply_empty(stream, serial);
        }
        (Some(IFACE_ROOT), Some("Quit")) => {
            on_command(MediaCommand::Quit);
            reply_empty(stream, serial);
        }
        (Some(IFACE_PLAYER), Some("Play")) => {
            on_command(MediaCommand::Play);
            reply_empty(stream, serial);
        }
        (Some(IFACE_PLAYER), Some("Pause")) => {
            on_command(MediaCommand::Pause);
            reply_empty(stream, serial);
        }
        (Some(IFACE_PLAYER), Some("PlayPause")) => {
            on_command(MediaCommand::PlayPause);
            reply_empty(stream, serial);
        }
        (Some(IFACE_PLAYER), Some("Stop")) => {
            on_command(MediaCommand::Stop);
            reply_empty(stream, serial);
        }
        (Some(IFACE_PLAYER), Some("Next")) => {
            on_command(MediaCommand::Next);
            reply_empty(stream, serial);
        }
        (Some(IFACE_PLAYER), Some("Previous")) => {
            on_command(MediaCommand::Previous);
            reply_empty(stream, serial);
        }
        (Some(IFACE_PLAYER), Some("Seek")) => {
            let mut d = Decoder::new(&msg.body, msg.le);
            if let Some(offset_us) = d.i64() {
                on_command(MediaCommand::SeekRelativeUs(offset_us));
            }
            reply_empty(stream, serial);
        }
        (Some(IFACE_PLAYER), Some("SetPosition")) => {
            let mut d = Decoder::new(&msg.body, msg.le);
            if let (Some(track_id), Some(pos_us)) = (d.string(), d.i64()) {
                let current_track = shared
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .snapshot
                    .track_id
                    .clone();
                if track_id == current_track {
                    on_command(MediaCommand::SetPositionUs(pos_us.max(0)));
                }
            }
            reply_empty(stream, serial);
        }
        _ => {
            reply_err(
                stream,
                serial,
                "org.freedesktop.DBus.Error.UnknownMethod",
                "unknown method",
            );
        }
    }
}

fn run_loop(
    sock_path: String,
    shared: Arc<Mutex<Shared>>,
    wake_r: OwnedFd,
    on_command: impl Fn(MediaCommand) + Send + Sync + 'static,
) {
    let Ok(mut stream) = dbus::connect_unix_bus(&sock_path, Duration::from_millis(250)) else {
        return;
    };
    let mut serial = 1u32;
    if send_and_wait(
        &mut stream,
        &mut serial,
        "org.freedesktop.DBus",
        "/org/freedesktop/DBus",
        "org.freedesktop.DBus",
        "Hello",
        None,
        &[],
    )
    .is_none()
    {
        return;
    }
    if !request_bus_name(&mut stream, &mut serial, PRIMARY_NAME) {
        let fallback = format!("{PRIMARY_NAME}.instance{}", std::process::id());
        let _ = request_bus_name(&mut stream, &mut serial, &fallback);
    }

    let mut pfds = [
        libc::pollfd {
            fd: stream.as_raw_fd(),
            events: libc::POLLIN,
            revents: 0,
        },
        libc::pollfd {
            fd: wake_r.as_raw_fd(),
            events: libc::POLLIN,
            revents: 0,
        },
    ];
    let mut drain = [0u8; 64];
    loop {
        // SAFETY: pfds contains two valid live file descriptors.
        let rc = unsafe { libc::poll(pfds.as_mut_ptr(), 2, -1) };
        if rc < 0 {
            if io::Error::last_os_error().kind() == io::ErrorKind::Interrupted {
                continue;
            }
            break;
        }
        if pfds[1].revents & libc::POLLIN != 0 {
            // SAFETY: draining the non-critical wake pipe buffer.
            unsafe {
                libc::read(wake_r.as_raw_fd(), drain.as_mut_ptr().cast(), drain.len());
            }
        }
        let (stop, emit_snap, seek_pos) = {
            let mut s = shared.lock().unwrap_or_else(|e| e.into_inner());
            let snap = if s.dirty {
                s.dirty = false;
                Some(s.snapshot.clone())
            } else {
                None
            };
            (s.stop, snap, s.pending_seek.take())
        };
        if stop {
            break;
        }
        if let Some(snap) = emit_snap {
            let _ = write_props_changed(&mut stream, &mut serial, &snap);
        }
        if let Some(pos_us) = seek_pos {
            let mut body = Encoder::new();
            body.i64(pos_us);
            let s = serial;
            serial = serial.wrapping_add(1).max(1);
            let wire =
                dbus::build_signal(s, OBJECT_PATH, IFACE_PLAYER, "Seeked", Some("x"), &body.buf);
            let _ = stream.write_all(&wire);
            let _ = stream.flush();
        }
        if pfds[0].revents & (libc::POLLHUP | libc::POLLERR) != 0
            && pfds[0].revents & libc::POLLIN == 0
        {
            break;
        }
        if pfds[0].revents & libc::POLLIN != 0 {
            match dbus::read_message(&mut stream) {
                Ok(msg) if msg.msg_type == MSG_METHOD_CALL => {
                    handle_call(&mut stream, &mut serial, &msg, &shared, &on_command);
                }
                Ok(_) => {}
                Err(e)
                    if matches!(
                        e.kind(),
                        io::ErrorKind::WouldBlock
                            | io::ErrorKind::TimedOut
                            | io::ErrorKind::Interrupted
                    ) => {}
                Err(_) => break,
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::media_control::PlaybackStatus;
    use std::os::unix::net::UnixListener;
    use std::sync::mpsc;

    #[test]
    fn mock_bus_serves_mpris_getall_pause_play_seek_and_quit() {
        let dir = std::env::temp_dir().join(format!(
            "rpv-mpris-test-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let sock = dir.join("bus");
        let listener = UnixListener::bind(&sock).unwrap();
        let (cmd_tx, cmd_rx) = mpsc::channel();
        let (done_tx, done_rx) = mpsc::channel();

        let bus = std::thread::spawn(move || {
            let (mut s, _) = listener.accept().unwrap();
            let _ = dbus::read_line(&mut s).unwrap();
            s.write_all(b"OK deadbeef\r\n").unwrap();
            let _ = dbus::read_line(&mut s).unwrap();

            // Answer Hello
            let hello = dbus::read_message(&mut s).unwrap();
            let mut b = Encoder::new();
            b.string(":1.99");
            s.write_all(&dbus::build_method_return(
                1,
                hello.serial,
                None,
                Some("s"),
                &b.buf,
            ))
            .unwrap();

            // Answer RequestName with PRIMARY_OWNER (1)
            let req = dbus::read_message(&mut s).unwrap();
            assert_eq!(req.member.as_deref(), Some("RequestName"));
            let mut b = Encoder::new();
            b.u32(1);
            s.write_all(&dbus::build_method_return(
                2,
                req.serial,
                None,
                Some("u"),
                &b.buf,
            ))
            .unwrap();

            // Send GetAll(Player)
            let mut b = Encoder::new();
            b.string(IFACE_PLAYER);
            s.write_all(&dbus::build_method_call(
                10,
                PRIMARY_NAME,
                OBJECT_PATH,
                IFACE_PROPS,
                "GetAll",
                Some("s"),
                &b.buf,
            ))
            .unwrap();
            let read_reply = |s: &mut UnixStream| {
                loop {
                    let msg = dbus::read_message(s).unwrap();
                    if msg.reply_serial.is_some() {
                        return msg;
                    }
                }
            };
            let get_all = read_reply(&mut s);
            assert_eq!(get_all.reply_serial, Some(10));
            assert!(!get_all.body.is_empty());

            for (serial, member, sig, payload) in [
                (11, "Pause", None, vec![]),
                (12, "Play", None, vec![]),
                (13, "Seek", Some("x"), {
                    let mut e = Encoder::new();
                    e.i64(5_000_000);
                    e.buf
                }),
                (14, "SetPosition", Some("ox"), {
                    let mut e = Encoder::new();
                    e.object_path("/org/mpris/MediaPlayer2/Track/Other");
                    e.i64(9_000_000);
                    e.buf
                }),
                (15, "SetPosition", Some("ox"), {
                    let mut e = Encoder::new();
                    e.object_path("/org/mpris/MediaPlayer2/Track/Current");
                    e.i64(12_000_000);
                    e.buf
                }),
                (16, "Set", Some("ssv"), {
                    let mut e = Encoder::new();
                    e.string(IFACE_PLAYER);
                    e.string("Volume");
                    e.variant("d", |v| v.f64(f64::NAN));
                    e.buf
                }),
                (17, "Set", Some("ssv"), {
                    let mut e = Encoder::new();
                    e.string(IFACE_PLAYER);
                    e.string("Rate");
                    e.variant("d", |v| v.f64(f64::INFINITY));
                    e.buf
                }),
                (18, "Quit", None, vec![]),
            ] {
                let iface = match member {
                    "Quit" => IFACE_ROOT,
                    "Set" => IFACE_PROPS,
                    _ => IFACE_PLAYER,
                };
                s.write_all(&dbus::build_method_call(
                    serial,
                    PRIMARY_NAME,
                    OBJECT_PATH,
                    iface,
                    member,
                    sig,
                    &payload,
                ))
                .unwrap();
                let r = read_reply(&mut s);
                assert_eq!(r.reply_serial, Some(serial));
            }
            let _ = done_tx.send(());
        });

        let server = MprisServer::start_on_bus(sock.to_string_lossy().into_owned(), move |cmd| {
            let _ = cmd_tx.send(cmd);
        })
        .unwrap();
        server.update(&MediaSnapshot {
            status: PlaybackStatus::Playing,
            title: "Episode 1".into(),
            track_id: "/org/mpris/MediaPlayer2/Track/Current".into(),
            duration_us: 120_000_000,
            ..Default::default()
        });
        done_rx.recv_timeout(Duration::from_secs(2)).unwrap();
        let got: Vec<_> = (0..5)
            .map(|_| cmd_rx.recv_timeout(Duration::from_secs(2)).unwrap())
            .collect();
        assert_eq!(
            got,
            vec![
                MediaCommand::Pause,
                MediaCommand::Play,
                MediaCommand::SeekRelativeUs(5_000_000),
                MediaCommand::SetPositionUs(12_000_000),
                MediaCommand::Quit,
            ]
        );
        let t0 = std::time::Instant::now();
        drop(server);
        assert!(t0.elapsed() < Duration::from_millis(200));
        bus.join().unwrap();
        let _ = std::fs::remove_dir_all(&dir);
    }
}
