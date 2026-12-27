//! Single-instance local IPC (Unix domain socket on Linux/macOS, Named Pipe on Windows).

#[cfg(unix)]
use std::time::Duration;
use std::{
    io::{self, Read, Write},
    path::PathBuf,
};

const MAGIC: &[u8; 4] = b"RPVI";
const VERSION: u8 = 1;
const ACK: &[u8; 2] = b"OK";
/// Maximum serialized IPC command size (1 MiB).
pub const MAX_IPC_BYTES: usize = 1024 * 1024;
#[cfg(unix)]
const IO_TIMEOUT: Duration = Duration::from_millis(500);

/// Command sent from a secondary `rpv` invocation to the running instance.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum IpcCommand {
    OpenReplace(Vec<PathBuf>),
    Enqueue(Vec<PathBuf>),
    Focus,
}

impl IpcCommand {
    /// Encodes the command into the binary wire format.
    pub fn encode(&self) -> io::Result<Vec<u8>> {
        let (opcode, paths): (u8, &[PathBuf]) = match self {
            IpcCommand::OpenReplace(p) => (1, p),
            IpcCommand::Enqueue(p) => (2, p),
            IpcCommand::Focus => (3, &[]),
        };
        let mut out = Vec::with_capacity(10);
        out.extend_from_slice(MAGIC);
        out.push(VERSION);
        out.push(opcode);
        let count = u32::try_from(paths.len())
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "too many paths"))?;
        out.extend_from_slice(&count.to_le_bytes());
        for path in paths {
            let s = path.to_string_lossy();
            let bytes = s.as_bytes();
            let len = u32::try_from(bytes.len())
                .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "path too long"))?;
            out.extend_from_slice(&len.to_le_bytes());
            out.extend_from_slice(bytes);
            if out.len() > MAX_IPC_BYTES {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "IPC message exceeds limit",
                ));
            }
        }
        Ok(out)
    }

    /// Reads and validates one framed command from `reader`.
    pub fn decode(reader: &mut impl Read) -> io::Result<Self> {
        let mut header = [0u8; 10];
        reader.read_exact(&mut header)?;
        if &header[..4] != MAGIC {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "invalid IPC magic",
            ));
        }
        if header[4] != VERSION {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "unsupported IPC version",
            ));
        }
        let opcode = header[5];
        let count = u32::from_le_bytes([header[6], header[7], header[8], header[9]]) as usize;
        let mut total = header.len();
        let mut paths = Vec::with_capacity(count.min(256));
        for _ in 0..count {
            let mut len_buf = [0u8; 4];
            reader.read_exact(&mut len_buf)?;
            let len = u32::from_le_bytes(len_buf) as usize;
            total = total.saturating_add(4).saturating_add(len);
            if total > MAX_IPC_BYTES {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "IPC payload exceeds limit",
                ));
            }
            let mut buf = vec![0u8; len];
            reader.read_exact(&mut buf)?;
            let text = String::from_utf8(buf)
                .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "non-UTF-8 IPC path"))?;
            paths.push(PathBuf::from(text));
        }
        match opcode {
            1 => Ok(IpcCommand::OpenReplace(paths)),
            2 => Ok(IpcCommand::Enqueue(paths)),
            3 => Ok(IpcCommand::Focus),
            _ => Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "unknown IPC opcode",
            )),
        }
    }
}

/// Resolves the Unix socket path (`RPV_IPC_SOCKET`, `$XDG_RUNTIME_DIR/rpv/ipc.sock`, or
/// `$TMPDIR/rpv-<uid>/ipc.sock`).
#[cfg(unix)]
pub fn socket_path() -> PathBuf {
    if let Some(custom) = std::env::var_os("RPV_IPC_SOCKET").filter(|v| !v.is_empty()) {
        return PathBuf::from(custom);
    }
    if let Some(runtime) = std::env::var_os("XDG_RUNTIME_DIR").filter(|v| !v.is_empty()) {
        return PathBuf::from(runtime).join("rpv/ipc.sock");
    }
    // SAFETY: geteuid has no preconditions and always succeeds.
    let uid = unsafe { libc::geteuid() };
    let tmp = std::env::var_os("TMPDIR")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("/tmp"));
    tmp.join(format!("rpv-{uid}/ipc.sock"))
}

#[cfg(windows)]
pub fn pipe_name() -> String {
    if let Some(custom) = std::env::var("RPV_IPC_SOCKET")
        .ok()
        .filter(|v| !v.is_empty())
    {
        return custom;
    }
    let user = std::env::var("USERNAME")
        .ok()
        .filter(|v| !v.is_empty())
        .unwrap_or_else(|| "default".into());
    let sanitized: String = user
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                c
            } else {
                '_'
            }
        })
        .collect();
    format!(r"\\.\pipe\rpv-ipc-{sanitized}")
}

/// Attempts to forward `cmd` to an already-running instance. Returns `true` when delivered and
/// acknowledged with `OK`.
#[cfg(unix)]
pub fn try_send_to_existing(cmd: &IpcCommand) -> bool {
    try_send_to_path(&socket_path(), cmd)
}

#[cfg(unix)]
fn try_send_to_path(path: &std::path::Path, cmd: &IpcCommand) -> bool {
    use std::os::unix::net::UnixStream;
    let payload = match cmd.encode() {
        Ok(p) => p,
        Err(_) => return false,
    };
    let mut stream = match UnixStream::connect(path) {
        Ok(s) => s,
        Err(e) => {
            if e.kind() == io::ErrorKind::ConnectionRefused {
                let _ = std::fs::remove_file(path);
            }
            return false;
        }
    };
    let _ = stream.set_read_timeout(Some(IO_TIMEOUT));
    let _ = stream.set_write_timeout(Some(IO_TIMEOUT));
    if stream.write_all(&payload).is_err() || stream.flush().is_err() {
        return false;
    }
    let mut ack = [0u8; 2];
    stream.read_exact(&mut ack).is_ok() && &ack == ACK
}

#[cfg(windows)]
pub fn try_send_to_existing(cmd: &IpcCommand) -> bool {
    let payload = match cmd.encode() {
        Ok(p) => p,
        Err(_) => return false,
    };
    let mut file = match std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .open(pipe_name())
    {
        Ok(f) => f,
        Err(_) => return false,
    };
    if file.write_all(&payload).is_err() || file.flush().is_err() {
        return false;
    }
    let mut ack = [0u8; 2];
    file.read_exact(&mut ack).is_ok() && &ack == ACK
}

/// Background single-instance IPC listener. Dropping shuts down the thread cleanly.
#[cfg(unix)]
pub struct IpcServer {
    path: PathBuf,
    inode: (u64, u64),
    wake_w: std::os::unix::io::OwnedFd,
    thread: Option<std::thread::JoinHandle<()>>,
}

#[cfg(unix)]
impl IpcServer {
    pub fn bind(on_command: impl Fn(IpcCommand) + Send + 'static) -> io::Result<Self> {
        Self::bind_at(socket_path(), on_command)
    }

    pub fn bind_at(
        path: PathBuf,
        on_command: impl Fn(IpcCommand) + Send + 'static,
    ) -> io::Result<Self> {
        use std::os::unix::{
            fs::{DirBuilderExt, MetadataExt},
            io::{AsRawFd, FromRawFd, OwnedFd},
            net::{UnixListener, UnixStream},
        };
        if let Some(parent) = path.parent() {
            std::fs::DirBuilder::new()
                .recursive(true)
                .mode(0o700)
                .create(parent)?;
        }
        if path.exists() {
            match UnixStream::connect(&path) {
                Ok(_) => {
                    return Err(io::Error::new(
                        io::ErrorKind::AddrInUse,
                        "another rpv instance is already listening",
                    ));
                }
                Err(e) if e.kind() == io::ErrorKind::ConnectionRefused => {
                    let _ = std::fs::remove_file(&path);
                }
                Err(_) => {}
            }
        }
        let listener = UnixListener::bind(&path)?;
        listener.set_nonblocking(true)?;
        let meta = std::fs::symlink_metadata(&path)?;
        let inode = (meta.dev(), meta.ino());

        let mut fds = [0; 2];
        // SAFETY: valid 2-element fd array passed to pipe().
        if unsafe { libc::pipe(fds.as_mut_ptr()) } != 0 {
            let _ = std::fs::remove_file(&path);
            return Err(io::Error::last_os_error());
        }
        // SAFETY: pipe returned two valid owned file descriptors.
        let wake_r = unsafe { OwnedFd::from_raw_fd(fds[0]) };
        let wake_w = unsafe { OwnedFd::from_raw_fd(fds[1]) };

        let thread = std::thread::Builder::new()
            .name("rpv-ipc".into())
            .spawn(move || {
                let mut pfds = [
                    libc::pollfd {
                        fd: listener.as_raw_fd(),
                        events: libc::POLLIN,
                        revents: 0,
                    },
                    libc::pollfd {
                        fd: wake_r.as_raw_fd(),
                        events: libc::POLLIN,
                        revents: 0,
                    },
                ];
                loop {
                    // SAFETY: pfds points to two valid pollfd entries with live descriptors.
                    let rc = unsafe { libc::poll(pfds.as_mut_ptr(), 2, -1) };
                    if rc < 0 {
                        let err = io::Error::last_os_error();
                        if err.kind() == io::ErrorKind::Interrupted {
                            continue;
                        }
                        break;
                    }
                    if pfds[1].revents & libc::POLLIN != 0 {
                        break;
                    }
                    if pfds[0].revents & libc::POLLIN != 0 {
                        while let Ok((mut stream, _)) = listener.accept() {
                            let _ = stream.set_nonblocking(false);
                            let _ = stream.set_read_timeout(Some(IO_TIMEOUT));
                            let _ = stream.set_write_timeout(Some(IO_TIMEOUT));
                            if let Ok(cmd) = IpcCommand::decode(&mut stream) {
                                let _ = stream.write_all(ACK);
                                let _ = stream.flush();
                                on_command(cmd);
                            }
                        }
                    }
                }
            })?;

        Ok(Self {
            path,
            inode,
            wake_w,
            thread: Some(thread),
        })
    }
}

#[cfg(unix)]
impl Drop for IpcServer {
    fn drop(&mut self) {
        use std::os::unix::{fs::MetadataExt, io::AsRawFd};
        let byte = [1u8; 1];
        // SAFETY: writing a single byte to the live pipe fd wakes the poll loop.
        unsafe {
            libc::write(self.wake_w.as_raw_fd(), byte.as_ptr().cast(), 1);
        }
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
        if let Ok(meta) = std::fs::symlink_metadata(&self.path)
            && (meta.dev(), meta.ino()) == self.inode
        {
            let _ = std::fs::remove_file(&self.path);
        }
    }
}

#[cfg(windows)]
pub struct IpcServer {
    name: String,
    stop: std::sync::Arc<std::sync::atomic::AtomicBool>,
    thread: Option<std::thread::JoinHandle<()>>,
}

#[cfg(windows)]
impl IpcServer {
    pub fn bind(on_command: impl Fn(IpcCommand) + Send + 'static) -> io::Result<Self> {
        use std::ffi::OsStr;
        use std::os::windows::ffi::OsStrExt;
        use std::sync::{
            Arc,
            atomic::{AtomicBool, Ordering},
        };

        const PIPE_ACCESS_DUPLEX: u32 = 0x0000_0003;
        const FILE_FLAG_FIRST_PIPE_INSTANCE: u32 = 0x0008_0000;
        const PIPE_TYPE_BYTE: u32 = 0x0000_0000;
        const PIPE_WAIT: u32 = 0x0000_0000;
        const INVALID_HANDLE_VALUE: *mut core::ffi::c_void = -1isize as *mut core::ffi::c_void;
        const ERROR_ACCESS_DENIED: u32 = 5;
        const ERROR_PIPE_CONNECTED: u32 = 535;

        unsafe extern "system" {
            fn CreateNamedPipeW(
                name: *const u16,
                open_mode: u32,
                pipe_mode: u32,
                max_instances: u32,
                out_buf_size: u32,
                in_buf_size: u32,
                default_timeout: u32,
                security: *mut core::ffi::c_void,
            ) -> *mut core::ffi::c_void;
            fn ConnectNamedPipe(
                pipe: *mut core::ffi::c_void,
                overlapped: *mut core::ffi::c_void,
            ) -> i32;
            fn DisconnectNamedPipe(pipe: *mut core::ffi::c_void) -> i32;
            fn FlushFileBuffers(file: *mut core::ffi::c_void) -> i32;
            fn ReadFile(
                file: *mut core::ffi::c_void,
                buf: *mut u8,
                len: u32,
                read: *mut u32,
                overlapped: *mut core::ffi::c_void,
            ) -> i32;
            fn WriteFile(
                file: *mut core::ffi::c_void,
                buf: *const u8,
                len: u32,
                written: *mut u32,
                overlapped: *mut core::ffi::c_void,
            ) -> i32;
            fn CloseHandle(handle: *mut core::ffi::c_void) -> i32;
            fn GetLastError() -> u32;
        }

        struct SendHandle(*mut core::ffi::c_void);
        // SAFETY: The single named-pipe handle is moved exclusively into the IPC worker thread.
        unsafe impl Send for SendHandle {}

        struct PipeReader(*mut core::ffi::c_void);
        impl Read for PipeReader {
            fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
                let mut got = 0u32;
                let ok = unsafe {
                    ReadFile(
                        self.0,
                        buf.as_mut_ptr(),
                        buf.len().min(u32::MAX as usize) as u32,
                        &mut got,
                        core::ptr::null_mut(),
                    )
                };
                if ok == 0 {
                    Err(io::Error::last_os_error())
                } else {
                    Ok(got as usize)
                }
            }
        }

        let name = pipe_name();
        let wide: Vec<u16> = OsStr::new(&name)
            .encode_wide()
            .chain(std::iter::once(0))
            .collect();
        let handle = unsafe {
            CreateNamedPipeW(
                wide.as_ptr(),
                PIPE_ACCESS_DUPLEX | FILE_FLAG_FIRST_PIPE_INSTANCE,
                PIPE_TYPE_BYTE | PIPE_WAIT,
                1,
                65_536,
                65_536,
                500,
                core::ptr::null_mut(),
            )
        };
        if handle == INVALID_HANDLE_VALUE {
            let err = unsafe { GetLastError() };
            if err == ERROR_ACCESS_DENIED {
                return Err(io::Error::new(
                    io::ErrorKind::AddrInUse,
                    "another rpv instance is already listening",
                ));
            }
            return Err(io::Error::from_raw_os_error(err as i32));
        }
        let pipe = SendHandle(handle);
        let stop = Arc::new(AtomicBool::new(false));
        let stop_bg = stop.clone();

        let thread = std::thread::Builder::new()
            .name("rpv-ipc".into())
            .spawn(move || {
                let pipe = pipe;
                let handle = pipe.0;
                while !stop_bg.load(Ordering::Acquire) {
                    let connected = unsafe { ConnectNamedPipe(handle, core::ptr::null_mut()) };
                    let err = if connected == 0 {
                        unsafe { GetLastError() }
                    } else {
                        0
                    };
                    if stop_bg.load(Ordering::Acquire) {
                        let _ = unsafe { DisconnectNamedPipe(handle) };
                        break;
                    }
                    if connected != 0 || err == ERROR_PIPE_CONNECTED {
                        let mut reader = PipeReader(handle);
                        if let Ok(cmd) = IpcCommand::decode(&mut reader) {
                            let mut written = 0u32;
                            unsafe {
                                WriteFile(
                                    handle,
                                    ACK.as_ptr(),
                                    ACK.len() as u32,
                                    &mut written,
                                    core::ptr::null_mut(),
                                );
                                FlushFileBuffers(handle);
                            }
                            on_command(cmd);
                        }
                    }
                    unsafe {
                        DisconnectNamedPipe(handle);
                    }
                }
                unsafe {
                    CloseHandle(handle);
                }
            })?;

        Ok(Self {
            name,
            stop,
            thread: Some(thread),
        })
    }
}

#[cfg(windows)]
impl Drop for IpcServer {
    fn drop(&mut self) {
        self.stop.store(true, std::sync::atomic::Ordering::Release);
        let _ = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .open(&self.name);
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn framing_round_trips_and_rejects_bad_input() {
        for cmd in [
            IpcCommand::OpenReplace(vec![
                PathBuf::from("/a/b c.mkv"),
                PathBuf::from("/d/é.flac"),
            ]),
            IpcCommand::Enqueue(vec![PathBuf::from("/e/f.mp4")]),
            IpcCommand::Focus,
        ] {
            let encoded = cmd.encode().unwrap();
            let decoded = IpcCommand::decode(&mut encoded.as_slice()).unwrap();
            assert_eq!(decoded, cmd);
        }
        assert!(IpcCommand::decode(&mut &b"BADX\x01\x03\x00\x00\x00\x00"[..]).is_err());
        assert!(IpcCommand::decode(&mut &b"RPVI\x02\x03\x00\x00\x00\x00"[..]).is_err());
        assert!(IpcCommand::decode(&mut &b"RPVI\x01\x09\x00\x00\x00\x00"[..]).is_err());
    }

    #[cfg(unix)]
    #[test]
    fn unix_server_delivers_commands_and_cleans_stale_socket() {
        let dir = std::env::temp_dir().join(format!(
            "rpv-ipc-test-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let sock = dir.join("ipc.sock");

        // Create a stale socket file by binding and leaking nothing (dropping unlinks),
        // or binding a raw listener that closes without unlinking.
        {
            use std::os::unix::net::UnixListener;
            let _stale = UnixListener::bind(&sock).unwrap();
        }
        assert!(sock.exists());

        let (tx, rx) = std::sync::mpsc::channel();
        let server = IpcServer::bind_at(sock.clone(), move |cmd| {
            let _ = tx.send(cmd);
        })
        .unwrap();

        let sent = IpcCommand::OpenReplace(vec![PathBuf::from("/tmp/movie.mkv")]);
        assert!(try_send_to_path(&sock, &sent));
        assert_eq!(rx.recv_timeout(Duration::from_secs(2)).unwrap(), sent);

        let enq = IpcCommand::Enqueue(vec![PathBuf::from("/tmp/two.mkv")]);
        assert!(try_send_to_path(&sock, &enq));
        assert_eq!(rx.recv_timeout(Duration::from_secs(2)).unwrap(), enq);

        drop(server);
        assert!(!sock.exists(), "socket should be unlinked on drop");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
