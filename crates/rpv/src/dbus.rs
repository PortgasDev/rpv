//! Minimal pure-Rust D-Bus wire protocol (little-endian, SASL EXTERNAL) shared by the
//! file-chooser portal, Linux sleep inhibition, and MPRIS2.

#[cfg(any(target_os = "linux", test))]
use std::io::{self, Read};
#[cfg(target_os = "linux")]
use std::{io::Write, os::unix::net::UnixStream, time::Duration};

pub const MSG_METHOD_CALL: u8 = 1;
pub const MSG_METHOD_RETURN: u8 = 2;
pub const MSG_ERROR: u8 = 3;
pub const MSG_SIGNAL: u8 = 4;

/// Decodes `%XX` percent-encoding into raw bytes.
pub fn percent_decode(input: &[u8]) -> Vec<u8> {
    let hex = |b: u8| -> Option<u8> {
        match b {
            b'0'..=b'9' => Some(b - b'0'),
            b'a'..=b'f' => Some(b - b'a' + 10),
            b'A'..=b'F' => Some(b - b'A' + 10),
            _ => None,
        }
    };
    let mut out = Vec::with_capacity(input.len());
    let mut i = 0;
    while i < bytes_len(input) {
        if input[i] == b'%'
            && i + 2 < input.len()
            && let (Some(hi), Some(lo)) = (hex(input[i + 1]), hex(input[i + 2]))
        {
            out.push((hi << 4) | lo);
            i += 3;
            continue;
        }
        out.push(input[i]);
        i += 1;
    }
    out
}

#[inline]
fn bytes_len(input: &[u8]) -> usize {
    input.len()
}

/// Extracts a Unix socket path from a `DBUS_SESSION_BUS_ADDRESS` string.
pub fn parse_dbus_unix_path(address: &str) -> Option<String> {
    for entry in address.split(';') {
        let Some(rest) = entry.strip_prefix("unix:") else {
            continue;
        };
        for pair in rest.split(',') {
            if let Some(raw) = pair.strip_prefix("path=") {
                let bytes = percent_decode(raw.as_bytes());
                return String::from_utf8(bytes).ok();
            }
        }
    }
    None
}

/// Resolves the session D-Bus Unix socket path from the environment.
#[cfg(target_os = "linux")]
pub fn session_bus_path() -> Option<String> {
    let address = std::env::var("DBUS_SESSION_BUS_ADDRESS").ok().or_else(|| {
        std::env::var("XDG_RUNTIME_DIR")
            .ok()
            .map(|dir| format!("unix:path={dir}/bus"))
    });
    address.as_deref().and_then(parse_dbus_unix_path)
}

/// Connects to the session D-Bus Unix socket and performs SASL EXTERNAL auth.
#[cfg(target_os = "linux")]
pub fn connect_session_bus(timeout: Duration) -> io::Result<UnixStream> {
    let sock_path = session_bus_path().ok_or_else(|| {
        io::Error::new(io::ErrorKind::NotFound, "session D-Bus address not found")
    })?;
    connect_unix_bus(&sock_path, timeout)
}

/// Connects to a specific D-Bus Unix socket path and performs SASL EXTERNAL auth.
#[cfg(target_os = "linux")]
pub fn connect_unix_bus(sock_path: &str, timeout: Duration) -> io::Result<UnixStream> {
    let mut stream = UnixStream::connect(sock_path)?;
    let _ = stream.set_read_timeout(Some(timeout));
    let _ = stream.set_write_timeout(Some(timeout));
    auth_external(&mut stream)?;
    Ok(stream)
}

#[cfg(any(target_os = "linux", test))]
pub struct Encoder {
    pub buf: Vec<u8>,
}

#[cfg(any(target_os = "linux", test))]
impl Default for Encoder {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(any(target_os = "linux", test))]
impl Encoder {
    pub fn new() -> Self {
        Self { buf: Vec::new() }
    }
    pub fn pad(&mut self, align: usize) {
        let rem = self.buf.len() % align;
        if rem != 0 {
            self.buf.resize(self.buf.len() + (align - rem), 0);
        }
    }
    pub fn u8(&mut self, v: u8) {
        self.buf.push(v);
    }
    pub fn bool_u32(&mut self, v: bool) {
        self.u32(u32::from(v));
    }
    pub fn u32(&mut self, v: u32) {
        self.pad(4);
        self.buf.extend_from_slice(&v.to_le_bytes());
    }
    pub fn i64(&mut self, v: i64) {
        self.pad(8);
        self.buf.extend_from_slice(&v.to_le_bytes());
    }
    pub fn f64(&mut self, v: f64) {
        self.pad(8);
        self.buf.extend_from_slice(&v.to_le_bytes());
    }
    pub fn string(&mut self, s: &str) {
        self.u32(s.len() as u32);
        self.buf.extend_from_slice(s.as_bytes());
        self.buf.push(0);
    }
    pub fn object_path(&mut self, path: &str) {
        self.string(path);
    }
    pub fn signature(&mut self, sig: &str) {
        self.buf.push(sig.len() as u8);
        self.buf.extend_from_slice(sig.as_bytes());
        self.buf.push(0);
    }
    pub fn struct_8(&mut self, f: impl FnOnce(&mut Self)) {
        self.pad(8);
        f(self);
    }
    pub fn variant(&mut self, sig: &str, f: impl FnOnce(&mut Self)) {
        self.signature(sig);
        f(self);
    }
    pub fn header_field_string(&mut self, code: u8, sig: &str, val: &str) {
        self.pad(8);
        self.buf.push(code);
        self.signature(sig);
        self.string(val);
    }
    pub fn header_field_u32(&mut self, code: u8, val: u32) {
        self.pad(8);
        self.buf.push(code);
        self.signature("u");
        self.u32(val);
    }
    pub fn header_field_sig(&mut self, code: u8, val: &str) {
        self.pad(8);
        self.buf.push(code);
        self.signature("g");
        self.signature(val);
    }
    pub fn array(&mut self, elem_align: usize, f: impl FnOnce(&mut Self)) {
        self.pad(4);
        let len_pos = self.buf.len();
        self.buf.extend_from_slice(&0u32.to_le_bytes());
        self.pad(elem_align);
        let start = self.buf.len();
        f(self);
        let len = (self.buf.len() - start) as u32;
        self.buf[len_pos..len_pos + 4].copy_from_slice(&len.to_le_bytes());
    }
}

#[cfg(any(target_os = "linux", test))]
pub fn build_method_call(
    serial: u32,
    dest: &str,
    path: &str,
    iface: &str,
    member: &str,
    body_sig: Option<&str>,
    body: &[u8],
) -> Vec<u8> {
    let mut e = Encoder::new();
    e.buf.extend_from_slice(&[b'l', MSG_METHOD_CALL, 0, 1]);
    e.u32(body.len() as u32);
    e.u32(serial);
    e.array(8, |h| {
        h.header_field_string(1, "o", path);
        h.header_field_string(2, "s", iface);
        h.header_field_string(3, "s", member);
        h.header_field_string(6, "s", dest);
        if let Some(sig) = body_sig {
            h.header_field_sig(8, sig);
        }
    });
    e.pad(8);
    e.buf.extend_from_slice(body);
    e.buf
}

#[cfg(any(target_os = "linux", test))]
pub fn build_method_return(
    serial: u32,
    reply_serial: u32,
    dest: Option<&str>,
    body_sig: Option<&str>,
    body: &[u8],
) -> Vec<u8> {
    let mut e = Encoder::new();
    e.buf.extend_from_slice(&[b'l', MSG_METHOD_RETURN, 0, 1]);
    e.u32(body.len() as u32);
    e.u32(serial);
    e.array(8, |h| {
        h.header_field_u32(5, reply_serial);
        if let Some(d) = dest {
            h.header_field_string(6, "s", d);
        }
        if let Some(sig) = body_sig {
            h.header_field_sig(8, sig);
        }
    });
    e.pad(8);
    e.buf.extend_from_slice(body);
    e.buf
}

#[cfg(any(target_os = "linux", test))]
pub fn build_error(
    serial: u32,
    reply_serial: u32,
    dest: Option<&str>,
    error_name: &str,
    message: &str,
) -> Vec<u8> {
    let mut body = Encoder::new();
    body.string(message);
    let mut e = Encoder::new();
    e.buf.extend_from_slice(&[b'l', MSG_ERROR, 0, 1]);
    e.u32(body.buf.len() as u32);
    e.u32(serial);
    e.array(8, |h| {
        h.header_field_string(4, "s", error_name);
        h.header_field_u32(5, reply_serial);
        if let Some(d) = dest {
            h.header_field_string(6, "s", d);
        }
        h.header_field_sig(8, "s");
    });
    e.pad(8);
    e.buf.extend_from_slice(&body.buf);
    e.buf
}

#[cfg(any(target_os = "linux", test))]
pub fn build_signal(
    serial: u32,
    path: &str,
    iface: &str,
    member: &str,
    body_sig: Option<&str>,
    body: &[u8],
) -> Vec<u8> {
    let mut e = Encoder::new();
    e.buf.extend_from_slice(&[b'l', MSG_SIGNAL, 0, 1]);
    e.u32(body.len() as u32);
    e.u32(serial);
    e.array(8, |h| {
        h.header_field_string(1, "o", path);
        h.header_field_string(2, "s", iface);
        h.header_field_string(3, "s", member);
        if let Some(sig) = body_sig {
            h.header_field_sig(8, sig);
        }
    });
    e.pad(8);
    e.buf.extend_from_slice(body);
    e.buf
}

#[cfg(any(target_os = "linux", test))]
pub struct Decoder<'a> {
    data: &'a [u8],
    pub pos: usize,
    le: bool,
}

#[cfg(any(target_os = "linux", test))]
impl<'a> Decoder<'a> {
    pub fn new(data: &'a [u8], le: bool) -> Self {
        Self { data, pos: 0, le }
    }
    pub fn len(&self) -> usize {
        self.data.len()
    }
    pub fn is_empty(&self) -> bool {
        self.data.is_empty()
    }
    pub fn pad(&mut self, align: usize) -> Option<()> {
        let rem = self.pos % align;
        if rem != 0 {
            self.pos = self.pos.checked_add(align - rem)?;
        }
        (self.pos <= self.data.len()).then_some(())
    }
    pub fn u8(&mut self) -> Option<u8> {
        let b = *self.data.get(self.pos)?;
        self.pos += 1;
        Some(b)
    }
    pub fn u32(&mut self) -> Option<u32> {
        self.pad(4)?;
        let bytes: [u8; 4] = self.data.get(self.pos..self.pos + 4)?.try_into().ok()?;
        self.pos += 4;
        Some(if self.le {
            u32::from_le_bytes(bytes)
        } else {
            u32::from_be_bytes(bytes)
        })
    }
    pub fn bool_u32(&mut self) -> Option<bool> {
        Some(self.u32()? != 0)
    }
    pub fn i64(&mut self) -> Option<i64> {
        self.pad(8)?;
        let bytes: [u8; 8] = self.data.get(self.pos..self.pos + 8)?.try_into().ok()?;
        self.pos += 8;
        Some(if self.le {
            i64::from_le_bytes(bytes)
        } else {
            i64::from_be_bytes(bytes)
        })
    }
    pub fn f64(&mut self) -> Option<f64> {
        self.pad(8)?;
        let bytes: [u8; 8] = self.data.get(self.pos..self.pos + 8)?.try_into().ok()?;
        self.pos += 8;
        Some(if self.le {
            f64::from_le_bytes(bytes)
        } else {
            f64::from_be_bytes(bytes)
        })
    }
    pub fn string(&mut self) -> Option<&'a str> {
        let len = self.u32()? as usize;
        let end = self.pos.checked_add(len)?;
        let next = end.checked_add(1)?;
        if next > self.data.len() || self.data[end] != 0 {
            return None;
        }
        let s = &self.data[self.pos..end];
        self.pos = next;
        std::str::from_utf8(s).ok()
    }
    pub fn signature(&mut self) -> Option<&'a str> {
        let len = self.u8()? as usize;
        let end = self.pos.checked_add(len)?;
        let next = end.checked_add(1)?;
        if next > self.data.len() || self.data[end] != 0 {
            return None;
        }
        let s = &self.data[self.pos..end];
        self.pos = next;
        std::str::from_utf8(s).ok()
    }
    /// Skips a single complete D-Bus value of type `sig`, advancing past it.
    pub fn skip_type(&mut self, sig: &str) -> Option<()> {
        let first = sig.as_bytes().first().copied()?;
        match first {
            b'y' => {
                self.u8()?;
            }
            b'n' | b'q' => {
                self.pad(2)?;
                self.pos = self.pos.checked_add(2)?;
            }
            b'b' | b'i' | b'u' | b'h' => {
                self.u32()?;
            }
            b'x' | b't' | b'd' => {
                self.pad(8)?;
                self.pos = self.pos.checked_add(8)?;
            }
            b's' | b'o' => {
                let len = self.u32()? as usize;
                let end = self.pos.checked_add(len)?;
                let next = end.checked_add(1)?;
                if next > self.data.len() || self.data[end] != 0 {
                    return None;
                }
                self.pos = next;
            }
            b'g' => {
                let len = self.u8()? as usize;
                let end = self.pos.checked_add(len)?;
                let next = end.checked_add(1)?;
                if next > self.data.len() || self.data[end] != 0 {
                    return None;
                }
                self.pos = next;
            }
            b'v' => {
                let inner = self.signature()?;
                self.skip_type(inner)?;
            }
            b'a' => {
                let elem = sig.get(1..)?;
                let align = type_align(elem.as_bytes().first().copied()?);
                let byte_len = self.u32()? as usize;
                self.pad(align)?;
                self.pos = self.pos.checked_add(byte_len)?;
            }
            b'(' | b'{' => {
                self.pad(8)?;
                let close = if first == b'(' { b')' } else { b'}' };
                let mut rest = &sig[1..];
                while let Some(&b) = rest.as_bytes().first() {
                    if b == close {
                        break;
                    }
                    let step = single_type_len(rest)?;
                    self.skip_type(&rest[..step])?;
                    rest = &rest[step..];
                }
            }
            _ => return None,
        }
        (self.pos <= self.data.len()).then_some(())
    }
}

#[cfg(any(target_os = "linux", test))]
fn type_align(tag: u8) -> usize {
    match tag {
        b'y' | b'g' | b'v' => 1,
        b'n' | b'q' => 2,
        b'b' | b'i' | b'u' | b'h' | b's' | b'o' | b'a' => 4,
        b'x' | b't' | b'd' | b'(' | b'{' => 8,
        _ => 1,
    }
}

#[cfg(any(target_os = "linux", test))]
fn single_type_len(sig: &str) -> Option<usize> {
    let bytes = sig.as_bytes();
    let first = *bytes.first()?;
    match first {
        b'a' => Some(1 + single_type_len(&sig[1..])?),
        b'(' | b'{' => {
            let close = if first == b'(' { b')' } else { b'}' };
            let mut depth = 0usize;
            for (i, &b) in bytes.iter().enumerate() {
                if b == first {
                    depth += 1;
                } else if b == close {
                    depth -= 1;
                    if depth == 0 {
                        return Some(i + 1);
                    }
                }
            }
            None
        }
        _ => Some(1),
    }
}

#[cfg(any(target_os = "linux", test))]
#[derive(Debug)]
pub struct Message {
    pub msg_type: u8,
    pub le: bool,
    pub serial: u32,
    pub reply_serial: Option<u32>,
    pub path: Option<String>,
    pub iface: Option<String>,
    pub member: Option<String>,
    pub sender: Option<String>,
    pub body: Vec<u8>,
}

#[cfg(any(target_os = "linux", test))]
pub fn read_message(r: &mut impl Read) -> io::Result<Message> {
    let mut head = [0u8; 16];
    r.read_exact(&mut head)?;
    let le = match head[0] {
        b'l' => true,
        b'B' => false,
        _ => return Err(io::Error::new(io::ErrorKind::InvalidData, "dbus endian")),
    };
    let u32_at = |slice: &[u8]| -> u32 {
        let b: [u8; 4] = slice.try_into().unwrap();
        if le {
            u32::from_le_bytes(b)
        } else {
            u32::from_be_bytes(b)
        }
    };
    let msg_type = head[1];
    let body_len = u32_at(&head[4..8]) as usize;
    let serial = u32_at(&head[8..12]);
    let fields_len = u32_at(&head[12..16]) as usize;
    if fields_len > 64 * 1024 || body_len > 4 * 1024 * 1024 {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "dbus size"));
    }
    let pad = (8 - ((16 + fields_len) % 8)) % 8;
    let mut fields = vec![0u8; fields_len + pad];
    r.read_exact(&mut fields)?;
    let mut body = vec![0u8; body_len];
    r.read_exact(&mut body)?;

    let mut d = Decoder::new(&fields[..fields_len], le);
    let (mut reply_serial, mut path, mut iface, mut member, mut sender) =
        (None, None, None, None, None);
    while d.pos < fields_len {
        if d.pad(8).is_none() || d.pos >= fields_len {
            break;
        }
        let Some(code) = d.u8() else { break };
        let Some(sig) = d.signature() else { break };
        match (code, sig) {
            (1, "o") => path = d.string().map(str::to_owned),
            (2, "s") => iface = d.string().map(str::to_owned),
            (3, "s") => member = d.string().map(str::to_owned),
            (5, "u") => reply_serial = d.u32(),
            (7, "s") => sender = d.string().map(str::to_owned),
            _ => {
                if d.skip_type(sig).is_none() {
                    break;
                }
            }
        }
    }
    Ok(Message {
        msg_type,
        le,
        serial,
        reply_serial,
        path,
        iface,
        member,
        sender,
        body,
    })
}

#[cfg(target_os = "linux")]
pub fn read_line(r: &mut impl Read) -> io::Result<String> {
    let mut buf = Vec::new();
    let mut byte = [0u8; 1];
    while buf.len() < 4096 {
        r.read_exact(&mut byte)?;
        buf.push(byte[0]);
        if buf.ends_with(b"\r\n") {
            return Ok(String::from_utf8_lossy(&buf).into_owned());
        }
    }
    Err(io::Error::new(
        io::ErrorKind::InvalidData,
        "sasl line too long",
    ))
}

#[cfg(target_os = "linux")]
pub fn auth_external(stream: &mut (impl Read + Write)) -> io::Result<()> {
    unsafe extern "C" {
        fn geteuid() -> u32;
    }
    // SAFETY: `geteuid` takes no arguments and cannot fail.
    let uid = unsafe { geteuid() }.to_string();
    let mut hex = String::with_capacity(uid.len() * 2);
    for b in uid.bytes() {
        use std::fmt::Write as _;
        let _ = write!(&mut hex, "{b:02x}");
    }
    stream.write_all(format!("\0AUTH EXTERNAL {hex}\r\n").as_bytes())?;
    stream.flush()?;
    let line = read_line(stream)?;
    if !line.starts_with("OK ") {
        return Err(io::Error::new(io::ErrorKind::PermissionDenied, line));
    }
    stream.write_all(b"BEGIN\r\n")?;
    stream.flush()?;
    Ok(())
}
