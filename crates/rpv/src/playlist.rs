//! Local `.m3u`/`.m3u8` playlist parsing and ordered playback queue.

use rpv_core::{Error, Result};
use std::{
    fs::File,
    io::Read,
    path::{Path, PathBuf},
};

/// Maximum playlist file size accepted (4 MiB).
pub const MAX_PLAYLIST_BYTES: u64 = 4 * 1024 * 1024;
/// Maximum number of entries extracted from a single playlist.
pub const MAX_PLAYLIST_ENTRIES: usize = 10_000;

/// Returns true if `path` ends with `.m3u` or `.m3u8` (ASCII case-insensitive).
pub fn is_playlist_path(path: &Path) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("m3u") || e.eq_ignore_ascii_case("m3u8"))
}

fn is_remote_uri(line: &str) -> bool {
    let lower = line.to_ascii_lowercase();
    lower.starts_with("http://")
        || lower.starts_with("https://")
        || lower.starts_with("rtsp://")
        || lower.starts_with("rtmp://")
        || lower.starts_with("mms://")
}

fn hex_val(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

fn percent_decode(input: &str) -> String {
    let bytes = input.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%'
            && i + 2 < bytes.len()
            && let (Some(hi), Some(lo)) = (hex_val(bytes[i + 1]), hex_val(bytes[i + 2]))
        {
            out.push((hi << 4) | lo);
            i += 3;
            continue;
        }
        out.push(bytes[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn decode_file_uri(uri: &str) -> Option<PathBuf> {
    let rest = if uri.len() >= 7 && uri[..7].eq_ignore_ascii_case("file://") {
        &uri[7..]
    } else {
        return None;
    };
    let path_part = if rest.len() >= 9 && rest[..9].eq_ignore_ascii_case("localhost") {
        &rest[9..]
    } else {
        rest
    };
    // Strip optional query/fragment.
    let path_part = path_part.split(['?', '#']).next().unwrap_or(path_part);
    let decoded = percent_decode(path_part);
    #[cfg(windows)]
    {
        let bytes = decoded.as_bytes();
        if bytes.len() >= 3
            && bytes[0] == b'/'
            && bytes[1].is_ascii_alphabetic()
            && bytes[2] == b':'
        {
            return Some(PathBuf::from(decoded[1..].replace('/', "\\")));
        }
    }
    if decoded.is_empty() {
        None
    } else {
        Some(PathBuf::from(decoded))
    }
}

/// Parses local file entries from an `.m3u`/`.m3u8` body, resolving relative paths against
/// `base_dir`. Remote stream URIs are skipped.
pub fn parse_m3u_entries(text: &str, base_dir: &Path) -> Vec<PathBuf> {
    let text = text.strip_prefix('\u{feff}').unwrap_or(text);
    let mut entries = Vec::new();
    for raw in text.lines() {
        if entries.len() >= MAX_PLAYLIST_ENTRIES {
            break;
        }
        let line = raw.trim();
        if line.is_empty() || line.starts_with('#') || is_remote_uri(line) {
            continue;
        }
        let resolved = if let Some(path) = decode_file_uri(line) {
            path
        } else {
            #[cfg(not(windows))]
            let normalized = line.replace('\\', "/");
            #[cfg(windows)]
            let normalized = line.to_owned();
            let candidate = PathBuf::from(&normalized);
            if candidate.is_absolute() {
                candidate
            } else {
                base_dir.join(candidate)
            }
        };
        entries.push(resolved);
    }
    entries
}

/// Loads a local `.m3u`/`.m3u8` playlist from disk (capped at 4 MiB) and returns existing
/// playable media files in playlist order.
pub fn load_m3u(path: &Path) -> Result<Vec<PathBuf>> {
    let file = File::open(path)?;
    let mut bytes = Vec::new();
    file.take(MAX_PLAYLIST_BYTES + 1).read_to_end(&mut bytes)?;
    if bytes.len() as u64 > MAX_PLAYLIST_BYTES {
        return Err(Error::Invalid(format!(
            "playlist exceeds {} bytes",
            MAX_PLAYLIST_BYTES
        )));
    }
    let text = String::from_utf8_lossy(&bytes);
    let base_dir = path.parent().unwrap_or_else(|| Path::new("."));
    let entries = parse_m3u_entries(&text, base_dir);
    Ok(entries
        .into_iter()
        .filter(|p| crate::controls::is_playable_path(p))
        .collect())
}

/// Ordered queue of explicit inputs (multi-file CLI, IPC enqueue, or `.m3u`/`.m3u8` playlists).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Queue {
    items: Vec<PathBuf>,
    index: usize,
}

impl Queue {
    /// Expands CLI or IPC inputs into a flat playback queue of playable local files.
    pub fn from_inputs(inputs: &[PathBuf]) -> Self {
        let mut items = Vec::new();
        for input in inputs {
            if input.is_dir() {
                if let Ok(found) = crate::controls::playable_in_dir(input) {
                    items.extend(found);
                }
            } else if is_playlist_path(input) {
                if let Ok(found) = load_m3u(input) {
                    items.extend(found);
                }
            } else if input.is_file() {
                items.push(input.clone());
            }
        }
        Self { items, index: 0 }
    }

    /// True when the queue explicitly holds more than one file.
    pub fn is_multi(&self) -> bool {
        self.items.len() > 1
    }

    pub fn len(&self) -> usize {
        self.items.len()
    }

    pub fn is_empty(&self) -> bool {
        self.items.is_empty()
    }

    pub fn current(&self) -> Option<&Path> {
        self.items.get(self.index).map(PathBuf::as_path)
    }

    pub fn current_index(&self) -> usize {
        self.index
    }

    pub fn items(&self) -> &[PathBuf] {
        &self.items
    }

    /// Returns the item at `index + delta` without mutating the queue.
    pub fn adjacent(&self, delta: isize) -> Option<PathBuf> {
        if self.items.is_empty() {
            return None;
        }
        let target = (self.index as isize).checked_add(delta)?;
        usize::try_from(target)
            .ok()
            .and_then(|i| self.items.get(i).cloned())
    }

    /// Moves the active cursor to `path` if present in the queue.
    pub fn advance_to(&mut self, path: &Path) -> bool {
        if let Some(pos) = self.items.iter().position(|p| p == path) {
            self.index = pos;
            true
        } else {
            false
        }
    }

    /// Replaces the entire queue and resets the cursor to 0.
    pub fn replace(&mut self, items: Vec<PathBuf>) {
        self.items = items;
        self.index = 0;
    }

    /// Appends `items` to the end of the queue and returns how many were added.
    pub fn append(&mut self, items: Vec<PathBuf>) -> usize {
        let added = items.len();
        self.items.extend(items);
        added
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    fn temp_dir(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "rpv-playlist-{name}-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn parses_m3u_entries_with_bom_comments_file_uri_and_rejects_remote() {
        let base = Path::new("/media/shows");
        let text = "\u{feff}#EXTM3U\n\
            #EXTINF:120,Ep 1\n\
            \n\
            ep01.mkv\n\
            sub\\ep02.mp4\n\
            https://example.com/stream.m3u8\n\
            http://example.com/video.mp4\n\
            rtsp://example.com/live\n\
            rtmp://example.com/live\n\
            mms://example.com/live\n\
            file:///media/shows/Ep%2003%20%C3%A9.mkv\n\
            file://localhost/media/shows/ep04.flac\n";
        let got = parse_m3u_entries(text, base);
        assert_eq!(got.len(), 4);
        assert_eq!(got[0], PathBuf::from("/media/shows/ep01.mkv"));
        #[cfg(not(windows))]
        assert_eq!(got[1], PathBuf::from("/media/shows/sub/ep02.mp4"));
        assert_eq!(got[2], PathBuf::from("/media/shows/Ep 03 é.mkv"));
        assert_eq!(got[3], PathBuf::from("/media/shows/ep04.flac"));
    }

    #[test]
    fn caps_entries_at_ten_thousand() {
        let mut text = String::from("#EXTM3U\n");
        for i in 0..10_200 {
            text.push_str(&format!("ep{i}.mkv\n"));
        }
        assert_eq!(
            parse_m3u_entries(&text, Path::new("/x")).len(),
            MAX_PLAYLIST_ENTRIES
        );
    }

    #[test]
    fn load_m3u_filters_playable_and_enforces_size_limit() {
        let dir = temp_dir("load");
        let ep1 = dir.join("01.mkv");
        let ep2 = dir.join("02.flac");
        let note = dir.join("readme.txt");
        fs::write(&ep1, b"").unwrap();
        fs::write(&ep2, b"").unwrap();
        fs::write(&note, b"").unwrap();
        let list = dir.join("watch.m3u8");
        fs::write(
            &list,
            "#EXTM3U\n01.mkv\nmissing.mkv\nreadme.txt\nhttps://x/y.mp4\n02.flac\n",
        )
        .unwrap();
        let loaded = load_m3u(&list).unwrap();
        assert_eq!(loaded, vec![ep1.clone(), ep2.clone()]);

        let huge = dir.join("huge.m3u");
        fs::write(&huge, vec![b'#'; (MAX_PLAYLIST_BYTES + 16) as usize]).unwrap();
        assert!(load_m3u(&huge).is_err());

        let mut q = Queue::from_inputs(&[list]);
        assert!(q.is_multi());
        assert_eq!(q.current(), Some(ep1.as_path()));
        assert_eq!(q.adjacent(-1), None);
        assert_eq!(q.adjacent(1), Some(ep2.clone()));
        assert!(q.advance_to(&ep2));
        assert_eq!(q.adjacent(-1), Some(ep1));
        assert_eq!(q.append(vec![PathBuf::from("/tmp/03.mkv")]), 1);
        assert_eq!(q.len(), 3);
        q.replace(vec![PathBuf::from("/tmp/only.mkv")]);
        assert!(!q.is_multi());
        let _ = fs::remove_dir_all(&dir);
    }
}
