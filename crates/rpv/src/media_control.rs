//! Cross-platform OS media controls (MPRIS2 on Linux, SMTC on Windows).

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum PlaybackStatus {
    #[default]
    Stopped,
    Playing,
    Paused,
}

impl PlaybackStatus {
    pub fn as_mpris(self) -> &'static str {
        match self {
            PlaybackStatus::Stopped => "Stopped",
            PlaybackStatus::Playing => "Playing",
            PlaybackStatus::Paused => "Paused",
        }
    }
}

/// Snapshot of player state exported to MPRIS2 / Windows SMTC.
#[derive(Clone, Debug, PartialEq)]
pub struct MediaSnapshot {
    pub status: PlaybackStatus,
    pub title: String,
    pub subtitle: Option<String>,
    pub track_id: String,
    pub duration_us: i64,
    pub position_us: i64,
    pub volume: f64,
    pub rate: f64,
    pub can_go_next: bool,
    pub can_go_previous: bool,
    pub can_seek: bool,
    pub is_audio: bool,
}

impl Default for MediaSnapshot {
    fn default() -> Self {
        Self {
            status: PlaybackStatus::Stopped,
            title: String::new(),
            subtitle: None,
            track_id: "/org/mpris/MediaPlayer2/TrackList/NoTrack".into(),
            duration_us: 0,
            position_us: 0,
            volume: 1.0,
            rate: 1.0,
            can_go_next: false,
            can_go_previous: false,
            can_seek: false,
            is_audio: false,
        }
    }
}

/// Command received from OS media keys, notification centers, or MPRIS2 clients.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum MediaCommand {
    Raise,
    Quit,
    Play,
    Pause,
    PlayPause,
    Stop,
    Next,
    Previous,
    SeekRelativeUs(i64),
    SetPositionUs(i64),
    SetVolume(f64),
    SetRate(f64),
}

/// Unified OS media-control handle; disabled automatically during automated/proof runs.
pub struct MediaControl {
    #[cfg(target_os = "linux")]
    mpris: Option<crate::mpris::MprisServer>,
    #[cfg(windows)]
    smtc: Option<crate::smtc_win32::SmtcServer>,
}

impl MediaControl {
    /// Starts the platform media-control service unless `disabled` is true.
    pub fn start(
        disabled: bool,
        hwnd: Option<isize>,
        on_command: impl Fn(MediaCommand) + Send + Sync + 'static,
    ) -> Self {
        if disabled {
            return Self {
                #[cfg(target_os = "linux")]
                mpris: None,
                #[cfg(windows)]
                smtc: None,
            };
        }
        #[cfg(target_os = "linux")]
        {
            let _ = hwnd;
            Self {
                mpris: crate::mpris::MprisServer::start(on_command).ok(),
            }
        }
        #[cfg(windows)]
        {
            Self {
                smtc: hwnd.and_then(|h| crate::smtc_win32::SmtcServer::start(h, on_command).ok()),
            }
        }
        #[cfg(not(any(target_os = "linux", windows)))]
        {
            let _ = (hwnd, on_command);
            Self {}
        }
    }

    /// Publishes the latest player state snapshot to the OS media surface.
    pub fn update(&self, snapshot: &MediaSnapshot) {
        #[cfg(target_os = "linux")]
        if let Some(m) = &self.mpris {
            m.update(snapshot);
        }
        #[cfg(windows)]
        if let Some(s) = &self.smtc {
            s.update(snapshot);
        }
        #[cfg(not(any(target_os = "linux", windows)))]
        let _ = snapshot;
    }

    /// Emits a seek notification when playback jumped via user or remote seek.
    pub fn notify_seeked(&self, position_us: i64) {
        #[cfg(target_os = "linux")]
        if let Some(m) = &self.mpris {
            m.emit_seeked(position_us);
        }
        #[cfg(not(target_os = "linux"))]
        let _ = position_us;
    }
}
