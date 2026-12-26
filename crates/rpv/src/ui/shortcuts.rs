//! Single source of truth for player keyboard shortcuts displayed in the `?` / `F1` help modal.

use super::text::{Msg, UiLang};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Group {
    Playback,
    Navigation,
    AudioSubtitles,
    ImageCapture,
    WindowPanels,
}

impl Group {
    pub const ALL: [Group; 5] = [
        Group::Playback,
        Group::Navigation,
        Group::AudioSubtitles,
        Group::ImageCapture,
        Group::WindowPanels,
    ];

    pub fn label(self, lang: UiLang) -> &'static str {
        let key = match self {
            Group::Playback => Msg::HelpGroupPlayback,
            Group::Navigation => Msg::HelpGroupNavigation,
            Group::AudioSubtitles => Msg::HelpGroupAudioSub,
            Group::ImageCapture => Msg::HelpGroupImageCapture,
            Group::WindowPanels => Msg::HelpGroupWindow,
        };
        key.text(lang)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Keys {
    Fixed(&'static str),
    Localized(Msg),
}

impl Keys {
    pub fn text(self, lang: UiLang) -> &'static str {
        match self {
            Keys::Fixed(s) => s,
            Keys::Localized(msg) => msg.text(lang),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Shortcut {
    pub group: Group,
    pub keys: Keys,
    pub label: Msg,
}

impl Shortcut {
    pub fn keys_text(&self, lang: UiLang) -> &'static str {
        self.keys.text(lang)
    }
}

pub const SHORTCUTS: &[Shortcut] = &[
    // Playback
    Shortcut {
        group: Group::Playback,
        keys: Keys::Localized(Msg::HelpKeyPlayPause),
        label: Msg::HelpPlayPause,
    },
    Shortcut {
        group: Group::Playback,
        keys: Keys::Fixed("[ / ] / Backspace"),
        label: Msg::HelpSpeed,
    },
    Shortcut {
        group: Group::Playback,
        keys: Keys::Fixed("L"),
        label: Msg::HelpLoop,
    },
    Shortcut {
        group: Group::Playback,
        keys: Keys::Fixed("Ctrl+R"),
        label: Msg::HelpResetOverrides,
    },
    // Navigation
    Shortcut {
        group: Group::Navigation,
        keys: Keys::Fixed("← / →"),
        label: Msg::HelpSeekShort,
    },
    Shortcut {
        group: Group::Navigation,
        keys: Keys::Fixed("↑ / ↓"),
        label: Msg::HelpSeekLong,
    },
    Shortcut {
        group: Group::Navigation,
        keys: Keys::Fixed(", / ."),
        label: Msg::HelpFrameStep,
    },
    Shortcut {
        group: Group::Navigation,
        keys: Keys::Fixed("PgUp / PgDn"),
        label: Msg::HelpChapter,
    },
    Shortcut {
        group: Group::Navigation,
        keys: Keys::Fixed("< / >"),
        label: Msg::HelpPrevNext,
    },
    // Audio & subtitles
    Shortcut {
        group: Group::AudioSubtitles,
        keys: Keys::Localized(Msg::HelpKeyVolume),
        label: Msg::HelpVolume,
    },
    Shortcut {
        group: Group::AudioSubtitles,
        keys: Keys::Fixed("M"),
        label: Msg::HelpMute,
    },
    Shortcut {
        group: Group::AudioSubtitles,
        keys: Keys::Fixed("#"),
        label: Msg::HelpAudioCycle,
    },
    Shortcut {
        group: Group::AudioSubtitles,
        keys: Keys::Fixed("J / V"),
        label: Msg::HelpSubCycle,
    },
    Shortcut {
        group: Group::AudioSubtitles,
        keys: Keys::Fixed("Alt+J"),
        label: Msg::HelpSubSecondary,
    },
    Shortcut {
        group: Group::AudioSubtitles,
        keys: Keys::Fixed("Z / X / Shift+Z"),
        label: Msg::HelpSubDelay,
    },
    Shortcut {
        group: Group::AudioSubtitles,
        keys: Keys::Fixed("Ctrl+- / = / 0"),
        label: Msg::HelpAudioDelay,
    },
    // Image, A/B & capture
    Shortcut {
        group: Group::ImageCapture,
        keys: Keys::Localized(Msg::HelpKeyAbHold),
        label: Msg::HelpAbHold,
    },
    Shortcut {
        group: Group::ImageCapture,
        keys: Keys::Fixed("Shift+B"),
        label: Msg::HelpAbCurtain,
    },
    Shortcut {
        group: Group::ImageCapture,
        keys: Keys::Fixed("Shift+S"),
        label: Msg::HelpScreenshotClean,
    },
    Shortcut {
        group: Group::ImageCapture,
        keys: Keys::Fixed("Ctrl+Shift+S"),
        label: Msg::HelpScreenshotSubs,
    },
    Shortcut {
        group: Group::ImageCapture,
        keys: Keys::Fixed("A"),
        label: Msg::HelpAspect,
    },
    // Window & panels
    Shortcut {
        group: Group::WindowPanels,
        keys: Keys::Localized(Msg::HelpKeyFullscreen),
        label: Msg::HelpFullscreen,
    },
    Shortcut {
        group: Group::WindowPanels,
        keys: Keys::Fixed("O"),
        label: Msg::HelpHudPin,
    },
    Shortcut {
        group: Group::WindowPanels,
        keys: Keys::Fixed("T"),
        label: Msg::HelpOnTop,
    },
    Shortcut {
        group: Group::WindowPanels,
        keys: Keys::Fixed("Tab"),
        label: Msg::HelpTracks,
    },
    Shortcut {
        group: Group::WindowPanels,
        keys: Keys::Fixed("I"),
        label: Msg::HelpStats,
    },
    Shortcut {
        group: Group::WindowPanels,
        keys: Keys::Fixed("S"),
        label: Msg::HelpSettings,
    },
    Shortcut {
        group: Group::WindowPanels,
        keys: Keys::Fixed("? / F1"),
        label: Msg::HelpThisModal,
    },
    Shortcut {
        group: Group::WindowPanels,
        keys: Keys::Fixed("Esc"),
        label: Msg::HelpEscape,
    },
];
