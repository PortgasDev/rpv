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
pub struct Shortcut {
    pub group: Group,
    pub keys: &'static str,
    pub label: Msg,
}

pub const SHORTCUTS: &[Shortcut] = &[
    // Playback
    Shortcut {
        group: Group::Playback,
        keys: "Space / P",
        label: Msg::HelpPlayPause,
    },
    Shortcut {
        group: Group::Playback,
        keys: "[ / ] / Backspace",
        label: Msg::HelpSpeed,
    },
    Shortcut {
        group: Group::Playback,
        keys: "L",
        label: Msg::HelpLoop,
    },
    Shortcut {
        group: Group::Playback,
        keys: "Ctrl+R",
        label: Msg::HelpResetOverrides,
    },
    // Navigation
    Shortcut {
        group: Group::Navigation,
        keys: "← / →",
        label: Msg::HelpSeekShort,
    },
    Shortcut {
        group: Group::Navigation,
        keys: "↑ / ↓",
        label: Msg::HelpSeekLong,
    },
    Shortcut {
        group: Group::Navigation,
        keys: ", / .",
        label: Msg::HelpFrameStep,
    },
    Shortcut {
        group: Group::Navigation,
        keys: "PgUp / PgDn",
        label: Msg::HelpChapter,
    },
    Shortcut {
        group: Group::Navigation,
        keys: "< / >",
        label: Msg::HelpPrevNext,
    },
    // Audio & subtitles
    Shortcut {
        group: Group::AudioSubtitles,
        keys: "9 / 0 / Wheel",
        label: Msg::HelpVolume,
    },
    Shortcut {
        group: Group::AudioSubtitles,
        keys: "M",
        label: Msg::HelpMute,
    },
    Shortcut {
        group: Group::AudioSubtitles,
        keys: "#",
        label: Msg::HelpAudioCycle,
    },
    Shortcut {
        group: Group::AudioSubtitles,
        keys: "J / V",
        label: Msg::HelpSubCycle,
    },
    Shortcut {
        group: Group::AudioSubtitles,
        keys: "Z / X / Shift+Z",
        label: Msg::HelpSubDelay,
    },
    Shortcut {
        group: Group::AudioSubtitles,
        keys: "Ctrl+- / = / 0",
        label: Msg::HelpAudioDelay,
    },
    // Image, A/B & capture
    Shortcut {
        group: Group::ImageCapture,
        keys: "B (hold)",
        label: Msg::HelpAbHold,
    },
    Shortcut {
        group: Group::ImageCapture,
        keys: "Shift+B",
        label: Msg::HelpAbCurtain,
    },
    Shortcut {
        group: Group::ImageCapture,
        keys: "Shift+S",
        label: Msg::HelpScreenshotClean,
    },
    Shortcut {
        group: Group::ImageCapture,
        keys: "Ctrl+Shift+S",
        label: Msg::HelpScreenshotSubs,
    },
    Shortcut {
        group: Group::ImageCapture,
        keys: "A",
        label: Msg::HelpAspect,
    },
    // Window & panels
    Shortcut {
        group: Group::WindowPanels,
        keys: "F / Dbl-click",
        label: Msg::HelpFullscreen,
    },
    Shortcut {
        group: Group::WindowPanels,
        keys: "O",
        label: Msg::HelpHudPin,
    },
    Shortcut {
        group: Group::WindowPanels,
        keys: "T",
        label: Msg::HelpOnTop,
    },
    Shortcut {
        group: Group::WindowPanels,
        keys: "Tab",
        label: Msg::HelpTracks,
    },
    Shortcut {
        group: Group::WindowPanels,
        keys: "I",
        label: Msg::HelpStats,
    },
    Shortcut {
        group: Group::WindowPanels,
        keys: "S",
        label: Msg::HelpSettings,
    },
    Shortcut {
        group: Group::WindowPanels,
        keys: "? / F1",
        label: Msg::HelpThisModal,
    },
    Shortcut {
        group: Group::WindowPanels,
        keys: "Esc",
        label: Msg::HelpEscape,
    },
];
