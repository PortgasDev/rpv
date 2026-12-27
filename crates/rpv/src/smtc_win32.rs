//! Windows System Media Transport Controls (SMTC) via `combase.dll` WinRT interop.
//! Button and status mapping helpers stay cross-platform so tests run on Linux too.

use crate::media_control::{MediaCommand, PlaybackStatus};

/// WinRT `MediaPlaybackStatus` enum values.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(i32)]
pub enum WinRtPlaybackStatus {
    Closed = 0,
    Changing = 1,
    Stopped = 2,
    Playing = 3,
    Paused = 4,
}

/// Maps player playback status to WinRT `MediaPlaybackStatus`.
pub fn map_playback_status(status: PlaybackStatus) -> WinRtPlaybackStatus {
    match status {
        PlaybackStatus::Stopped => WinRtPlaybackStatus::Stopped,
        PlaybackStatus::Playing => WinRtPlaybackStatus::Playing,
        PlaybackStatus::Paused => WinRtPlaybackStatus::Paused,
    }
}

/// Maps WinRT `SystemMediaTransportControlsButton` raw values to [`MediaCommand`].
pub fn map_smtc_button(button: i32) -> Option<MediaCommand> {
    match button {
        0 => Some(MediaCommand::Play),
        1 => Some(MediaCommand::Pause),
        2 => Some(MediaCommand::Stop),
        6 => Some(MediaCommand::Next),
        7 => Some(MediaCommand::Previous),
        _ => None,
    }
}

#[cfg(windows)]
mod win {
    use super::{map_playback_status, map_smtc_button};
    use crate::media_control::{MediaCommand, MediaSnapshot};
    use core::ffi::c_void;
    use std::io;
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicU32, Ordering};

    #[repr(C)]
    #[derive(Clone, Copy, PartialEq, Eq)]
    struct Guid {
        data1: u32,
        data2: u16,
        data3: u16,
        data4: [u8; 8],
    }

    const E_NOINTERFACE: i32 = 0x8000_4002u32 as i32;

    // IUnknown {00000000-0000-0000-c000-000000000046}
    const IID_IUNKNOWN: Guid = Guid {
        data1: 0x0000_0000,
        data2: 0x0000,
        data3: 0x0000,
        data4: [0xc0, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x46],
    };

    // IAgileObject {94ea2b94-e9cc-49e0-c0ff-ee64ca8f5b90}
    const IID_IAGILE_OBJECT: Guid = Guid {
        data1: 0x94ea_2b94,
        data2: 0xe9cc,
        data3: 0x49e0,
        data4: [0xc0, 0xff, 0xee, 0x64, 0xca, 0x8f, 0x5b, 0x90],
    };

    // ITypedEventHandler<SystemMediaTransportControls*, SystemMediaTransportControlsButtonPressedEventArgs*>
    // {0557e996-7b23-5bae-aa81-ea0d671143a4}
    const IID_BUTTON_PRESSED_HANDLER: Guid = Guid {
        data1: 0x0557_e996,
        data2: 0x7b23,
        data3: 0x5bae,
        data4: [0xaa, 0x81, 0xea, 0x0d, 0x67, 0x11, 0x43, 0xa4],
    };

    // ISystemMediaTransportControlsInterop {ddb0472d-c911-4a1f-86d9-dc3d71a95f5a}
    const IID_SMTC_INTEROP: Guid = Guid {
        data1: 0xddb0_472d,
        data2: 0xc911,
        data3: 0x4a1f,
        data4: [0x86, 0xd9, 0xdc, 0x3d, 0x71, 0xa9, 0x5f, 0x5a],
    };

    // ISystemMediaTransportControls {99fa3ff4-1742-42a6-902e-087d41f965ec}
    const IID_SMTC: Guid = Guid {
        data1: 0x99fa_3ff4,
        data2: 0x1742,
        data3: 0x42a6,
        data4: [0x90, 0x2e, 0x08, 0x7d, 0x41, 0xf9, 0x65, 0xec],
    };

    #[repr(C)]
    struct HStringHeader {
        reserved: [u8; 24],
    }

    const LOAD_LIBRARY_SEARCH_SYSTEM32: u32 = 0x0000_0800;

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn LoadLibraryExA(
            name: *const std::ffi::c_char,
            file: *mut c_void,
            flags: u32,
        ) -> *mut c_void;
        fn GetProcAddress(module: *mut c_void, proc_name: *const std::ffi::c_char)
        -> *const c_void;
        fn FreeLibrary(module: *mut c_void) -> i32;
    }

    type RoInitializeFn = unsafe extern "system" fn(init_type: i32) -> i32;
    type RoGetActivationFactoryFn = unsafe extern "system" fn(
        activatable_class_id: *mut c_void,
        iid: *const Guid,
        factory: *mut *mut c_void,
    ) -> i32;
    type WindowsCreateStringReferenceFn = unsafe extern "system" fn(
        source_string: *const u16,
        length: u32,
        header: *mut HStringHeader,
        string: *mut *mut c_void,
    ) -> i32;

    struct Lib(*mut c_void);

    impl Drop for Lib {
        fn drop(&mut self) {
            if !self.0.is_null() {
                unsafe {
                    let _ = FreeLibrary(self.0);
                }
            }
        }
    }

    #[repr(C)]
    struct InteropVtbl {
        query_interface: usize,
        add_ref: usize,
        release: unsafe extern "system" fn(*mut c_void) -> u32,
        get_iids: usize,
        get_runtime_class_name: usize,
        get_trust_level: usize,
        get_for_window:
            unsafe extern "system" fn(*mut c_void, isize, *const Guid, *mut *mut c_void) -> i32,
    }

    // Verified against mingw windows.media.h ISystemMediaTransportControlsVtbl slots 0..=33.
    #[repr(C)]
    struct SmtcVtbl {
        query_interface: usize,
        add_ref: usize,
        release: unsafe extern "system" fn(*mut c_void) -> u32,
        get_iids: usize,
        get_runtime_class_name: usize,
        get_trust_level: usize,
        get_playback_status: usize,
        put_playback_status: unsafe extern "system" fn(*mut c_void, i32) -> i32,
        get_display_updater: unsafe extern "system" fn(*mut c_void, *mut *mut c_void) -> i32,
        get_sound_level: usize,
        get_is_enabled: usize,
        put_is_enabled: unsafe extern "system" fn(*mut c_void, u8) -> i32,
        get_is_play_enabled: usize,
        put_is_play_enabled: unsafe extern "system" fn(*mut c_void, u8) -> i32,
        get_is_stop_enabled: usize,
        put_is_stop_enabled: unsafe extern "system" fn(*mut c_void, u8) -> i32,
        get_is_pause_enabled: usize,
        put_is_pause_enabled: unsafe extern "system" fn(*mut c_void, u8) -> i32,
        get_is_record_enabled: usize,
        put_is_record_enabled: usize,
        get_is_fast_forward_enabled: usize,
        put_is_fast_forward_enabled: usize,
        get_is_rewind_enabled: usize,
        put_is_rewind_enabled: usize,
        get_is_previous_enabled: usize,
        put_is_previous_enabled: unsafe extern "system" fn(*mut c_void, u8) -> i32,
        get_is_next_enabled: usize,
        put_is_next_enabled: unsafe extern "system" fn(*mut c_void, u8) -> i32,
        get_is_channel_up_enabled: usize,
        put_is_channel_up_enabled: usize,
        get_is_channel_down_enabled: usize,
        put_is_channel_down_enabled: usize,
        add_button_pressed: unsafe extern "system" fn(*mut c_void, *mut c_void, *mut i64) -> i32,
        remove_button_pressed: unsafe extern "system" fn(*mut c_void, i64) -> i32,
    }

    #[repr(C)]
    struct ButtonPressedArgsVtbl {
        query_interface: usize,
        add_ref: usize,
        release: usize,
        get_iids: usize,
        get_runtime_class_name: usize,
        get_trust_level: usize,
        get_button: unsafe extern "system" fn(*mut c_void, *mut i32) -> i32,
    }

    // Verified against mingw windows.media.h ISystemMediaTransportControlsDisplayUpdaterVtbl 0..=17.
    #[repr(C)]
    struct DisplayUpdaterVtbl {
        query_interface: usize,
        add_ref: usize,
        release: unsafe extern "system" fn(*mut c_void) -> u32,
        get_iids: usize,
        get_runtime_class_name: usize,
        get_trust_level: usize,
        get_type: usize,
        put_type: unsafe extern "system" fn(*mut c_void, i32) -> i32,
        get_app_media_id: usize,
        put_app_media_id: usize,
        get_thumbnail: usize,
        put_thumbnail: usize,
        get_music_properties: unsafe extern "system" fn(*mut c_void, *mut *mut c_void) -> i32,
        get_video_properties: unsafe extern "system" fn(*mut c_void, *mut *mut c_void) -> i32,
        get_image_properties: usize,
        copy_from_file_async: usize,
        clear_all: usize,
        update: unsafe extern "system" fn(*mut c_void) -> i32,
    }

    #[repr(C)]
    struct VideoPropsVtbl {
        query_interface: usize,
        add_ref: usize,
        release: unsafe extern "system" fn(*mut c_void) -> u32,
        get_iids: usize,
        get_runtime_class_name: usize,
        get_trust_level: usize,
        get_title: usize,
        put_title: unsafe extern "system" fn(*mut c_void, *mut c_void) -> i32,
        get_subtitle: usize,
        put_subtitle: unsafe extern "system" fn(*mut c_void, *mut c_void) -> i32,
    }

    #[repr(C)]
    struct MusicPropsVtbl {
        query_interface: usize,
        add_ref: usize,
        release: unsafe extern "system" fn(*mut c_void) -> u32,
        get_iids: usize,
        get_runtime_class_name: usize,
        get_trust_level: usize,
        get_title: usize,
        put_title: unsafe extern "system" fn(*mut c_void, *mut c_void) -> i32,
        get_album_artist: usize,
        put_album_artist: usize,
        get_artist: usize,
        put_artist: unsafe extern "system" fn(*mut c_void, *mut c_void) -> i32,
    }

    #[repr(C)]
    struct ButtonPressedHandlerVtbl {
        query_interface: unsafe extern "system" fn(
            *mut ButtonPressedHandler,
            *const Guid,
            *mut *mut c_void,
        ) -> i32,
        add_ref: unsafe extern "system" fn(*mut ButtonPressedHandler) -> u32,
        release: unsafe extern "system" fn(*mut ButtonPressedHandler) -> u32,
        invoke:
            unsafe extern "system" fn(*mut ButtonPressedHandler, *mut c_void, *mut c_void) -> i32,
    }

    #[repr(C)]
    struct ButtonPressedHandler {
        vtbl: *const ButtonPressedHandlerVtbl,
        ref_count: AtomicU32,
        on_command: Box<dyn Fn(MediaCommand) + Send + Sync>,
    }

    unsafe extern "system" fn handler_qi(
        this: *mut ButtonPressedHandler,
        iid: *const Guid,
        out: *mut *mut c_void,
    ) -> i32 {
        if out.is_null() || iid.is_null() {
            return E_NOINTERFACE;
        }
        let g = unsafe { *iid };
        if g == IID_IUNKNOWN || g == IID_IAGILE_OBJECT || g == IID_BUTTON_PRESSED_HANDLER {
            unsafe {
                handler_add_ref(this);
                *out = this.cast();
            }
            0
        } else {
            unsafe {
                *out = core::ptr::null_mut();
            }
            E_NOINTERFACE
        }
    }

    unsafe extern "system" fn handler_add_ref(this: *mut ButtonPressedHandler) -> u32 {
        unsafe { (*this).ref_count.fetch_add(1, Ordering::Relaxed) + 1 }
    }

    unsafe extern "system" fn handler_release(this: *mut ButtonPressedHandler) -> u32 {
        let prev = unsafe { (*this).ref_count.fetch_sub(1, Ordering::AcqRel) };
        if prev == 1 {
            unsafe {
                drop(Box::from_raw(this));
            }
        }
        prev - 1
    }

    unsafe extern "system" fn handler_invoke(
        this: *mut ButtonPressedHandler,
        _sender: *mut c_void,
        args: *mut c_void,
    ) -> i32 {
        if !args.is_null() {
            let mut button = -1i32;
            let hr = unsafe {
                let vtbl = &*(*(args as *const *const ButtonPressedArgsVtbl));
                (vtbl.get_button)(args, &mut button)
            };
            if hr >= 0
                && let Some(cmd) = map_smtc_button(button)
            {
                unsafe {
                    ((*this).on_command)(cmd);
                }
            }
        }
        0
    }

    static BUTTON_PRESSED_VTBL: ButtonPressedHandlerVtbl = ButtonPressedHandlerVtbl {
        query_interface: handler_qi,
        add_ref: handler_add_ref,
        release: handler_release,
        invoke: handler_invoke,
    };

    type MetaKey = (String, Option<String>, bool, bool, bool);

    pub struct SmtcServer {
        smtc: *mut c_void,
        create_string_ref: WindowsCreateStringReferenceFn,
        button_token: Option<i64>,
        handler: *mut ButtonPressedHandler,
        last_meta: Mutex<Option<MetaKey>>,
        combase: Option<Lib>,
    }

    // SAFETY: SMTC COM calls are only invoked behind the owning `MediaControl` on the main loop;
    // the handler implements `IAgileObject` and uses atomic refcounting for WinRT threadpool calls.
    unsafe impl Send for SmtcServer {}

    impl SmtcServer {
        pub fn start(
            hwnd: isize,
            on_command: impl Fn(MediaCommand) + Send + Sync + 'static,
        ) -> io::Result<Self> {
            unsafe {
                let module = LoadLibraryExA(
                    c"combase.dll".as_ptr(),
                    core::ptr::null_mut(),
                    LOAD_LIBRARY_SEARCH_SYSTEM32,
                );
                if module.is_null() {
                    return Err(io::Error::new(
                        io::ErrorKind::Unsupported,
                        "combase.dll unavailable",
                    ));
                }
                let combase = Lib(module);
                let ro_init_sym = GetProcAddress(module, c"RoInitialize".as_ptr());
                let ro_factory_sym = GetProcAddress(module, c"RoGetActivationFactory".as_ptr());
                let create_str_sym =
                    GetProcAddress(module, c"WindowsCreateStringReference".as_ptr());
                if ro_init_sym.is_null() || ro_factory_sym.is_null() || create_str_sym.is_null() {
                    return Err(io::Error::new(
                        io::ErrorKind::Unsupported,
                        "WinRT symbols unavailable in combase.dll",
                    ));
                }
                let ro_initialize: RoInitializeFn = core::mem::transmute(ro_init_sym);
                let ro_get_activation_factory: RoGetActivationFactoryFn =
                    core::mem::transmute(ro_factory_sym);
                let create_string_ref: WindowsCreateStringReferenceFn =
                    core::mem::transmute(create_str_sym);

                let _ = ro_initialize(0); // RO_INIT_SINGLETHREADED (may already be initialized)
                let class_name: Vec<u16> = "Windows.Media.SystemMediaTransportControls\0"
                    .encode_utf16()
                    .collect();
                let mut header = HStringHeader { reserved: [0; 24] };
                let mut hstr: *mut c_void = core::ptr::null_mut();
                let hr = create_string_ref(
                    class_name.as_ptr(),
                    (class_name.len() - 1) as u32,
                    &mut header,
                    &mut hstr,
                );
                if hr < 0 {
                    return Err(io::Error::from_raw_os_error(hr));
                }
                let mut interop: *mut c_void = core::ptr::null_mut();
                let hr = ro_get_activation_factory(hstr, &IID_SMTC_INTEROP, &mut interop);
                if hr < 0 || interop.is_null() {
                    return Err(io::Error::from_raw_os_error(hr));
                }
                let mut smtc: *mut c_void = core::ptr::null_mut();
                let vtbl = &*(*(interop as *const *const InteropVtbl));
                let hr = (vtbl.get_for_window)(interop, hwnd, &IID_SMTC, &mut smtc);
                let _ = (vtbl.release)(interop);
                if hr < 0 || smtc.is_null() {
                    return Err(io::Error::from_raw_os_error(hr));
                }

                let smtc_vtbl = &*(*(smtc as *const *const SmtcVtbl));
                let _ = (smtc_vtbl.put_is_enabled)(smtc, 1);
                let _ = (smtc_vtbl.put_is_play_enabled)(smtc, 1);
                let _ = (smtc_vtbl.put_is_pause_enabled)(smtc, 1);
                let _ = (smtc_vtbl.put_is_stop_enabled)(smtc, 1);

                let handler = Box::into_raw(Box::new(ButtonPressedHandler {
                    vtbl: &BUTTON_PRESSED_VTBL,
                    ref_count: AtomicU32::new(1),
                    on_command: Box::new(on_command),
                }));
                let mut token = 0i64;
                let hr = (smtc_vtbl.add_button_pressed)(smtc, handler.cast(), &mut token);
                let button_token = if hr >= 0 {
                    Some(token)
                } else {
                    let _ = handler_release(handler);
                    None
                };

                Ok(Self {
                    smtc,
                    create_string_ref,
                    button_token,
                    handler: if button_token.is_some() {
                        handler
                    } else {
                        core::ptr::null_mut()
                    },
                    last_meta: Mutex::new(None),
                    combase: Some(combase),
                })
            }
        }

        unsafe fn make_hstr(
            create: WindowsCreateStringReferenceFn,
            text: &str,
            header: &mut HStringHeader,
            buf: &mut Vec<u16>,
        ) -> *mut c_void {
            buf.clear();
            buf.extend(text.encode_utf16());
            buf.push(0);
            let mut hstr: *mut c_void = core::ptr::null_mut();
            let hr = unsafe { create(buf.as_ptr(), (buf.len() - 1) as u32, header, &mut hstr) };
            if hr >= 0 { hstr } else { core::ptr::null_mut() }
        }

        pub fn update(&self, snapshot: &MediaSnapshot) {
            if self.smtc.is_null() {
                return;
            }
            let status = map_playback_status(snapshot.status) as i32;
            // SAFETY: `self.smtc` is a valid ISystemMediaTransportControls interface pointer.
            unsafe {
                let vtbl = &*(*(self.smtc as *const *const SmtcVtbl));
                let _ = (vtbl.put_playback_status)(self.smtc, status);

                let key: MetaKey = (
                    snapshot.title.clone(),
                    snapshot.subtitle.clone(),
                    snapshot.is_audio,
                    snapshot.can_go_next,
                    snapshot.can_go_previous,
                );
                let changed = {
                    let mut last = self.last_meta.lock().unwrap_or_else(|e| e.into_inner());
                    if last.as_ref() == Some(&key) {
                        false
                    } else {
                        *last = Some(key);
                        true
                    }
                };
                if !changed {
                    return;
                }
                let _ = (vtbl.put_is_next_enabled)(self.smtc, u8::from(snapshot.can_go_next));
                let _ =
                    (vtbl.put_is_previous_enabled)(self.smtc, u8::from(snapshot.can_go_previous));

                let mut updater: *mut c_void = core::ptr::null_mut();
                if (vtbl.get_display_updater)(self.smtc, &mut updater) < 0 || updater.is_null() {
                    return;
                }
                let up_vtbl = &*(*(updater as *const *const DisplayUpdaterVtbl));
                let mut h_title = HStringHeader { reserved: [0; 24] };
                let mut h_sub = HStringHeader { reserved: [0; 24] };
                let mut b_title = Vec::new();
                let mut b_sub = Vec::new();
                let title_h = Self::make_hstr(
                    self.create_string_ref,
                    &snapshot.title,
                    &mut h_title,
                    &mut b_title,
                );
                let sub_text = snapshot.subtitle.as_deref().unwrap_or("");
                let sub_h =
                    Self::make_hstr(self.create_string_ref, sub_text, &mut h_sub, &mut b_sub);

                if snapshot.is_audio {
                    let _ = (up_vtbl.put_type)(updater, 1); // MediaPlaybackType::Music
                    let mut props: *mut c_void = core::ptr::null_mut();
                    if (up_vtbl.get_music_properties)(updater, &mut props) >= 0 && !props.is_null()
                    {
                        let pv = &*(*(props as *const *const MusicPropsVtbl));
                        if !title_h.is_null() {
                            let _ = (pv.put_title)(props, title_h);
                        }
                        if !sub_h.is_null() {
                            let _ = (pv.put_artist)(props, sub_h);
                        }
                        let _ = (pv.release)(props);
                    }
                } else {
                    let _ = (up_vtbl.put_type)(updater, 2); // MediaPlaybackType::Video
                    let mut props: *mut c_void = core::ptr::null_mut();
                    if (up_vtbl.get_video_properties)(updater, &mut props) >= 0 && !props.is_null()
                    {
                        let pv = &*(*(props as *const *const VideoPropsVtbl));
                        if !title_h.is_null() {
                            let _ = (pv.put_title)(props, title_h);
                        }
                        if !sub_h.is_null() {
                            let _ = (pv.put_subtitle)(props, sub_h);
                        }
                        let _ = (pv.release)(props);
                    }
                }
                let _ = (up_vtbl.update)(updater);
                let _ = (up_vtbl.release)(updater);
            }
        }
    }

    impl Drop for SmtcServer {
        fn drop(&mut self) {
            if !self.smtc.is_null() {
                // SAFETY: unregisters our button handler and releases owned COM pointers before freeing `combase.dll`.
                unsafe {
                    let vtbl = &*(*(self.smtc as *const *const SmtcVtbl));
                    if let Some(token) = self.button_token.take() {
                        let _ = (vtbl.remove_button_pressed)(self.smtc, token);
                    }
                    if !self.handler.is_null() {
                        let _ = handler_release(self.handler);
                        self.handler = core::ptr::null_mut();
                    }
                    let _ = (vtbl.release)(self.smtc);
                }
                self.smtc = core::ptr::null_mut();
            }
            self.combase = None;
        }
    }
}

#[cfg(windows)]
pub use win::SmtcServer;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn maps_buttons_and_status_accurately() {
        assert_eq!(
            map_playback_status(PlaybackStatus::Stopped),
            WinRtPlaybackStatus::Stopped
        );
        assert_eq!(
            map_playback_status(PlaybackStatus::Playing),
            WinRtPlaybackStatus::Playing
        );
        assert_eq!(
            map_playback_status(PlaybackStatus::Paused),
            WinRtPlaybackStatus::Paused
        );
        assert_eq!(map_smtc_button(0), Some(MediaCommand::Play));
        assert_eq!(map_smtc_button(1), Some(MediaCommand::Pause));
        assert_eq!(map_smtc_button(2), Some(MediaCommand::Stop));
        assert_eq!(map_smtc_button(6), Some(MediaCommand::Next));
        assert_eq!(map_smtc_button(7), Some(MediaCommand::Previous));
        assert_eq!(map_smtc_button(99), None);
    }
}
