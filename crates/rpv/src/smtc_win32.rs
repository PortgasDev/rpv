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
    use super::map_playback_status;
    use crate::media_control::{MediaCommand, MediaSnapshot};
    use core::ffi::c_void;
    use std::io;

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct Guid {
        data1: u32,
        data2: u16,
        data3: u16,
        data4: [u8; 8],
    }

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
        fn GetProcAddress(
            module: *mut c_void,
            proc_name: *const std::ffi::c_char,
        ) -> *const c_void;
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
        get_for_window: unsafe extern "system" fn(
            *mut c_void,
            isize,
            *const Guid,
            *mut *mut c_void,
        ) -> i32,
    }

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
    }

    pub struct SmtcServer {
        smtc: *mut c_void,
        combase: Option<Lib>,
    }

    // SAFETY: SMTC COM calls are only invoked behind the owning `MediaControl` on the main loop.
    unsafe impl Send for SmtcServer {}

    impl SmtcServer {
        pub fn start(
            hwnd: isize,
            _on_command: impl Fn(MediaCommand) + Send + Sync + 'static,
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
                let windows_create_string_reference: WindowsCreateStringReferenceFn =
                    core::mem::transmute(create_str_sym);

                let _ = ro_initialize(0); // RO_INIT_SINGLETHREADED (may already be initialized)
                let class_name: Vec<u16> =
                    "Windows.Media.SystemMediaTransportControls\0".encode_utf16().collect();
                let mut header = HStringHeader { reserved: [0; 24] };
                let mut hstr: *mut c_void = core::ptr::null_mut();
                let hr = windows_create_string_reference(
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
                Ok(Self {
                    smtc,
                    combase: Some(combase),
                })
            }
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
            }
        }
    }

    impl Drop for SmtcServer {
        fn drop(&mut self) {
            if !self.smtc.is_null() {
                // SAFETY: releases our owned interface pointer once before freeing `combase.dll`.
                unsafe {
                    let vtbl = &*(*(self.smtc as *const *const SmtcVtbl));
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
        assert_eq!(map_playback_status(PlaybackStatus::Stopped), WinRtPlaybackStatus::Stopped);
        assert_eq!(map_playback_status(PlaybackStatus::Playing), WinRtPlaybackStatus::Playing);
        assert_eq!(map_playback_status(PlaybackStatus::Paused), WinRtPlaybackStatus::Paused);
        assert_eq!(map_smtc_button(0), Some(MediaCommand::Play));
        assert_eq!(map_smtc_button(1), Some(MediaCommand::Pause));
        assert_eq!(map_smtc_button(2), Some(MediaCommand::Stop));
        assert_eq!(map_smtc_button(6), Some(MediaCommand::Next));
        assert_eq!(map_smtc_button(7), Some(MediaCommand::Previous));
        assert_eq!(map_smtc_button(99), None);
    }
}
