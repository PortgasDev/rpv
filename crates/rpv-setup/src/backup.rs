//! Backup and rollback of an existing `rpv.exe` across silent Inno Setup upgrades.

use std::ffi::OsString;
use std::fs::{self, File};
use std::io;
use std::path::{Path, PathBuf};

/// Returns `<exe>.prev` without stripping `.exe` (e.g., `rpv.exe` -> `rpv.exe.prev`).
pub fn prev_path(exe: &Path) -> PathBuf {
    let mut name: OsString = exe.as_os_str().to_os_string();
    name.push(".prev");
    PathBuf::from(name)
}

fn temp_backup_path(exe: &Path) -> PathBuf {
    let mut name: OsString = exe.as_os_str().to_os_string();
    name.push(format!(".prev.tmp.{}", std::process::id()));
    PathBuf::from(name)
}

/// Holds a durable `.prev` copy of `target` while an installer upgrade runs.
pub struct ExeBackup {
    target: PathBuf,
    prev: PathBuf,
}

impl ExeBackup {
    /// Creates `<target>.prev` atomically if `target` currently exists as a regular file.
    /// Returns `Ok(None)` for fresh installs where no prior binary is present.
    pub fn create(target: &Path) -> io::Result<Option<Self>> {
        if !target.is_file() {
            return Ok(None);
        }
        let prev = prev_path(target);
        let tmp = temp_backup_path(target);
        let _ = fs::remove_file(&tmp);
        fs::copy(target, &tmp)?;
        if let Ok(f) = File::open(&tmp) {
            let _ = f.sync_all();
        }
        if let Err(e) = crate::conf::rename_with_retry(&tmp, &prev) {
            let _ = fs::remove_file(&tmp);
            return Err(e);
        }
        Ok(Some(Self {
            target: target.to_path_buf(),
            prev,
        }))
    }

    pub fn prev(&self) -> &Path {
        &self.prev
    }

    /// Removes the backup after a verified successful upgrade.
    pub fn commit(self) -> io::Result<()> {
        match fs::remove_file(&self.prev) {
            Ok(()) => Ok(()),
            Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(()),
            Err(e) => Err(e),
        }
    }

    /// Restores the backup over `target` after a failed or incomplete upgrade.
    /// Returns `Ok(true)` if the backup existed and was restored.
    pub fn restore(self) -> io::Result<bool> {
        if !self.prev.is_file() {
            return Ok(false);
        }
        if crate::conf::rename_with_retry(&self.prev, &self.target).is_ok() {
            return Ok(true);
        }
        fs::copy(&self.prev, &self.target)?;
        if let Ok(f) = File::open(&self.target) {
            let _ = f.sync_all();
        }
        let _ = fs::remove_file(&self.prev);
        Ok(true)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    fn test_dir(name: &str) -> PathBuf {
        static SEQ: AtomicU64 = AtomicU64::new(0);
        let id = SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "rpv-setup-backup-{name}-{}-{id}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn prev_path_appends_prev_without_dropping_exe() {
        assert_eq!(
            prev_path(Path::new("/app/bin/rpv.exe")),
            PathBuf::from("/app/bin/rpv.exe.prev")
        );
        assert_eq!(
            prev_path(Path::new("rpv.exe")),
            PathBuf::from("rpv.exe.prev")
        );
    }

    #[test]
    fn fresh_install_without_existing_exe_is_noop() {
        let dir = test_dir("fresh");
        let target = dir.join("rpv.exe");
        assert!(ExeBackup::create(&target).unwrap().is_none());
        assert!(!prev_path(&target).exists());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn failed_update_restores_previous_exe_when_target_missing_or_corrupted() {
        let dir = test_dir("restore");
        let target = dir.join("rpv.exe");
        fs::write(&target, b"old-binary-bytes").unwrap();

        // Missing target case.
        let b1 = ExeBackup::create(&target).unwrap().unwrap();
        assert_eq!(fs::read(b1.prev()).unwrap(), b"old-binary-bytes");
        fs::remove_file(&target).unwrap();
        assert!(b1.restore().unwrap());
        assert_eq!(fs::read(&target).unwrap(), b"old-binary-bytes");
        assert!(!prev_path(&target).exists());

        // Corrupted / truncated target case.
        let b2 = ExeBackup::create(&target).unwrap().unwrap();
        fs::write(&target, b"corrupt").unwrap();
        assert!(b2.restore().unwrap());
        assert_eq!(fs::read(&target).unwrap(), b"old-binary-bytes");
        assert!(!prev_path(&target).exists());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn successful_update_commits_and_removes_prev_backup() {
        let dir = test_dir("commit");
        let target = dir.join("rpv.exe");
        fs::write(&target, b"old-binary").unwrap();
        let backup = ExeBackup::create(&target).unwrap().unwrap();
        assert!(backup.prev().is_file());
        fs::write(&target, b"new-binary").unwrap();
        backup.commit().unwrap();
        assert_eq!(fs::read(&target).unwrap(), b"new-binary");
        assert!(!prev_path(&target).exists());
        let _ = fs::remove_dir_all(&dir);
    }
}
