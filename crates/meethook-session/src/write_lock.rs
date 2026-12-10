//! The writer guard for the root's shared state.
//!
//! `speakers.json` and the transcripts are written by `transcribe`, `enroll`, `forget --yes`
//! and `meeting`, and `run_batch` reads `speakers.json` once at the start on the assumption
//! that nobody rewrites it underneath it. This lock makes that assumption true: each of those
//! commands takes `<root>/write.lock` before it touches anything and refuses, naming the holder,
//! while another one has it.
//!
//! It is a different file from `record.lock` on purpose. `enroll` must work while a call is
//! being recorded, so `record` never takes this lock and the two never conflict.
//!
//! The mechanism, and every reason for it (kernel-answered liveness, OFD rather than POSIX
//! locks, never unlinking the file, `O_CLOEXEC`, the holder line being messaging only, network
//! mounts), is the one in [`crate::record_lock`]; this module reuses its helpers rather than
//! restating them. Non-blocking, like `record`'s: two waiters is the shape that guard rejects,
//! and `enroll` is interactive, so a refusal that names the holder beats a silent hang.
//!
//! Read-only commands (`speakers`, `sessions`, `enroll --list`/`--dry-run`, `forget` without
//! `--yes`, `meeting` without a change) never take it, and so keep running while it is held.

use std::os::fd::{AsRawFd, RawFd};
use std::path::Path;

use crate::record_lock::{
    open_lock_file, probe_path, read_holder, try_ofd_write_lock, write_holder_metadata,
};
use crate::{Error, Holder, LockState, Paths, Result};

/// The live guard. Releasing it is dropping it, for the reasons given on
/// [`RecordLock`](crate::RecordLock): there is deliberately no `unlock`.
#[derive(Debug)]
pub struct WriteLock {
    file: std::fs::File,
}

/// The outcome of [`WriteLock::acquire`].
#[derive(Debug)]
pub enum WriteAcquisition {
    /// Nothing else is writing to this root. Keep the guard for the whole command.
    Held(WriteLock),
    /// Another live command holds it. Refuse, and name it.
    Taken(Holder),
}

impl WriteLock {
    /// Takes `<root>/write.lock` on behalf of this process, creating the root and the file if
    /// they do not exist yet. Non-blocking; an unexpected errno is an error naming the path, as
    /// for `RecordLock::acquire`.
    pub fn acquire(paths: &Paths) -> Result<WriteAcquisition> {
        let path = paths.write_lock();
        let parent = path.parent().unwrap_or_else(|| Path::new("."));
        std::fs::create_dir_all(parent).map_err(|e| Error::io(parent, e))?;

        let file = open_lock_file(&path)?;

        if let Err(e) = try_ofd_write_lock(file.as_raw_fd()) {
            return match e.raw_os_error() {
                Some(libc::EAGAIN) | Some(libc::EACCES) => {
                    Ok(WriteAcquisition::Taken(read_holder(&path)))
                }
                _ => Err(Error::io(&path, e)),
            };
        }

        // After acquiring, never before: see `RecordLock::acquire`.
        write_holder_metadata(&file, &path)?;

        Ok(WriteAcquisition::Held(WriteLock { file }))
    }

    /// Asks whether another process holds `<root>/write.lock`, without taking it.
    ///
    /// Read-only like [`RecordLock::probe`](crate::RecordLock::probe): no `O_CREAT`, so probing
    /// a root nobody has written to leaves nothing behind. The menu bar uses it to say that
    /// another command is writing before it starts a transcription that would be refused.
    pub fn probe(paths: &Paths) -> LockState {
        probe_path(&paths.write_lock())
    }
}

impl AsRawFd for WriteLock {
    /// Exposed so the descriptor's flags can be asserted rather than assumed.
    fn as_raw_fd(&self) -> RawFd {
        self.file.as_raw_fd()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use std::os::unix::process::ExitStatusExt;
    use std::time::{Duration, Instant};

    use crate::record_lock::tests::serial;
    use crate::{Acquisition, LockState, RecordLock};

    fn held(root: &Path) -> WriteLock {
        match WriteLock::acquire(&Paths::new(root)).unwrap() {
            WriteAcquisition::Held(lock) => lock,
            WriteAcquisition::Taken(holder) => panic!("expected the lock, held by {holder:?}"),
        }
    }

    fn taken(root: &Path) -> Holder {
        match WriteLock::acquire(&Paths::new(root)).unwrap() {
            WriteAcquisition::Held(_) => panic!("expected the lock to be held by someone else"),
            WriteAcquisition::Taken(holder) => holder,
        }
    }

    #[test]
    fn a_second_acquire_refuses_and_names_the_holder() {
        let _serial = serial();
        let dir = tempfile::tempdir().unwrap();
        let _lock = held(dir.path());

        let holder = taken(dir.path());
        assert_eq!(holder.pid, Some(std::process::id()));
        assert_eq!(
            holder.argv.as_deref(),
            Some(std::env::args().collect::<Vec<_>>().join(" ").as_str())
        );
        assert!(holder.started.is_some());
    }

    #[test]
    fn a_probe_sees_the_lock_without_creating_or_taking_it() {
        let _serial = serial();
        let dir = tempfile::tempdir().unwrap();
        let paths = Paths::new(dir.path());

        assert_eq!(WriteLock::probe(&paths), LockState::Free);
        assert!(!paths.write_lock().exists(), "a probe must not create it");

        let lock = held(dir.path());
        match WriteLock::probe(&paths) {
            LockState::Held(holder) => assert_eq!(holder.pid, Some(std::process::id())),
            other => panic!("expected Held, got {other:?}"),
        }

        drop(lock);
        assert_eq!(WriteLock::probe(&paths), LockState::Free);
        let _again = held(dir.path());
    }

    #[test]
    fn dropping_releases_and_the_file_stays() {
        let _serial = serial();
        let dir = tempfile::tempdir().unwrap();
        drop(held(dir.path()));
        assert!(Paths::new(dir.path()).write_lock().exists());
        let _again = held(dir.path());
    }

    /// Recording runs alongside writing: the two locks are different files.
    #[test]
    fn the_record_lock_and_the_write_lock_are_held_at_once() {
        let _serial = serial();
        let dir = tempfile::tempdir().unwrap();
        let paths = Paths::new(dir.path());

        let _write = held(dir.path());
        assert_eq!(RecordLock::probe(&paths), LockState::Free);
        let Acquisition::Held(_record) = RecordLock::acquire(&paths).unwrap() else {
            panic!("a held write lock must not stop a recorder");
        };
        taken(dir.path());
    }

    const HOLDER_HELPER_ENV: &str = "MEETHOOK_WRITE_LOCK_HOLDER_HELPER";

    fn spawn_holder(root: &Path) -> std::process::Child {
        let mut child = std::process::Command::new(std::env::current_exe().unwrap())
            .arg("--exact")
            .arg("write_lock::tests::a_sigkilled_holder_releases_the_lock")
            .stdin(std::process::Stdio::null())
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .env(HOLDER_HELPER_ENV, root)
            .spawn()
            .expect("spawning the holder helper");

        let path = Paths::new(root).write_lock();
        let deadline = Instant::now() + Duration::from_secs(30);
        let marker = format!("\"pid\":{}", child.id());
        loop {
            let bytes = std::fs::read(&path).unwrap_or_default();
            if String::from_utf8_lossy(&bytes).contains(&marker) {
                return child;
            }
            if Instant::now() > deadline || child.try_wait().unwrap().is_some() {
                panic!("the helper never acquired {path:?}");
            }
            std::thread::sleep(Duration::from_millis(20));
        }
    }

    /// The holder is a re-executed copy of this test binary, killed by signal: the kernel has to
    /// release the lock with no cleanup from anyone.
    #[test]
    fn a_sigkilled_holder_releases_the_lock() {
        let _serial = serial();
        if std::env::var_os(HOLDER_HELPER_ENV).is_some() {
            let _lock = held(Path::new(&std::env::var(HOLDER_HELPER_ENV).unwrap()));
            std::thread::sleep(Duration::from_secs(60));
            return;
        }

        let dir = tempfile::tempdir().unwrap();
        let mut child = spawn_holder(dir.path());

        // Held while the child lives, from this process's point of view.
        let holder = taken(dir.path());
        assert_eq!(holder.pid, Some(child.id()));

        // SAFETY: `child` is this test's own live, un-waited process.
        let killed = unsafe { libc::kill(child.id() as libc::pid_t, libc::SIGKILL) } == 0;
        assert!(killed, "signalling our own child failed");
        assert_eq!(child.wait().unwrap().signal(), Some(libc::SIGKILL));

        // The file still stands and the lock is ours to take.
        assert!(Paths::new(dir.path()).write_lock().exists());
        let _lock = held(dir.path());
    }

    #[test]
    fn the_descriptor_is_close_on_exec() {
        let _serial = serial();
        let dir = tempfile::tempdir().unwrap();
        let lock = held(dir.path());

        // SAFETY: `F_GETFD` reads flags of a descriptor this process owns.
        let flags = unsafe { libc::fcntl(lock.as_raw_fd(), libc::F_GETFD) };
        assert!(flags >= 0, "F_GETFD: {}", std::io::Error::last_os_error());
        assert_ne!(flags & libc::FD_CLOEXEC, 0, "missing FD_CLOEXEC");
    }
}
