//! The writer guard (`write.lock`) seen from outside: the built binary is run against a root
//! whose lock this test holds.
//!
//! - `transcribe` and the writing path of `enroll` refuse, non-zero, naming the holder.
//! - A live `record` (its own lock, `record.lock`) stops neither.
//! - The read-only faces (`enroll --list`, `speakers`, `sessions`) run while it is held.

use std::path::Path;
use std::process::{Command, Output, Stdio};

use meethook_session::{Acquisition, Paths, RecordLock, WriteAcquisition, WriteLock};

fn hold_write_lock(root: &Path) -> WriteLock {
    match WriteLock::acquire(&Paths::new(root)) {
        Ok(WriteAcquisition::Held(lock)) => lock,
        other => panic!("expected to take the write lock of {root:?}, got {other:?}"),
    }
}

fn run(root: &Path, args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_meethook"))
        .arg("--root")
        .arg(root)
        .args(args)
        .stdin(Stdio::null())
        .output()
        .expect("running the built binary")
}

fn stderr(out: &Output) -> String {
    String::from_utf8_lossy(&out.stderr).into_owned()
}

#[test]
fn a_held_write_lock_refuses_transcribe_and_names_the_holder() {
    let dir = tempfile::tempdir().unwrap();
    let _lock = hold_write_lock(dir.path());

    let out = run(dir.path(), &["transcribe"]);
    let text = stderr(&out);
    assert!(!out.status.success(), "{text}");
    assert!(
        text.contains("another meethook command is writing"),
        "{text}"
    );
    assert!(
        text.contains(&format!("pid {}", std::process::id())),
        "{text}"
    );
}

#[test]
fn a_held_write_lock_refuses_the_writing_path_of_enroll() {
    let dir = tempfile::tempdir().unwrap();
    let _lock = hold_write_lock(dir.path());

    let out = run(dir.path(), &["enroll", "--plain"]);
    let text = stderr(&out);
    assert!(!out.status.success(), "{text}");
    assert!(text.contains("meethook enroll cannot start"), "{text}");
    assert!(
        text.contains(&format!("pid {}", std::process::id())),
        "{text}"
    );
}

#[test]
fn read_only_commands_run_while_the_write_lock_is_held() {
    let dir = tempfile::tempdir().unwrap();
    let _lock = hold_write_lock(dir.path());

    for args in [
        &["enroll", "--list"][..],
        &["enroll", "--dry-run"][..],
        &["speakers"][..],
        &["sessions"][..],
    ] {
        let out = run(dir.path(), args);
        let text = stderr(&out);
        assert!(!text.contains("is writing to"), "{args:?}: {text}");
    }
}

#[test]
fn a_live_recorder_does_not_stop_a_writer() {
    let dir = tempfile::tempdir().unwrap();
    let Ok(Acquisition::Held(_record)) = RecordLock::acquire(&Paths::new(dir.path())) else {
        panic!("could not take the record lock");
    };

    let out = run(dir.path(), &["transcribe"]);
    let text = stderr(&out);
    assert!(!text.contains("is writing to"), "{text}");
    // And it released its own lock on the way out.
    let _again = hold_write_lock(dir.path());
}
