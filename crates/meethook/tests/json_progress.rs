//! `meethook transcribe --json-progress` seen from outside the process: stdout is JSON lines and
//! nothing else, the run ends with `run_finished`, and the default mode still prints for humans
//! and never reads stdin.
//!
//! Nothing here needs a model: an empty root and an id that is not on disk both finish before
//! any engine is opened.

use std::io::Read;
use std::path::Path;
use std::process::{Command, Output, Stdio};

/// Runs `meethook --root <root> transcribe <args>` with stdin a pipe this test holds open, as a
/// parent of `--json-progress` is required to.
fn transcribe(root: &Path, args: &[&str]) -> Output {
    let mut child = Command::new(env!("CARGO_BIN_EXE_meethook"))
        .arg("--root")
        .arg(root)
        .arg("transcribe")
        .args(args)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawning the built meethook");
    let held = child.stdin.take().expect("a piped stdin");
    let mut stdout = child.stdout.take().unwrap();
    let mut text = Vec::new();
    stdout.read_to_end(&mut text).unwrap();
    let mut output = child.wait_with_output().unwrap();
    drop(held);
    output.stdout = text;
    output
}

fn events(output: &Output) -> Vec<serde_json::Value> {
    String::from_utf8(output.stdout.clone())
        .unwrap()
        .lines()
        .map(|line| serde_json::from_str(line).unwrap_or_else(|e| panic!("{line:?}: {e}")))
        .collect()
}

#[test]
fn an_empty_root_prints_only_json_and_ends_with_run_finished() {
    let root = tempfile::tempdir().unwrap();

    let output = transcribe(root.path(), &["--json-progress"]);

    assert!(output.status.success(), "{output:?}");
    let events = events(&output);
    assert_eq!(
        events.last().unwrap(),
        &serde_json::json!({"event": "run_finished", "transcribed": 0, "skipped": 0, "failed": 0})
    );
}

#[test]
fn a_missing_session_is_a_session_failed_event_and_the_run_still_finishes() {
    let root = tempfile::tempdir().unwrap();

    let output = transcribe(root.path(), &["--json-progress", "20260101-000000"]);

    assert!(!output.status.success());
    let events = events(&output);
    assert_eq!(events[0]["event"], "session_failed");
    assert_eq!(events[0]["id"], "20260101-000000");
    assert_eq!(events[1]["event"], "run_finished");
    assert_eq!(events[1]["failed"], 1);
    assert_eq!(events.last().unwrap()["event"], "run_failed");
}

/// A refusal for the write lock says so, so that a parent queueing work can wait and retry
/// rather than drop it; any other failure says `locked: false`.
#[test]
fn a_held_write_lock_is_a_run_failed_marked_locked() {
    use meethook_session::{Paths, WriteAcquisition, WriteLock};

    let root = tempfile::tempdir().unwrap();
    let held = match WriteLock::acquire(&Paths::new(root.path())) {
        Ok(WriteAcquisition::Held(lock)) => lock,
        other => panic!("expected to take the write lock, got {other:?}"),
    };

    let output = transcribe(root.path(), &["--json-progress", "20260101-000000"]);
    let refused = events(&output);
    assert_eq!(refused.len(), 1, "{refused:?}");
    assert_eq!(refused[0]["event"], "run_failed");
    assert_eq!(refused[0]["locked"], true);

    drop(held);
    let output = transcribe(root.path(), &["--json-progress", "20260101-000000"]);
    assert_eq!(events(&output).last().unwrap()["locked"], false);
}

#[test]
fn without_the_flag_stdout_is_for_humans_and_stdin_is_never_read() {
    let root = tempfile::tempdir().unwrap();

    // /dev/null would end a --json-progress run at once; the ordinary run must not care.
    let output = Command::new(env!("CARGO_BIN_EXE_meethook"))
        .arg("--root")
        .arg(root.path())
        .args(["transcribe", "20260101-000000"])
        .stdin(Stdio::null())
        .output()
        .unwrap();

    let stdout = String::from_utf8(output.stdout).unwrap();
    assert!(stdout.contains("20260101-000000  not found"), "{stdout:?}");
    assert!(!stdout.contains("\"event\""), "{stdout:?}");
}
