//! One `meethook transcribe --json-progress` child, owned by the menu bar app.
//!
//! Transcription runs in a child process, not a thread, because transcribe.cpp and the ONNX
//! graphs can crash inside C code that Rust cannot catch (`meethook-transcribe`'s `gpu.rs`),
//! and a crash there must not end a recording that the app is making at the same time.
//!
//! The parent holds the write end of the child's stdin for the child's whole life. The child
//! ends itself when that pipe closes (`exit_when_stdin_closes`), and the kernel closes it when
//! this process dies by any means, a SIGKILL included, so no way out of the app leaves a
//! transcription running. [`Job`]'s `Drop` covers the ordinary ways out by killing the child.
//!
//! No AppKit in here: the tests drive it with `sh` scripts standing in for the child.

use std::ffi::OsStr;
use std::io::{self, BufRead, BufReader};
use std::os::unix::process::ExitStatusExt;
use std::process::{Child, ChildStdin, Command, ExitStatus, Stdio};
use std::sync::mpsc::{self, Receiver, TryRecvError};
use std::time::Instant;

/// One line of the child's stdout, as far as the menu cares. The events are listed on
/// `meethook_transcribe::progress`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum Progress {
    SessionStarted {
        index: usize,
        total: usize,
        id: String,
    },
    Phase {
        label: String,
        percent: u64,
    },
    SessionFinished,
    SessionFailed {
        error: String,
    },
    SessionSkipped,
    Download {
        name: String,
        done: u64,
        total: u64,
    },
    RunFinished {
        transcribed: u64,
        skipped: u64,
        failed: u64,
    },
    RunFailed {
        error: String,
    },
    /// A line that is not an event this version knows. It still proves the child is alive.
    Heard,
}

impl Progress {
    /// Reads one stdout line. Never fails: what cannot be read is [`Progress::Heard`].
    pub fn parse(line: &str) -> Progress {
        let Ok(value) = serde_json::from_str::<serde_json::Value>(line) else {
            return Progress::Heard;
        };
        let text = |key: &str| value.get(key).and_then(|v| v.as_str()).map(str::to_owned);
        let number = |key: &str| value.get(key).and_then(|v| v.as_u64());
        let parsed = match value.get("event").and_then(|v| v.as_str()) {
            Some("session_started") => (|| {
                Some(Progress::SessionStarted {
                    index: usize::try_from(number("index")?).ok()?,
                    total: usize::try_from(number("total")?).ok()?,
                    id: text("id")?,
                })
            })(),
            Some("phase") => (|| {
                Some(Progress::Phase {
                    label: text("label")?,
                    percent: number("percent")?.min(100),
                })
            })(),
            Some("session_finished") => Some(Progress::SessionFinished),
            Some("session_failed") => Some(Progress::SessionFailed {
                error: text("error").unwrap_or_default(),
            }),
            Some("session_skipped") => Some(Progress::SessionSkipped),
            Some("download") => (|| {
                Some(Progress::Download {
                    name: text("name")?,
                    done: number("done")?,
                    total: number("total")?,
                })
            })(),
            Some("run_finished") => Some(Progress::RunFinished {
                transcribed: number("transcribed").unwrap_or(0),
                skipped: number("skipped").unwrap_or(0),
                failed: number("failed").unwrap_or(0),
            }),
            Some("run_failed") => Some(Progress::RunFailed {
                error: text("error").unwrap_or_default(),
            }),
            _ => None,
        };
        parsed.unwrap_or(Progress::Heard)
    }
}

/// How a job ended.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum JobEnd {
    /// The child said `run_finished` and exited cleanly. `failed` counts sessions that failed
    /// inside an otherwise finished run.
    Finished {
        transcribed: u64,
        skipped: u64,
        failed: u64,
    },
    /// It reported a failure, or it died without a result: a crash is never a success.
    Failed(String),
    /// It was cancelled from the menu.
    Cancelled,
}

/// The child's stdout has closed and everything it said has been read.
pub(crate) struct Ended;

/// A transcription child under way.
pub(crate) struct Job {
    child: Child,
    /// Held, never written: dropping it is what tells the child to end. See the module doc.
    _stdin: Option<ChildStdin>,
    events: Receiver<(Instant, Progress)>,
    cancelled: bool,
    finished: Option<JobEnd>,
    failure: Option<String>,
}

impl Job {
    /// Starts `program args...` with a pipe on stdin that this `Job` keeps, its stdout read on a
    /// thread of its own, and its stderr wherever `stderr` says.
    pub fn spawn<S: AsRef<OsStr>>(
        program: impl AsRef<OsStr>,
        args: &[S],
        stderr: Stdio,
    ) -> io::Result<Job> {
        let mut child = Command::new(program)
            .args(args)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(stderr)
            .spawn()?;
        let stdin = child.stdin.take();
        let stdout = child.stdout.take();
        let (tx, events) = mpsc::channel();
        if let Some(stdout) = stdout {
            std::thread::Builder::new()
                .name("transcribe-stdout".to_owned())
                .spawn(move || {
                    for line in BufReader::new(stdout).lines() {
                        // A read error is as final as the end of the stream.
                        let Ok(line) = line else { break };
                        if tx.send((Instant::now(), Progress::parse(&line))).is_err() {
                            break;
                        }
                    }
                })?;
        }
        Ok(Job {
            child,
            _stdin: stdin,
            events,
            cancelled: false,
            finished: None,
            failure: None,
        })
    }

    /// The next thing the child said, `Ok(None)` when it has said nothing new, or [`Ended`] when
    /// its stdout has closed.
    pub fn poll(&mut self) -> Result<Option<(Instant, Progress)>, Ended> {
        match self.events.try_recv() {
            Ok(event) => {
                self.remember(&event.1);
                Ok(Some(event))
            }
            Err(TryRecvError::Empty) => Ok(None),
            Err(TryRecvError::Disconnected) => Err(Ended),
        }
    }

    fn remember(&mut self, progress: &Progress) {
        match progress {
            Progress::RunFinished {
                transcribed,
                skipped,
                failed,
            } => {
                self.finished = Some(JobEnd::Finished {
                    transcribed: *transcribed,
                    skipped: *skipped,
                    failed: *failed,
                });
            }
            Progress::RunFailed { error } => self.failure = Some(error.clone()),
            _ => {}
        }
    }

    /// Kills the child and reaps it. SIGKILL, because the child may be inside C code that no
    /// signal handler could unwind; every file it writes is written atomically, so stopping it
    /// anywhere leaves no torn output.
    pub fn cancel(&mut self) {
        self.cancelled = true;
        let _ = self.child.kill();
        let _ = self.child.wait();
    }

    /// How the job ended. Call once [`Job::poll`] has said [`Ended`]; it waits for the child to
    /// exit, which follows the closing of its stdout.
    pub fn outcome(mut self) -> JobEnd {
        while let Ok((_, progress)) = self.events.try_recv() {
            self.remember(&progress);
        }
        let status = self.child.wait();
        if self.cancelled {
            return JobEnd::Cancelled;
        }
        match (self.finished.take(), self.failure.take(), status) {
            (Some(end), _, Ok(status)) if status.success() => end,
            (_, Some(error), _) if !error.is_empty() => JobEnd::Failed(error),
            (_, _, Ok(status)) => JobEnd::Failed(describe_exit(status)),
            (_, _, Err(e)) => JobEnd::Failed(format!("could not wait for the transcriber: {e}")),
        }
    }
}

/// Never leave a transcription behind: any path out of the app that drops a job ends the child.
impl Drop for Job {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

fn describe_exit(status: ExitStatus) -> String {
    if let Some(signal) = status.signal() {
        format!("the transcriber crashed (signal {signal})")
    } else if let Some(code) = status.code().filter(|code| *code != 0) {
        format!("the transcriber stopped (exit code {code})")
    } else {
        "the transcriber ended without a result".to_owned()
    }
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use super::*;
    use crate::menubar::model::{MenuModel, TranscribeAction};

    fn sh(script: &str) -> Job {
        Job::spawn("sh", &["-c", script], Stdio::null()).unwrap()
    }

    /// Reads events until the child's stdout closes.
    fn drain(job: &mut Job) -> Vec<Progress> {
        let deadline = Instant::now() + Duration::from_secs(20);
        let mut seen = Vec::new();
        loop {
            match job.poll() {
                Ok(Some((_, progress))) => seen.push(progress),
                Ok(None) => {
                    assert!(Instant::now() < deadline, "the child never closed stdout");
                    std::thread::sleep(Duration::from_millis(10));
                }
                Err(Ended) => return seen,
            }
        }
    }

    fn alive(pid: u32) -> bool {
        // SAFETY: signal 0 only asks whether the process exists.
        unsafe { libc::kill(pid as libc::pid_t, 0) == 0 }
    }

    fn wait_until_gone(pid: u32) {
        let deadline = Instant::now() + Duration::from_secs(10);
        while alive(pid) {
            assert!(Instant::now() < deadline, "pid {pid} is still running");
            std::thread::sleep(Duration::from_millis(10));
        }
    }

    const STARTED: &str =
        r#"echo '{"event":"session_started","index":1,"total":2,"id":"20261123-115624"}'"#;
    const PHASE: &str = r#"echo '{"event":"phase","session":"20261123-115624","label":"aligning","percent":42,"elapsed_s":6}'"#;

    #[test]
    fn events_arrive_in_order_and_a_finished_run_is_a_success() {
        let _serial = crate::os_lock_serial();
        let finish = r#"echo '{"event":"run_finished","transcribed":2,"skipped":0,"failed":1}'"#;
        let mut job = sh(&format!("{STARTED}; {PHASE}; echo 'not json'; {finish}"));
        let seen = drain(&mut job);
        assert_eq!(
            seen,
            [
                Progress::SessionStarted {
                    index: 1,
                    total: 2,
                    id: "20261123-115624".to_owned()
                },
                Progress::Phase {
                    label: "aligning".to_owned(),
                    percent: 42
                },
                Progress::Heard,
                Progress::RunFinished {
                    transcribed: 2,
                    skipped: 0,
                    failed: 1
                },
            ]
        );
        assert_eq!(
            job.outcome(),
            JobEnd::Finished {
                transcribed: 2,
                skipped: 0,
                failed: 1
            }
        );
    }

    #[test]
    fn unknown_and_malformed_lines_are_heard_but_say_nothing() {
        let _serial = crate::os_lock_serial();
        for line in [
            "",
            "{",
            r#"{"event":"from_the_future"}"#,
            r#"{"event":"phase"}"#,
            "[1]",
        ] {
            assert_eq!(Progress::parse(line), Progress::Heard, "{line}");
        }
        assert_eq!(
            Progress::parse(r#"{"event":"run_failed","error":"boom"}"#),
            Progress::RunFailed {
                error: "boom".to_owned()
            }
        );
    }

    #[test]
    fn a_reported_failure_is_the_outcome_even_when_the_child_exits_cleanly() {
        let _serial = crate::os_lock_serial();
        let mut job = sh(r#"echo '{"event":"run_failed","error":"another meethook is writing"}'"#);
        drain(&mut job);
        assert_eq!(
            job.outcome(),
            JobEnd::Failed("another meethook is writing".to_owned())
        );
    }

    #[test]
    fn exiting_without_a_result_is_a_failure_never_a_success() {
        let _serial = crate::os_lock_serial();
        let mut job = sh("exit 0");
        drain(&mut job);
        assert_eq!(
            job.outcome(),
            JobEnd::Failed("the transcriber ended without a result".to_owned())
        );
        let mut job = sh("exit 3");
        drain(&mut job);
        assert_eq!(
            job.outcome(),
            JobEnd::Failed("the transcriber stopped (exit code 3)".to_owned())
        );
    }

    /// A child killed by a signal mid-run, as ggml can, is a failure with a Retry on the
    /// menu, and the recorder's half of the menu does not move.
    #[test]
    fn a_crashed_child_shows_retry_and_leaves_the_recorder_alone() {
        let _serial = crate::os_lock_serial();
        let t = Instant::now();
        let mut model = MenuModel::new();
        model.run_started();
        model.note(&crate::record::Note::Watching, t);
        model.pending_counted(1);
        let before = model.view(t);

        model.transcribe_started(t);
        let mut job = sh(&format!("{STARTED}; {PHASE}; kill -SEGV $$"));
        drain_into(&mut job, &mut model);
        let end = job.outcome();
        let JobEnd::Failed(message) = &end else {
            panic!("a crash must be a failure: {end:?}");
        };
        assert!(
            message.contains("crashed") && message.contains("signal"),
            "{message}"
        );
        model.transcribe_ended(end);

        let after = model.view(t);
        assert_eq!(after.transcribe.action, TranscribeAction::Retry);
        assert!(after.transcribe.action_enabled);
        assert!(after.transcribe.failure_line.is_some());
        let mut recorder = after.clone();
        recorder.transcribe = before.transcribe.clone();
        assert_eq!(recorder, before, "only the transcription part may differ");
        // A quit still waits for the recorder, and a failed transcription changes nothing there.
        assert!(model.quit_must_wait());
    }

    fn drain_into(job: &mut Job, model: &mut MenuModel) -> Vec<Progress> {
        let deadline = Instant::now() + Duration::from_secs(20);
        let mut seen = Vec::new();
        loop {
            match job.poll() {
                Ok(Some((at, progress))) => {
                    model.transcribe_event(&progress, at);
                    seen.push(progress);
                }
                Ok(None) => {
                    assert!(Instant::now() < deadline, "the child never closed stdout");
                    std::thread::sleep(Duration::from_millis(10));
                }
                Err(Ended) => return seen,
            }
        }
    }

    /// A child that says one thing and then nothing: the menu says how long ago, and Cancel ends
    /// the process at once.
    #[test]
    fn a_hung_child_is_shown_as_stalled_and_cancel_kills_it() {
        let _serial = crate::os_lock_serial();
        let dir = tempfile::tempdir().unwrap();
        let pidfile = dir.path().join("pid");
        let script = format!("echo $$ > '{}'; {PHASE}; exec sleep 600", pidfile.display());
        let mut job = sh(&script);
        let t = Instant::now();
        let mut model = MenuModel::new();
        model.pending_counted(1);
        model.transcribe_started(t);

        let deadline = Instant::now() + Duration::from_secs(20);
        let heard_at = loop {
            if let Ok(Some((at, progress))) = job.poll() {
                model.transcribe_event(&progress, at);
                break at;
            }
            assert!(Instant::now() < deadline, "the phase never arrived");
            std::thread::sleep(Duration::from_millis(10));
        };
        let pid: u32 = std::fs::read_to_string(&pidfile)
            .unwrap()
            .trim()
            .parse()
            .unwrap();
        assert!(alive(pid));

        let quiet = model.view(heard_at + Duration::from_secs(5)).transcribe;
        assert_eq!(quiet.stalled_line, None);
        let stalled = model.view(heard_at + Duration::from_secs(130)).transcribe;
        assert_eq!(stalled.stalled_line.as_deref(), Some("No news for 02:10"));
        assert!(stalled.cancel_enabled);

        let started = Instant::now();
        job.cancel();
        assert!(started.elapsed() < Duration::from_secs(5));
        wait_until_gone(pid);
        assert_eq!(job.outcome(), JobEnd::Cancelled);
    }

    /// Dropping the job is what a quit does: no child outlives it.
    #[test]
    fn dropping_a_job_leaves_no_process_behind() {
        let _serial = crate::os_lock_serial();
        let dir = tempfile::tempdir().unwrap();
        let pidfile = dir.path().join("pid");
        let mut job = sh(&format!(
            "echo $$ > '{}'; exec sleep 600",
            pidfile.display()
        ));
        let deadline = Instant::now() + Duration::from_secs(20);
        let pid = loop {
            if let Ok(text) = std::fs::read_to_string(&pidfile)
                && let Ok(pid) = text.trim().parse::<u32>()
            {
                break pid;
            }
            assert!(Instant::now() < deadline, "the child never wrote its pid");
            std::thread::sleep(Duration::from_millis(10));
        };
        assert!(alive(pid));
        let _ = job.poll();
        drop(job);
        wait_until_gone(pid);
    }

    /// The force-kill half of "no child outlives the app": the child's stdin is a pipe whose
    /// write end only the job holds, so the kernel closing it is the child's cue, with no help
    /// from the app. The real child's reaction to that is `parent_tie.rs` in the transcribe
    /// crate; this proves the job keeps its end open, and that closing it is what ends a child.
    #[test]
    fn the_job_holds_the_childs_stdin_open_until_it_goes() {
        let _serial = crate::os_lock_serial();
        let dir = tempfile::tempdir().unwrap();
        let marker = dir.path().join("gone");
        let mut job = sh(&format!(
            "cat >/dev/null; echo gone > '{}'; exec sleep 600",
            marker.display()
        ));
        std::thread::sleep(Duration::from_millis(300));
        assert!(
            !marker.exists(),
            "the child saw its stdin close while the job lives"
        );
        let _ = job.poll();

        // What the kernel does when the app dies: the write end closes.
        drop(job._stdin.take());
        let deadline = Instant::now() + Duration::from_secs(10);
        while !marker.exists() {
            assert!(
                Instant::now() < deadline,
                "closing stdin never reached the child"
            );
            std::thread::sleep(Duration::from_millis(10));
        }
    }
}
