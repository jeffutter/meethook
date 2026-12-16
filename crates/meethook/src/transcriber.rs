//! `meethook transcribe --json-progress` run as a child, for the two recorders that want a
//! transcript while they keep recording: `record --auto-transcribe` and the menu bar app.
//!
//! Transcription runs in a child process, not a thread, because transcribe.cpp and the ONNX
//! graphs can crash inside C code that Rust cannot catch (`meethook-transcribe`'s `gpu.rs`),
//! and a crash there must not end a recording being made at the same time.
//!
//! - [`Job`] is one child. The parent holds the write end of the child's stdin for the child's
//!   whole life. The child ends itself when that pipe closes (`exit_when_stdin_closes`), and the
//!   kernel closes it when this process dies by any means, a SIGKILL included, so no way out
//!   leaves a transcription running. [`Job`]'s `Drop` covers the ordinary ways out by killing
//!   the child. The child has a process group of its own, so that a Ctrl-C meant to stop a
//!   recording does not reach it.
//! - [`Status`] is what a running child has said so far, as one line of text.
//! - [`Queue`] is the finished sessions that wait for a transcript, and the one child at a time
//!   that makes it. The menu bar app steps it in its tick.
//! - [`Background`] is `record`'s [`Queue`], stepped on a thread of its own.
//!
//! No AppKit in here: the tests drive it with `sh` scripts standing in for the child.

use std::ffi::OsStr;
#[cfg(target_os = "macos")]
use std::ffi::OsString;
use std::io::{self, BufRead, BufReader};
use std::os::unix::process::{CommandExt, ExitStatusExt};
use std::process::{Child, ChildStdin, Command, ExitStatus, Stdio};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError, Sender, TryRecvError};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use meethook_session::{LockState, Paths, SessionId, WriteLock};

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
        /// Refused for the write lock: the same request may succeed once the holder is done.
        locked: bool,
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
                locked: value.get("locked").and_then(|v| v.as_bool()) == Some(true),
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
    /// Another meethook took the write lock first, so the child did nothing. [`Queue`] puts
    /// the sessions back and tries again once the lock is free.
    Locked,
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
    locked: bool,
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
            .process_group(0)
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
            locked: false,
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
            Progress::RunFailed { error, locked } => {
                self.failure = Some(error.clone());
                self.locked = *locked;
            }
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
        if self.locked {
            return JobEnd::Locked;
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

// Only the macOS front ends start the real binary; the tests stand `sh` in for it.
#[cfg(target_os = "macos")]
/// Starts a transcription of `sessions` under `paths`, or of every session that lacks a
/// transcript when `sessions` is empty.
pub(crate) fn spawn(paths: &Paths, sessions: &[SessionId], stderr: Stdio) -> io::Result<Job> {
    let mut args: Vec<OsString> = vec![
        "--root".into(),
        paths.root().into(),
        "transcribe".into(),
        "--json-progress".into(),
    ];
    args.extend(sessions.iter().map(|id| OsString::from(id.to_string())));
    Job::spawn(std::env::current_exe()?, &args, stderr)
}

/// What a running [`Job`] is doing, folded from its events.
#[derive(Default)]
pub(crate) struct Status {
    /// `(index, total, id)` of the session being worked on.
    session: Option<(usize, usize, String)>,
    label: String,
    percent: Option<u64>,
}

impl Status {
    pub fn apply(&mut self, progress: &Progress) {
        match progress {
            Progress::SessionStarted { index, total, id } => {
                self.session = Some((*index, *total, id.clone()));
                self.label.clear();
                self.percent = None;
            }
            Progress::Phase { label, percent } => {
                self.label = label.clone();
                self.percent = Some(*percent);
            }
            Progress::Download { name, done, total } => {
                self.label = format!("downloading {name}");
                self.percent = done
                    .saturating_mul(100)
                    .checked_div(*total)
                    .map(|p| p.min(100));
            }
            Progress::SessionFinished
            | Progress::SessionFailed { .. }
            | Progress::SessionSkipped => {
                self.label.clear();
                self.percent = None;
            }
            Progress::RunFinished { .. } | Progress::RunFailed { .. } | Progress::Heard => {}
        }
    }

    /// `[2/5] 20261123-115624 - Aligning`: session ids and phase labels only, nothing of the
    /// meeting. Changes only when the session or the phase does.
    pub fn step(&self) -> String {
        let mut parts = Vec::new();
        if let Some((index, total, id)) = &self.session {
            parts.push(format!("[{index}/{total}] {id}"));
        }
        let mut chars = self.label.chars();
        if let Some(first) = chars.next() {
            parts.push(first.to_uppercase().chain(chars).collect());
        }
        if parts.is_empty() {
            "Starting...".to_owned()
        } else {
            parts.join(" - ")
        }
    }

    /// [`Status::step`] with how far along it is.
    pub fn line(&self) -> String {
        match self.percent {
            Some(percent) if self.session.is_some() || !self.label.is_empty() => {
                format!("{} - {percent}%", self.step())
            }
            Some(percent) => format!("{percent}%"),
            None => self.step(),
        }
    }
}

/// What a [`Queue`] reports, from [`Queue::step`] and [`Queue::start_all`].
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum Event {
    /// A child started on these sessions; none means every session that lacks a transcript.
    Started(Vec<SessionId>),
    /// The running child said something.
    Progress(Instant, Progress),
    /// The child for these sessions ended. After [`JobEnd::Locked`] they wait again.
    Ended(Vec<SessionId>, JobEnd),
    /// Sessions wait because another meethook holds the write lock. Said once per wait.
    Waiting,
}

type Spawn = Box<dyn FnMut(&[SessionId]) -> io::Result<Job> + Send>;

/// Finished sessions waiting for a transcript, and the one child at a time that makes it.
///
/// Both recorders keep one: the menu bar app in its tick, `record` in [`Background`]. Sessions
/// wait while a child runs and while another meethook holds the write lock. A child that is
/// refused the lock anyway, because it changed hands after the look, puts its sessions back to
/// wait again. Dropping the queue kills the child.
pub(crate) struct Queue {
    paths: Paths,
    spawn: Spawn,
    waiting: Vec<SessionId>,
    running: Option<(Job, Vec<SessionId>)>,
    /// Whether [`Event::Waiting`] has been said for the wait under way.
    told_waiting: bool,
}

impl Queue {
    /// A queue whose children are `meethook transcribe --json-progress` on `paths`, each with
    /// its stderr wherever `stderr` says at the time.
    #[cfg(target_os = "macos")]
    pub fn new(paths: Paths, stderr: impl Fn() -> Stdio + Send + 'static) -> Queue {
        let spawn_paths = paths.clone();
        Self::with_spawn(paths, move |ids| spawn(&spawn_paths, ids, stderr()))
    }

    fn with_spawn(
        paths: Paths,
        spawn: impl FnMut(&[SessionId]) -> io::Result<Job> + Send + 'static,
    ) -> Queue {
        Queue {
            paths,
            spawn: Box::new(spawn),
            waiting: Vec::new(),
            running: None,
            told_waiting: false,
        }
    }

    pub fn add(&mut self, id: SessionId) {
        self.waiting.push(id);
    }

    pub fn running(&self) -> bool {
        self.running.is_some()
    }

    /// Nothing running and nothing waiting.
    pub fn idle(&self) -> bool {
        self.running.is_none() && self.waiting.is_empty()
    }

    /// Forgets the waiting sessions. A running child carries on.
    #[cfg(target_os = "macos")]
    pub fn forget_waiting(&mut self) {
        self.waiting.clear();
    }

    /// Forgets the waiting sessions and kills the running child, if any, saying whether there
    /// was one. Its [`Event::Ended`], with [`JobEnd::Cancelled`], comes from the next
    /// [`Queue::step`].
    pub fn cancel(&mut self) -> bool {
        self.waiting.clear();
        match &mut self.running {
            Some((job, _)) => {
                job.cancel();
                true
            }
            None => false,
        }
    }

    /// Transcribe Now: one child for every session that lacks a transcript, which takes in the
    /// waiting ones. The caller has seen that nothing runs and that the write lock is free.
    #[cfg(target_os = "macos")]
    pub fn start_all(&mut self, out: impl FnMut(Event)) {
        self.waiting.clear();
        self.start(Vec::new(), out);
    }

    /// Kills the running child and returns the sessions left without a transcript: the
    /// child's, then the waiting ones.
    pub fn abandon(mut self) -> Vec<SessionId> {
        // Dropping the job kills the child.
        let mut left = self.running.take().map(|(_, ids)| ids).unwrap_or_default();
        left.append(&mut self.waiting);
        left
    }

    /// Reads the running child. When none runs, starts one for the waiting sessions, unless
    /// another meethook holds the write lock and the child would be refused.
    pub fn step(&mut self, mut out: impl FnMut(Event)) {
        if let Some((job, _)) = &mut self.running {
            let ended = loop {
                match job.poll() {
                    Ok(Some((at, progress))) => out(Event::Progress(at, progress)),
                    Ok(None) => break false,
                    Err(Ended) => break true,
                }
            };
            if ended && let Some((job, ids)) = self.running.take() {
                let end = job.outcome();
                if end == JobEnd::Locked {
                    self.waiting.splice(0..0, ids.iter().cloned());
                }
                out(Event::Ended(ids, end));
            }
        }
        if self.running.is_some() || self.waiting.is_empty() {
            return;
        }
        // `enroll` may hold the lock for a long while; looking is cheaper than a refused child.
        if let LockState::Held(_) = WriteLock::probe(&self.paths) {
            if !self.told_waiting {
                self.told_waiting = true;
                out(Event::Waiting);
            }
            return;
        }
        self.told_waiting = false;
        let ids = std::mem::take(&mut self.waiting);
        self.start(ids, out);
    }

    fn start(&mut self, ids: Vec<SessionId>, mut out: impl FnMut(Event)) {
        match (self.spawn)(&ids) {
            Ok(job) => {
                out(Event::Started(ids.clone()));
                self.running = Some((job, ids));
            }
            Err(e) => out(Event::Ended(
                ids,
                JobEnd::Failed(format!("Could not start the transcriber: {e}")),
            )),
        }
    }
}

/// What a [`Background`] tells whoever shows it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum Update {
    /// A job under way: `step` changes with the session or phase, `line` with the percent too.
    Working { step: String, line: String },
    /// Something that happened once: a session done, a failure, a wait.
    Said(String),
}

/// How often the worker steps its queue.
const POLL: Duration = Duration::from_millis(250);

enum Order {
    Add(SessionId),
    Finish,
    Abandon,
}

/// `record`'s [`Queue`], stepped on a thread of its own so the recorder's loop never waits on it.
///
/// Dropping this without [`Background::finish`] kills the child and forgets the queue.
pub(crate) struct Background {
    orders: Sender<Order>,
    worker: JoinHandle<()>,
}

impl Background {
    #[cfg(target_os = "macos")]
    pub fn start(
        paths: Paths,
        stderr: impl Fn() -> Stdio + Send + 'static,
        say: impl FnMut(Update) + Send + 'static,
    ) -> io::Result<Background> {
        Self::with_queue(Queue::new(paths, stderr), say)
    }

    fn with_queue(
        queue: Queue,
        say: impl FnMut(Update) + Send + 'static,
    ) -> io::Result<Background> {
        let (orders, rx) = mpsc::channel();
        let worker = thread::Builder::new()
            .name("auto-transcribe".to_owned())
            .spawn(move || work(queue, &rx, say))?;
        Ok(Background { orders, worker })
    }

    pub fn add(&self, id: SessionId) {
        let _ = self.orders.send(Order::Add(id));
    }

    /// Waits for everything queued to be transcribed, or for `abandon` to say yes.
    pub fn finish(self, mut abandon: impl FnMut() -> bool) {
        let _ = self.orders.send(Order::Finish);
        while !self.worker.is_finished() {
            if abandon() {
                let _ = self.orders.send(Order::Abandon);
                break;
            }
            thread::sleep(Duration::from_millis(50));
        }
        let _ = self.worker.join();
    }
}

fn work(mut queue: Queue, orders: &Receiver<Order>, mut say: impl FnMut(Update)) {
    let names = |ids: &[SessionId]| {
        ids.iter()
            .map(ToString::to_string)
            .collect::<Vec<_>>()
            .join(", ")
    };
    let mut status = Status::default();
    let mut finishing = false;
    loop {
        match orders.recv_timeout(POLL) {
            Ok(Order::Add(id)) => queue.add(id),
            Ok(Order::Finish) => finishing = true,
            Ok(Order::Abandon) | Err(RecvTimeoutError::Disconnected) => {
                let left = queue.abandon();
                if !left.is_empty() {
                    say(Update::Said(format!(
                        "Not transcribed: {}. Run `meethook transcribe` to do it later.",
                        names(&left)
                    )));
                }
                return;
            }
            Err(RecvTimeoutError::Timeout) => {}
        }

        queue.step(|event| match event {
            Event::Started(ids) => {
                status = Status::default();
                say(Update::Said(format!("Transcribing {}", names(&ids))));
            }
            Event::Progress(_, progress) => {
                status.apply(&progress);
                match &progress {
                    Progress::SessionFailed { error } => {
                        say(Update::Said(format!("Transcription failed: {error}")));
                    }
                    Progress::Phase { .. } | Progress::Download { .. } => say(Update::Working {
                        step: status.step(),
                        line: status.line(),
                    }),
                    _ => {}
                }
            }
            Event::Ended(ids, end) => match end {
                // Each failed session has already been said.
                JobEnd::Finished { failed: 0, .. } => {
                    say(Update::Said(format!("Transcribed {}", names(&ids))));
                }
                // Locked: they wait again, and the wait is said next.
                JobEnd::Finished { .. } | JobEnd::Cancelled | JobEnd::Locked => {}
                JobEnd::Failed(error) => say(Update::Said(format!(
                    "Transcription of {} failed: {error}",
                    names(&ids)
                ))),
            },
            Event::Waiting => say(Update::Said(
                "Transcription is waiting: another meethook is writing".to_owned(),
            )),
        });
        if finishing && queue.idle() {
            return;
        }
    }
}

#[cfg(test)]
mod tests {
    use std::path::Path;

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
                error: "boom".to_owned(),
                locked: false
            }
        );
        assert_eq!(
            Progress::parse(r#"{"event":"run_failed","error":"held","locked":true}"#),
            Progress::RunFailed {
                error: "held".to_owned(),
                locked: true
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

    /// Runs a `Background` over `sh` children and returns what it said.
    fn background(
        script: &'static str,
        ids: &[&str],
        abandon: impl FnMut() -> bool,
    ) -> Vec<Update> {
        let dir = tempfile::tempdir().unwrap();
        let (tx, rx) = mpsc::channel();
        let background = Background::with_queue(
            Queue::with_spawn(Paths::new(dir.path()), move |_| {
                Job::spawn("sh", &["-c", script], Stdio::null())
            }),
            move |update| {
                let _ = tx.send(update);
            },
        )
        .unwrap();
        for id in ids {
            background.add(SessionId::parse(id).unwrap());
        }
        background.finish(abandon);
        rx.try_iter().collect()
    }

    fn said(text: &str) -> Update {
        Update::Said(text.to_owned())
    }

    #[test]
    fn finish_waits_for_the_queued_session_and_reports_it() {
        let _serial = crate::os_lock_serial();
        let script = r#"echo '{"event":"phase","label":"aligning","percent":42}'
            echo '{"event":"run_finished","transcribed":1,"skipped":0,"failed":0}'"#;
        assert_eq!(
            background(script, &["20261123-115624"], || false),
            [
                said("Transcribing 20261123-115624"),
                Update::Working {
                    step: "Aligning".to_owned(),
                    line: "Aligning - 42%".to_owned()
                },
                said("Transcribed 20261123-115624"),
            ]
        );
    }

    #[test]
    fn abandoning_kills_the_child_and_names_what_was_left() {
        let _serial = crate::os_lock_serial();
        let started = Instant::now();
        let seen = background("exec sleep 600", &["20261123-115624"], || {
            started.elapsed() > Duration::from_secs(1)
        });
        assert!(started.elapsed() < Duration::from_secs(20));
        assert_eq!(
            seen.last(),
            Some(&said(
                "Not transcribed: 20261123-115624. Run `meethook transcribe` to do it later."
            ))
        );
    }

    /// Steps `queue` until it is idle and returns what it said, progress left out.
    fn step_until_idle(queue: &mut Queue) -> Vec<Event> {
        let deadline = Instant::now() + Duration::from_secs(20);
        let mut seen = Vec::new();
        while !queue.idle() {
            assert!(Instant::now() < deadline, "the queue never went idle");
            queue.step(|event| {
                if !matches!(event, Event::Progress(..)) {
                    seen.push(event);
                }
            });
            std::thread::sleep(Duration::from_millis(10));
        }
        seen
    }

    fn id() -> SessionId {
        SessionId::parse("20261123-115624").unwrap()
    }

    const FINISHED: &str =
        r#"echo '{"event":"run_finished","transcribed":1,"skipped":0,"failed":0}'"#;

    /// The lock changed hands between the look and the child: the session waits again rather
    /// than being dropped, and the next child does it.
    #[test]
    fn a_child_refused_the_lock_puts_its_sessions_back() {
        let _serial = crate::os_lock_serial();
        let dir = tempfile::tempdir().unwrap();
        let mut children = 0;
        let mut queue = Queue::with_spawn(Paths::new(dir.path()), move |_| {
            children += 1;
            let script = if children == 1 {
                r#"echo '{"event":"run_failed","error":"held","locked":true}'; exit 1"#
            } else {
                FINISHED
            };
            Job::spawn("sh", &["-c", script], Stdio::null())
        });
        queue.add(id());
        let finished = JobEnd::Finished {
            transcribed: 1,
            skipped: 0,
            failed: 0,
        };
        assert_eq!(
            step_until_idle(&mut queue),
            [
                Event::Started(vec![id()]),
                Event::Ended(vec![id()], JobEnd::Locked),
                Event::Started(vec![id()]),
                Event::Ended(vec![id()], finished),
            ]
        );
    }

    /// While another meethook holds the write lock nothing starts, the wait is said once, and
    /// the session starts once the lock is let go.
    #[test]
    fn sessions_wait_for_the_write_lock() {
        let _serial = crate::os_lock_serial();
        let dir = tempfile::tempdir().unwrap();
        let paths = Paths::new(dir.path());
        let held = match WriteLock::acquire(&paths).unwrap() {
            meethook_session::WriteAcquisition::Held(lock) => lock,
            other => panic!("expected the lock, got {other:?}"),
        };
        let mut queue = Queue::with_spawn(paths, |_| {
            Job::spawn("sh", &["-c", FINISHED], Stdio::null())
        });
        queue.add(id());
        let mut seen = Vec::new();
        for _ in 0..3 {
            queue.step(|event| seen.push(event));
        }
        assert_eq!(seen, [Event::Waiting]);
        assert!(!queue.running());

        drop(held);
        let rest = step_until_idle(&mut queue);
        assert_eq!(rest.first(), Some(&Event::Started(vec![id()])));
    }

    fn sleeper(dir: &Path) -> Queue {
        Queue::with_spawn(Paths::new(dir), |_| {
            Job::spawn("sh", &["-c", "exec sleep 600"], Stdio::null())
        })
    }

    /// Cancel stops transcribing: the child ends as cancelled and the waiting never start.
    #[test]
    fn cancel_kills_the_child_and_forgets_the_waiting() {
        let _serial = crate::os_lock_serial();
        let dir = tempfile::tempdir().unwrap();
        let mut queue = sleeper(dir.path());
        queue.add(id());
        queue.step(|_| {});
        queue.add(SessionId::parse("20261123-125624").unwrap());
        assert!(queue.cancel());
        assert_eq!(
            step_until_idle(&mut queue),
            [Event::Ended(vec![id()], JobEnd::Cancelled)]
        );
    }

    #[test]
    fn abandon_names_the_running_then_the_waiting() {
        let _serial = crate::os_lock_serial();
        let dir = tempfile::tempdir().unwrap();
        let mut queue = sleeper(dir.path());
        queue.add(id());
        queue.step(|_| {});
        assert!(queue.running());
        let other = SessionId::parse("20261123-125624").unwrap();
        queue.add(other.clone());
        assert_eq!(queue.abandon(), [id(), other]);
    }
}
