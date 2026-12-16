//! Detect calls on the default microphone and sequence one session per call.
//!
//! The sequencing here is platform-neutral on purpose -- it is what makes the record loop
//! testable without a microphone -- but on non-macOS builds the only production caller of
//! any of it is macOS's `record`, so each item compiles for tests there rather than sitting
//! dead in the binary and tripping the no-dead-code gate.

// The channel types exist only where the record loop does: on Linux production builds the
// loop is excluded by its `any(macos, test)` gate, and an import nothing names is a warning.
// The bare `mpsc` path is narrower still -- its production uses are `record` and `listen`, which
// are macOS-only, so even the test build leaves it unused off macOS.
#[cfg(target_os = "macos")]
use std::sync::mpsc;
#[cfg(any(target_os = "macos", test))]
use std::sync::mpsc::{RecvError, RecvTimeoutError};
#[cfg(any(target_os = "macos", test))]
use std::time::Duration;
// `Instant` is named only by `LiveEvents` and `SessionCapture`, both macOS-only; the tests
// import their own.
#[cfg(target_os = "macos")]
use std::time::Instant;
#[cfg(target_os = "macos")]
use std::{
    process::Stdio,
    sync::atomic::{AtomicUsize, Ordering},
    sync::{Arc, Mutex, PoisonError},
};

#[cfg(target_os = "macos")]
use crate::transcriber::{Background, Update};

#[cfg(any(target_os = "macos", test))]
use std::fmt;
// Only the narration sink names I/O: on Linux production builds `record_loop`'s presenters are
// excluded by their `any(macos, test)` gates, and an import nothing names is a warning. The two
// halves gate differently because naming the stream itself (`io::stdout()`) is something only the
// macOS production paths do, while the trait that pushes bytes at it is named by the sink's own
// `say`, which compiles for tests everywhere.
#[cfg(target_os = "macos")]
use std::io;
#[cfg(any(target_os = "macos", test))]
use std::io::Write;
#[cfg(any(target_os = "macos", test))]
use std::path::PathBuf;

#[cfg(any(target_os = "macos", test))]
use crate::commands::Tty;
#[cfg(target_os = "macos")]
use anyhow::Context;
#[cfg(any(target_os = "macos", test))]
use anyhow::Result;
#[cfg(any(target_os = "macos", test))]
use meethook_enroll::{MeetingLabel, MeetingOffer};
// The single-instance guard is taken by `with_record_lock` alone, which needs no microphone and
// so compiles for tests everywhere, like the `refusal` that names a holder it lost to.
#[cfg(any(target_os = "macos", test))]
use meethook_session::Holder;
#[cfg(any(target_os = "macos", test))]
use meethook_session::Paths;
#[cfg(any(target_os = "macos", test))]
use meethook_session::SessionId;
#[cfg(any(target_os = "macos", test))]
use meethook_session::{Acquisition, RecordLock};
#[cfg(any(target_os = "macos", test))]
use meethook_session::{AppIdentities, Attendee, HandLabel, Meeting, MeetingFit, RosterEdit};
// The capture backend exists only where its Apple frameworks compile; the platform-neutral
// sequencing in `record_loop` below stays ungated and keeps testing without it.
#[cfg(target_os = "macos")]
use meethook_record::{
    ACTIVITY_DEBUG_ENV_VAR, Activity, MicActivityWatcher, Recorder, RunningSession, meetings_for,
    preflight,
};

#[cfg(any(target_os = "macos", test))]
/// The four waits the record loop's behaviour depends on.
///
/// Gathered into one value so the sequencing can be exercised at millisecond scale. The live
/// figures would make the loop's tests take half a minute, and a slow test is one nobody
/// runs.
#[derive(Debug, Clone, Copy)]
struct Timing {
    /// How long microphone activity must stay stopped before a session is finalized.
    ///
    /// Asymmetric with the start side, which has no debounce at all, on purpose: three
    /// seconds of extra tail audio is harmless, while a premature finalize loses the end of
    /// a meeting and a late start loses its opening.
    grace: Duration,
    /// How long to wait between attempts at a session start that failed.
    retry: Duration,
    /// How many attempts one call gets before it is abandoned.
    ///
    /// Bounded because the failure may be permanent -- a revoked permission, a display that
    /// has gone away -- and an unbounded retry would spin for the length of the meeting.
    attempts: u32,
    /// How often the world is re-examined *while a session is live*. Two questions are asked
    /// on this interval, and it is the detection mechanism for only one of them.
    ///
    /// The activity level is a safety net: every edge is expected to arrive from a listener,
    /// and the re-check exists only because a release edge can be lost outright when the
    /// recomputation behind a notification reads the world a moment too early. See
    /// `MicActivityWatcher::recheck`.
    ///
    /// The microphone's liveness has no listener at all, so this interval *is* how a dead
    /// capture engine is found. `RunningSession::mic_stalled` declares a stall once the mic
    /// track's frame count has stood still for its own limit -- one second at 48 kHz, longer
    /// on a device that delivers more slowly -- and since that limit is shorter than this
    /// interval, the effective test at 48 kHz is "not one buffer arrived across a whole
    /// sampling interval", about 23 consecutive missed callbacks. Detection therefore lands
    /// 0-2 s after the engine dies. The rule is expressed as a duration rather than as "one
    /// non-advancing sample" so that it stays meaningful if this cadence changes, and so a
    /// slow device gets its extra margin automatically.
    ///
    /// Nothing is polled while idle.
    recheck: Duration,
}

#[cfg(any(target_os = "macos", test))]
impl Timing {
    // The live figures are what `record` runs on; the tests run on `LOOP_TIMING` instead, so
    // off macOS -- where `record` does not compile -- this constant has no user at all.
    #[cfg(target_os = "macos")]
    const LIVE: Timing = Timing {
        grace: Duration::from_secs(3),
        retry: Duration::from_secs(2),
        attempts: 5,
        // Two seconds of re-check plus the three-second grace is the worst-case stop
        // latency after a lost edge, against extra tail audio being harmless (see `grace`).
        // The cost while recording is one walk of the process objects every two seconds.
        recheck: Duration::from_secs(2),
    };
}

#[cfg(any(target_os = "macos", test))]
/// Where the record loop's events come from, and the only clock it reads.
///
/// The loop's behaviour is made of waits -- the grace period, the retry interval, the
/// re-check tick -- and a wait is a receive with a timeout, so the channel and the clock are
/// one seam. Production uses [`LiveEvents`], a real channel on the real monotonic clock. The
/// tests use a scripted source on a virtual clock, which makes every timing assertion exact:
/// a test that compared real sleeps against a 120 ms grace period was at the mercy of the
/// scheduler.
trait Events {
    /// Blocks until an event arrives.
    fn recv(&self) -> Result<Event, RecvError>;
    /// Blocks until an event arrives or `timeout` has passed.
    fn recv_timeout(&self, timeout: Duration) -> Result<Event, RecvTimeoutError>;
    /// A monotonic reading, as the time since some fixed origin. Only differences between two
    /// readings from the same source mean anything.
    fn now(&self) -> Duration;
}

// macOS only, like `record`, its one user: tests drive the loop through their own `Events`, so
// off macOS this would be dead code.
#[cfg(target_os = "macos")]
/// The real thing: an `mpsc` channel on the system's monotonic clock.
struct LiveEvents {
    rx: mpsc::Receiver<Event>,
    origin: Instant,
}

#[cfg(target_os = "macos")]
impl LiveEvents {
    fn new(rx: mpsc::Receiver<Event>) -> Self {
        Self {
            rx,
            origin: Instant::now(),
        }
    }
}

#[cfg(target_os = "macos")]
impl Events for LiveEvents {
    fn recv(&self) -> Result<Event, RecvError> {
        self.rx.recv()
    }

    fn recv_timeout(&self, timeout: Duration) -> Result<Event, RecvTimeoutError> {
        self.rx.recv_timeout(timeout)
    }

    fn now(&self) -> Duration {
        self.origin.elapsed()
    }
}

#[cfg(any(target_os = "macos", test))]
/// Anything the record loop waits on.
///
/// One enum, one channel: a Ctrl-C during a recording has to be seen at the same instant
/// as a microphone edge, and two separate waits cannot both be blocking. `pub(crate)` because
/// the full-screen frame is a second producer of these -- it delivers its Ctrl-C, its hand stop,
/// and its calendar picks and roster edits through a clone of this channel's sender; the event set
/// itself stays private to this module, and every match site below owes a deliberate answer per
/// variant.
pub(crate) enum Event {
    Started,
    Stopped,
    /// The default input device moved. Not an edge of the activity predicate: it says the
    /// microphone engine is now bound to the wrong device, which every wait below has to have
    /// a deliberate answer for.
    InputDeviceChanged,
    Interrupt,
    /// End the session that is recording right now and keep the run watching for the next
    /// call. Only the full-screen frame produces it, from its `s` key.
    ///
    /// Its own variant rather than a reuse of [`Event::Stopped`]: that route goes through
    /// [`await_end`], where a microphone edge that resumes inside the grace period vetoes the
    /// stop and the session lives on -- the exact outcome this key exists to escape. A hand
    /// stop is not an observation about the microphone but a decision about the session, so it
    /// never enters the wait that a microphone observation can cancel.
    StopSession,
    /// The user confirmed one of the calendar offers the frame was showing, addressed by the
    /// event's own identifier rather than its title: titles repeat across calendars, and the
    /// identifier is what `finish` writes. The first payload-carrying variant -- kept a
    /// `String`, so the channel's contract (one reader, events decided at the loop) is
    /// unchanged in kind, and no `Meeting` crosses it.
    MeetingPicked(String),
    /// The user removed the meeting the session was attached to: the same decision as
    /// `meethook meeting <session> --clear`, made while the session is live. Carries nothing
    /// -- there is no event to address -- and never reaches the calendar. A later
    /// [`Event::MeetingPicked`] supersedes it, as `meeting --event` does after a clear.
    MeetingCleared,
    /// The user committed a correction to the attached meeting's roster in the frame's roster
    /// pane, riding the same addressing rule [`Event::MeetingPicked`] sets: the session
    /// crate's own [`RosterEdit`], identified by the event id the frame was shown, resolved
    /// against the held list at the loop. It carries the FULL edited roster rather than a
    /// delta -- last write wins, and merging partial changes across the channel would invent
    /// merge bugs the run does not need. No `Meeting` crosses it either: the invite content
    /// stays out of the frame's reach by construction.
    RosterEdited(RosterEdit),
    /// Record the call that is up right now, after a hand stop. A request, not an edge: the
    /// microphone is still held, so no [`Event::Started`] will come, and the idle wait asks the
    /// watcher's `recheck` whether a call is really up before it opens a session. Only the
    /// idle wait acts on it; a press while a session is live, starting or finalizing changes
    /// nothing. Stop This Recording still never restarts by itself (MH-15.13) -- this is the
    /// way to ask.
    ResumeRecording,
}

#[cfg(any(target_os = "macos", test))]
/// The calendar's answer for the session being recorded.
///
/// Every meeting worth offering as a hand correction, and the one the automatic rule would
/// attach (with the fit that rule decided) -- or nothing, when there is no live session or no
/// calendar. Total rather than fallible, exactly as the lookup behind it is: a missing grant
/// or an empty calendar is an empty answer, and the selector degrades to "no meetings" rather
/// than erroring. The full values stay on the main thread where a pick resolves; what crosses
/// into the frame are projections of them.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
struct Offered {
    /// Every meeting worth offering, in the listing's stable order.
    meetings: Vec<Meeting>,
    /// The one the automatic rule would attach, with the fit that rule decided.
    chosen: Option<Meeting>,
}

#[cfg(any(target_os = "macos", test))]
/// What the record loop needs from a capture backend.
///
/// The loop's whole responsibility is sequencing -- when to open a session, when to hold on
/// through a blip, when to finalize, when to give up -- and none of that needs a microphone
/// to decide. This three-method seam is what makes it decidable in `cargo test`: the live
/// implementation drives a [`Recorder`], and the test one records the order it was called
/// in. Everything either of them knows about audio stays on their side of it.
///
/// Each method takes the run's note sink rather than printing: the backend is where the
/// session's wording happens (its id, its rates, what a finish produced), and the sink is
/// what decides whether those words land on a terminal or in a frame. Passing it in rather
/// than storing it keeps the backend free of any reference into the run's presentation.
trait Capture {
    /// Begins a session and announces it.
    fn start(&mut self, sink: &mut dyn Reporter) -> Result<()>;
    /// The calendar's answer for the session being recorded, asked once per session start.
    fn candidates(&mut self) -> Offered;
    /// Finalizes the current session and reports what it produced.
    ///
    /// `hand` is the pick (or removal) the user settled while recording, if any, and `roster_edit` the
    /// roster correction the frame committed, if any. Both are applied here, at the single
    /// finalize point, rather than written mid-flight: `session.json` does not exist until
    /// this write, and its presence is the completion marker every other process reads.
    fn finish(
        &mut self,
        sink: &mut dyn Reporter,
        hand: Option<HandLabel>,
        roster_edit: Option<RosterEdit>,
        mic_apps: AppIdentities,
    ) -> Result<()>;
    /// Who holds the input device right now, as far as the trigger can name them.
    ///
    /// Asked once when a session opens and then once per `Timing::recheck`, with the answers
    /// accumulated for [`Capture::finish`]. Sampling rather than watching is deliberate: the
    /// predicate that decides when a session starts *short-circuits* on the first counted holder,
    /// so it never sees the rest of them, while this walks every capturing process. That walk
    /// costs roughly five property reads per holder, which is why it rides on the poll the loop
    /// already makes every couple of seconds instead of arriving on a notification of its own --
    /// the module docs of `meethook_record::activity` record what a per-notification walk did to
    /// a real Meet join.
    ///
    /// Returning nothing is always a legal answer, and a capture with no way to look may return it
    /// unconditionally: this is a diagnostic, and no session's correctness depends on it.
    fn observe_mic_apps(&mut self) -> AppIdentities;
    /// Every process the trigger currently sees capturing, counted or not, for the overrun
    /// notice. Asked only when a notice is about to be emitted, since the walk costs about one
    /// re-check. An empty answer is legal and is stated as such.
    fn mic_holders(&mut self) -> Vec<MicHolderText>;
    /// Whether the microphone track has stopped receiving audio.
    ///
    /// Asked only while a session is live, once per `Timing::recheck`. The live backend
    /// answers from the track's own delivered frame count, so it catches every way an input
    /// tap can go quiet rather than only the ones that post a notification; nothing here
    /// needs a microphone to decide what the answer means.
    fn mic_stalled(&mut self, sink: &mut dyn Reporter) -> bool;
}

#[cfg(any(target_os = "macos", test))]
/// Which presentation a run gets.
///
/// Two rather than three, because `record` has no up-front answerer the way `enroll` has
/// `--name`: every line it prints is decided by the loop itself, so the only question is
/// whether those lines land on a real terminal or in a buffer somebody is capturing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Presenter {
    /// The line-based output: what piped, redirected and CI runs have always gotten.
    Lines,
    /// The full-screen interface.
    Screen,
}

/// Which presenter a run gets, given `--plain` and what the streams are attached to.
///
/// The order is the rule, and it is deliberate:
///
/// 1. A pipe on *either* end is the line output. Both streams, not just one: the plain lines
///    go to stdout and the interface reads keys from stdin, so a run being driven -- by CI, by
///    a shell pipeline, by a subprocess -- must not write escape sequences into a captured
///    buffer and must not wait for a keypress a script cannot send.
/// 2. `--plain` is the explicit override, for somebody on a real terminal who wants the lines
///    back, or who needs the interface out of a reproduction.
///
/// A function rather than an inline `if`, for exactly the reason `answerer` and `meeting_line`
/// are functions: the rule is then decidable in `cargo test` with no terminal in front of it,
/// and "a driven run can never accidentally open a full-screen UI" stays independently
/// testable. Called once at the top of [`record`], before any prompt or print.
#[cfg(any(target_os = "macos", test))]
pub(crate) fn presenter(plain: bool, tty: Tty) -> Presenter {
    if plain || !tty.is_attached() {
        Presenter::Lines
    } else {
        Presenter::Screen
    }
}

/// One thing the record run has to say, as the loop produces it.
///
/// Every user-visible message the run prints -- session start, device-change and mic-stall
/// notices, the finish summary, the give-up line -- flows through this type rather than a
/// `println!` at the point it happens. That is what lets the plain and the full-screen
/// presenters share one source of truth for wording: the composers below produce today's exact
/// literals, and both presenters render them.
///
/// The stream class is encoded in the variant itself rather than passed alongside, so that an
/// exhaustive match forces a deliberate stream choice per note -- the same discipline the
/// [`Recording`] enum applies to outcomes. Stdout-class notes describe the run to the user; in
/// screen mode they also feed the narration buffer that restores scrollback parity. Stderr-class
/// ones report faults and developer diagnostics; in screen mode they surface in-frame instead
/// of drawing over the alternate screen.
///
/// The string-carrying variants carry the composed sentence rather than the error or problem
/// value it came from: the calendar-problem text is static guidance that names no person, and
/// the errors are flattened at the point they happen because a `String` is what a notice pane
/// and a scrollback line alike can hold.
///
/// Three frame-only notes ride the same type with nothing to print: `MeetingOffered`,
/// `MeetingSettled` and `RosterAttached` carry data the interface renders, and composing
/// them to the empty string is what keeps a plain run silent about the calendar -- headless
/// output stays byte-identical to the pre-interface binary.
#[cfg(any(target_os = "macos", test))]
pub(crate) enum Note {
    // ---- stdout class ----
    /// The calendar grant is missing: guidance, not an error, printed once at startup.
    CalendarProblem(String),
    /// The loop is idle, waiting for a call.
    Watching,
    /// A call was already in progress when the process started, so recording began at once.
    AlreadyActive,
    /// Whether a hand-stopped call may still be up and so can be resumed. `true` right after
    /// a hand stop, `false` when the idle wait sees the call end or refuses a resume. Frame-only;
    /// composes to nothing for the same reason [`Note::MeetingOffered`] does.
    Resumable(bool),
    /// A session opened: its id, directory, and the rates both engines actually came up at.
    SessionStarted {
        id: SessionId,
        dir: PathBuf,
        mic_rate: u32,
        mic_channels: u32,
        speaker_rate: u32,
    },
    /// The default input device moved mid-session; the old one is being finalized.
    DeviceChanged,
    /// The microphone track stopped delivering audio; the session is being finalized.
    MicStalled,
    /// The session is ending on purpose: the call ended or the user interrupted.
    Stopping,
    /// A finalize-and-restart found the call was already over, so nothing new was opened.
    NoNewSession,
    /// The calendar's view of the session just opened: the numbered offers and the guess among
    /// them, projected so far as a frame may show them.
    ///
    /// Composes to nothing -- see the type doc -- and is sent once per session start, even
    /// when both halves are empty, so a restarted session cannot inherit its predecessor's
    /// list.
    MeetingOffered {
        offered: Vec<MeetingOffer>,
        guess: Option<MeetingLabel>,
    },
    /// A hand pick settled: which offer the user confirmed, in the same projection the offers
    /// crossed in. Carries `MeetingFit::Confirmed` -- what `label_by_hand` will write at
    /// finish -- never the candidate's own fit, whose caveat would qualify a pick a human just
    /// made. Composes to nothing for the same reason [`Note::MeetingOffered`] does.
    MeetingSettled { label: MeetingLabel },
    /// A hand removal settled: the session's meeting was cleared by the user. The frame drops
    /// the guess, any pick and the roster. Composes to nothing, like [`Note::MeetingSettled`].
    MeetingCleared,
    /// The attached meeting's roster, for the frame's roster pane: name, email, status and
    /// `is_you` per attendee -- the [`Attendee`] fields are exactly the disclosure unit, and
    /// nothing more crosses. The invite content (`notes`, `location`, `url`) lives on the
    /// `Meeting`, which still never crosses this seam, so it stays out of the frame by
    /// construction (decision-008, as amended for the roster pane).
    ///
    /// Sent whenever the attachment changes: once at session start when the automatic rule
    /// chose a meeting, and again when a hand pick settles one -- the settled meeting
    /// supersedes whatever the frame was shown, and the frame replaces its copy wholesale.
    /// Composes to nothing for the same reason [`Note::MeetingOffered`] does: a plain run
    /// says nothing about the calendar's people.
    RosterAttached {
        event_id: String,
        attendees: Vec<Attendee>,
    },
    /// A session finished: what it produced, and the meeting it was matched to if any.
    ///
    /// The meeting crosses as a [`MeetingLabel`] -- title and fit only -- never as the full
    /// [`meethook_session::Meeting`]. Attendee names and addresses are written to
    /// `session.json` for speaker identification and are deliberately never printed, and the
    /// projection is what makes that a property of the type rather than a review of format
    /// strings.
    Recorded {
        id: SessionId,
        mic_secs: f64,
        speaker_secs: f64,
        dir: PathBuf,
        meeting: Option<MeetingLabel>,
        /// A person removed the meeting, as opposed to none ever being found.
        cleared: bool,
    },

    /// The live session has run past the end of the meeting it is attached to, and nothing
    /// will stop it: how far past, and who the microphone trigger says is holding the input.
    ///
    /// Display only -- see `meethook_session::overrun_past`. Carries `end` as well as the
    /// figure at emission: the plain run prints the snapshot, while the frame keeps `end` and
    /// recomposes against its own clock on every draw, through the same composer.
    Overrun {
        title: String,
        end: jiff::Timestamp,
        over: Duration,
        holders: Vec<MicHolderText>,
    },

    // ---- stderr class ----
    /// The first failed attempt to open a session, in full.
    BeginFailed(String),
    /// A session that could not be finalized.
    FinishFailed(String),
    /// The start retry is exhausted; the loop goes back to watching.
    ///
    /// Stderr rather than stdout because the pre-interface run said it with `eprintln!`: the
    /// give-up is a fault report about the recorder's own machinery, not narration of the
    /// meeting, and AC #4 pins it to the stream it always had.
    GivingUp(u32),
    /// Developer diagnostics, gated at the call site on `MEETHOOK_ACTIVITY_DEBUG`.
    ActivityDebug(String),
}

#[cfg(any(target_os = "macos", test))]
impl Note {
    /// This note's exact text, trailing newline included, as the line-based run prints it.
    ///
    /// Multi-line notes compose their whole block here -- `SessionStarted`'s five lines,
    /// `Recorded`'s summary plus its conditional meeting clause -- so a presenter that prints
    /// one string reproduces the byte sequence of the separate `println!` calls it replaced,
    /// in the same order. `pub(crate)` because the full-screen state machine stores the
    /// composed text verbatim rather than re-deriving it.
    pub(crate) fn composed(&self) -> String {
        match self {
            Note::CalendarProblem(problem)
            | Note::BeginFailed(problem)
            | Note::FinishFailed(problem)
            | Note::ActivityDebug(problem) => format!("{problem}\n"),
            Note::Watching => format!("{WATCHING}\n"),
            Note::AlreadyActive => format!("{ALREADY_ACTIVE}\n"),
            Note::SessionStarted {
                id,
                dir,
                mic_rate,
                mic_channels,
                speaker_rate,
            } => session_started_lines(id, dir.display(), *mic_rate, *mic_channels, *speaker_rate),
            Note::DeviceChanged => format!("{DEVICE_CHANGED}\n"),
            Note::MicStalled => format!("{MIC_STALLED}\n"),
            Note::Stopping => format!("{STOPPING}\n"),
            Note::NoNewSession => format!("{NO_NEW_SESSION}\n"),
            // Frame-only: data for the interface, not words for a terminal. Composing them
            // away is what keeps the line-based run byte-identical.
            Note::MeetingOffered { .. }
            | Note::MeetingSettled { .. }
            | Note::MeetingCleared
            | Note::Resumable(_)
            | Note::RosterAttached { .. } => String::new(),
            Note::Recorded {
                id,
                mic_secs,
                speaker_secs,
                dir,
                meeting,
                cleared,
            } => recorded_lines(
                id,
                *mic_secs,
                *speaker_secs,
                dir.display(),
                meeting.as_ref(),
                *cleared,
            ),
            Note::GivingUp(attempts) => giving_up_line(*attempts),
            Note::Overrun {
                title,
                over,
                holders,
                ..
            } => format!(
                "{}\n",
                overrun_lines(title, *over, holders, Some(OVERRUN_PLAIN_HINT))
            ),
        }
    }

    /// Whether this note goes to stderr: the faults and the developer diagnostics, and only
    /// those. Everything the user is meant to read lands on stdout, which is the stream a
    /// full-screen frame would fight over and the one a pipe captures. `pub(crate)` because
    /// the full-screen state machine routes each note by its stream class rather than
    /// re-deciding it.
    pub(crate) fn to_stderr(&self) -> bool {
        matches!(
            self,
            Note::BeginFailed(_)
                | Note::FinishFailed(_)
                | Note::GivingUp(_)
                | Note::ActivityDebug(_)
        )
    }
}

/// The lines the run says while idle and between sessions.
///
/// Constants rather than inline formats because both presenters need them verbatim: the plain
/// one prints them and the full-screen state machine stores them as notices, and one spelling
/// is what keeps the frame and the scrollback from describing the same condition differently.
#[cfg(any(target_os = "macos", test))]
pub(crate) const WATCHING: &str = "Watching the default microphone. Press Ctrl-C to stop.";
#[cfg(any(target_os = "macos", test))]
pub(crate) const ALREADY_ACTIVE: &str = "A microphone is already in use; recording immediately.";
#[cfg(any(target_os = "macos", test))]
pub(crate) const RECORDING_PROMPT: &str = "Recording... press Ctrl-C to stop.";
#[cfg(any(target_os = "macos", test))]
pub(crate) const DEVICE_CHANGED: &str = "The default input device changed. The microphone engine is bound to the device that went away, so this session is being finalized and a new one opened on the new device.";
#[cfg(any(target_os = "macos", test))]
pub(crate) const MIC_STALLED: &str = "The microphone stopped delivering audio, so this session is being finalized and a new one opened. (The device did not change; something reconfigured or took the input, which stops the recording engine without any notice that it happened.)";
#[cfg(any(target_os = "macos", test))]
pub(crate) const STOPPING: &str = "Stopping...";
#[cfg(any(target_os = "macos", test))]
pub(crate) const NO_NEW_SESSION: &str =
    "That call has ended as well, so no new session was opened.";

/// The roster pane's degraded view: a meeting is attached but its invite lists nobody.
///
/// A separate literal from the empty-selector sentence -- which itself has a separate
/// plain-mode twin the `meeting` command owns: the two panes say different things (no
/// meeting found, versus a meeting found with nobody on it), and pinning each in its own
/// pane's tests keeps them from drifting into each other's words.
#[cfg(any(target_os = "macos", test))]
pub(crate) const NO_ROSTER: &str =
    "This meeting lists no attendees, so there is no roster to correct";

/// How long past the end of its meeting a live session must be before either presenter says so.
///
/// Short enough to be useful the moment a room runs long, long enough that an event ending a
/// minute early or a rounded clock announces nothing. A measured decision, not a flag.
#[cfg(any(target_os = "macos", test))]
pub(crate) const OVERRUN_GRACE: Duration = Duration::from_secs(120);

/// How much further the overrun must grow before the plain run says it again, so a runaway
/// found hours later in a scrollback or log shows a growing trail rather than one stale figure.
#[cfg(any(target_os = "macos", test))]
const OVERRUN_STEP: Duration = Duration::from_secs(300);

/// The stop advice the line-based run appends. The frame leaves it off, because its footer
/// already advertises `s` (end this session, keep watching) and Ctrl-C (quit) side by side.
#[cfg(any(target_os = "macos", test))]
const OVERRUN_PLAIN_HINT: &str = "Press Ctrl-C to stop.";

/// One microphone holder as the overrun notice quotes it: the trigger's own identity text, and
/// the reason the trigger does not count it, if it does not.
///
/// A bin-crate mirror of `meethook_record::MicHolder`, which is macOS-only: the loop and both
/// presenters compile and are tested elsewhere.
#[cfg(any(target_os = "macos", test))]
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct MicHolderText {
    pub identity: String,
    pub not_counted_because: Option<String>,
}

/// An overrun as a short figure: `45s` under a minute, `12m` under an hour, `1h04m` beyond.
///
/// Not `format_elapsed`, which is a `mm:ss` stopwatch and would read as a duration of
/// recording rather than as lateness.
#[cfg(any(target_os = "macos", test))]
pub(crate) fn overrun_figure(over: Duration) -> String {
    let secs = over.as_secs();
    match secs {
        0..=59 => format!("{secs}s"),
        60..=3599 => format!("{}m", secs / 60),
        _ => format!("{}h{:02}m", secs / 3600, secs % 3600 / 60),
    }
}

/// The overrun block, without a trailing newline: the single composer both presenters use.
///
/// Names the meeting by title only (never attendees) and, one line per holder, the identity
/// text the `[activity]` debug log prints, with that log's own `<- excluded:` marker. An empty
/// list says so plainly: the trigger is provably true -- the session is running -- yet names
/// nobody, which is itself the finding.
#[cfg(any(target_os = "macos", test))]
pub(crate) fn overrun_lines(
    title: &str,
    over: Duration,
    holders: &[MicHolderText],
    hint: Option<&str>,
) -> String {
    let mut out = format!(
        "Recording has run {} past the end of {title:?} and will not stop on its own.",
        overrun_figure(over)
    );
    if let Some(hint) = hint {
        out.push(' ');
        out.push_str(hint);
    }
    if holders.is_empty() {
        out.push_str("\n  holding   none reported by the trigger");
    }
    for holder in holders {
        out.push_str("\n  holding   ");
        out.push_str(&holder.identity);
        if let Some(reason) = &holder.not_counted_because {
            out.push_str("   <- excluded: ");
            out.push_str(reason);
        }
    }
    out
}

/// The line naming a session as it opens.
#[cfg(any(target_os = "macos", test))]
pub(crate) fn session_id_line(id: impl fmt::Display) -> String {
    format!("Session {id}")
}

/// The line naming a session's directory.
#[cfg(any(target_os = "macos", test))]
pub(crate) fn session_dir_line(dir: impl fmt::Display) -> String {
    format!("  {dir}")
}

/// The line reporting the microphone engine's rate and channel count.
///
/// The padding aligns `mic` and `speaker` into one column in the plain output; the full-screen
/// pane trims it away, since a bordered pane supplies its own margin.
#[cfg(any(target_os = "macos", test))]
pub(crate) fn mic_line(rate: u32, channels: u32) -> String {
    format!("  mic       {rate} Hz, {channels} channel(s) reported by the input device")
}

/// The line reporting the speaker engine's rate.
#[cfg(any(target_os = "macos", test))]
pub(crate) fn speaker_line(rate: u32) -> String {
    format!("  speaker   {rate} Hz")
}

/// The whole block a session opening prints: id, directory, both rates, and the prompt.
///
/// Printing both rates proves both engines actually came up; a user who sees only one line
/// knows something is wrong before the meeting rather than after it.
#[cfg(any(target_os = "macos", test))]
pub(crate) fn session_started_lines(
    id: impl fmt::Display,
    dir: impl fmt::Display,
    mic_rate: u32,
    mic_channels: u32,
    speaker_rate: u32,
) -> String {
    format!(
        "{}\n{}\n{}\n{}\n{}\n",
        session_id_line(id),
        session_dir_line(dir),
        mic_line(mic_rate, mic_channels),
        speaker_line(speaker_rate),
        RECORDING_PROMPT,
    )
}

/// The whole block a finished session prints: the summary line, and the meeting clause if a
/// meeting was attached.
#[cfg(any(target_os = "macos", test))]
pub(crate) fn recorded_lines(
    id: impl fmt::Display,
    mic_secs: f64,
    speaker_secs: f64,
    dir: impl fmt::Display,
    meeting: Option<&MeetingLabel>,
    cleared: bool,
) -> String {
    let mut lines =
        format!("Recorded {id} ({mic_secs:.1}s mic, {speaker_secs:.1}s speaker) to {dir}\n");
    if let Some(meeting) = meeting {
        lines.push_str(&meeting_clause_line(meeting));
        lines.push('\n');
    } else if cleared {
        lines.push_str(&meeting_cleared_line());
        lines.push('\n');
    }
    lines
}

/// The give-up line, with the attempt count the retry actually burned.
#[cfg(any(target_os = "macos", test))]
pub(crate) fn giving_up_line(attempts: u32) -> String {
    format!("Giving up on this call after {attempts} attempts; still watching.\n")
}

/// One stream of narration, written to as though the terminal might already be gone.
///
/// Closing the terminal window does two things at once: the kernel hangs up the controlling
/// terminal (which arrives as an interrupt, so the graceful path *is* taken) and the streams
/// stop accepting bytes. Rust ignores `SIGPIPE`, so those writes come back as errors rather
/// than killing the process, and `print!` answers an error by panicking -- which is how a run
/// that was dutifully trying to save the meeting died in the middle of saying "Stopping...",
/// having written no `session.json` and finalized nothing. A hung-up pty then answers every
/// further write with `EIO` forever, not `BrokenPipe`, so retrying is pointless and the error
/// kind is not something this type can usefully branch on.
///
/// So the failure is absorbed here rather than handed to callers: [`Narration::say`] reports
/// nothing, and the first refusal latches the stream shut -- everything after it is discarded
/// without another attempt at the descriptor. The owed work at stake is `Capture::finish`,
/// which has *not* happened yet when the shutdown narration is printed, so any write error that
/// aborts the loop costs the recording. That is also why one latch per stream rather than one
/// global flag: a fault line that could not reach stderr must not silence the session report on
/// stdout that follows it.
#[cfg(any(target_os = "macos", test))]
pub(crate) struct Narration {
    dest: Box<dyn Write>,
    /// Set by the first refusal; from then on [`Narration::say`] discards silently.
    dead: bool,
}

#[cfg(any(target_os = "macos", test))]
impl Narration {
    /// A narration stream over any writer, so a test can hand one a stream that refuses.
    ///
    /// Private to this module (its tests included): the rest of the crate gets the two named
    /// streams below, which is the whole set a run may speak through.
    fn to(dest: impl Write + 'static) -> Self {
        Narration {
            dest: Box::new(dest),
            dead: false,
        }
    }

    /// The stream the user reads: standard output, shared with any other print in the process
    /// so the bytes stay in one order.
    #[cfg(target_os = "macos")]
    pub(crate) fn stdout() -> Self {
        Narration::to(io::stdout())
    }

    /// The stream the faults go to: standard error.
    #[cfg(target_os = "macos")]
    pub(crate) fn stderr() -> Self {
        Narration::to(io::stderr())
    }

    /// Say `text` if anyone is still listening, and never fail.
    ///
    /// Crate-visible rather than private to this module because the full-screen teardown says its
    /// farewell after this module's run has already finished.
    ///
    /// Every error kind is swallowed -- a closed pipe, an `EIO`, a full disk all mean the same
    /// thing here: nobody is receiving this, and the finalize matters more. Flushing is part of
    /// the same promise: composed notes always end in a newline and std's stdout is
    /// line-buffered, so the bytes would usually have left already, but a run whose stdout is a
    /// pipe needs them out *now* rather than at an exit that may never come. Latching covers a
    /// failed flush too, since a stream that cannot drain its buffer will not drain the next one
    /// either.
    pub(crate) fn say(&mut self, text: &str) {
        if self.dead {
            return;
        }
        if self.dest.write_all(text.as_bytes()).is_err() || self.dest.flush().is_err() {
            self.dead = true;
        }
    }
}

/// Where a note goes.
///
/// The seam the loop writes into instead of a stream: the plain implementation reproduces the
/// pre-interface binary byte for byte, and the screen-mode one feeds the state machine and the
/// narration buffer. The loop's sequencing never learns which it holds.
#[cfg(any(target_os = "macos", test))]
pub(crate) trait Reporter {
    fn note(&mut self, note: Note);
}

/// The line-based reporter: each note composed and sent to its own stream.
///
/// The composed block goes out as one write rather than as separate `println!`s -- byte-identical,
/// since the newline is in the block -- which is what keeps a multi-line note one write per note,
/// in the same order the old `println!`s ran. Both streams are [`Narration`]s, so a terminal that
/// hangs up mid-run costs the user the rest of the narration and nothing else: the finalize that
/// follows is exactly the work a panicking print used to skip.
#[cfg(any(target_os = "macos", test))]
pub(crate) struct Plain {
    out: Narration,
    err: Narration,
}

#[cfg(any(target_os = "macos", test))]
impl Plain {
    /// The reporter for a real run: narration on stdout, faults on stderr.
    #[cfg(target_os = "macos")]
    fn new() -> Self {
        Plain::writing_to(io::stdout(), io::stderr())
    }

    /// The same reporter over two streams chosen by the caller, so a test can point it at ones
    /// that refuse -- the way a hung-up terminal does -- and still watch the loop reach its
    /// finalize.
    fn writing_to(out: impl Write + 'static, err: impl Write + 'static) -> Self {
        Plain {
            out: Narration::to(out),
            err: Narration::to(err),
        }
    }
}

#[cfg(any(target_os = "macos", test))]
impl Reporter for Plain {
    fn note(&mut self, note: Note) {
        let text = note.composed();
        if note.to_stderr() {
            self.err.say(&text);
        } else {
            self.out.say(&text);
        }
    }
}

/// The two reporters [`record`] can hand the loop, behind one trait object.
#[cfg(target_os = "macos")]
enum Sink {
    Lines(Plain),
    Screen(crate::record_screen::Screen),
}

#[cfg(target_os = "macos")]
impl Reporter for Sink {
    fn note(&mut self, note: Note) {
        match self {
            Sink::Lines(plain) => plain.note(note),
            Sink::Screen(screen) => screen.note(note),
        }
    }
}

#[cfg(target_os = "macos")]
/// Renders observed app identities for the `[activity] session apps:` line.
///
/// A function here rather than a `Display` impl on the type: the same reasoning
/// `MicHolder` records for its own identity field -- the wording of a notice is not the data
/// type's decision to make, and `session.json` needs these lists as JSON, never as a sentence.
///
/// Both kinds are printed on one line because a user reading it is deciding what to paste into
/// `exclusions.json`, and the two kinds land under different keys there. An empty observation says
/// so in words rather than printing nothing after the colon, which would read as a broken line.
fn summarize_app_identities(identities: &AppIdentities) -> String {
    if identities.is_empty() {
        return "(none observed)".to_owned();
    }
    let mut parts = Vec::with_capacity(identities.bundle_ids.len() + identities.executables.len());
    parts.extend(identities.bundle_ids.iter().cloned());
    parts.extend(
        identities
            .executables
            .iter()
            .map(|path| path.display().to_string()),
    );
    parts.join(", ")
}

/// The live backend: one session at a time, plus the user-facing report of it.
#[cfg(target_os = "macos")]
struct SessionCapture<'a> {
    recorder: &'a Recorder,
    paths: &'a Paths,
    debug: bool,
    running: Option<RunningSession>,
    /// The trigger that names microphone holders, so a session can record who held its input.
    ///
    /// Held rather than consulted by a free function because the watcher owns the device walk and
    /// the lock around it; one per run, same as the loop's `recheck` closure.
    watcher: &'a MicActivityWatcher,
}

#[cfg(target_os = "macos")]
impl Capture for SessionCapture<'_> {
    fn start(&mut self, sink: &mut dyn Reporter) -> Result<()> {
        let started_at = Instant::now();
        let session = self
            .recorder
            .start(self.paths, &jiff::ZonedDateTime::now())?;
        if self.debug {
            // This latency sits directly on the "no debounce, a late start loses the
            // opening" path, so it is worth being able to see rather than assume.
            sink.note(Note::ActivityDebug(format!(
                "[activity] Recorder::start took {:.1} ms",
                started_at.elapsed().as_secs_f64() * 1000.0
            )));
        }

        // Printing both rates proves both engines actually came up; a user who sees only
        // one line knows something is wrong before the meeting rather than after it.
        sink.note(Note::SessionStarted {
            id: session.id().clone(),
            dir: session.paths().dir().to_path_buf(),
            mic_rate: session.mic_sample_rate(),
            mic_channels: session.mic_channels(),
            speaker_rate: session.speaker_sample_rate(),
        });

        self.running = Some(session);
        Ok(())
    }

    fn candidates(&mut self) -> Offered {
        // Asked against the session's own start -- the moment a recording began, not now --
        // because that is the instant decision-009 says identifies the meeting. The query is
        // a pure read; the calendar *ask* happened once at process start, so asking mid-call
        // costs a brief main-thread pause rather than a prompt, and the capture engines run
        // on their own threads.
        let Some(session) = self.running.as_ref() else {
            return Offered::default();
        };
        let lookup = meetings_for(session.start_time());
        Offered {
            meetings: lookup.offered,
            chosen: lookup.chosen,
        }
    }

    fn finish(
        &mut self,
        sink: &mut dyn Reporter,
        hand: Option<HandLabel>,
        roster_edit: Option<RosterEdit>,
        mic_apps: AppIdentities,
    ) -> Result<()> {
        // Said while the debug gate is still in scope, and before the finalize can fail: these are
        // the lines a user greps when a stray session shows up, and the app identities they need
        // are worth more on a session that produced no recording than on one that did.
        if self.debug {
            sink.note(Note::ActivityDebug(format!(
                "[activity] session apps: {}",
                summarize_app_identities(&mic_apps)
            )));
        }
        // Nothing running is not an error. The loop only finishes a start it saw succeed, so
        // defining the case away here is cheaper than a branch that can only ever be wrong.
        let Some(session) = self.running.take() else {
            return Ok(());
        };
        let recording = session.finish(hand, roster_edit, mic_apps)?;
        sink.note(Note::Recorded {
            id: recording.id.clone(),
            mic_secs: recording.mic.seconds(),
            speaker_secs: recording.speaker.seconds(),
            dir: recording.paths.dir().to_path_buf(),
            // Projected at the point the full meeting exists: from here on the run only ever
            // holds title and fit, which is what makes "nothing sensitive crosses" a property
            // of the type.
            meeting: recording.metadata.meeting.as_ref().map(MeetingLabel::from),
            cleared: recording.metadata.meeting_cleared,
        });
        Ok(())
    }

    fn observe_mic_apps(&mut self) -> AppIdentities {
        // Counted holders only: an app the user already excluded, and our own capture plus the
        // ScreenCaptureKit helper, are all facts about this run rather than about the call, and
        // naming them would put noise where a user looks for the thing to exclude.
        let mut observed = AppIdentities::new();
        for holder in self.watcher.holders() {
            if holder.not_counted_because.is_some() {
                continue;
            }
            if let Some(id) = holder.bundle_id {
                observed.insert_bundle_id(id);
            }
            if let Some(exe) = holder.executable {
                observed.insert_executable(exe);
            }
        }
        observed
    }

    fn mic_holders(&mut self) -> Vec<MicHolderText> {
        self.watcher
            .holders()
            .into_iter()
            .map(|h| MicHolderText {
                identity: h.identity,
                not_counted_because: h.not_counted_because,
            })
            .collect()
    }

    fn mic_stalled(&mut self, sink: &mut dyn Reporter) -> bool {
        // Nothing running cannot be stalled. The loop only asks while a session is live, so
        // defining the case away here is cheaper than a branch that can only ever be wrong --
        // the same reading `finish` above takes.
        let Some(session) = self.running.as_mut() else {
            return false;
        };
        let stalled = session.mic_stalled();
        if self.debug {
            // The only evidence a hardware run will have for what the counter was doing, so
            // it is printed on every re-check rather than only when it trips.
            sink.note(Note::ActivityDebug(format!(
                "[activity] mic delivered {} frames{}",
                session.mic_frames_delivered(),
                if stalled { "  <- STALLED" } else { "" }
            )));
        }
        stalled
    }
}

/// Why [`with_record_lock`] ran nothing: another process is recording into this data directory.
///
/// A type rather than a bare message so the menu bar can tell this apart from a run that failed,
/// and say it in its own few words. The command line prints it, and gets [`refusal`]'s text.
#[cfg(any(target_os = "macos", test))]
#[derive(Debug)]
pub(crate) struct LockTaken {
    pub holder: Holder,
    message: String,
}

#[cfg(any(target_os = "macos", test))]
impl fmt::Display for LockTaken {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}

#[cfg(any(target_os = "macos", test))]
impl std::error::Error for LockTaken {}

/// Runs `body` as the only recorder of this data directory, and releases that claim when it
/// returns, whichever way it returns.
///
/// The claim is per run rather than per process: a process that stops listening and starts again
/// takes it again, and in between anyone else may.
///
/// `body` is meant to include `preflight`. Taking the lock before that is the one place this
/// module knowingly cuts across the property `Recorder::new` advertises -- see the scoping note
/// there -- and it is worth the exception:
///
/// - A TCC prompt can sit out its 120-second timeout (`preflight::PROMPT_TIMEOUT`) on a run
///   that was never going to record, and a refusal that arrives afterwards cost the user two
///   minutes and a dialog for nothing.
/// - Refusing on a clean terminal beats refusing from inside the full-screen frame, or into
///   a pipe that has already swallowed the reason.
/// - It is the only ordering under which a second instance can be tested at all without a
///   microphone and a granted TCC database behind it.
///
/// What it costs is a zero-byte file under `<root>` before permissions were checked, which is
/// not the thing that invariant protects: no session directory and no half-written audio reaches
/// disk either way.
#[cfg(any(target_os = "macos", test))]
pub(crate) fn with_record_lock<T>(paths: &Paths, body: impl FnOnce() -> Result<T>) -> Result<T> {
    // Named, never `_`: releasing is dropping it, and a bare underscore would drop it here.
    let _lock = match RecordLock::acquire(paths)? {
        Acquisition::Held(lock) => lock,
        Acquisition::Taken(holder) => {
            return Err(LockTaken {
                message: refusal(paths, &holder),
                holder,
            }
            .into());
        }
    };
    body()
}

/// Records every call until the process is interrupted: the `record` command.
///
/// The two required permissions are checked first and separately, so a missing TCC grant costs
/// the user an error message rather than a silently unrecorded meeting. Calendar access is
/// asked for immediately afterwards and is *not* required: it only decides whether a session
/// can be named after the meeting it was recorded during, so a refusal prints guidance and the
/// recorder carries on.
///
/// Once per process, because `ctrlc` installs one handler per process. What belongs to the
/// command -- that handler, and the terminal -- stays here; the run itself is [`listen`], which
/// a process may start as often as it likes.
#[cfg(target_os = "macos")]
pub fn record(paths: &Paths, plain: bool, auto_transcribe: bool) -> Result<()> {
    // Decided first, before `preflight` and before anything session-specific: a driven run
    // must never open the interface even when it aborts in preflight, so the decision cannot
    // wait for the first line the run would print.
    let presenter = presenter(plain, Tty::current());

    // Ctrl-C presses seen by the handler, for the wait on transcription after the run.
    let interrupts = Arc::new(AtomicUsize::new(0));
    let held_back: HeldBack = Arc::new(Mutex::new(
        matches!(presenter, Presenter::Screen).then(Vec::new),
    ));

    let background = with_record_lock(paths, || {
        let authorized = preflight()?;
        let recorder = Recorder::new(authorized)?;

        let (tx, rx) = mpsc::channel::<Event>();

        // The screen sink takes a clone of the sender because raw mode means no SIGINT arrives
        // and the frame thread has to deliver Ctrl-C itself through the channel; the original
        // stays with the ctrlc handler below, which remains the plain-mode path and the
        // out-of-band fallback. A single Receiver either way: cloning Senders does not split
        // the stream.
        let mut sink = match presenter {
            Presenter::Lines => Sink::Lines(Plain::new()),
            Presenter::Screen => {
                Sink::Screen(crate::record_screen::Screen::new(tx.clone(), paths.clone()))
            }
        };

        // After `preflight` on purpose: a run about to abort for a missing microphone grant
        // must not first ask for an optional one, and the essential prompts should arrive
        // before it. Before the watcher on purpose too: nothing is being watched, and nothing
        // can be recorded, while this prompt is up. And before the interrupt handler: with that
        // installed, a Ctrl-C at the prompt would be queued instead of ending the process.
        if let Some(problem) = meethook_record::request_calendar_access() {
            sink.note(Note::CalendarProblem(problem.to_string()));
        }

        // `ctrlc` runs its handler on a thread of its own rather than in signal context, so the
        // finalize path is free to allocate and do I/O. The handler itself only signals.
        let interrupt_tx = tx.clone();
        let pressed = Arc::clone(&interrupts);
        ctrlc::set_handler(move || {
            pressed.fetch_add(1, Ordering::Relaxed);
            let _ = interrupt_tx.send(Event::Interrupt);
        })
        .context("could not install the interrupt handler")?;

        let background = auto_transcribe
            .then(|| background_for(paths, &sink, Arc::clone(&held_back)))
            .transpose()
            .context("could not start the transcription thread")?;

        listen(
            paths,
            &recorder,
            &tx,
            rx,
            &mut Queueing {
                inner: &mut sink,
                background: background.as_ref(),
            },
        )?;

        // The screen-mode tail, wrapped in a function boundary so the frame structurally cannot
        // outlive the call: frame down, then the narration flushed to stdout, then any stashed
        // trouble. Plain mode owes nothing and falls straight through.
        if let Sink::Screen(screen) = sink {
            crate::record_screen::close(screen)?;
            let lines = held_back
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .take();
            for line in lines.into_iter().flatten() {
                Narration::stdout().say(&format!("{line}\n"));
            }
        }

        Ok(background)
    })?;

    // Outside the record lock, so that another recorder can start while this one waits.
    if let Some(background) = background {
        let before = interrupts.load(Ordering::Relaxed);
        let mut told = false;
        let started = Instant::now();
        background.finish(|| {
            // Said only if there is something to wait for.
            if !told && started.elapsed() > Duration::from_millis(500) {
                Narration::stdout()
                    .say("Waiting for transcription. Press Ctrl-C to quit without it.\n");
                told = true;
            }
            interrupts.load(Ordering::Relaxed) > before
        });
    }
    Ok(())
}

/// Passes notes on, and hands each finished session to the background transcriber.
#[cfg(target_os = "macos")]
struct Queueing<'a> {
    inner: &'a mut Sink,
    background: Option<&'a Background>,
}

#[cfg(target_os = "macos")]
impl Reporter for Queueing<'_> {
    fn note(&mut self, note: Note) {
        let finished = match &note {
            Note::Recorded { id, .. } => Some(id.clone()),
            _ => None,
        };
        // The finish summary first, then whatever transcribing it has to say.
        self.inner.note(note);
        if let (Some(id), Some(background)) = (finished, self.background) {
            background.add(id);
        }
    }
}

/// What the background transcriber said while the full screen was up, for stdout once it has
/// closed: the screen shows only the latest line, and a failure must not go with it. `None`
/// from then on, and throughout a plain run.
#[cfg(target_os = "macos")]
type HeldBack = Arc<Mutex<Option<Vec<String>>>>;

/// The background transcriber, speaking through whichever presenter `sink` is.
///
/// While the screen is up it shows the latest line on the bottom row, and each thing said is
/// also kept in `held_back`. Otherwise everything said is a line on stdout, and progress is a
/// line for each step rather than for each percent.
#[cfg(target_os = "macos")]
fn background_for(paths: &Paths, sink: &Sink, held_back: HeldBack) -> std::io::Result<Background> {
    let frame = match sink {
        Sink::Screen(screen) => Some(screen.transcription_sender()),
        Sink::Lines(_) => None,
    };
    // The child's own notes would be drawn over the frame.
    let quiet = frame.is_some();
    let mut last_step = String::new();
    Background::start(
        paths.clone(),
        move || {
            if quiet {
                Stdio::null()
            } else {
                Stdio::inherit()
            }
        },
        move |update| {
            let line = match &update {
                Update::Working { line, .. } => line,
                Update::Said(text) => text,
            };
            if let Some(frame) = &frame {
                let _ = frame.send(line.clone());
            }
            let mut held = held_back.lock().unwrap_or_else(PoisonError::into_inner);
            match update {
                // Progress is on the screen, or no longer worth saying.
                Update::Working { .. } if held.is_some() => {}
                Update::Working { step, .. } => {
                    if step != last_step {
                        Narration::stdout().say(&format!("{step}\n"));
                        last_step = step;
                    }
                }
                Update::Said(text) => {
                    // The next step is said again after it, even if it is the same.
                    last_step.clear();
                    match held.as_mut() {
                        Some(lines) => lines.push(text),
                        None => Narration::stdout().say(&format!("{text}\n")),
                    }
                }
            }
        },
    )
}

/// One run: watches the microphone and records every call until [`Event::Interrupt`] arrives on
/// `rx`.
///
/// Restartable: everything it starts ends with it, and it installs nothing process-wide. Each
/// run wants a channel of its own, so that an event meant for one cannot reach the next. `tx` is
/// the sending half of `rx`, which the microphone's edges arrive through too.
///
/// Call it inside [`with_record_lock`]; it does not take the lock itself, because the permission
/// checks behind a [`Recorder`] belong inside the lock as well.
///
/// The loop is deliberately forgiving of a failed session: a two-second false start that
/// produces a silent track prints an error and goes back to watching. Ending a day of
/// recording over one bad session would be a far worse failure than the session itself.
///
/// Everything past the setup lives in [`record_loop`], which is where the sequencing is and
/// where it can be tested without a microphone.
#[cfg(target_os = "macos")]
pub(crate) fn listen(
    paths: &Paths,
    recorder: &Recorder,
    tx: &mpsc::Sender<Event>,
    rx: mpsc::Receiver<Event>,
    sink: &mut dyn Reporter,
) -> Result<()> {
    let debug = std::env::var_os(ACTIVITY_DEBUG_ENV_VAR).is_some();

    let activity_tx = tx.clone();
    // Bound to the whole function: dropping the watcher removes its listeners, and a
    // recorder that has stopped watching is the failure this command exists to prevent.
    // The root lets the watcher resolve the user's app-exclusion list once at start; a
    // corrupt file fails here, before any listener is installed.
    let (watcher, already_active) = MicActivityWatcher::start(paths.root(), move |activity| {
        let _ = activity_tx.send(match activity {
            Activity::Started => Event::Started,
            Activity::Stopped => Event::Stopped,
            Activity::InputDeviceChanged => Event::InputDeviceChanged,
        });
    })?;

    sink.note(Note::Watching);
    if already_active {
        sink.note(Note::AlreadyActive);
    }

    let mut capture = SessionCapture {
        recorder,
        paths,
        debug,
        running: None,
        watcher: &watcher,
    };
    record_loop(
        &LiveEvents::new(rx),
        &mut capture,
        &|| watcher.recheck(),
        &jiff::Timestamp::now,
        already_active,
        Timing::LIVE,
        sink,
    );

    Ok(())
}

#[cfg(any(target_os = "macos", test))]
/// Sequences one session per detected call until the run is interrupted.
///
/// `recheck` recomputes the activity level from the world, delivering any edge it finds
/// onto `rx` before returning that level. It is called from three places, for three reasons:
/// while a session is live it is the safety net for a release edge that was lost outright,
/// inside [`begin`] it is the level a start retry is driven by, and after a session finalized
/// by an input-device change or a dead microphone it decides whether there is still a call to
/// open a new one for.
///
/// The same timeout that drives the first of those also asks the capture whether the
/// microphone track is still receiving audio. That question has no listener behind it, so this
/// poll is its detection mechanism rather than a safety net; see `Timing::recheck`.
///
/// `now` is the wall clock the overrun notice measures against `Meeting::end`; an argument so a
/// test can place a session inside or past its meeting without sleeping.
///
/// `already_active` skips the first idle wait, because a call that was already in progress
/// when this process started will not produce a start edge.
fn record_loop(
    rx: &dyn Events,
    capture: &mut dyn Capture,
    recheck: &dyn Fn() -> bool,
    now: &dyn Fn() -> jiff::Timestamp,
    already_active: bool,
    timing: Timing,
    sink: &mut dyn Reporter,
) {
    let mut already_active = already_active;
    loop {
        if !already_active {
            match rx.recv() {
                Ok(Event::Started) => {}
                // The call ended, so there is nothing left to resume.
                Ok(Event::Stopped) => {
                    sink.note(Note::Resumable(false));
                    continue;
                }
                // A swap between calls is nothing to do: the next session opens the input
                // device afresh, so it already records from the new one. It emphatically must
                // not fall through to the arm below, which would end the recorder outright
                // because somebody unplugged their headphones.
                Ok(Event::InputDeviceChanged) => continue,
                // No session is live to attach a pick to -- it cannot normally arrive here --
                // and dropping it is the answer that keeps the idle wait idle.
                Ok(Event::MeetingPicked(_)) => continue,
                Ok(Event::MeetingCleared) => continue,
                // No session is live to attach an edit to either; the same answer.
                Ok(Event::RosterEdited(_)) => continue,
                // Nothing is recording, so there is nothing here to end -- and above all a
                // stray press must not fall into the arm below, which would have quitting be
                // what a mispress costs.
                Ok(Event::StopSession) => continue,
                // A request to record the call that is up now. Asked of the world, not
                // assumed: a resume that arrives after the call ended opens no session.
                Ok(Event::ResumeRecording) => {
                    if !recheck() {
                        sink.note(Note::Resumable(false));
                        continue;
                    }
                }
                Ok(Event::Interrupt) | Err(_) => break,
            }
        }
        already_active = false;

        match begin(rx, capture, recheck, timing, sink) {
            Begin::Recording => {}
            Begin::Abandoned => {
                sink.note(Note::Watching);
                continue;
            }
            Begin::Interrupted => break,
        }

        // The calendar's answer for this session, asked once at start and held until finish:
        // the offers project into the frame, the full values stay here where a pick resolves.
        // Both locals die with the session, so a device-change or stall restart cannot
        // inherit a predecessor's list or pick.
        let offered = capture.candidates();
        let mut hand: Option<HandLabel> = None;
        // The frame's committed roster correction, if any: stashed beside the pick so both
        // die with the session block, and applied at the single finalize point below.
        let mut roster_edit: Option<RosterEdit> = None;
        // Sent even when both halves are empty: a restarted session starts clean rather than
        // inheriting what the frame was last shown.
        sink.note(Note::MeetingOffered {
            guess: offered.chosen.as_ref().map(MeetingLabel::from),
            offered: offered.meetings.iter().map(MeetingOffer::from).collect(),
        });
        // The roster note goes out only when an attachment exists: the pane opens on the
        // attached meeting's people, and with no guess there is nothing to open on. A pick
        // later settles a different meeting and re-sends the note for it, superseding this
        // copy wholesale in the frame.
        if let Some(chosen) = &offered.chosen {
            sink.note(Note::RosterAttached {
                event_id: chosen.event_id.clone(),
                attendees: chosen.attendees().to_vec(),
            });
        }

        // Who holds the microphone for this session, accumulated across the session rather than
        // read once: the app that joins late (or leaves early) is exactly the one a single sample
        // misses, and the finish below needs the whole set. Sampled at the start and then on every
        // re-check tick -- see [`Capture::observe_mic_apps`] for why a poll is the right cadence.
        // Dies with this block so a device-change or stall restart cannot inherit a predecessor's
        // roster, the same reason `hand` and `roster_edit` live here.
        let mut mic_apps = capture.observe_mic_apps();
        // The overrun last announced on the plain path, declared here so it dies with the
        // session: "the notice is gone for the next session" is then structure, not a reset.
        let mut announced: Option<Duration> = None;

        let outcome = loop {
            match rx.recv_timeout(timing.recheck) {
                Ok(Event::Stopped) => match await_end(rx, timing.grace) {
                    Outcome::CallEnded => break Recording::Ended,
                    Outcome::Interrupted => break Recording::Interrupted,
                    Outcome::Continue => {}
                },
                // A redundant start edge cannot happen while recording, but ignoring it is
                // the interpretation that keeps the session whole either way.
                Ok(Event::Started) => {}
                // The frame settled on one of the offers it was shown. Resolved against the
                // held list -- an unknown id changes nothing, since the frame can only offer
                // what it was given -- and stashed for the single finalize point; a later pick
                // replaces an earlier one, and the finish applies the last.
                Ok(Event::MeetingPicked(event_id)) => {
                    if let Some(meeting) = offered
                        .meetings
                        .iter()
                        .find(|m| m.event_id == event_id)
                        .cloned()
                    {
                        hand = Some(HandLabel::Pick(meeting.clone()));
                        // A new deadline: the overrun is measured afresh against it.
                        announced = None;
                        // Lifted out before the Confirmed stamp moves the meeting into the
                        // label: the supersedure below needs the same id.
                        let event_id = meeting.event_id.clone();
                        // A correction the frame already committed for this very meeting rides
                        // along instead of the pristine snapshot: the pane replaces its copy
                        // wholesale, so resending the calendar's people would visibly revert
                        // the edit -- and a further edit made against that reverted display
                        // would build on the wrong baseline and silently drop the first at
                        // finish.
                        let attendees = match &roster_edit {
                            Some(edit) if edit.event_id == event_id => edit.attendees.clone(),
                            _ => meeting.attendees().to_vec(),
                        };
                        // What crosses to the frame is what `label_by_hand` will write at
                        // finish -- the Confirmed stamp -- never the candidate's own fit,
                        // whose caveat would qualify a pick a human just made.
                        sink.note(Note::MeetingSettled {
                            label: MeetingLabel::from(&meeting.with_fit(MeetingFit::Confirmed)),
                        });
                        // Supersedure, not merge: the pane's copy is replaced wholesale,
                        // mirroring how the settlement supersedes the guess itself -- so what
                        // crosses here must already be the roster the frame should keep (the
                        // edit above, else the meeting's own people).
                        sink.note(Note::RosterAttached {
                            event_id,
                            attendees,
                        });
                    }
                }
                // The user removed the meeting. Stashed as its own outcome rather than as the
                // absence of a pick, because "nothing decided" lets the calendar attach a
                // guess at finish. The roster edit dies with the meeting it corrected, and a
                // later pick replaces this -- `hand` is simply overwritten. The calendar is
                // not consulted here or at finish.
                Ok(Event::MeetingCleared) => {
                    hand = Some(HandLabel::Clear);
                    announced = None;
                    roster_edit = None;
                    sink.note(Note::MeetingCleared);
                }
                // The frame committed a roster correction, addressed by the event id it was
                // shown. Validated against the held list -- an unknown id changes nothing,
                // since the frame can only edit what it was given -- and stashed for the
                // single finalize point; a later edit replaces an earlier one. Unlike a pick,
                // nothing settles back: an edit changes neither the fit nor the label, so the
                // frame's local copy stays authoritative and no note goes home.
                Ok(Event::RosterEdited(edit)) => {
                    if offered.meetings.iter().any(|m| m.event_id == edit.event_id) {
                        roster_edit = Some(edit);
                    }
                }
                // The engine is bound to the device that was default when it started, so it
                // is now delivering nothing. Everything worth keeping is already on disk;
                // finalize it and open a new session on the new device.
                Ok(Event::InputDeviceChanged) => break Recording::DeviceChanged,
                Ok(Event::Interrupt) => break Recording::Interrupted,
                // The hand stop, and the whole mechanism of it: an immediate break to the one
                // finalize point, never the grace wait. Someone looking at the frame has
                // decided this call is over, which outranks whatever the microphone could still
                // be reporting -- the runaway case is precisely a process that keeps reporting.
                Ok(Event::StopSession) => break Recording::StoppedByUser,
                // A session is live: there is nothing to resume.
                Ok(Event::ResumeRecording) => {}
                // The safety net, and the only reason this wait has a timeout at all. A
                // release edge can be lost outright -- the recomputation behind a
                // notification reads a world that can move under it -- and once the machine
                // settles no further notification is coming, so the session would run until
                // the user killed it. Recomputing here costs a few extra seconds of tail
                // instead.
                //
                // The result is dropped because it is the *edge*, not the level, that ends a
                // session: the watcher sends the `Stopped` itself, and the next pass through
                // this loop handles it exactly as it would a timely one.
                //
                // The mic's liveness is asked here too, and this is the only place it is
                // asked. Each place it is *not* asked has its own reason: `begin`'s retry has
                // no session and no engine, `await_end`'s session is already ending so a dead
                // engine changes nothing (the same argument its `InputDeviceChanged` arm
                // already makes), and the idle wait has no session at all. Naming the
                // consequence too: because the check rides on the timeout, an event arriving
                // every couple of seconds would starve it. Events while recording are rare by
                // construction, so that is a hazard to record rather than to engineer around.
                Err(RecvTimeoutError::Timeout) => {
                    // Cheapest question first, and one atomic load at that. A dead engine also
                    // makes the activity level moot until after the finalize, which recomputes
                    // it anyway.
                    if capture.mic_stalled(sink) {
                        break Recording::MicStalled;
                    }
                    // The walk behind this is the session's only other view of the world between
                    // start and finish, and it rides the same tick as the stall check so it costs
                    // no timer of its own. Placed after the stall break because a dead engine ends
                    // the session on this pass, and a holder sampled then would be attributed to a
                    // session that is already over.
                    mic_apps.merge(&capture.observe_mic_apps());
                    // Visibility, never a stop: a hand pick moves the meeting the session is
                    // measured against, and a session with none attached has nothing to
                    // overrun. Announced at the crossing and then once per step, and the
                    // holders are asked only when a notice is actually emitted.
                    let target = match &hand {
                        Some(HandLabel::Pick(m)) => Some(m),
                        Some(HandLabel::Clear) => None,
                        None => offered.chosen.as_ref(),
                    };
                    if let Some(m) = target
                        && let Some(over) =
                            meethook_session::overrun_past(m.end, now(), OVERRUN_GRACE)
                        && announced.is_none_or(|last| over.saturating_sub(last) >= OVERRUN_STEP)
                    {
                        announced = Some(over);
                        sink.note(Note::Overrun {
                            title: m.title.clone(),
                            end: m.end,
                            over,
                            holders: capture.mic_holders(),
                        });
                    }
                    let _ = recheck();
                }
                // Every sender is gone, so no edge can arrive again.
                Err(RecvTimeoutError::Disconnected) => break Recording::Interrupted,
            }
        };

        // Said before the finish line rather than after it, so the two session reports the
        // user is about to see read as a consequence of the swap rather than as a fault.
        match outcome {
            Recording::DeviceChanged => sink.note(Note::DeviceChanged),
            Recording::MicStalled => sink.note(Note::MicStalled),
            Recording::Ended | Recording::Interrupted | Recording::StoppedByUser => {
                sink.note(Note::Stopping)
            }
        }

        if let Err(e) = capture.finish(
            sink,
            hand.take(),
            roster_edit.take(),
            std::mem::take(&mut mic_apps),
        ) {
            sink.note(Note::FinishFailed(format!(
                "This session did not produce a usable recording: {e}"
            )));
        }

        match outcome {
            Recording::Interrupted => break,
            // A hand stop lands where a call that ended on its own lands: back to watching.
            // Not the device-change arm's `recheck()`-and-reopen -- the counted process is
            // usually still holding the microphone in the case this key exists for, so opening
            // a session again at once would make the key look like it did nothing.
            Recording::Ended => sink.note(Note::Watching),
            // Same landing, plus a report that a call may still be up: the frames use it to
            // offer Resume Recording. The loop itself never consumes it.
            Recording::StoppedByUser => {
                sink.note(Note::Watching);
                sink.note(Note::Resumable(true));
            }
            // The level, recomputed from the world, is what keeps a swap that coincides with
            // the call ending from opening a session for a call that is already over. When it
            // is still up, `already_active` is exactly the "record without waiting for a start
            // edge that has already happened" case the top of this loop already handles, so
            // the restart inherits `begin`'s bounded retry and its Ctrl-C responsiveness with
            // no second start path. A false answer has already sent `Stopped`, which the idle
            // wait above consumes harmlessly.
            //
            // A stall takes the same arm because the answer is the same: the audio so far is
            // on disk, and whether to open another session is a question about the call, not
            // about what killed the engine. Two variants sharing one arm rather than a single
            // `Restart(Reason)` carrying the message, so that exhaustiveness still forces a
            // deliberate answer for each and the shape TASK-011 landed stays put.
            Recording::DeviceChanged | Recording::MicStalled => {
                if recheck() {
                    already_active = true;
                    continue;
                }
                sink.note(Note::NoNewSession);
                sink.note(Note::Watching);
            }
        }
    }
}

/// How the inner recording loop ended.
///
#[cfg(any(target_os = "macos", test))]
/// An enum rather than the `interrupted` boolean it replaced, so that the one finalize point
/// after the loop stays the only one: five ways out of a recording, three answers to "what
/// happens after `finish`", and a single place where the audio is written.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Recording {
    /// The microphone went idle for the whole grace period: finalize and go back to watching.
    Ended,
    /// Ctrl-C, or every sender gone: finalize and exit.
    Interrupted,
    /// The frame's key ended this session while the run keeps watching: finalize and go back to
    /// watching, like `Ended` -- but decided by a person at the frame rather than by the
    /// microphone having looked idle long enough.
    StoppedByUser,
    /// The default input device moved out from under the engine: finalize, and open a new
    /// session on the new device if the call is still up.
    DeviceChanged,
    /// The microphone track stopped receiving audio with no device change behind it -- the
    /// device reconfigured, something took it exclusively, or the machine slept. Same
    /// reaction as `DeviceChanged`, different sentence.
    MicStalled,
}

#[cfg(any(target_os = "macos", test))]
/// How the attempt to open a session for the call that just started resolved.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Begin {
    /// A session is live and must be finalized.
    Recording,
    /// No session was opened: go back to watching.
    Abandoned,
    /// Ctrl-C arrived before a session existed: exit.
    Interrupted,
}

#[cfg(any(target_os = "macos", test))]
/// Opens a session, retrying for as long as the call is still up.
///
/// The retry is driven by the *level*, not by edges, and that is the whole point. Capture
/// can fail transiently -- a ScreenCaptureKit timeout, an input device caught mid-swap --
/// and returning to the idle wait after one failure would cost the entire meeting: the
/// microphone is still in use, so no further start edge can arrive until this call ends and
/// a different one begins. One timeout two seconds into a 45-minute meeting would leave
/// meethook watching an active microphone in silence for the rest of it.
///
/// Bounded, because a permanent failure should cost this call rather than the day, and the
/// loop stays responsive to Ctrl-C and to the call ending throughout.
fn begin(
    rx: &dyn Events,
    capture: &mut dyn Capture,
    recheck: &dyn Fn() -> bool,
    timing: Timing,
    sink: &mut dyn Reporter,
) -> Begin {
    for attempt in 1..=timing.attempts {
        match capture.start(sink) {
            Ok(()) => return Begin::Recording,
            // Only the first failure is printed in full, and only the give-up line follows
            // it: five copies of one message is noise to read past rather than information.
            Err(e) if attempt == 1 => sink.note(Note::BeginFailed(format!(
                "Could not start recording: {e:#}"
            ))),
            Err(_) => {}
        }

        // Waiting on the channel rather than sleeping: the two things that should abandon
        // the retry both arrive here, and a sleep would delay both by up to the retry
        // interval.
        match rx.recv_timeout(timing.retry) {
            // The call ended while we were failing; there is nothing left to record.
            Ok(Event::Stopped) => return Begin::Abandoned,
            Ok(Event::Interrupt) => return Begin::Interrupted,
            // Cannot normally arrive, since the level was already true. Retrying at once is
            // the reading that loses the least if it does.
            Ok(Event::Started) => {}
            // A device caught mid-swap is one of the transient failures this retry exists for,
            // and the next attempt opens the input device afresh -- so the useful answer is to
            // retry immediately rather than wait out the interval against the old device.
            Ok(Event::InputDeviceChanged) => {}
            // No session exists yet to attach a pick to -- it cannot normally arrive here --
            // so the answer is the same as a redundant start edge: keep retrying.
            Ok(Event::MeetingPicked(_)) => {}
            Ok(Event::MeetingCleared) => {}
            // No session exists yet to attach an edit to either; the same answer.
            Ok(Event::RosterEdited(_)) => {}
            // And no session exists yet to end, so the same answer again: keep retrying.
            // Abandoning here would throw away a call the user may still want recorded, on the
            // strength of a keypress made a moment before the session the user meant came up.
            Ok(Event::StopSession) => {}
            // A session is already on its way up; nothing to resume.
            Ok(Event::ResumeRecording) => {}
            Err(RecvTimeoutError::Timeout) => {
                // The stop edge can be missed outright, so the level is recomputed from the
                // world here rather than inferred from the absence of a message. It has to
                // be a recomputation and not a cached value: a lost edge is precisely the
                // case where the cached level is the wrong one, and retrying against it
                // would burn every remaining attempt on a call that is already over.
                if !recheck() {
                    return Begin::Abandoned;
                }
            }
            // Every sender is gone, so no edge can arrive again. Nothing is recording, so
            // unlike the grace period there is nothing here worth finalizing.
            Err(RecvTimeoutError::Disconnected) => return Begin::Interrupted,
        }
    }

    sink.note(Note::GivingUp(timing.attempts));
    Begin::Abandoned
}

#[cfg(any(target_os = "macos", test))]
/// What the grace period after a stop edge resolved to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Outcome {
    /// The microphone stayed idle for the whole grace period: finalize.
    CallEnded,
    /// Activity resumed inside the grace period: this was a blip, keep the session.
    Continue,
    /// Ctrl-C arrived during the grace period: finalize now and exit.
    Interrupted,
}

#[cfg(any(target_os = "macos", test))]
/// Waits out the grace period following a stop edge.
///
/// A receive timeout rather than a cancellable timer: the thing that would cancel a timer
/// is a message on this very channel, so waiting on the channel *is* the timer, with no
/// second thread and no cancellation bookkeeping to get wrong.
///
/// The remaining time is recomputed each pass so that events which do not resolve the wait
/// cannot extend it indefinitely.
fn await_end(rx: &dyn Events, grace: Duration) -> Outcome {
    let deadline = rx.now() + grace;
    loop {
        match rx.recv_timeout(deadline.saturating_sub(rx.now())) {
            Ok(Event::Started) => return Outcome::Continue,
            Ok(Event::Interrupt) => return Outcome::Interrupted,
            // Edges alternate, so a second stop should not be possible; wait out the
            // remainder rather than treating an unexpected message as the answer.
            Ok(Event::Stopped) => {}
            // Wait out the remainder too. This session is already ending and its engine is
            // already dead, so there is nothing left for a new device to capture into it --
            // returning `Continue` would rescue a session that has no audio coming.
            Ok(Event::InputDeviceChanged) => {}
            // The session is already ending; the grace period is seconds, and a pick lost here
            // is a recorded edge rather than a hole -- the post-hoc `meeting` command remains
            // the fallback. Waiting out the remainder keeps the grace honest.
            Ok(Event::MeetingPicked(_)) => {}
            Ok(Event::MeetingCleared) => {}
            // An edit lost here is dropped with the same reasoning: the session finalizes
            // within seconds and the pane closes with it, so no further edit could arrive
            // anyway -- waiting out the remainder keeps the grace honest.
            Ok(Event::RosterEdited(_)) => {}
            // Already ending, and seconds from the finalize either way. Shortening the wait
            // here would make the grace period a second owner of the session lifecycle for a
            // saving nobody can notice; waiting it out keeps one answer for "when is this
            // session over". The hand stop that matters -- the one taken while the session is
            // live -- never gets here.
            Ok(Event::StopSession) => {}
            // The session is still live (just ending): nothing to resume.
            Ok(Event::ResumeRecording) => {}
            Err(RecvTimeoutError::Timeout) => return Outcome::CallEnded,
            // Every sender is gone, so nothing can resume this session. Finalizing is the
            // only outcome that does not lose the audio already captured.
            Err(RecvTimeoutError::Disconnected) => return Outcome::CallEnded,
        }
    }
}

/// The finish summary's meeting line, off the label: the prefix plus [`MeetingLabel::clause`]'s
/// wording, the same composer the enroll queue announcement derives its line from, so `record`
/// and `enroll` cannot print two shapes of the same meeting.
///
/// The title only, and only the title. It is the sole user-visible evidence that the calendar
/// lookup worked, and it is the one field of a meeting that is safe to put on a terminal:
/// attendee names and addresses are written to `session.json` for speaker identification and
/// are deliberately never printed, and neither is the invite body. A match the session's start
/// does not actually support is qualified rather than stated flat, so a session that merely
/// *sat inside* a booked hour does not read as that meeting; the wording is `MeetingFit`'s own
/// -- this crate owns the stream, the library owns the sentence -- and it names only the
/// timing, so the rule above survives it.
///
/// A function rather than the `println!` it replaced so that the whole rule is decidable in
/// `cargo test` with no terminal, which is the split this module's own documentation describes.
#[cfg(any(target_os = "macos", test))]
pub(crate) fn meeting_clause_line(label: &MeetingLabel) -> String {
    format!("  meeting   {}", label.clause())
}

/// What a meeting a person removed reads as, in the frame and on the finish line alike.
#[cfg(any(target_os = "macos", test))]
pub(crate) const MEETING_CLEARED_CLAUSE: &str = "none (cleared by hand)";

/// The finish line's clause for a session whose meeting was removed by hand.
#[cfg(any(target_os = "macos", test))]
pub(crate) fn meeting_cleared_line() -> String {
    format!("  meeting   {MEETING_CLEARED_CLAUSE}")
}

/// The record loop's sequencing, exercised without a microphone.
///
/// This is where "a blip does not split a session", "a mute does not end one", "two calls
/// produce two sessions" and "Ctrl-C finalizes before it exits" are decidable in an
/// automated test. What is *not* decidable here is whether the trigger fires at all against
/// real hardware -- these tests feed the loop the edges a working watcher would produce, and
/// prove only what it does with them.
#[cfg(any(target_os = "macos", test))]
/// Why a second `record` was refused, in the shape of every other startup refusal here.
///
/// Modelled on `MissingPermissions`'s wording (`meethook_record::preflight`): say what cannot
/// start, then the facts that identify the thing standing in the way, then what to do about it.
/// Returned as an error rather than printed here because the CLI's exit status comes from
/// `main`'s `Result`, and a refusal that exited 0 would be indistinguishable from a recording
/// that went fine to anything scripting this.
///
/// The last paragraph is the one that earns its length. Deleting `record.lock` *looks* like the
/// fix -- it is a file with a name that says what it is for, sitting where other meethook state
/// sits -- and deleting it does nothing whatever except strand the next `record` into thinking
/// it is first in line while the original keeps recording. So the message says that out loud
/// rather than leaving the user to discover it.
fn refusal(paths: &Paths, holder: &Holder) -> String {
    let mut message = String::new();
    message
        .push_str("meethook record cannot start: another recording holds this data directory.\n\n");
    // Every detail the holder chose to publish gets its own line, and a gap means the line is
    // absent rather than guessed at: a refusal that invented a pid would send the user to kill
    // the wrong process.
    match holder.pid {
        Some(pid) => message.push_str(&format!(
            "  {} is held by pid {pid}\n",
            paths.record_lock().display()
        )),
        None => message.push_str(&format!(
            "  {} is held by a live process whose pid is unknown\n",
            paths.record_lock().display()
        )),
    }
    if let Some(started) = &holder.started {
        // To the second, and without the zone-name annotation jiff's default rendering appends:
        // whoever reads this is deciding whether that is the run they forgot to quit, and six
        // digits of microseconds plus `[America/Chicago]` is noise in that decision.
        message.push_str(&format!(
            "  started {}\n",
            started.strftime("%Y-%m-%d %H:%M:%S %:z")
        ));
    }
    if let Some(argv) = &holder.argv {
        message.push_str(&format!("  started as: {argv}\n"));
    }
    message.push_str("\nQuitting that process releases the lock. Deleting record.lock does not:");
    message.push_str("\nthe lock is held by the operating system, not by the file.");
    message
}

#[cfg(test)]
mod tests {
    use std::cell::{Cell, RefCell};
    use std::collections::VecDeque;
    use std::io::{self, Write};
    use std::rc::Rc;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::mpsc::{RecvError, RecvTimeoutError};
    use std::sync::{Arc, Mutex};
    use std::thread;
    use std::time::{Duration, Instant};

    use crate::commands::Tty;
    use meethook_session::{
        AppIdentities, Holder, LockState, Meeting, MeetingFit, Paths, RecordLock, RosterEdit,
        SessionId,
    };

    use super::{
        Capture, DEVICE_CHANGED, Event, Events, HandLabel, LockTaken, MIC_STALLED, Narration, Note,
        Offered, Outcome, Plain, Presenter, Reporter, Timing, WATCHING, await_end,
        meeting_clause_line, mic_line, presenter, record_loop, recorded_lines, refusal,
        session_dir_line, session_id_line, speaker_line, with_record_lock,
    };

    /// A reporter that records nothing.
    ///
    /// The sequencing tests below assert on the capture's call log, and a note they did not
    /// expect would surface in the composer tests instead: wording is pinned there, ordering
    /// here, and neither suite needs the other's eyes.
    #[derive(Default)]
    struct Silent;

    impl super::Reporter for Silent {
        fn note(&mut self, _note: Note) {}
    }

    /// Drives [`record_loop`] with a silent reporter at the test timing, so the call sites
    /// read like the loop itself rather than like a plumbing exercise.
    fn run(
        rx: &Script,
        capture: &mut FakeCapture,
        recheck: &dyn Fn() -> bool,
        already_active: bool,
    ) {
        let mut silent = Silent;
        record_loop(
            rx,
            capture,
            recheck,
            &|| test_now(),
            already_active,
            LOOP_TIMING,
            &mut silent,
        );
    }

    /// A reporter that records the notes it is handed, in order.
    ///
    /// The pick tests below assert on what the loop *says* as well as what it does: the
    /// offer note and the settlement note are the frame's whole view of the calendar, so
    /// their order and content are part of the contract the call log alone cannot see.
    #[derive(Default)]
    struct Noted {
        notes: Vec<Note>,
    }

    impl super::Reporter for Noted {
        fn note(&mut self, note: Note) {
            self.notes.push(note);
        }
    }

    /// Drives [`record_loop`] with a note-recording reporter at the test timing, handing back
    /// what the loop said in the order it said it.
    fn run_noted(
        rx: &Script,
        capture: &mut FakeCapture,
        recheck: &dyn Fn() -> bool,
        already_active: bool,
    ) -> Vec<Note> {
        let mut noted = Noted::default();
        record_loop(
            rx,
            capture,
            recheck,
            &|| test_now(),
            already_active,
            LOOP_TIMING,
            &mut noted,
        );
        noted.notes
    }

    /// The wall clock the loop tests run on: inside `meeting_of`'s window (10:00 to 11:00), so
    /// no test is told its session overran unless it asks.
    fn test_now() -> jiff::Timestamp {
        "2026-08-15T10:30:00Z".parse().unwrap()
    }

    /// A candidate meeting, the way the record crate's lookup would hand one over: the fit
    /// left at the candidate's own, since only a person choosing it makes it Confirmed.
    fn meeting_of(event_id: &str, title: &str) -> Meeting {
        Meeting::new(
            event_id.to_owned(),
            title.to_owned(),
            "Work".to_owned(),
            "2026-08-15T10:00:00Z".parse().unwrap(),
            "2026-08-15T11:00:00Z".parse().unwrap(),
        )
    }

    /// Virtual time, so the value only has to be distinguishable from its fractions.
    const GRACE: Duration = Duration::from_millis(300);

    /// The finish line says the title plainly for a match the start supports, and qualifies
    /// one it does not -- driven over every fit so a variant added later cannot slip through
    /// unqualified.
    ///
    /// It also re-asserts the standing rule on this line, against a meeting carrying every
    /// field that must never reach a terminal: no attendee, no organizer, no location and no
    /// invite body, however the fit came out.
    #[test]
    fn the_finish_line_qualifies_a_meeting_the_session_start_does_not_support() {
        use meethook_session::{Attendee, AttendeeStatus, Meeting, MeetingFit};

        for fit in MeetingFit::ALL {
            let meeting = Meeting::new(
                "EVENT-ABC".to_owned(),
                "Incident review".to_owned(),
                "Work".to_owned(),
                "2026-08-15T10:00:00Z".parse().unwrap(),
                "2026-08-15T11:00:00Z".parse().unwrap(),
            )
            .with_people(
                Some(Attendee {
                    name: Some("Alan Turing".to_owned()),
                    email: Some("alan@example.com".to_owned()),
                    status: AttendeeStatus::Accepted,
                    is_you: false,
                }),
                vec![Attendee {
                    name: Some("Grace Hopper".to_owned()),
                    email: Some("grace@example.com".to_owned()),
                    status: AttendeeStatus::Accepted,
                    is_you: true,
                }],
            )
            .with_invite(
                None,
                Some("Babbage Room".to_owned()),
                Some("Dial-in 555-0100, passcode 481516".to_owned()),
            )
            .with_fit(fit);

            let line = meeting_clause_line(&super::MeetingLabel::from(&meeting));
            assert!(line.contains("Incident review"), "{fit:?}: {line}");

            if fit.is_strong() {
                assert_eq!(line, "  meeting   Incident review", "{fit:?}");
            } else {
                let caveat = fit.caveat().expect("a weak fit has a caveat");
                assert!(line.contains(caveat), "{fit:?}: {line}");
                assert!(
                    line.contains("uncertain") || line.contains("unverified"),
                    "{line}"
                );
            }

            for secret in [
                "Grace",
                "Hopper",
                "grace@example.com",
                "Alan",
                "Turing",
                "@",
                "Babbage",
                "Dial-in",
                "481516",
            ] {
                assert!(
                    !line.contains(secret),
                    "the finish line leaks {secret:?}: {line}"
                );
            }
        }
    }

    #[test]
    fn silence_for_the_whole_grace_period_ends_the_call() {
        let (_tx, rx) = script(vec![]);
        assert_eq!(await_end(&rx, GRACE), Outcome::CallEnded);
        assert_eq!(rx.elapsed(), GRACE, "returned before the grace elapsed");
    }

    /// A mute toggle, or any other blip: the microphone comes back before the grace
    /// expires, and the session must survive it whole.
    #[test]
    fn activity_inside_the_grace_period_keeps_the_session() {
        let (_tx, rx) = script(vec![(GRACE / 6, Event::Started)]);

        assert_eq!(await_end(&rx, GRACE), Outcome::Continue);
        // The early return is the point: waiting out the full grace and *then* continuing
        // would look identical from the outcome alone.
        assert_eq!(rx.elapsed(), GRACE / 6, "waited out the whole grace period");
    }

    #[test]
    fn an_interrupt_inside_the_grace_period_wins() {
        let (_tx, rx) = script(vec![(GRACE / 6, Event::Interrupt)]);
        assert_eq!(await_end(&rx, GRACE), Outcome::Interrupted);
    }

    #[test]
    fn activity_after_the_grace_period_does_not_rescue_the_session() {
        let (_tx, rx) = script(vec![(GRACE * 2, Event::Started)]);
        assert_eq!(await_end(&rx, GRACE), Outcome::CallEnded);
    }

    /// A device swap during the grace period must not rescue a session that is ending. The
    /// engine is dead either way, so "continue" would keep a session open with no audio
    /// arriving -- the same silent truncation the device change is reported to prevent.
    #[test]
    fn a_device_change_during_the_grace_period_does_not_rescue_the_session() {
        let (_tx, rx) = script(vec![(GRACE / 6, Event::InputDeviceChanged)]);

        assert_eq!(await_end(&rx, GRACE), Outcome::CallEnded);
        assert_eq!(rx.elapsed(), GRACE, "the device change cut the wait short");
    }

    #[test]
    fn a_stray_stop_does_not_shorten_or_resolve_the_wait() {
        let (_tx, rx) = script(vec![(GRACE / 6, Event::Stopped)]);

        assert_eq!(await_end(&rx, GRACE), Outcome::CallEnded);
        assert_eq!(rx.elapsed(), GRACE, "the stray stop cut the wait short");
    }

    /// Nor does a hand stop. Once the session is in the grace wait it is ending either way,
    /// and letting the frame's key resolve the wait early would make the grace period a second
    /// owner of "when is this session over" for a saving nobody can see.
    #[test]
    fn a_hand_stop_inside_the_grace_period_waits_it_out() {
        let (_tx, rx) = script(vec![(GRACE / 6, Event::StopSession)]);

        assert_eq!(await_end(&rx, GRACE), Outcome::CallEnded);
        assert_eq!(rx.elapsed(), GRACE, "the hand stop cut the wait short");
    }

    /// Losing every sender cannot leave a live recording waiting forever.
    #[test]
    fn a_disconnected_channel_ends_the_call() {
        let (tx, rx) = script(vec![]);
        drop(tx);
        assert_eq!(await_end(&rx, GRACE), Outcome::CallEnded);
    }

    /// Timing for the whole-loop tests below.
    ///
    /// `SETTLE` is what separates one call from the next: longer than `grace`, so a gap the
    /// loop is meant to read as "the call ended" is unambiguous. `BLIP` is the opposite --
    /// shorter than it, so it must land inside the grace window. All of this is virtual time,
    /// so the margins only have to be ordered, not wide enough to survive a busy machine.
    ///
    /// `recheck` is well inside `SETTLE`, so every test below also exercises a safety-net
    /// re-check that has to stay inert.
    const LOOP_TIMING: Timing = Timing {
        grace: Duration::from_millis(120),
        retry: Duration::from_millis(30),
        attempts: 3,
        recheck: Duration::from_millis(40),
    };
    const SETTLE: Duration = Duration::from_millis(400);
    const BLIP: Duration = Duration::from_millis(20);

    /// A [`Capture`] that records the order it was called in.
    ///
    /// `start` is logged whether or not it succeeds, so the retry tests can count attempts
    /// as well as sessions.
    #[derive(Default)]
    struct FakeCapture {
        calls: Vec<&'static str>,
        /// How many of the next starts should fail.
        failing_starts: u32,
        /// How many of the next sessions should report a dead microphone on their first
        /// re-check. Decremented as it is consumed, mirroring `failing_starts`.
        stalling_sessions: u32,
        /// How many times `mic_stalled` was asked, and what that stood at when the first
        /// session opened.
        ///
        /// The second is snapshotted rather than read at the end because asking a capture with
        /// no session is the bug shape worth catching.
        mic_stalled_calls: usize,
        mic_stalled_before_the_first_session: Option<usize>,
        /// How many times the loop has re-checked, shared with the re-check closure.
        rechecks: Arc<AtomicUsize>,
        /// That counter as it stood when the first session opened.
        ///
        /// Snapshotted here rather than read at the end because it is the *idle* stretch
        /// before a session exists that is meant to recompute nothing.
        rechecks_before_the_first_session: Option<usize>,
        /// When the first session was finalized.
        ///
        /// `record_loop` returns only once it is interrupted, so its own elapsed time says
        /// nothing about *when* a session ended; this is what distinguishes a session the
        /// loop ended on its own from one an interrupt cleaned up afterwards.
        finished_at: Option<Duration>,
        /// The virtual clock the script runs on, shared in with [`Script::clock`] by a test
        /// that asserts on `finished_at`; unshared, it never advances.
        clock: Clock,
        /// The calendar's answer `candidates` hands back, scripted like the rest. Not logged
        /// into `calls`: the sequencing tests' exact call logs predate the seam, and asking
        /// for candidates is not a sequencing decision.
        candidates: Option<Offered>,
        /// How many times the loop asked the calendar. A removal must not add to it: the
        /// only question per session is the one asked at its start.
        candidate_calls: usize,
        /// What each `finish` was handed as the in-memory pick -- the event ids, in order --
        /// so a test can assert a pick reached the single finalize point without holding a
        /// full `Meeting` of its own.
        hands: Vec<Option<String>>,
        /// What each `finish` was handed as the roster edit -- the full values, in order --
        /// so a test can assert both the addressing id and the edited rows reached the
        /// single finalize point.
        roster_edits: Vec<Option<RosterEdit>>,
        /// What each `finish` was handed as the observed microphone apps -- the full sets, in
        /// order -- so a test can assert the accumulation reached the single finalize point.
        mic_apps: Vec<AppIdentities>,
        /// The scripted answers `observe_mic_apps` hands back, consumed one per call and then
        /// repeating the last. A queue rather than one fixed answer because the interesting case
        /// is an app that appears *mid-session*: a constant answer cannot tell accumulation from
        /// a single read.
        observed: std::collections::VecDeque<AppIdentities>,
        /// How many times the loop asked who holds the microphone.
        ///
        /// Counted because "it is sampled on the tick the loop already makes" is the whole cost
        /// argument for this design, and a device walk on some other cadence would be the way it
        /// quietly regresses.
        observations: usize,
        /// What `mic_holders` answers with.
        holders: Vec<super::MicHolderText>,
        /// Calendar answers for sessions after the first, consumed one per `candidates` call
        /// once `candidates` itself has answered the first.
        later_candidates: VecDeque<Offered>,
    }

    impl Capture for FakeCapture {
        fn observe_mic_apps(&mut self) -> AppIdentities {
            self.observations += 1;
            if self.observed.len() > 1 {
                self.observed.pop_front().expect("checked non-empty")
            } else {
                self.observed.front().cloned().unwrap_or_default()
            }
        }

        fn start(&mut self, _sink: &mut dyn super::Reporter) -> super::Result<()> {
            self.calls.push("start");
            if self.rechecks_before_the_first_session.is_none() {
                self.rechecks_before_the_first_session = Some(self.rechecks.load(Ordering::SeqCst));
                self.mic_stalled_before_the_first_session = Some(self.mic_stalled_calls);
            }
            if self.failing_starts > 0 {
                self.failing_starts -= 1;
                anyhow::bail!("deliberate start failure");
            }
            Ok(())
        }

        fn finish(
            &mut self,
            _sink: &mut dyn super::Reporter,
            hand: Option<HandLabel>,
            roster_edit: Option<RosterEdit>,
            mic_apps: AppIdentities,
        ) -> super::Result<()> {
            self.calls.push("finish");
            self.finished_at.get_or_insert(self.clock.get());
            // A removal reads as the sentinel `CLEARED`, which no calendar event id is.
            self.hands.push(hand.map(|h| match h {
                HandLabel::Pick(m) => m.event_id,
                HandLabel::Clear => "CLEARED".to_owned(),
            }));
            self.roster_edits.push(roster_edit);
            self.mic_apps.push(mic_apps);
            Ok(())
        }

        fn candidates(&mut self) -> Offered {
            self.candidate_calls += 1;
            if self.candidate_calls > 1
                && let Some(next) = self.later_candidates.pop_front()
            {
                return next;
            }
            self.candidates.clone().unwrap_or_default()
        }

        fn mic_holders(&mut self) -> Vec<super::MicHolderText> {
            self.holders.clone()
        }

        fn mic_stalled(&mut self, _sink: &mut dyn super::Reporter) -> bool {
            self.mic_stalled_calls += 1;
            if self.stalling_sessions > 0 {
                self.stalling_sessions -= 1;
                return true;
            }
            false
        }
    }

    /// The virtual clock a [`Script`] runs on. Shared with a [`FakeCapture`] when a test needs
    /// to know *when* the loop did something.
    type Clock = Rc<Cell<Duration>>;

    /// What a [`Script`] and its [`Sender`]s share.
    struct Shared {
        clock: Clock,
        /// Events not yet received, as (absolute time due, event), in time order.
        queue: RefCell<VecDeque<(Duration, Event)>>,
        /// Live [`Sender`]s, so that "every sender is gone" can be told from "nothing is due".
        senders: Cell<usize>,
    }

    /// Plays a script of events at the record loop on a virtual clock.
    ///
    /// A script rather than pre-queued messages, because the loop's decisions are made of
    /// *gaps*: a stop followed immediately by a queued start is a blip, and the same pair
    /// separated by the grace period is two calls. Sending them all up front would collapse
    /// every one of those distinctions.
    ///
    /// The clock moves only when the loop waits: a receive with a timeout jumps straight to
    /// whichever comes first, the next event or the end of the timeout. So the loop's waits
    /// are exact and instantaneous, and nothing here can be reordered by a busy machine. The
    /// loop's own work takes no virtual time, which is what a test of its sequencing wants.
    struct Script {
        shared: Rc<Shared>,
    }

    /// A handle that can add events to a [`Script`], and whose lifetime is what keeps the
    /// channel connected.
    struct Sender {
        shared: Rc<Shared>,
    }

    /// Virtual time after which a script is taken to have run away: a loop still waiting then
    /// is waiting for an interrupt the script never sends.
    const RUNAWAY: Duration = Duration::from_secs(3600);

    impl Script {
        /// Virtual time since the script began.
        fn elapsed(&self) -> Duration {
            self.shared.clock.get()
        }

        fn clock(&self) -> Clock {
            Rc::clone(&self.shared.clock)
        }

        /// Pops the next event if it is due by `deadline` (or at all, with no deadline),
        /// moving the clock up to its due time.
        fn take(&self, deadline: Option<Duration>) -> Option<Event> {
            let mut queue = self.shared.queue.borrow_mut();
            match queue.front() {
                Some((due, _)) if deadline.is_none_or(|d| *due <= d) => {
                    let (due, event) = queue.pop_front().expect("checked non-empty");
                    let now = self.shared.clock.get();
                    self.shared.clock.set(now.max(due));
                    Some(event)
                }
                _ => None,
            }
        }
    }

    impl Events for Script {
        fn recv(&self) -> Result<Event, RecvError> {
            if let Some(event) = self.take(None) {
                return Ok(event);
            }
            assert!(
                self.shared.senders.get() == 0,
                "the loop blocked in `recv` with nothing left in the script, which would wait \
                 forever on a live channel"
            );
            Err(RecvError)
        }

        fn recv_timeout(&self, timeout: Duration) -> Result<Event, RecvTimeoutError> {
            let now = self.shared.clock.get();
            assert!(
                now < RUNAWAY,
                "the loop was still waiting {now:?} into the script; it never sent an interrupt"
            );
            if let Some(event) = self.take(Some(now + timeout)) {
                return Ok(event);
            }
            if self.shared.queue.borrow().is_empty() && self.shared.senders.get() == 0 {
                return Err(RecvTimeoutError::Disconnected);
            }
            self.shared.clock.set(now + timeout);
            Err(RecvTimeoutError::Timeout)
        }

        fn now(&self) -> Duration {
            self.shared.clock.get()
        }
    }

    impl Sender {
        /// Delivers `event` at the current virtual time, after anything already due.
        fn send(&self, event: Event) -> Result<(), Event> {
            let now = self.shared.clock.get();
            let mut queue = self.shared.queue.borrow_mut();
            let at = queue.partition_point(|(due, _)| *due <= now);
            queue.insert(at, (now, event));
            Ok(())
        }
    }

    impl Clone for Sender {
        fn clone(&self) -> Self {
            self.shared.senders.set(self.shared.senders.get() + 1);
            Self {
                shared: Rc::clone(&self.shared),
            }
        }
    }

    impl Drop for Sender {
        fn drop(&mut self) {
            self.shared.senders.set(self.shared.senders.get() - 1);
        }
    }

    /// Builds a [`Script`] from events spaced `delay` apart, each measured from the one before.
    ///
    /// The returned [`Sender`] is kept alive by the caller on purpose: in the real loop the
    /// original sender lives for the whole run, and a disconnect means something quite
    /// different from "the script is finished".
    fn script(events: Vec<(Duration, Event)>) -> (Sender, Script) {
        let mut at = Duration::ZERO;
        let queue = events
            .into_iter()
            .map(|(delay, event)| {
                at += delay;
                (at, event)
            })
            .collect();
        let shared = Rc::new(Shared {
            clock: Rc::new(Cell::new(Duration::ZERO)),
            queue: RefCell::new(queue),
            senders: Cell::new(1),
        });
        (
            Sender {
                shared: Rc::clone(&shared),
            },
            Script { shared },
        )
    }

    /// The app that joins after a session starts is the one a single sample would miss.
    #[test]
    fn an_app_that_appears_mid_session_is_still_recorded() {
        // Two holders in the scripted queue: the first answered at session start, the second only
        // once a re-check tick fires while the session is live. Accumulation is what makes the
        // finish carry both -- an implementation that sampled once, or that overwrote instead of
        // merging, hands back one identity or the other.
        let (_tx, rx) = script(vec![
            (BLIP, Event::Started),
            (SETTLE, Event::Stopped),
            (SETTLE, Event::Interrupt),
        ]);

        let mut capture = FakeCapture {
            observed: [teams(), zoom()].into_iter().collect(),
            ..FakeCapture::default()
        };
        run(&rx, &mut capture, &|| true, false);

        assert_eq!(capture.mic_apps.len(), 1, "one session, one finish");
        assert_eq!(
            capture.mic_apps[0],
            AppIdentities::from_parts(
                [
                    "com.microsoft.teams2".to_owned(),
                    "com.zoom.xcode".to_owned()
                ],
                [],
            ),
            "the late arrival joined the set rather than replacing it"
        );
    }

    /// Sampling rides the poll the loop already makes, and nothing else.
    #[test]
    fn the_microphone_is_asked_who_holds_it_once_at_start_and_then_per_tick() {
        // The cost argument for this whole design is that the device walk adds no timer of its
        // own. Asserted against the re-check count rather than a wall clock: a second timeout
        // doing the same job would show up here as observations outpacing rechecks.
        let (_tx, rx) = script(vec![
            (BLIP, Event::Started),
            // Long enough for several re-check ticks to expire while the session is live.
            (SETTLE, Event::Stopped),
            (SETTLE, Event::Interrupt),
        ]);

        let mut capture = FakeCapture::default();
        let rechecks = Arc::new(AtomicUsize::new(0));
        let counter = rechecks.clone();
        run(
            &rx,
            &mut capture,
            &|| {
                counter.fetch_add(1, Ordering::SeqCst);
                true
            },
            false,
        );

        let asked = capture.observations;
        let ticks = rechecks.load(Ordering::SeqCst);
        // One ask at session start, then at most one per tick. `<=` rather than `==` because an
        // event landing mid-tick legitimately skips that tick's ask -- the loop's own comment
        // records that starvation -- but never more than one, which is the regression sought.
        assert!(asked >= 1, "a session always asks at least once");
        assert!(
            asked - 1 <= ticks,
            "{asked} asks against {ticks} re-check ticks means a second cadence"
        );
    }

    /// A session that observed nothing is finalized with an empty set, not skipped.
    #[test]
    fn a_session_that_observed_nothing_still_finishes_with_an_empty_set() {
        // The default `FakeCapture` has no scripted holders, which is the shape of a capture with
        // no way to look. Reaching `finish` with an empty set is what keeps the field absent in
        // `session.json` rather than making a session go missing.
        let (_tx, rx) = script(vec![
            (BLIP, Event::Started),
            (BLIP, Event::Stopped),
            (SETTLE, Event::Interrupt),
        ]);

        let mut capture = FakeCapture::default();
        run(&rx, &mut capture, &|| true, false);

        assert_eq!(capture.calls, ["start", "finish"]);
        assert_eq!(capture.mic_apps, vec![AppIdentities::new()]);
    }

    /// A meeting app spelled the way the trigger reports one.
    fn teams() -> AppIdentities {
        AppIdentities::from_parts(["com.microsoft.teams2".to_owned()], [])
    }

    /// A second meeting app, for the cases where two holders matter.
    fn zoom() -> AppIdentities {
        AppIdentities::from_parts(["com.zoom.xcode".to_owned()], [])
    }

    /// Two consecutive calls in one process lifetime are two separate sessions.
    #[test]
    fn two_calls_produce_two_sessions() {
        let (_tx, rx) = script(vec![
            (BLIP, Event::Started),
            (BLIP, Event::Stopped),
            (SETTLE, Event::Started),
            (BLIP, Event::Stopped),
            (SETTLE, Event::Interrupt),
        ]);

        let mut capture = FakeCapture::default();
        run(&rx, &mut capture, &|| true, false);

        assert_eq!(capture.calls, ["start", "finish", "start", "finish"]);
    }

    /// The menu bar's start and stop: one process runs the whole sequence twice, each run on its
    /// own channel, and owns the data directory only while it is running.
    #[test]
    fn a_second_run_in_the_same_process_records_and_each_run_frees_the_lock() {
        let _serial = crate::os_lock_serial();
        let root = tempfile::tempdir().unwrap();
        let paths = Paths::new(root.path());

        for _ in 0..2 {
            let calls = with_record_lock(&paths, || {
                assert!(matches!(RecordLock::probe(&paths), LockState::Held(_)));
                let (_tx, rx) = script(vec![
                    (Duration::ZERO, Event::Started),
                    (SETTLE, Event::Stopped),
                    (SETTLE, Event::Interrupt),
                ]);
                let mut capture = FakeCapture::default();
                run(&rx, &mut capture, &|| true, false);
                Ok(capture.calls)
            })
            .unwrap();

            assert_eq!(calls, ["start", "finish"]);
            assert_eq!(RecordLock::probe(&paths), LockState::Free);
        }
    }

    /// A run that fails to start -- a missing grant, say -- must not keep the next one out.
    #[test]
    fn a_run_that_fails_frees_the_lock() {
        let _serial = crate::os_lock_serial();
        let root = tempfile::tempdir().unwrap();
        let paths = Paths::new(root.path());

        let failed: super::Result<()> =
            with_record_lock(&paths, || anyhow::bail!("deliberate failure"));

        assert!(failed.is_err());
        assert_eq!(RecordLock::probe(&paths), LockState::Free);
    }

    /// The menu bar tells a held lock apart from every other failure by this type; the command
    /// line prints it, and must keep printing the refusal.
    #[test]
    fn losing_the_lock_is_a_typed_error_that_prints_the_refusal() {
        let _serial = crate::os_lock_serial();
        let root = tempfile::tempdir().unwrap();
        let paths = Paths::new(root.path());

        let error = with_record_lock(&paths, || with_record_lock(&paths, || Ok(()))).unwrap_err();

        let taken = error.downcast_ref::<LockTaken>().expect("a LockTaken");
        assert_eq!(taken.holder.pid, Some(std::process::id()));
        assert_eq!(error.to_string(), refusal(&paths, &taken.holder));
    }

    /// A device-state blip shorter than the grace period is one session, not two -- the same
    /// shape a mute toggle would take if it produced edges at all.
    #[test]
    fn a_blip_inside_the_grace_period_does_not_split_the_session() {
        let (_tx, rx) = script(vec![
            (BLIP, Event::Started),
            (BLIP, Event::Stopped),
            (BLIP, Event::Started),
            (SETTLE, Event::Stopped),
            (SETTLE, Event::Interrupt),
        ]);

        let mut capture = FakeCapture::default();
        run(&rx, &mut capture, &|| true, false);

        assert_eq!(capture.calls, ["start", "finish"]);
    }

    /// Ctrl-C mid-recording finalizes before it exits. The alternative is a truncated WAV
    /// with no header and no `session.json`, which is unrecoverable audio.
    #[test]
    fn an_interrupt_while_recording_finalizes_first() {
        let (_tx, rx) = script(vec![(BLIP, Event::Started), (BLIP, Event::Interrupt)]);

        let mut capture = FakeCapture::default();
        run(&rx, &mut capture, &|| true, false);

        assert_eq!(capture.calls, ["start", "finish"]);
    }

    /// The hand stop: `s` in the frame ends the session that is recording, finalizes it through
    /// the same single point a natural ending uses, and leaves the run watching.
    ///
    /// *When* it finalized is the load-bearing assertion. A stop that had been routed through
    /// [`await_end`] -- reusing the microphone's own stop edge, which is the tempting shortcut --
    /// would also produce `["start", "finish"]`, just not until the grace had elapsed. Landing
    /// inside the grace is what says the press broke the recording wait directly.
    ///
    /// The grace is stretched past `LOOP_TIMING`'s so the two answers sit apart: a direct stop
    /// lands a blip in, and a stop that waited out the grace cannot land before it. The
    /// interrupt is set *after* the grace for the same reason in the other direction -- earlier,
    /// it would end the wait first and let the wrong implementation finalize inside the bound
    /// too.
    #[test]
    fn a_hand_stop_finalizes_the_session_and_returns_to_watching() {
        let timing = Timing {
            grace: SETTLE * 3 / 2,
            ..LOOP_TIMING
        };
        let (_tx, rx) = script(vec![
            (BLIP, Event::Started),
            (BLIP, Event::StopSession),
            (timing.grace + SETTLE, Event::Interrupt),
        ]);

        let mut capture = FakeCapture {
            clock: rx.clock(),
            ..FakeCapture::default()
        };
        let mut silent = Silent;
        record_loop(
            &rx,
            &mut capture,
            &|| true,
            &|| test_now(),
            false,
            timing,
            &mut silent,
        );

        assert_eq!(capture.calls, ["start", "finish"]);
        let finished = capture
            .finished_at
            .expect("the session was never finalized");
        assert!(
            finished < timing.grace,
            "the hand stop sat in the grace period and finalized after {finished:?}"
        );
    }

    /// The reason the hand stop is its own event rather than [`Event::Stopped`]: the grace
    /// period can veto a stop, because a microphone edge that resumes inside it means the call
    /// never ended. A person who pressed the key has already made that judgement, so an edge
    /// arriving a moment later must not rescue the session.
    ///
    /// The counterpoint to `a_blip_inside_the_grace_period_does_not_split_the_session`, which
    /// scripts the identical `Stopped`-then-`Started` pair and is owed the opposite answer: there
    /// the pair is one call with a mute in it, here it is a call that was ended by hand and a new
    /// one that opened afterwards. Two sessions is therefore the only correct call log, and a
    /// veto would leave one.
    #[test]
    fn a_hand_stop_is_not_vetoed_by_activity_that_resumes() {
        let (_tx, rx) = script(vec![
            (BLIP, Event::Started),
            (BLIP, Event::StopSession),
            (BLIP, Event::Started),
            (SETTLE, Event::Interrupt),
        ]);

        let mut capture = FakeCapture::default();
        run(&rx, &mut capture, &|| true, false);

        assert_eq!(
            capture.calls,
            ["start", "finish", "start", "finish"],
            "the resumed edge vetoed the hand stop"
        );
    }

    /// Two presses, two finalized sessions, and the watcher still watching between them: the
    /// shape of the runaway case this key exists for, where the trigger stays pinned true and
    /// each hand stop opens the way onto the next call rather than quitting the run.
    #[test]
    fn two_hand_stops_produce_two_sessions() {
        let (_tx, rx) = script(vec![
            (BLIP, Event::Started),
            (BLIP, Event::StopSession),
            (SETTLE, Event::Started),
            (BLIP, Event::StopSession),
            (SETTLE, Event::Interrupt),
        ]);

        let mut capture = FakeCapture::default();
        run(&rx, &mut capture, &|| true, false);

        assert_eq!(capture.calls, ["start", "finish", "start", "finish"]);
    }

    /// Pressing the key with nothing recording costs nothing. An empty call log alone cannot
    /// tell "ignored" from "the recorder exited", and the second of those is what falling into
    /// the idle wait's interrupt arm would make a mispress.
    #[test]
    fn a_hand_stop_while_idle_opens_nothing() {
        let (_tx, rx) = script(vec![(BLIP, Event::StopSession), (SETTLE, Event::Interrupt)]);

        let mut capture = FakeCapture::default();
        run(&rx, &mut capture, &|| true, false);

        assert!(capture.calls.is_empty(), "{:?}", capture.calls);
        assert!(
            rx.elapsed() >= SETTLE,
            "the loop returned on the hand stop, not on the interrupt"
        );
    }

    /// The point of Resume Recording: after a hand stop the call still holds the microphone, so
    /// no start edge comes, and the request alone opens the next session. The notes say
    /// "resumable" after the stop and nothing of it once the new session is live.
    #[test]
    fn a_resume_after_a_hand_stop_records_the_rest_of_the_call() {
        let (_tx, rx) = script(vec![
            (BLIP, Event::Started),
            (BLIP, Event::StopSession),
            (SETTLE, Event::ResumeRecording),
            (SETTLE, Event::Interrupt),
        ]);

        let mut capture = FakeCapture::default();
        let notes = run_noted(&rx, &mut capture, &|| true, false);

        assert_eq!(capture.calls, ["start", "finish", "start", "finish"]);
        let resumable: Vec<bool> = notes
            .iter()
            .filter_map(|n| match n {
                Note::Resumable(r) => Some(*r),
                _ => None,
            })
            .collect();
        assert_eq!(resumable, [true], "offered once, after the hand stop");
    }

    /// Stop This Recording alone never restarts by itself while the call is up (MH-15.13): only
    /// the request does.
    #[test]
    fn a_hand_stop_alone_does_not_restart_while_the_call_is_up() {
        let (_tx, rx) = script(vec![
            (BLIP, Event::Started),
            (BLIP, Event::StopSession),
            (SETTLE, Event::Interrupt),
        ]);

        let mut capture = FakeCapture::default();
        run(&rx, &mut capture, &|| true, false);

        assert_eq!(capture.calls, ["start", "finish"]);
    }

    /// A resume that arrives after the call ended opens no session and withdraws the offer; the
    /// loop stays idle rather than quitting.
    #[test]
    fn a_resume_with_no_call_opens_nothing() {
        let (_tx, rx) = script(vec![
            (BLIP, Event::Started),
            (BLIP, Event::StopSession),
            (SETTLE, Event::ResumeRecording),
            (SETTLE, Event::Interrupt),
        ]);

        let mut capture = FakeCapture::default();
        // The recheck is only asked for the resume here; the call is over by then.
        let notes = run_noted(&rx, &mut capture, &|| false, false);

        assert_eq!(capture.calls, ["start", "finish"]);
        assert!(
            matches!(notes.last(), Some(Note::Resumable(false))),
            "the refused resume withdraws the offer"
        );
        assert!(rx.elapsed() >= SETTLE, "the loop quit on the resume");
    }

    /// A resume with nothing ever recorded, or with the call seen to end, opens nothing.
    #[test]
    fn a_resume_while_idle_opens_nothing() {
        let (_tx, rx) = script(vec![
            (BLIP, Event::ResumeRecording),
            (SETTLE, Event::Interrupt),
        ]);

        let mut capture = FakeCapture::default();
        run(&rx, &mut capture, &|| false, false);

        assert!(capture.calls.is_empty(), "{:?}", capture.calls);
    }

    /// The call ending in idle clears the offer, so the menu stops showing Resume Recording.
    #[test]
    fn the_call_ending_withdraws_the_resume_offer() {
        let (_tx, rx) = script(vec![
            (BLIP, Event::Started),
            (BLIP, Event::StopSession),
            (SETTLE, Event::Stopped),
            (SETTLE, Event::Interrupt),
        ]);

        let mut capture = FakeCapture::default();
        let notes = run_noted(&rx, &mut capture, &|| true, false);

        assert!(matches!(notes.last(), Some(Note::Resumable(false))));
        assert_eq!(capture.calls, ["start", "finish"]);
    }

    /// A press during a live session changes nothing: one session, ended by the call.
    #[test]
    fn a_resume_during_a_live_session_is_ignored() {
        let (_tx, rx) = script(vec![
            (BLIP, Event::Started),
            (BLIP, Event::ResumeRecording),
            (SETTLE, Event::Interrupt),
        ]);

        let mut capture = FakeCapture::default();
        run(&rx, &mut capture, &|| true, false);

        assert_eq!(capture.calls, ["start", "finish"]);
    }

    /// During a start retry there is no session yet to end, so the press is dropped and the
    /// retry continues. Abandoning the attempt instead would throw away a call the user may
    /// still want recorded because the key was pressed a moment too early.
    #[test]
    fn a_hand_stop_during_a_start_retry_keeps_retrying() {
        let (_tx, rx) = script(vec![
            (BLIP, Event::Started),
            // Queued immediately, so it is waiting when the first failed start reaches the
            // retry wait; a delay near `retry` would race the timeout instead.
            (Duration::ZERO, Event::StopSession),
            (SETTLE, Event::Stopped),
            (SETTLE, Event::Interrupt),
        ]);

        let mut capture = FakeCapture {
            failing_starts: 1,
            ..FakeCapture::default()
        };
        run(&rx, &mut capture, &|| true, false);

        assert_eq!(capture.calls, ["start", "start", "finish"]);
    }

    /// What a [`ScriptedStream`] did about the bytes it was handed.
    ///
    /// Shared so a test can read it back after the stream itself has moved into a [`Narration`].
    #[derive(Clone, Default)]
    struct StreamLog {
        /// The bytes the stream accepted, in order.
        heard: Arc<Mutex<String>>,
        /// How many writes it refused.
        refusals: Arc<AtomicUsize>,
    }

    impl StreamLog {
        fn heard(&self) -> String {
            self.heard.lock().unwrap().clone()
        }

        fn refusals(&self) -> usize {
            self.refusals.load(Ordering::SeqCst)
        }
    }

    /// A stream whose willingness to accept bytes is scripted like the rest of the doubles here.
    ///
    /// This is the hung-up terminal: the one that refuses forever, the one that refuses once and
    /// then recovers (so the latch is visible from outside rather than assumed), and the healthy
    /// one that must hear everything, since a latch that fired early would look exactly like a
    /// passing suite.
    struct ScriptedStream {
        log: StreamLog,
        /// Built per refusal, because [`io::Error`] is not `Clone` and a stream refuses more
        /// than once.
        error: fn() -> io::Error,
        /// How many more writes to refuse before accepting again.
        refusals_left: usize,
        /// Whether the flush refuses even when the write is accepted.
        flush_refuses: bool,
    }

    impl ScriptedStream {
        /// Refuses the next `refusals` writes and then accepts and records, as `flush_refuses`
        /// dictates for the flushes.
        fn flaky(
            error: fn() -> io::Error,
            refusals: usize,
            flush_refuses: bool,
        ) -> (Self, StreamLog) {
            let log = StreamLog::default();
            (
                ScriptedStream {
                    log: log.clone(),
                    error,
                    refusals_left: refusals,
                    flush_refuses,
                },
                log,
            )
        }

        /// Refuses every write forever, the way a terminal whose master has closed does.
        fn hung_up(error: fn() -> io::Error) -> (Self, StreamLog) {
            Self::flaky(error, usize::MAX, false)
        }

        /// Accepts everything, for a test that must show the latch stayed asleep.
        fn healthy() -> (Self, StreamLog) {
            Self::flaky(
                || io::Error::other("unused: this stream never refuses"),
                0,
                false,
            )
        }

        /// Takes the bytes and then cannot drain them.
        fn unflushable() -> (Self, StreamLog) {
            Self::flaky(|| io::Error::from_raw_os_error(5), 0, true)
        }
    }

    impl Write for ScriptedStream {
        fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
            if self.refusals_left > 0 {
                self.refusals_left -= 1;
                self.log.refusals.fetch_add(1, Ordering::SeqCst);
                return Err((self.error)());
            }
            self.log
                .heard
                .lock()
                .unwrap()
                .push_str(&String::from_utf8_lossy(buf));
            Ok(buf.len())
        }

        fn flush(&mut self) -> io::Result<()> {
            if self.flush_refuses {
                self.log.refusals.fetch_add(1, Ordering::SeqCst);
                return Err((self.error)());
            }
            Ok(())
        }
    }

    /// What a closed pipe reports -- the shape a broken-pipe helper would recognise.
    fn broken_pipe() -> io::Error {
        io::Error::from(io::ErrorKind::BrokenPipe)
    }

    /// The error a hung-up pty actually answers with, which is *not* what a closed pipe gives.
    fn input_output_error() -> io::Error {
        io::Error::from_raw_os_error(5)
    }

    /// A broken pipe is swallowed rather than panicked on, and the stream goes quiet after it.
    ///
    /// The panic is the bug: `print!` raises it, it lands between the interrupt and the finalize,
    /// and the meeting is lost. Silence costs the user a line they could no longer have read.
    #[test]
    fn a_broken_pipe_is_swallowed_and_latches_the_stream() {
        let (stream, log) = ScriptedStream::hung_up(broken_pipe);
        let mut narration = Narration::to(stream);

        narration.say("Stopping...\n");
        narration.say("Session 2026-09-10T10-00Z\n");

        assert_eq!(log.refusals(), 1, "one attempt, then the latch holds");
        assert_eq!(log.heard(), "");
    }

    /// The same for the error a closed terminal really returns, which no broken-pipe helper
    /// would recognise: the kind is deliberately not asserted, because nothing here branches on
    /// it -- every refusal means the same thing.
    #[test]
    fn an_input_output_error_is_swallowed_and_latches_the_stream() {
        let (stream, log) = ScriptedStream::hung_up(input_output_error);
        let mut narration = Narration::to(stream);

        narration.say("Stopping...\n");
        narration.say("Session 2026-09-10T10-00Z\n");

        assert_eq!(log.refusals(), 1, "one attempt, then the latch holds");
        assert_eq!(log.heard(), "");
    }

    /// Latching is a decision to stop trying, not a reaction to one transient failure: a stream
    /// that recovers is still written to no further, which is why the trouble loop cannot hammer
    /// a dead descriptor for the length of the teardown.
    #[test]
    fn a_stream_that_recovers_after_one_refusal_is_still_not_written_to_again() {
        let (stream, log) = ScriptedStream::flaky(broken_pipe, 1, false);
        let mut narration = Narration::to(stream);

        narration.say("first\n");
        narration.say("second\n");

        assert_eq!(log.refusals(), 1);
        assert_eq!(log.heard(), "", "the recovered stream hears nothing either");
    }

    /// Bytes that went in but never drained count as a failure: the buffer will not drain the
    /// next note either, and the promise of this type is that its text reaches the terminal or
    /// the latch closes, not that it sits in memory until an exit that may never come.
    #[test]
    fn a_stream_that_cannot_flush_latches_on_its_own() {
        let (stream, log) = ScriptedStream::unflushable();
        let mut narration = Narration::to(stream);

        narration.say("first\n");
        narration.say("second\n");

        assert_eq!(log.refusals(), 1, "the failed flush alone is enough");
    }

    /// A stream that is merely fine hears every note in full.
    ///
    /// The other direction from the tests above: without this one, a latch that fired on the
    /// first write of every run would keep the shutdown path safe and the user's terminal blank.
    #[test]
    fn a_stream_that_accepts_writes_hears_every_note() {
        let (stream, log) = ScriptedStream::healthy();
        let mut narration = Narration::to(stream);

        narration.say("Watching the default microphone.\n");
        narration.say("Stopping...\n");

        assert_eq!(
            log.heard(),
            "Watching the default microphone.\nStopping...\n",
            "byte for byte, in order"
        );
        assert_eq!(log.refusals(), 0, "nothing latched");
    }

    /// The two streams a plain run speaks through fail apart from each other.
    ///
    /// One global flag would be simpler and wrong: a diagnostic that could not reach stderr is
    /// no reason to withhold the session report that follows it on stdout.
    #[test]
    fn a_stream_that_went_quiet_does_not_silence_the_other() {
        let (out, out_log) = ScriptedStream::healthy();
        let (err, err_log) = ScriptedStream::hung_up(input_output_error);
        let mut plain = Plain::writing_to(out, err);

        plain.note(Note::ActivityDebug("[activity] engine died".to_owned()));
        plain.note(Note::Watching);
        plain.note(Note::ActivityDebug("[activity] again".to_owned()));

        assert_eq!(
            err_log.refusals(),
            1,
            "both diagnostics were refused, one attempted"
        );
        assert_eq!(out_log.heard(), format!("{WATCHING}\n"));
    }

    /// The regression this whole guard exists for: narration goes nowhere, and the meeting is
    /// still finalized.
    ///
    /// Driven with the production reporter rather than a silent double, because the fault lives
    /// in that reporter: `Note::Stopping` is printed one statement before `Capture::finish`, so
    /// a `print!` that panics there left the session with WAVs and nothing else -- no
    /// `clips.json`, no `wav_align.json`, no `session.json`. The refusal counts are what make
    /// this non-vacuous: the narration really was tried against a dead stream.
    #[test]
    fn a_terminal_that_stops_listening_does_not_skip_the_finalize() {
        let (_tx, rx) = script(vec![(BLIP, Event::Started), (BLIP, Event::Interrupt)]);
        let (out, out_log) = ScriptedStream::hung_up(input_output_error);
        let (err, err_log) = ScriptedStream::hung_up(input_output_error);
        let mut plain = Plain::writing_to(out, err);

        let mut capture = FakeCapture::default();
        record_loop(
            &rx,
            &mut capture,
            &|| true,
            &|| test_now(),
            false,
            LOOP_TIMING,
            &mut plain,
        );

        assert!(out_log.refusals() > 0, "the shutdown was narrated anyway");
        assert_eq!(err_log.refusals(), 0, "no fault note was owed");
        assert_eq!(capture.calls, ["start", "finish"]);
    }

    /// A pick of an offered id reaches the single finalize point as the hand, and the frame
    /// is told about both halves in order: the offers when the session opens, the settlement
    /// when the pick lands -- carrying the Confirmed stamp `label_by_hand` will write, never
    /// the candidate's own fit.
    #[test]
    fn a_pick_reaches_finish_as_the_hand_and_settles_in_order() {
        let (_tx, rx) = script(vec![
            (BLIP, Event::Started),
            (BLIP, Event::MeetingPicked("EVENT-A".to_owned())),
            (SETTLE, Event::Stopped),
            (SETTLE, Event::Interrupt),
        ]);

        let mut capture = FakeCapture {
            candidates: Some(Offered {
                meetings: vec![
                    meeting_of("EVENT-A", "Standup"),
                    meeting_of("EVENT-B", "Planning"),
                ],
                chosen: Some(meeting_of("EVENT-A", "Standup")),
            }),
            ..FakeCapture::default()
        };
        let notes = run_noted(&rx, &mut capture, &|| true, false);

        assert_eq!(capture.calls, ["start", "finish"]);
        assert_eq!(capture.hands, [Some("EVENT-A".to_owned())]);

        let mut seen_offer = false;
        let mut settled = None;
        for note in &notes {
            match note {
                Note::MeetingOffered { offered, guess } => {
                    assert!(!seen_offer, "two offer notes for one session");
                    seen_offer = true;
                    assert_eq!(offered.len(), 2);
                    assert_eq!(
                        guess.as_ref().map(|label| label.title.as_str()),
                        Some("Standup")
                    );
                }
                Note::MeetingSettled { label } => {
                    assert!(seen_offer, "the settlement crossed before the offers");
                    settled = Some(label.clone());
                }
                _ => {}
            }
        }
        assert!(
            seen_offer,
            "the session opened without offering its calendar"
        );
        let settled = settled.expect("no settlement reached the frame");
        assert_eq!(settled.title, "Standup");
        assert_eq!(settled.fit, MeetingFit::Confirmed);
    }

    /// A later pick replaces an earlier one: the finish applies the last, and the frame sees
    /// both settlements in the order they were made.
    #[test]
    fn a_later_pick_replaces_an_earlier_one() {
        let (_tx, rx) = script(vec![
            (BLIP, Event::Started),
            (BLIP, Event::MeetingPicked("EVENT-A".to_owned())),
            (BLIP, Event::MeetingPicked("EVENT-B".to_owned())),
            (SETTLE, Event::Stopped),
            (SETTLE, Event::Interrupt),
        ]);

        let mut capture = FakeCapture {
            candidates: Some(Offered {
                meetings: vec![
                    meeting_of("EVENT-A", "Standup"),
                    meeting_of("EVENT-B", "Planning"),
                ],
                chosen: Some(meeting_of("EVENT-A", "Standup")),
            }),
            ..FakeCapture::default()
        };
        let notes = run_noted(&rx, &mut capture, &|| true, false);

        assert_eq!(capture.calls, ["start", "finish"]);
        assert_eq!(capture.hands, [Some("EVENT-B".to_owned())]);
        let settled: Vec<String> = notes
            .iter()
            .filter_map(|note| match note {
                Note::MeetingSettled { label } => Some(label.title.clone()),
                _ => None,
            })
            .collect();
        assert_eq!(
            settled,
            vec!["Standup".to_owned(), "Planning".to_owned()],
            "both picks settled, in the order they were made"
        );
    }

    fn two_offers() -> Offered {
        Offered {
            meetings: vec![
                meeting_of("EVENT-A", "Standup"),
                meeting_of("EVENT-B", "Planning"),
            ],
            chosen: Some(meeting_of("EVENT-A", "Standup")),
        }
    }

    /// A removal reaches the finalize point as its own outcome (not as "nothing decided",
    /// which would let the calendar guess), tells the frame, and never asks the calendar
    /// again: the one `candidates` call is the session start's.
    #[test]
    fn a_removal_reaches_finish_as_a_clear_and_never_consults_the_calendar() {
        let (_tx, rx) = script(vec![
            (BLIP, Event::Started),
            (BLIP, Event::MeetingCleared),
            (SETTLE, Event::Stopped),
            (SETTLE, Event::Interrupt),
        ]);
        let mut capture = FakeCapture {
            candidates: Some(two_offers()),
            ..FakeCapture::default()
        };
        let notes = run_noted(&rx, &mut capture, &|| true, false);

        assert_eq!(capture.calls, ["start", "finish"]);
        assert_eq!(capture.hands, [Some("CLEARED".to_owned())]);
        assert_eq!(capture.candidate_calls, 1);
        assert!(notes.iter().any(|n| matches!(n, Note::MeetingCleared)));
        assert_eq!(
            Note::MeetingCleared.composed(),
            "",
            "a plain run stays silent"
        );
    }

    /// A roster correction made before the removal is not kept: it was a correction to a
    /// meeting that no longer applies.
    #[test]
    fn a_roster_edit_made_before_the_removal_is_dropped() {
        let (_tx, rx) = script(vec![
            (BLIP, Event::Started),
            (
                BLIP,
                Event::RosterEdited(RosterEdit {
                    event_id: "EVENT-A".to_owned(),
                    attendees: Vec::new(),
                }),
            ),
            (BLIP, Event::MeetingCleared),
            (SETTLE, Event::Stopped),
            (SETTLE, Event::Interrupt),
        ]);
        let mut capture = FakeCapture {
            candidates: Some(two_offers()),
            ..FakeCapture::default()
        };
        run_noted(&rx, &mut capture, &|| true, false);

        assert_eq!(capture.hands, [Some("CLEARED".to_owned())]);
        assert_eq!(capture.roster_edits, [None]);
    }

    /// The last decision wins, in either order: a pick after a removal undoes it, and a
    /// removal after a pick undoes that.
    #[test]
    fn the_last_of_a_pick_and_a_removal_wins() {
        for (events, expected) in [
            (
                vec![
                    Event::MeetingCleared,
                    Event::MeetingPicked("EVENT-B".to_owned()),
                ],
                "EVENT-B",
            ),
            (
                vec![
                    Event::MeetingPicked("EVENT-B".to_owned()),
                    Event::MeetingCleared,
                ],
                "CLEARED",
            ),
        ] {
            let mut steps = vec![(BLIP, Event::Started)];
            steps.extend(events.into_iter().map(|e| (BLIP, e)));
            steps.push((SETTLE, Event::Stopped));
            steps.push((SETTLE, Event::Interrupt));
            let (_tx, rx) = script(steps);
            let mut capture = FakeCapture {
                candidates: Some(two_offers()),
                ..FakeCapture::default()
            };
            run_noted(&rx, &mut capture, &|| true, false);
            assert_eq!(capture.hands, [Some(expected.to_owned())]);
        }
    }

    /// A removal sent with no session live is dropped, and the next session starts with no
    /// inherited decision.
    #[test]
    fn a_removal_with_no_session_is_dropped() {
        let (_tx, rx) = script(vec![
            (BLIP, Event::MeetingCleared),
            (BLIP, Event::Started),
            (SETTLE, Event::Stopped),
            (SETTLE, Event::Interrupt),
        ]);
        let mut capture = FakeCapture::default();
        run_noted(&rx, &mut capture, &|| true, false);
        assert_eq!(capture.hands, [None]);
    }

    /// The finish line says the meeting was removed by hand, and says nothing of the kind
    /// for a session that merely matched nothing.
    #[test]
    fn the_finish_line_says_the_meeting_was_cleared_by_hand() {
        let dir = std::path::Path::new("/tmp/meethook/sessions/20260809-052600");
        let id = SessionId::parse("20260809-052600").unwrap();
        let cleared = recorded_lines(&id, 7.5, 7.5, dir.display(), None, true);
        assert!(
            cleared.ends_with("\n  meeting   none (cleared by hand)\n"),
            "{cleared}"
        );
        let none = recorded_lines(&id, 7.5, 7.5, dir.display(), None, false);
        assert!(!none.contains("meeting"), "{none}");
    }

    /// An id the frame was never offered changes nothing: no settlement crosses, and the
    /// finish settles by the automatic rule rather than a pick the run cannot resolve.
    #[test]
    fn an_unresolvable_pick_changes_nothing() {
        let (_tx, rx) = script(vec![
            (BLIP, Event::Started),
            (BLIP, Event::MeetingPicked("NOT-OFFERED".to_owned())),
            (SETTLE, Event::Stopped),
            (SETTLE, Event::Interrupt),
        ]);

        let mut capture = FakeCapture {
            candidates: Some(Offered {
                meetings: vec![meeting_of("EVENT-A", "Standup")],
                chosen: Some(meeting_of("EVENT-A", "Standup")),
            }),
            ..FakeCapture::default()
        };
        let notes = run_noted(&rx, &mut capture, &|| true, false);

        assert_eq!(capture.calls, ["start", "finish"]);
        assert_eq!(
            capture.hands,
            [None],
            "the unresolvable pick reached finish as a pick"
        );
        assert!(
            !notes
                .iter()
                .any(|note| matches!(note, Note::MeetingSettled { .. })),
            "the frame was told a pick stuck that the run could not resolve"
        );
        assert!(
            notes
                .iter()
                .any(|note| matches!(note, Note::MeetingOffered { .. })),
            "the offers still went out"
        );
    }

    /// A device change right after a pick finalizes the first session with it and starts the
    /// next clean: the second finish sees no inherited pick, and the frame is offered again
    /// for the session it now describes.
    #[test]
    fn a_pick_does_not_leak_across_a_restart() {
        let (_tx, rx) = script(vec![
            (BLIP, Event::Started),
            (BLIP, Event::MeetingPicked("EVENT-A".to_owned())),
            (BLIP, Event::InputDeviceChanged),
            (SETTLE, Event::Stopped),
            (SETTLE, Event::Interrupt),
        ]);

        let mut capture = FakeCapture {
            candidates: Some(Offered {
                meetings: vec![meeting_of("EVENT-A", "Standup")],
                chosen: Some(meeting_of("EVENT-A", "Standup")),
            }),
            ..FakeCapture::default()
        };
        let notes = run_noted(&rx, &mut capture, &|| true, false);

        assert_eq!(capture.calls, ["start", "finish", "start", "finish"]);
        assert_eq!(
            capture.hands,
            [Some("EVENT-A".to_owned()), None],
            "the second session inherited its predecessor's pick"
        );
        let offers = notes
            .iter()
            .filter(|note| matches!(note, Note::MeetingOffered { .. }))
            .count();
        assert_eq!(offers, 2, "each session got its own offer note");
    }

    /// A calendar that answers nothing still gets offered: the note goes out even when both
    /// halves are empty, so a restarted session cannot inherit its predecessor's list.
    #[test]
    fn an_empty_calendar_still_gets_offered() {
        let (_tx, rx) = script(vec![
            (BLIP, Event::Started),
            (SETTLE, Event::Stopped),
            (SETTLE, Event::Interrupt),
        ]);

        let mut capture = FakeCapture::default();
        let notes = run_noted(&rx, &mut capture, &|| true, false);

        assert_eq!(capture.calls, ["start", "finish"]);
        let Note::MeetingOffered { offered, guess } = notes
            .iter()
            .find(|note| matches!(note, Note::MeetingOffered { .. }))
            .expect("no offer note for an empty calendar")
        else {
            unreachable!("the match above found a MeetingOffered")
        };
        assert!(offered.is_empty());
        assert!(guess.is_none());
        // No attachment means no roster note: the pane has nothing to open on, and the
        // frame's copy stays whatever it last had rather than being cleared by absence.
        assert!(
            !notes
                .iter()
                .any(|note| matches!(note, Note::RosterAttached { .. })),
            "no roster crossed for a calendar with nothing attached"
        );
    }

    /// An edit of the attached roster reaches the single finalize point addressed by the
    /// event id the frame was shown, and the frame was told the roster right after the
    /// offers -- composing to nothing, so a plain run says nothing about the people.
    #[test]
    fn an_edit_reaches_finish_addressed_by_event_id() {
        let (_tx, rx) = script(vec![
            (BLIP, Event::Started),
            (
                BLIP,
                Event::RosterEdited(RosterEdit {
                    event_id: "EVENT-A".to_owned(),
                    attendees: vec![],
                }),
            ),
            (SETTLE, Event::Stopped),
            (SETTLE, Event::Interrupt),
        ]);

        let mut capture = FakeCapture {
            candidates: Some(Offered {
                meetings: vec![meeting_of("EVENT-A", "Standup")],
                chosen: Some(meeting_of("EVENT-A", "Standup")),
            }),
            ..FakeCapture::default()
        };
        let notes = run_noted(&rx, &mut capture, &|| true, false);

        assert_eq!(capture.calls, ["start", "finish"]);
        assert_eq!(capture.hands, [None]);
        assert_eq!(capture.roster_edits.len(), 1);
        let edit = capture.roster_edits[0]
            .as_ref()
            .expect("the edit did not reach finish");
        assert_eq!(edit.event_id, "EVENT-A");

        // The roster crossed into the frame after the offers, and composes to nothing.
        let mut seen_offer = false;
        for note in &notes {
            match note {
                Note::MeetingOffered { .. } => seen_offer = true,
                Note::RosterAttached { event_id, .. } => {
                    assert!(seen_offer, "the roster crossed before the offers");
                    assert_eq!(event_id, "EVENT-A");
                    assert_eq!(note.composed(), "", "a roster note must compose to nothing");
                }
                _ => {}
            }
        }
        assert!(
            seen_offer,
            "the session opened without offering its calendar"
        );
    }

    /// A pick and an edit of the same meeting both reach finish: the mismatch question is
    /// deliberately NOT pre-filtered in the loop -- the documented drop lives in
    /// `apply_roster_edit` alone, so the semantics have one home. The settlement also
    /// re-sends the roster for the picked meeting, superseding the guess's copy.
    #[test]
    fn an_edit_rides_alside_a_hand_pick() {
        let (_tx, rx) = script(vec![
            (BLIP, Event::Started),
            (BLIP, Event::MeetingPicked("EVENT-B".to_owned())),
            (
                BLIP,
                Event::RosterEdited(RosterEdit {
                    event_id: "EVENT-B".to_owned(),
                    attendees: vec![],
                }),
            ),
            (SETTLE, Event::Stopped),
            (SETTLE, Event::Interrupt),
        ]);

        let mut capture = FakeCapture {
            candidates: Some(Offered {
                meetings: vec![
                    meeting_of("EVENT-A", "Standup"),
                    meeting_of("EVENT-B", "Planning"),
                ],
                chosen: Some(meeting_of("EVENT-A", "Standup")),
            }),
            ..FakeCapture::default()
        };
        let notes = run_noted(&rx, &mut capture, &|| true, false);

        assert_eq!(capture.calls, ["start", "finish"]);
        assert_eq!(capture.hands, [Some("EVENT-B".to_owned())]);
        assert_eq!(capture.roster_edits.len(), 1);
        assert_eq!(
            capture.roster_edits[0]
                .as_ref()
                .map(|e| e.event_id.as_str()),
            Some("EVENT-B"),
            "the edit rode alongside the pick, addressed to the picked meeting"
        );
        // Two attachments in order: the guess at start, the settled pick after.
        let attached: Vec<&str> = notes
            .iter()
            .filter_map(|note| match note {
                Note::RosterAttached { event_id, .. } => Some(event_id.as_str()),
                _ => None,
            })
            .collect();
        assert_eq!(attached, ["EVENT-A", "EVENT-B"]);
    }

    /// Re-picking a meeting whose roster the frame already edited must not revert the frame to
    /// the pristine calendar snapshot: the resent attachment carries the committed edit, and
    /// the loop's stashed edit is untouched by the re-pick alone.
    #[test]
    fn re_picking_an_already_edited_meeting_keeps_the_frame_on_the_edit() {
        use meethook_session::{Attendee, AttendeeStatus};

        let alan = Attendee {
            name: Some("Alan Turing".to_owned()),
            email: Some("alan@example.com".to_owned()),
            status: AttendeeStatus::Accepted,
            is_you: false,
        };
        let seeded = meeting_of("EVENT-A", "Standup").with_people(None, vec![alan.clone()]);

        let (_tx, rx) = script(vec![
            (BLIP, Event::Started),
            (
                BLIP,
                Event::RosterEdited(RosterEdit {
                    event_id: "EVENT-A".to_owned(),
                    attendees: vec![],
                }),
            ),
            (BLIP, Event::MeetingPicked("EVENT-A".to_owned())),
            (SETTLE, Event::Stopped),
            (SETTLE, Event::Interrupt),
        ]);

        let mut capture = FakeCapture {
            candidates: Some(Offered {
                meetings: vec![seeded.clone()],
                chosen: Some(seeded),
            }),
            ..FakeCapture::default()
        };
        let notes = run_noted(&rx, &mut capture, &|| true, false);

        // Two attachments in order: the guess at start (pristine, one attendee), then the
        // re-pick -- which must carry the committed edit (empty), not the pristine snapshot.
        let rosters: Vec<Vec<Attendee>> = notes
            .iter()
            .filter_map(|note| match note {
                Note::RosterAttached {
                    event_id,
                    attendees,
                } if event_id == "EVENT-A" => Some(attendees.clone()),
                _ => None,
            })
            .collect();
        assert_eq!(
            rosters,
            [vec![alan], vec![]],
            "the re-pick reverted the frame to the pristine roster"
        );

        // The pick still settles the hand, and the stashed edit rides to finish untouched.
        assert_eq!(capture.calls, ["start", "finish"]);
        assert_eq!(capture.hands, [Some("EVENT-A".to_owned())]);
        assert_eq!(capture.roster_edits.len(), 1);
        let edit = capture.roster_edits[0]
            .as_ref()
            .expect("the edit reached finish");
        assert_eq!(edit.event_id, "EVENT-A");
        assert!(edit.attendees.is_empty());
    }

    /// An edit addressed to a meeting the frame was never shown changes nothing: finish
    /// receives no edit, exactly as an unresolvable pick settles nothing.
    #[test]
    fn an_unknown_roster_id_changes_nothing() {
        let (_tx, rx) = script(vec![
            (BLIP, Event::Started),
            (
                BLIP,
                Event::RosterEdited(RosterEdit {
                    event_id: "NOT-OFFERED".to_owned(),
                    attendees: vec![],
                }),
            ),
            (SETTLE, Event::Stopped),
            (SETTLE, Event::Interrupt),
        ]);

        let mut capture = FakeCapture {
            candidates: Some(Offered {
                meetings: vec![meeting_of("EVENT-A", "Standup")],
                chosen: Some(meeting_of("EVENT-A", "Standup")),
            }),
            ..FakeCapture::default()
        };
        run_noted(&rx, &mut capture, &|| true, false);

        assert_eq!(capture.calls, ["start", "finish"]);
        assert_eq!(capture.hands, [None]);
        assert_eq!(
            capture.roster_edits,
            [None],
            "the unresolvable edit reached finish as an edit"
        );
    }

    /// A device change right after an edit finalizes the first session with it and starts
    /// the next clean: the second finish sees no inherited edit, mirroring the pick's
    /// restart-clean guarantee.
    #[test]
    fn an_edit_does_not_leak_across_a_restart() {
        let (_tx, rx) = script(vec![
            (BLIP, Event::Started),
            (
                BLIP,
                Event::RosterEdited(RosterEdit {
                    event_id: "EVENT-A".to_owned(),
                    attendees: vec![],
                }),
            ),
            (BLIP, Event::InputDeviceChanged),
            (SETTLE, Event::Stopped),
            (SETTLE, Event::Interrupt),
        ]);

        let mut capture = FakeCapture {
            candidates: Some(Offered {
                meetings: vec![meeting_of("EVENT-A", "Standup")],
                chosen: Some(meeting_of("EVENT-A", "Standup")),
            }),
            ..FakeCapture::default()
        };
        run_noted(&rx, &mut capture, &|| true, false);

        assert_eq!(capture.calls, ["start", "finish", "start", "finish"]);
        assert_eq!(
            capture.roster_edits,
            [
                Some(RosterEdit {
                    event_id: "EVENT-A".to_owned(),
                    attendees: vec![]
                }),
                None,
            ],
            "the second session inherited its predecessor's edit"
        );
    }

    /// A call already in progress at startup is recorded without waiting for an edge that
    /// has already happened.
    #[test]
    fn an_already_active_microphone_records_without_a_start_edge() {
        let (_tx, rx) = script(vec![(BLIP, Event::Stopped), (SETTLE, Event::Interrupt)]);

        let mut capture = FakeCapture::default();
        run(&rx, &mut capture, &|| true, true);

        assert_eq!(capture.calls, ["start", "finish"]);
    }

    /// The defect this retry exists for: a transient start failure must not cost the whole
    /// meeting. No second start edge can arrive while the call is still up, so a loop that
    /// went back to waiting for one would watch an active microphone in silence.
    #[test]
    fn a_transient_start_failure_still_records_the_call() {
        let (_tx, rx) = script(vec![
            (BLIP, Event::Started),
            (SETTLE, Event::Stopped),
            (SETTLE, Event::Interrupt),
        ]);

        let mut capture = FakeCapture {
            failing_starts: 1,
            ..FakeCapture::default()
        };
        run(&rx, &mut capture, &|| true, false);

        assert_eq!(capture.calls, ["start", "start", "finish"]);
    }

    /// A start that keeps failing costs this call and nothing more: the retry is bounded,
    /// and the loop is still watching when the next call arrives.
    #[test]
    fn a_permanent_start_failure_gives_up_without_ending_the_loop() {
        let (_tx, rx) = script(vec![
            (BLIP, Event::Started),
            (SETTLE, Event::Stopped),
            (BLIP, Event::Started),
            (SETTLE, Event::Stopped),
            (SETTLE, Event::Interrupt),
        ]);

        let mut capture = FakeCapture {
            failing_starts: LOOP_TIMING.attempts,
            ..FakeCapture::default()
        };
        run(&rx, &mut capture, &|| true, false);

        let attempts = LOOP_TIMING.attempts as usize;
        assert_eq!(capture.calls.len(), attempts + 2, "{:?}", capture.calls);
        assert!(capture.calls[..attempts].iter().all(|c| *c == "start"));
        assert_eq!(capture.calls[attempts..], ["start", "finish"]);
    }

    /// A call that ends while the start is still failing stops the retry, without waiting
    /// for the remaining attempts and without opening a session for a call that is over.
    #[test]
    fn a_start_failure_stops_retrying_once_the_microphone_goes_idle() {
        let (_tx, rx) = script(vec![(BLIP, Event::Started), (SETTLE, Event::Interrupt)]);

        let mut capture = FakeCapture {
            failing_starts: LOOP_TIMING.attempts,
            ..FakeCapture::default()
        };
        // The level is false by the time the first retry is due: the stop edge was missed
        // outright, which is exactly the case the level check is there to cover.
        run(&rx, &mut capture, &|| false, false);

        assert_eq!(capture.calls, ["start"]);
    }

    /// The TASK-005.03 defect: the release notification arrived, the recomputation behind
    /// it read the world microseconds too early and answered `true`, and no further
    /// notification was ever coming -- so the session ran for 1862.8 s until Ctrl-C.
    ///
    /// Nothing in this script delivers a stop edge, which is the point: only the safety-net
    /// re-check can end this session. The interrupt is there solely to let `record_loop`
    /// return, and *when* the session was finalized is therefore the real assertion -- an
    /// unrecovered session would also finish, just not until the interrupt cleaned it up.
    #[test]
    fn a_missed_stop_edge_is_recovered_by_the_recheck() {
        let (tx, rx) = script(vec![(BLIP, Event::Started), (SETTLE * 3, Event::Interrupt)]);

        let stopped = tx.clone();
        let calls = AtomicUsize::new(0);
        // Two re-checks still lose the race, and the third catches up. What it does then is
        // what the watcher does on hardware: it emits the edge itself rather than returning
        // it, so the loop handles an ordinary `Stopped` and needs no second path.
        let recheck = move || {
            if calls.fetch_add(1, Ordering::SeqCst) < 2 {
                return true;
            }
            let _ = stopped.send(Event::Stopped);
            false
        };

        let mut capture = FakeCapture {
            clock: rx.clock(),
            ..FakeCapture::default()
        };
        run(&rx, &mut capture, &recheck, false);

        assert_eq!(capture.calls, ["start", "finish"]);
        let finished = capture
            .finished_at
            .expect("the session was never finalized");
        assert!(
            finished < SETTLE * 3,
            "the interrupt ended this session after {finished:?}, not the recheck"
        );
    }

    /// The defect this ticket exists for: `AVAudioEngine` binds its input node to whatever
    /// device was default at start, so a swap mid-session leaves the microphone track silently
    /// receiving nothing for the rest of the meeting. Two sessions is the answer -- each with
    /// its own sample rate in its own WAV header, and its own mic/speaker lag for `transcribe`
    /// to measure.
    #[test]
    fn a_device_change_while_recording_splits_the_session() {
        let (_tx, rx) = script(vec![
            (BLIP, Event::Started),
            (BLIP, Event::InputDeviceChanged),
            (BLIP, Event::Stopped),
            (SETTLE, Event::Interrupt),
        ]);

        let mut capture = FakeCapture::default();
        run(&rx, &mut capture, &|| true, false);

        assert_eq!(capture.calls, ["start", "finish", "start", "finish"]);
    }

    /// The guard on that restart: a swap in the same breath as the call ending must not open a
    /// session for a call that is over. The level, recomputed from the world, is what decides.
    #[test]
    fn a_device_change_does_not_reopen_a_session_for_a_call_that_ended() {
        let (_tx, rx) = script(vec![
            (BLIP, Event::Started),
            (BLIP, Event::InputDeviceChanged),
            (SETTLE, Event::Interrupt),
        ]);

        let mut capture = FakeCapture::default();
        run(&rx, &mut capture, &|| false, false);

        assert_eq!(capture.calls, ["start", "finish"]);
    }

    /// A swap between calls is nothing to do -- the next session opens the input device afresh
    /// -- and above all it must not end the recorder, which is what unplugging a pair of
    /// headphones would cost if this event fell into the idle wait's interrupt arm.
    #[test]
    fn a_device_change_while_idle_does_not_start_a_session() {
        let (_tx, rx) = script(vec![
            (BLIP, Event::InputDeviceChanged),
            (SETTLE, Event::Interrupt),
        ]);

        let mut capture = FakeCapture::default();
        run(&rx, &mut capture, &|| true, false);

        assert!(capture.calls.is_empty(), "{:?}", capture.calls);
        // "Returned early" and "returned on the interrupt" are indistinguishable from an empty
        // call log alone, and the first of those is the recorder exiting on a device swap.
        assert!(
            rx.elapsed() >= SETTLE,
            "the loop returned on the device change, not on the interrupt"
        );
    }

    /// A device caught mid-swap is one of the transient failures the start retry exists for, so
    /// the change arriving during it is a reason to try again at once rather than to give up.
    #[test]
    fn a_device_change_during_a_start_retry_keeps_retrying() {
        let (_tx, rx) = script(vec![
            (BLIP, Event::Started),
            // Queued immediately, so it is waiting when the first failed start reaches the
            // retry wait; a delay near `retry` would race the timeout instead.
            (Duration::ZERO, Event::InputDeviceChanged),
            (SETTLE, Event::Stopped),
            (SETTLE, Event::Interrupt),
        ]);

        let mut capture = FakeCapture {
            failing_starts: 1,
            ..FakeCapture::default()
        };
        run(&rx, &mut capture, &|| true, false);

        assert_eq!(capture.calls, ["start", "start", "finish"]);
    }

    /// The defect this ticket exists for: an input tap can stop delivering buffers with the
    /// default device exactly where it was -- the device reconfigured its rate, something took
    /// it exclusively, the machine slept -- and no notification says so. The frame count
    /// standing still is what says so, and the answer is the same split a device change gets.
    ///
    /// Nothing in this script delivers a stop edge before the interrupt, which is the point:
    /// only the stall check can end the first session, so *when* it was finalized is the real
    /// assertion. An undetected stall would also finish, just not until the interrupt.
    #[test]
    fn a_stalled_microphone_splits_the_session() {
        let (_tx, rx) = script(vec![(BLIP, Event::Started), (SETTLE * 3, Event::Interrupt)]);

        let mut capture = FakeCapture {
            stalling_sessions: 1,
            clock: rx.clock(),
            ..FakeCapture::default()
        };
        run(&rx, &mut capture, &|| true, false);

        assert_eq!(capture.calls, ["start", "finish", "start", "finish"]);
        let finished = capture
            .finished_at
            .expect("the first session was never finalized");
        assert!(
            finished < SETTLE * 3,
            "the interrupt ended this session after {finished:?}, not the stall check"
        );
    }

    /// The guard on that restart, same as the device-change one: a mic that dies in the same
    /// breath as the call ending must not open a session for a call that is over.
    #[test]
    fn a_stalled_microphone_does_not_reopen_a_session_for_a_call_that_ended() {
        let (_tx, rx) = script(vec![(BLIP, Event::Started), (SETTLE, Event::Interrupt)]);

        let mut capture = FakeCapture {
            stalling_sessions: 1,
            ..FakeCapture::default()
        };
        run(&rx, &mut capture, &|| false, false);

        assert_eq!(capture.calls, ["start", "finish"]);
    }

    /// The false-positive guard at loop level: a session spanning many re-check intervals with
    /// a live microphone is one session. A quiet stretch of a meeting looks exactly like this,
    /// because a live tap delivers silence as samples.
    #[test]
    fn a_live_microphone_is_never_mistaken_for_a_stalled_one() {
        let (_tx, rx) = script(vec![
            (BLIP, Event::Started),
            // Ten re-check intervals of recording before the call ends.
            (SETTLE, Event::Stopped),
            (SETTLE, Event::Interrupt),
        ]);

        let mut capture = FakeCapture {
            stalling_sessions: 0,
            ..FakeCapture::default()
        };
        run(&rx, &mut capture, &|| true, false);

        assert_eq!(capture.calls, ["start", "finish"]);
        assert!(
            capture.mic_stalled_calls > 0,
            "the stall check never ran, so this proves nothing"
        );
    }

    /// Asking a capture with no session whether its microphone is dead is a bug shape worth a
    /// test rather than a comment.
    #[test]
    fn a_stall_is_never_asked_about_while_idle() {
        // `SETTLE` is ten re-check intervals, so an idle path that asked at all is caught here
        // several times over.
        let (_tx, rx) = script(vec![
            (SETTLE, Event::Started),
            (BLIP, Event::Stopped),
            (SETTLE, Event::Interrupt),
        ]);

        let mut capture = FakeCapture::default();
        run(&rx, &mut capture, &|| true, false);

        assert_eq!(capture.calls, ["start", "finish"]);
        assert_eq!(
            capture.mic_stalled_before_the_first_session,
            Some(0),
            "the idle wait asked a capture with no session whether its microphone was dead"
        );
    }

    /// Nothing is recomputed until there is a session to protect.
    ///
    /// The re-check is a safety net for a lost *release* edge, not the detection mechanism:
    /// start edges arrive from listeners, and polling an idle machine would cost a walk of
    /// every audio process object every couple of seconds for nothing.
    #[test]
    fn the_idle_wait_never_rechecks() {
        // `SETTLE` is ten re-check intervals, so an idle path that polled at all would be
        // caught here several times over.
        let (_tx, rx) = script(vec![
            (SETTLE, Event::Started),
            (BLIP, Event::Stopped),
            (SETTLE, Event::Interrupt),
        ]);

        let mut capture = FakeCapture::default();
        let rechecks = Arc::clone(&capture.rechecks);
        run(
            &rx,
            &mut capture,
            &|| {
                rechecks.fetch_add(1, Ordering::SeqCst);
                true
            },
            false,
        );

        assert_eq!(capture.calls, ["start", "finish"]);
        assert_eq!(
            capture.rechecks_before_the_first_session,
            Some(0),
            "the idle wait recomputed the activity level"
        );
    }

    // ---- overrun notice ----

    /// A clock that starts `first` seconds past the 11:00Z end `meeting_of` uses and moves on
    /// `per_call` seconds each time the loop reads it.
    fn clock_past_the_end(first: i64, per_call: i64) -> impl Fn() -> jiff::Timestamp {
        let calls = Cell::new(0_i64);
        move || {
            let n = calls.get();
            calls.set(n + 1);
            let end: jiff::Timestamp = "2026-08-15T11:00:00Z".parse().unwrap();
            end + jiff::SignedDuration::from_secs(first + n * per_call)
        }
    }

    /// Like `run_noted`, on a caller-supplied wall clock.
    fn run_noted_at(
        rx: &Script,
        capture: &mut FakeCapture,
        now: &dyn Fn() -> jiff::Timestamp,
    ) -> Vec<Note> {
        let mut noted = Noted::default();
        record_loop(rx, capture, &|| true, now, false, LOOP_TIMING, &mut noted);
        noted.notes
    }

    fn one_call() -> (Sender, Script) {
        script(vec![
            (BLIP, Event::Started),
            (SETTLE, Event::Stopped),
            (SETTLE, Event::Interrupt),
        ])
    }

    fn overruns(notes: &[Note]) -> Vec<&Note> {
        notes
            .iter()
            .filter(|n| matches!(n, Note::Overrun { .. }))
            .collect()
    }

    fn standup_chosen() -> Option<Offered> {
        let m = meeting_of("A", "Standup");
        Some(Offered {
            meetings: vec![m.clone()],
            chosen: Some(m),
        })
    }

    fn mic_holder(identity: &str, why: Option<&str>) -> super::MicHolderText {
        super::MicHolderText {
            identity: identity.to_owned(),
            not_counted_because: why.map(str::to_owned),
        }
    }

    #[test]
    fn no_overrun_notice_before_the_meeting_end_plus_grace() {
        // 119 seconds past the end: inside the grace, so silent.
        let (_tx, rx) = one_call();
        let mut capture = FakeCapture {
            candidates: standup_chosen(),
            ..FakeCapture::default()
        };
        let notes = run_noted_at(&rx, &mut capture, &clock_past_the_end(119, 0));
        assert!(overruns(&notes).is_empty());

        // And the default test clock, inside the meeting itself.
        let (_tx, rx) = one_call();
        let mut capture = FakeCapture {
            candidates: standup_chosen(),
            ..FakeCapture::default()
        };
        assert!(overruns(&run_noted(&rx, &mut capture, &|| true, false)).is_empty());
    }

    #[test]
    fn a_session_that_outlives_its_meeting_names_the_holders_keeping_it_alive() {
        let (_tx, rx) = one_call();
        let mut capture = FakeCapture {
            candidates: standup_chosen(),
            holders: vec![
                mic_holder("pid=9848 exe=/Users/j/mic-hold", None),
                mic_holder("pid=1 exe=/usr/bin/meethook", Some("our own capture")),
            ],
            ..FakeCapture::default()
        };
        let notes = run_noted_at(&rx, &mut capture, &clock_past_the_end(720, 0));
        let found = overruns(&notes);
        assert_eq!(
            found.len(),
            1,
            "a steady clock announces once, not every tick"
        );
        assert!(!found[0].to_stderr());
        assert_eq!(
            found[0].composed(),
            "Recording has run 12m past the end of \"Standup\" and will not stop on its own. Press Ctrl-C to stop.\n\
             \x20 holding   pid=9848 exe=/Users/j/mic-hold\n\
             \x20 holding   pid=1 exe=/usr/bin/meethook   <- excluded: our own capture\n"
        );
    }

    #[test]
    fn an_overrun_is_announced_again_only_after_another_step() {
        let (_tx, rx) = one_call();
        let mut capture = FakeCapture {
            candidates: standup_chosen(),
            ..FakeCapture::default()
        };
        // 120s, 270s, 420s, 570s, 720s ...: only the crossing and each 300s of growth speak.
        let notes = run_noted_at(&rx, &mut capture, &clock_past_the_end(120, 150));
        let overs: Vec<u64> = overruns(&notes)
            .iter()
            .map(|n| match n {
                Note::Overrun { over, .. } => over.as_secs(),
                _ => unreachable!(),
            })
            .collect();
        assert!(overs.len() >= 3, "several ticks pass: {overs:?}");
        assert_eq!(overs[..3], [120, 420, 720]);
    }

    #[test]
    fn the_overrun_does_not_follow_the_recorder_into_the_next_session() {
        let later = meeting_of("B", "Retro");
        let later = Meeting::new(
            later.event_id.clone(),
            later.title.clone(),
            "Work".to_owned(),
            "2026-08-15T11:00:00Z".parse().unwrap(),
            "2026-08-15T12:00:00Z".parse().unwrap(),
        );
        let (_tx, rx) = script(vec![
            (BLIP, Event::Started),
            (SETTLE, Event::Stopped),
            (SETTLE, Event::Started),
            (SETTLE, Event::Stopped),
            (SETTLE, Event::Interrupt),
        ]);
        let mut capture = FakeCapture {
            candidates: standup_chosen(),
            later_candidates: [Offered {
                meetings: vec![later.clone()],
                chosen: Some(later),
            }]
            .into_iter()
            .collect(),
            ..FakeCapture::default()
        };
        // 11:10Z: past the first meeting, inside the second.
        let notes = run_noted_at(&rx, &mut capture, &clock_past_the_end(600, 0));
        let sequence: Vec<&str> = notes
            .iter()
            .filter_map(|n| match n {
                Note::Overrun { .. } => Some("overrun"),
                Note::MeetingOffered { .. } => Some("session"),
                _ => None,
            })
            .collect();
        assert_eq!(sequence, ["session", "overrun", "session"]);
    }

    #[test]
    fn a_hand_pick_moves_the_deadline_the_session_is_measured_against() {
        let later = Meeting::new(
            "B".to_owned(),
            "Retro".to_owned(),
            "Work".to_owned(),
            "2026-08-15T11:00:00Z".parse().unwrap(),
            "2026-08-15T12:00:00Z".parse().unwrap(),
        );
        let (_tx, rx) = script(vec![
            (BLIP, Event::Started),
            (BLIP / 4, Event::MeetingPicked("B".to_owned())),
            (SETTLE, Event::Stopped),
            (SETTLE, Event::Interrupt),
        ]);
        let mut capture = FakeCapture {
            candidates: Some(Offered {
                meetings: vec![meeting_of("A", "Standup"), later],
                chosen: Some(meeting_of("A", "Standup")),
            }),
            ..FakeCapture::default()
        };
        let notes = run_noted_at(&rx, &mut capture, &clock_past_the_end(600, 0));
        assert!(
            overruns(&notes).is_empty(),
            "10 minutes past A's end is inside B"
        );
    }

    #[test]
    fn a_session_with_no_attached_meeting_reports_no_overrun() {
        let (_tx, rx) = one_call();
        let mut capture = FakeCapture::default();
        let notes = run_noted_at(&rx, &mut capture, &clock_past_the_end(7200, 0));
        assert!(overruns(&notes).is_empty());
    }

    #[test]
    fn the_overrun_block_says_plainly_when_the_trigger_names_no_holder() {
        assert_eq!(
            super::overrun_lines("Standup", Duration::from_secs(3840), &[], None),
            "Recording has run 1h04m past the end of \"Standup\" and will not stop on its own.\n\
             \x20 holding   none reported by the trigger"
        );
        assert_eq!(super::overrun_figure(Duration::from_secs(45)), "45s");
        assert_eq!(super::overrun_figure(Duration::from_secs(3599)), "59m");
        assert_eq!(super::overrun_figure(Duration::from_secs(3600)), "1h00m");
    }

    /// The plain mode's guarantee, pinned: every composer produces the pre-interface literal
    /// verbatim. This suite is what makes AC #4 a test rather than a review -- a rewording
    /// that slipped into a composer fails here instead of showing up in a user's scrollback.
    #[test]
    fn the_composers_reproduce_the_pre_interface_literals_verbatim() {
        let id = SessionId::parse("20260809-052600").unwrap();
        let dir = std::path::Path::new("/tmp/meethook/sessions/20260809-052600");

        // The stream class first: the faults and the diagnostics go to stderr, everything
        // the user reads goes to stdout.
        assert!(!Note::CalendarProblem(String::new()).to_stderr());
        assert!(!Note::Watching.to_stderr());
        assert!(!Note::AlreadyActive.to_stderr());
        assert!(
            !Note::SessionStarted {
                id: id.clone(),
                dir: dir.to_path_buf(),
                mic_rate: 48_000,
                mic_channels: 1,
                speaker_rate: 44_100,
            }
            .to_stderr()
        );
        assert!(!Note::DeviceChanged.to_stderr());
        assert!(!Note::MicStalled.to_stderr());
        assert!(!Note::Stopping.to_stderr());
        assert!(!Note::NoNewSession.to_stderr());
        // Stdout class: a notice the user is meant to read, and `refusals() == 0` in the
        // hung-up-terminal test depends on it not being a fault.
        assert!(
            !Note::Overrun {
                title: "Standup".to_owned(),
                end: "2026-08-15T11:00:00Z".parse().unwrap(),
                over: Duration::from_secs(45 * 60),
                holders: vec![],
            }
            .to_stderr()
        );
        assert!(
            !Note::Recorded {
                id: id.clone(),
                mic_secs: 1.0,
                speaker_secs: 2.0,
                dir: dir.to_path_buf(),
                meeting: None,
                cleared: false,
            }
            .to_stderr()
        );
        assert!(Note::GivingUp(3).to_stderr());
        assert!(Note::BeginFailed(String::new()).to_stderr());
        assert!(Note::FinishFailed(String::new()).to_stderr());
        assert!(Note::ActivityDebug(String::new()).to_stderr());

        // Then the wording itself, byte for byte.
        assert_eq!(
            Note::Watching.composed(),
            "Watching the default microphone. Press Ctrl-C to stop.\n"
        );
        assert_eq!(
            Note::AlreadyActive.composed(),
            "A microphone is already in use; recording immediately.\n"
        );
        assert_eq!(Note::Stopping.composed(), "Stopping...\n");
        assert_eq!(
            Note::NoNewSession.composed(),
            "That call has ended as well, so no new session was opened.\n"
        );
        assert_eq!(
            Note::DeviceChanged.composed(),
            format!("{DEVICE_CHANGED}\n")
        );
        assert_eq!(Note::MicStalled.composed(), format!("{MIC_STALLED}\n"));
        assert_eq!(
            Note::GivingUp(5).composed(),
            "Giving up on this call after 5 attempts; still watching.\n"
        );

        assert_eq!(session_id_line(&id), "Session 20260809-052600");
        assert_eq!(
            session_dir_line(dir.display()),
            "  /tmp/meethook/sessions/20260809-052600"
        );
        assert_eq!(
            mic_line(48_000, 1),
            "  mic       48000 Hz, 1 channel(s) reported by the input device"
        );
        assert_eq!(speaker_line(44_100), "  speaker   44100 Hz");

        assert_eq!(
            Note::SessionStarted {
                id: id.clone(),
                dir: dir.to_path_buf(),
                mic_rate: 48_000,
                mic_channels: 1,
                speaker_rate: 44_100,
            }
            .composed(),
            "Session 20260809-052600\n  /tmp/meethook/sessions/20260809-052600\n  mic       48000 Hz, 1 channel(s) reported by the input device\n  speaker   44100 Hz\nRecording... press Ctrl-C to stop.\n"
        );

        assert_eq!(
            recorded_lines(&id, 7.5, 7.5, dir.display(), None, false),
            "Recorded 20260809-052600 (7.5s mic, 7.5s speaker) to /tmp/meethook/sessions/20260809-052600\n"
        );
        assert_eq!(
            Note::Recorded {
                id: id.clone(),
                mic_secs: 7.5,
                speaker_secs: 7.5,
                dir: dir.to_path_buf(),
                meeting: None,
                cleared: false,
            }
            .composed(),
            recorded_lines(&id, 7.5, 7.5, dir.display(), None, false)
        );
    }

    /// `Recorded` carries only the meeting clause, never the meeting's other fields.
    ///
    /// Attendee names and addresses are written to `session.json` for speaker identification
    /// and are deliberately never printed: the note holds a [`super::MeetingLabel`] projection,
    /// so the assertion below can hold at all, and it pins the clause shape both presenters
    /// render.
    #[test]
    fn the_recorded_block_carries_only_the_meeting_clause() {
        use meethook_session::{Attendee, AttendeeStatus, Meeting};

        let meeting = Meeting::new(
            "EVENT-ABC".to_owned(),
            "Incident review".to_owned(),
            "Work".to_owned(),
            "2026-08-15T10:00:00Z".parse().unwrap(),
            "2026-08-15T11:00:00Z".parse().unwrap(),
        )
        .with_people(
            Some(Attendee {
                name: Some("Alan Turing".to_owned()),
                email: Some("alan@example.com".to_owned()),
                status: AttendeeStatus::Accepted,
                is_you: false,
            }),
            vec![Attendee {
                name: Some("Grace Hopper".to_owned()),
                email: Some("grace@example.com".to_owned()),
                status: AttendeeStatus::Accepted,
                is_you: true,
            }],
        )
        .with_invite(
            None,
            Some("Babbage Room".to_owned()),
            Some("Dial-in 555-0100, passcode 481516".to_owned()),
        );

        let id = SessionId::parse("20260809-052600").unwrap();
        let dir = std::path::Path::new("/tmp/meethook/sessions/20260809-052600");
        let label = super::MeetingLabel::from(&meeting);
        let block = recorded_lines(&id, 7.5, 7.5, dir.display(), Some(&label), false);

        // The clause, and only the clause: title plus caveat if the fit is weak.
        assert!(block.contains("  meeting   Incident review"), "{block}");
        for secret in [
            "Grace",
            "Hopper",
            "grace@example.com",
            "Alan",
            "Turing",
            "@",
            "Babbage",
            "Dial-in",
            "481516",
        ] {
            assert!(
                !block.contains(secret),
                "the finish block leaks {secret:?}: {block}"
            );
        }
    }

    /// Which presenter a run gets, given `--plain` and what the streams are attached to.
    ///
    /// AC #1, decidable with no terminal: a pipe on either end keeps driven runs on the line
    /// output, `--plain` forces it on a real terminal, and only an attached run without the
    /// flag opens the interface.
    const STREAMS: [Tty; 4] = [
        Tty {
            stdin: false,
            stdout: false,
        },
        Tty {
            stdin: true,
            stdout: false,
        },
        Tty {
            stdin: false,
            stdout: true,
        },
        Tty {
            stdin: true,
            stdout: true,
        },
    ];
    const ATTACHED: Tty = Tty {
        stdin: true,
        stdout: true,
    };

    #[test]
    fn a_pipe_on_either_end_is_the_lines() {
        for tty in STREAMS.iter().filter(|t| !t.is_attached()) {
            assert_eq!(presenter(false, *tty), Presenter::Lines);
            assert_eq!(presenter(true, *tty), Presenter::Lines);
        }
    }

    #[test]
    fn plain_forces_the_lines_even_on_a_terminal() {
        assert_eq!(presenter(true, ATTACHED), Presenter::Lines);
    }

    #[test]
    fn an_attached_run_without_plain_is_the_screen() {
        assert_eq!(presenter(false, ATTACHED), Presenter::Screen);
    }

    // --- refusing a second instance -------------------------------------------------------

    /// The whole point of the refusal is that a user can act on it: which process to quit, and
    /// where it came from.
    #[test]
    fn a_refusal_names_the_instance_it_lost_to() {
        let holder = Holder {
            pid: Some(4242),
            argv: Some("/nix/store/abc-meethook-0.4.0/bin/meethook record".to_string()),
            started: Some("2026-09-10T14:02:11+02:00[Europe/Berlin]".parse().unwrap()),
        };
        let text = refusal(&Paths::new("/Users/you/meethook"), &holder);

        assert!(
            text.starts_with("meethook record cannot start:"),
            "the first line has to say what could not start, as every other startup refusal does: {text}"
        );
        assert!(
            text.contains("/Users/you/meethook/record.lock is held by pid 4242"),
            "{text}"
        );
        assert!(
            text.contains("started 2026-09-10 14:02:11 +02:00"),
            "{text}"
        );
        assert!(
            text.contains("started as: /nix/store/abc-meethook-0.4.0/bin/meethook record"),
            "{text}"
        );
        assert!(text.contains("Deleting record.lock does not"), "{text}");
    }

    /// A holder that published nothing still gets a refusal -- but one that says so, because a
    /// made-up pid would send the user to kill a stranger's process.
    #[test]
    fn a_refusal_says_unknown_rather_than_guessing() {
        let text = refusal(
            &Paths::new("/tmp/meethook"),
            &Holder {
                pid: None,
                argv: None,
                started: None,
            },
        );

        assert!(text.contains("whose pid is unknown"), "{text}");
        assert!(!text.contains("pid 0"), "{text}");
        assert!(!text.contains("started as:"), "{text}");
        assert!(!text.contains("started "), "{text}");
    }

    /// Without `features = ["termination"]` on the root workspace's ctrlc declaration
    /// (`Cargo.toml` in this repo's root), `kill <pid>` -- or a hangup on the controlling
    /// terminal -- kills `record` mid-recording with the mic still claimed: ctrlc then
    /// registers SIGINT only, and SIGTERM/SIGHUP keep their default disposition, so the
    /// quit path above never runs and nothing else in the suite notices. That single
    /// Cargo.toml word is the whole mechanism, so this test reads the kernel's
    /// dispositions back after installing a handler exactly the way `record` does.
    ///
    /// Feature resolution does not hide this anywhere: `crates/meethook-record` roots its
    /// own workspace (it is excluded from this one) and does not depend on ctrlc at all, so
    /// nothing there could shadow this declaration even if it wanted to -- `cargo tree -e
    /// features -i ctrlc` shows the root's declaration as the only decider, which is why
    /// the guard lives here rather than beside the handler's macOS-only call site.
    ///
    /// `set_handler` installs the sigaction handlers synchronously, before it returns --
    /// `init_and_set_handler` calls `platform::init_os_handler` first and only spawns a
    /// thread afterward, to wait on delivered signals -- so the dispositions below are
    /// already set by the time this line returns. The poll below is defensive margin
    /// against a future ctrlc version changing that ordering, not evidence of a race today.
    /// nextest gives each test its own process -- ctrlc's one-handler-per-process rule costs
    /// nothing here -- and ctrlc builds on Linux too, so the guard runs on both CI matrix
    /// OSes without a microphone, a TCC grant, or a pty.
    #[test]
    fn sigterm_and_sighup_are_handled_so_a_kill_reaches_the_quit_path() {
        ctrlc::set_handler(|| {}).expect("ctrlc refused to install its handler");

        /// The process's current disposition for `sig`, read back without changing it
        /// (a null `act` makes `sigaction` query-only).
        fn disposition(sig: libc::c_int) -> usize {
            let mut old: libc::sigaction = unsafe { std::mem::zeroed() };
            let rc = unsafe { libc::sigaction(sig, std::ptr::null(), &mut old) };
            assert_eq!(rc, 0, "querying the disposition of signal {sig} failed");
            old.sa_sigaction
        }

        let deadline = Instant::now() + Duration::from_secs(1);
        for (name, sig) in [("SIGTERM", libc::SIGTERM), ("SIGHUP", libc::SIGHUP)] {
            loop {
                let d = disposition(sig);
                if d != libc::SIG_DFL && d != libc::SIG_IGN {
                    break;
                }
                assert!(
                    Instant::now() < deadline,
                    "{name} is still {d:#x}: ctrlc installed no handler for it, which \
                     means the shipped binary was linked without ctrlc's `termination` \
                     feature (root Cargo.toml). A kill or hangup would then take the \
                     default disposition -- instant death mid-recording, no finalize, \
                     mic left claimed.",
                );
                thread::sleep(Duration::from_millis(5));
            }
        }
    }
}
