//! What the menu shows, decided without AppKit.
//!
//! [`MenuModel`] folds what happens -- a run starting and ending, the notes it says, a stop being
//! asked for -- and [`MenuModel::view`] says what the menu should read. The shell paints that and
//! decides nothing, so everything worth testing is here.
//!
//! The run's own sentences (`Note::composed`, `RunStatus::notice`) are written for a terminal and
//! mention Ctrl-C, so the menu has short words of its own.

use std::time::{Duration, Instant};

use crate::record::{MEETING_CLEARED_CLAUSE, Note, OVERRUN_GRACE, overrun_figure};
use crate::record_status::{Phase, RunStatus, format_elapsed};

use super::transcribe::{JobEnd, Progress};

/// Which macOS grants recording lacks.
///
/// A bin-crate mirror of `meethook_record::MissingPermissions`, which is macOS-only: this module
/// compiles and is tested everywhere, so it cannot name the record crate. `run.rs`, which is
/// macOS-only, converts.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct MissingPermissions {
    pub screen_recording: bool,
    pub microphone: bool,
}

/// How a run ended.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum RunEnd {
    /// It was asked to.
    Clean,
    /// It never began: another process is recording into this data directory.
    LockTaken { pid: Option<u32> },
    /// It never began: macOS has not granted what recording needs.
    Permissions(MissingPermissions),
    /// It could not start, or it broke.
    Failed(String),
}

/// Which System Settings pane a missing grant is fixed in.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Pane {
    ScreenRecording,
    Microphone,
}

impl Pane {
    pub fn url(self) -> &'static str {
        match self {
            Pane::ScreenRecording => {
                "x-apple.systempreferences:com.apple.preference.security?Privacy_ScreenCapture"
            }
            Pane::Microphone => {
                "x-apple.systempreferences:com.apple.preference.security?Privacy_Microphone"
            }
        }
    }
}

/// Where the app stands as a login item, read from the system each time it is shown: nothing is
/// stored here, so a change made in System Settings shows up the next time the menu is painted.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum LoginItem {
    Off,
    On,
    /// Registered, but the user has not approved it in System Settings.
    NeedsApproval,
    /// Not running from an installed .app, so there is nothing to register.
    Unavailable,
}

impl LoginItem {
    pub fn title(self) -> &'static str {
        match self {
            LoginItem::Off | LoginItem::On => "Launch at Login",
            LoginItem::NeedsApproval => "Launch at Login (approve in System Settings)",
            LoginItem::Unavailable => "Launch at Login (needs the installed app)",
        }
    }

    pub fn checked(self) -> bool {
        self == LoginItem::On
    }

    pub fn enabled(self) -> bool {
        self != LoginItem::Unavailable
    }

    /// Records `now` as what is on screen and returns it only if that differs from what was
    /// painted before (or nothing was painted yet), so the caller touches AppKit only on a change.
    pub fn to_paint(painted: &mut Option<LoginItem>, now: LoginItem) -> Option<LoginItem> {
        (painted.replace(now) != Some(now)).then_some(now)
    }
}

/// The longest one-line problem the menu shows, in characters.
const PROBLEM_CHARS: usize = 80;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Icon {
    Off,
    Listening,
    Recording,
    Busy,
}

/// Everything the menu shows. Comparable, so the shell repaints only on a change.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct MenuView {
    pub headline: String,
    /// Why nothing is being listened for, when that was not the user's choice.
    pub detail: Option<String>,
    /// What to do about a missing grant, under `detail`.
    pub hint: Option<String>,
    /// The pane "Open System Settings" opens: set exactly when a grant is missing.
    pub settings_pane: Option<Pane>,
    /// The latest start or finish failure, in one line. Outlives the run that had it, until the
    /// next run starts.
    pub trouble: Option<String>,
    /// That the live session is past its meeting's end, and by how much.
    pub overrun: Option<String>,
    pub icon: Icon,
    pub start_stop: StartStop,
    pub start_stop_enabled: bool,
    /// Stop This Recording is shown (and enabled) only while a session is recording; the two
    /// items below never show together, and with neither the menu has no per-recording item.
    pub stop_recording_enabled: bool,
    /// Resume Recording takes Stop This Recording's place after a hand stop while the call is
    /// still up.
    pub resume_recording_enabled: bool,
    pub meeting: MeetingView,
    pub transcribe: TranscribeView,
}

/// What the transcription part of the menu says. Independent of the recorder's part: a failed
/// transcription never changes the headline, the icon or what Start/Stop does.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct TranscribeView {
    /// "3 sessions to transcribe", "Nothing to transcribe".
    pub pending_line: String,
    /// The session, phase and percent of a running job.
    pub progress_line: Option<String>,
    /// How long ago a running job last said anything, once that is long enough to worry about.
    pub stalled_line: Option<String>,
    /// Why the last job did not finish.
    pub failure_line: Option<String>,
    /// Said when another meethook command holds the write lock.
    pub lock_note: Option<String>,
    pub action: TranscribeAction,
    pub action_enabled: bool,
    pub cancel_enabled: bool,
    /// Whether a job is running, which is when Cancel is shown.
    pub running: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum TranscribeAction {
    Transcribe,
    Retry,
}

impl TranscribeAction {
    pub fn label(self) -> &'static str {
        match self {
            TranscribeAction::Transcribe => "Transcribe Now",
            TranscribeAction::Retry => "Retry Transcription",
        }
    }
}

/// How long a job may be silent before the menu says so. The child speaks at least every five
/// seconds while it works (`meethook_transcribe::progress`), so six heartbeats is not a pause.
const STALLED_AFTER: Duration = Duration::from_secs(30);

/// Whether a transcription is under way. Separate from [`RunState`] on purpose.
enum TranscribeState {
    Idle,
    Running(Box<TranscribeLive>),
    Failed(String),
}

struct TranscribeLive {
    /// `(index, total, id)` of the session being worked on.
    session: Option<(usize, usize, String)>,
    label: String,
    percent: Option<u64>,
    /// When the child last said anything, even a line this version cannot read.
    last_heard: Instant,
    cancelling: bool,
}

/// The longest title the menu shows whole, in characters.
const TITLE_CHARS: usize = 48;

/// The live session's meeting, as the menu may show it.
///
/// Titles and the fit's caveat only. Attendees, the calendar's name, times and invite contents
/// have no field here, so they cannot reach the menu (decision-008 keeps names to the TUI's
/// roster pane).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct MeetingView {
    /// The line saying what is attached. `None` hides the whole section: no session is recording.
    pub current: Option<String>,
    pub offers: Vec<OfferRow>,
    /// Said, disabled, in place of the offers when there are none.
    pub empty_note: Option<String>,
    pub can_remove: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct OfferRow {
    pub title: String,
    /// How a click addresses the offer to the run. Never rendered.
    pub event_id: String,
    pub checked: bool,
}

/// `text` cut to `max` characters, with an ellipsis marking a cut.
fn shorten(text: &str, max: usize) -> String {
    if text.chars().count() <= max {
        return text.to_owned();
    }
    let kept: String = text.chars().take(max.saturating_sub(1)).collect();
    format!("{}…", kept.trim_end())
}

/// Which of the two things the one start/stop item does.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum StartStop {
    Start,
    Stop,
}

impl StartStop {
    pub fn label(self) -> &'static str {
        match self {
            StartStop::Start => "Start Listening",
            StartStop::Stop => "Stop Listening",
        }
    }
}

/// Whether there is a run, and how far along it is.
enum RunState {
    /// No run, and how the last one ended. The menu explains every ending but a clean one.
    Off(RunEnd),
    On(Box<Live>),
}

/// The run under way. Built afresh for each run, so nothing of one shows through in the next.
#[derive(Default)]
struct Live {
    status: RunStatus,
    /// When the live session opened, for the clock.
    recording_since: Option<Instant>,
    /// Whether the run has said anything yet. Until it has, it is checking permissions and can
    /// have recorded nothing.
    heard: bool,
    /// Whether it was asked to end.
    stopping: bool,
}

pub(crate) struct MenuModel {
    run: RunState,
    /// The latest failure note of this run or the last, see [`MenuView::trouble`].
    trouble: Option<String>,
    transcribe: TranscribeState,
    /// How many sessions wait for a transcript.
    pending: usize,
    /// Another command holds the write lock: `Some(pid)` if it said who.
    write_lock_held: Option<Option<u32>>,
}

impl MenuModel {
    pub fn new() -> Self {
        MenuModel {
            run: RunState::Off(RunEnd::Clean),
            trouble: None,
            transcribe: TranscribeState::Idle,
            pending: 0,
            write_lock_held: None,
        }
    }

    pub fn pending_counted(&mut self, pending: usize) {
        self.pending = pending;
    }

    /// A transcription child was started.
    pub fn transcribe_started(&mut self, now: Instant) {
        self.transcribe = TranscribeState::Running(Box::new(TranscribeLive {
            session: None,
            label: String::new(),
            percent: None,
            last_heard: now,
            cancelling: false,
        }));
        self.write_lock_held = None;
    }

    /// The child said something, at `now`.
    pub fn transcribe_event(&mut self, progress: &Progress, now: Instant) {
        let TranscribeState::Running(live) = &mut self.transcribe else {
            return;
        };
        live.last_heard = now;
        match progress {
            Progress::SessionStarted { index, total, id } => {
                live.session = Some((*index, *total, id.clone()));
                live.label.clear();
                live.percent = None;
            }
            Progress::Phase { label, percent } => {
                live.label = label.clone();
                live.percent = Some(*percent);
            }
            Progress::Download { name, done, total } => {
                live.label = format!("downloading {name}");
                live.percent = done
                    .saturating_mul(100)
                    .checked_div(*total)
                    .map(|p| p.min(100));
            }
            Progress::SessionFinished
            | Progress::SessionFailed { .. }
            | Progress::SessionSkipped => {
                live.label.clear();
                live.percent = None;
            }
            Progress::RunFinished { .. } | Progress::RunFailed { .. } | Progress::Heard => {}
        }
    }

    /// Cancel was clicked; the job ends when the shell has killed it.
    pub fn transcribe_cancelling(&mut self) {
        if let TranscribeState::Running(live) = &mut self.transcribe {
            live.cancelling = true;
        }
    }

    pub fn transcribe_ended(&mut self, end: JobEnd) {
        self.transcribe = match end {
            JobEnd::Finished { failed: 0, .. } | JobEnd::Cancelled => TranscribeState::Idle,
            JobEnd::Finished { failed, .. } => TranscribeState::Failed(format!(
                "{failed} {} failed to transcribe",
                if failed == 1 { "session" } else { "sessions" }
            )),
            JobEnd::Failed(message) => TranscribeState::Failed(shorten(
                message.lines().next().unwrap_or("Transcription failed"),
                PROBLEM_CHARS,
            )),
        };
    }

    pub fn transcribe_running(&self) -> bool {
        matches!(self.transcribe, TranscribeState::Running(_))
    }

    /// Another meethook command holds the write lock, so a transcription would be refused.
    pub fn transcribe_lock_held(&mut self, pid: Option<u32>) {
        self.write_lock_held = Some(pid);
    }

    pub fn transcribe_lock_free(&mut self) {
        self.write_lock_held = None;
    }

    pub fn transcribe_view(&self, now: Instant) -> TranscribeView {
        let pending_line = match self.pending {
            0 => "Nothing to transcribe".to_owned(),
            1 => "1 session to transcribe".to_owned(),
            n => format!("{n} sessions to transcribe"),
        };
        let running = self.transcribe_running();
        let lock_note = self
            .write_lock_held
            .filter(|_| !running)
            .map(|pid| match pid {
                Some(pid) => format!("Another meethook is writing (pid {pid})"),
                None => "Another meethook is writing".to_owned(),
            });
        let (progress_line, stalled_line) = match &self.transcribe {
            TranscribeState::Running(live) => {
                let silent = now.saturating_duration_since(live.last_heard);
                (
                    Some(live.progress_line()),
                    (silent > STALLED_AFTER)
                        .then(|| format!("No news for {}", format_elapsed(silent))),
                )
            }
            _ => (None, None),
        };
        let failed = matches!(self.transcribe, TranscribeState::Failed(_));
        TranscribeView {
            pending_line,
            progress_line,
            stalled_line,
            failure_line: match &self.transcribe {
                TranscribeState::Failed(message) => Some(message.clone()),
                _ => None,
            },
            action: if failed {
                TranscribeAction::Retry
            } else {
                TranscribeAction::Transcribe
            },
            action_enabled: !running && lock_note.is_none() && self.pending > 0,
            cancel_enabled: matches!(&self.transcribe, TranscribeState::Running(l) if !l.cancelling),
            lock_note,
            running,
        }
    }

    pub fn run_started(&mut self) {
        self.run = RunState::On(Box::default());
        self.trouble = None;
    }

    /// The run said something.
    pub fn note(&mut self, note: &Note, now: Instant) {
        let RunState::On(live) = &mut self.run else {
            return;
        };
        live.heard = true;
        let held = live.status.trouble.len();
        live.status.apply(note);
        if live.status.trouble.len() > held
            && let Some(line) = live.status.trouble.last().and_then(|t| t.lines().next())
        {
            self.trouble = Some(shorten(line, PROBLEM_CHARS));
        }
        if matches!(note, Note::SessionStarted { .. }) {
            live.recording_since = Some(now);
        }
    }

    /// The run was asked to end, and has not yet.
    pub fn stop_requested(&mut self) {
        if let RunState::On(live) = &mut self.run {
            live.stopping = true;
        }
    }

    pub fn run_ended(&mut self, end: RunEnd) {
        self.run = RunState::Off(end);
    }

    /// Nobody holds the recording lock any more, so the menu stops saying that somebody does.
    pub fn lock_free(&mut self) {
        if self.lock_is_taken() {
            self.run = RunState::Off(RunEnd::Clean);
        }
    }

    /// Whether the menu is saying that another recorder holds the lock.
    pub fn lock_is_taken(&self) -> bool {
        matches!(self.run, RunState::Off(RunEnd::LockTaken { .. }))
    }

    /// Whether quitting now could lose audio, so that it has to wait for the run to end.
    ///
    /// A run still checking permissions has recorded nothing, and may sit at a prompt for two
    /// minutes.
    pub fn quit_must_wait(&self) -> bool {
        matches!(&self.run, RunState::On(live) if live.heard)
    }

    pub fn view(&self, now: Instant) -> MenuView {
        self.view_at(now, jiff::Timestamp::now())
    }

    /// [`MenuModel::view`] with the wall clock given, which the overrun is measured against.
    pub fn view_at(&self, now: Instant, wall: jiff::Timestamp) -> MenuView {
        match &self.run {
            RunState::Off(end) => MenuView {
                headline: "Off".to_owned(),
                detail: match end {
                    RunEnd::Clean => None,
                    RunEnd::LockTaken { pid: Some(pid) } => {
                        Some(format!("Another meethook is recording (pid {pid})"))
                    }
                    RunEnd::LockTaken { pid: None } => {
                        Some("Another meethook is recording".to_owned())
                    }
                    // The errors a run starts with are paragraphs; their first line is the what.
                    RunEnd::Failed(message) => message.lines().next().map(str::to_owned),
                    RunEnd::Permissions(missing) => Some(permissions_detail(*missing)),
                },
                hint: matches!(end, RunEnd::Permissions(_)).then(|| PERMISSIONS_HINT.to_owned()),
                settings_pane: match end {
                    RunEnd::Permissions(missing) => Some(if missing.screen_recording {
                        Pane::ScreenRecording
                    } else {
                        Pane::Microphone
                    }),
                    _ => None,
                },
                trouble: self.trouble.clone(),
                overrun: None,
                icon: Icon::Off,
                start_stop: StartStop::Start,
                start_stop_enabled: true,
                stop_recording_enabled: false,
                resume_recording_enabled: false,
                meeting: MeetingView::default(),
                transcribe: self.transcribe_view(now),
            },
            RunState::On(live) => {
                let (headline, icon) = live.headline(now);
                MenuView {
                    headline,
                    detail: None,
                    hint: None,
                    settings_pane: None,
                    trouble: self.trouble.clone(),
                    overrun: live.overrun_line(wall),
                    icon,
                    start_stop: StartStop::Stop,
                    start_stop_enabled: !live.stopping,
                    stop_recording_enabled: !live.stopping && live.status.can_stop_session(),
                    resume_recording_enabled: !live.stopping && live.status.can_resume_recording(),
                    meeting: live.meeting_view(),
                    transcribe: self.transcribe_view(now),
                }
            }
        }
    }
}

/// What the menu says is missing. The CLI's own sentence tells the user to grant their terminal,
/// which is wrong for the app, so the menu has words of its own.
fn permissions_detail(missing: MissingPermissions) -> String {
    let mut needs = Vec::new();
    if missing.screen_recording {
        needs.push("Screen & System Audio Recording");
    }
    if missing.microphone {
        needs.push("Microphone");
    }
    format!("Meethook needs {}", needs.join(" and "))
}

/// macOS often applies a Screen Recording grant only to a process started after it, so the way
/// out is stated rather than a live re-check promised.
const PERMISSIONS_HINT: &str =
    "Grant Meethook, then Start Listening. Still failing? Quit and reopen Meethook.";

impl TranscribeLive {
    /// `[2/5] 20261123-115624 - Aligning - 42%`: session ids and phase labels only, nothing of
    /// the meeting.
    fn progress_line(&self) -> String {
        let mut parts = Vec::new();
        if let Some((index, total, id)) = &self.session {
            parts.push(format!("[{index}/{total}] {id}"));
        }
        if !self.label.is_empty() {
            let mut chars = self.label.chars();
            let label = chars
                .next()
                .map(|first| first.to_uppercase().chain(chars).collect::<String>())
                .unwrap_or_default();
            parts.push(shorten(&label, PROBLEM_CHARS));
        }
        if let Some(percent) = self.percent {
            parts.push(format!("{percent}%"));
        }
        if parts.is_empty() {
            "Starting...".to_owned()
        } else {
            parts.join(" - ")
        }
    }
}

impl Live {
    /// The overrun, by title only: holders have no place in the menu.
    fn overrun_line(&self, wall: jiff::Timestamp) -> Option<String> {
        if self.stopping || self.status.phase != Phase::Recording {
            return None;
        }
        let view = self.status.overrun.as_ref()?;
        let over = meethook_session::overrun_past(view.end, wall, OVERRUN_GRACE)?;
        Some(format!(
            "Recording is {} past the end of {} (does not stop on its own)",
            overrun_figure(over),
            shorten(&view.title, TITLE_CHARS),
        ))
    }

    /// The meeting section: empty unless a session is recording and the run is not stopping.
    fn meeting_view(&self) -> MeetingView {
        let status = &self.status;
        if self.stopping || !status.can_stop_session() {
            return MeetingView::default();
        }
        let current = if status.cleared {
            format!("Meeting: {MEETING_CLEARED_CLAUSE}")
        } else {
            match status.settled.as_ref().or(status.guess.as_ref()) {
                Some(label) => format!("Meeting: {}", label.clause()),
                None => "Meeting: none attached".to_owned(),
            }
        };
        let attached = if status.cleared {
            None
        } else {
            status.settled.as_ref().or(status.guess.as_ref())
        };
        let offers = status
            .offered
            .iter()
            .map(|offer| OfferRow {
                title: shorten(&offer.title, TITLE_CHARS),
                event_id: offer.event_id.clone(),
                checked: attached.is_some_and(|label| label.event_id == offer.event_id),
            })
            .collect::<Vec<_>>();
        MeetingView {
            current: Some(current),
            empty_note: offers.is_empty().then(|| "No meetings offered".to_owned()),
            offers,
            can_remove: status.can_clear_meeting(),
        }
    }

    fn headline(&self, now: Instant) -> (String, Icon) {
        let phase = self.status.phase;
        if self.stopping {
            let words = match phase {
                Phase::Recording | Phase::Finalizing => "Finalizing...",
                Phase::Idle | Phase::Beginning => "Stopping...",
            };
            return (words.to_owned(), Icon::Busy);
        }
        if !self.heard {
            return ("Starting...".to_owned(), Icon::Busy);
        }
        match phase {
            Phase::Idle => ("Listening".to_owned(), Icon::Listening),
            Phase::Beginning => ("Opening a session...".to_owned(), Icon::Listening),
            Phase::Recording => {
                let elapsed = self
                    .recording_since
                    .map(|since| now.saturating_duration_since(since))
                    .unwrap_or_default();
                (
                    format!("Recording {}", format_elapsed(elapsed)),
                    Icon::Recording,
                )
            }
            Phase::Finalizing => ("Finalizing...".to_owned(), Icon::Busy),
        }
    }
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use super::*;
    use crate::record_status::fixtures::{meeting_of, offer_of, recorded, started};
    use meethook_enroll::MeetingLabel;
    use meethook_session::MeetingFit;

    fn after(origin: Instant, secs: u64) -> Instant {
        origin + Duration::from_secs(secs)
    }

    /// A run that has said `notes`, the last of them at `now`.
    fn running(notes: &[Note], now: Instant) -> MenuModel {
        let mut model = MenuModel::new();
        model.run_started();
        for note in notes {
            model.note(note, now);
        }
        model
    }

    /// The whole menu for `model`, as `(headline, icon, start/stop, enabled, stop recording)`.
    fn shown(model: &MenuModel, now: Instant) -> (String, Icon, StartStop, bool, bool) {
        let view = model.view(now);
        (
            view.headline,
            view.icon,
            view.start_stop,
            view.start_stop_enabled,
            view.stop_recording_enabled,
        )
    }

    fn row(
        headline: &str,
        icon: Icon,
        start_stop: StartStop,
        enabled: bool,
        stop_recording: bool,
    ) -> (String, Icon, StartStop, bool, bool) {
        (
            headline.to_owned(),
            icon,
            start_stop,
            enabled,
            stop_recording,
        )
    }

    #[test]
    fn each_phase_has_its_headline_and_its_items() {
        use StartStop::{Start, Stop};
        let t = Instant::now();

        assert_eq!(Start.label(), "Start Listening");
        assert_eq!(Stop.label(), "Stop Listening");

        let mut m = MenuModel::new();
        assert_eq!(shown(&m, t), row("Off", Icon::Off, Start, true, false));
        assert_eq!(m.view(t).detail, None);

        m.run_started();
        assert_eq!(
            shown(&m, t),
            row("Starting...", Icon::Busy, Stop, true, false)
        );

        m.note(&Note::Watching, t);
        assert_eq!(
            shown(&m, t),
            row("Listening", Icon::Listening, Stop, true, false)
        );

        m.note(&Note::AlreadyActive, t);
        assert_eq!(
            shown(&m, t),
            row("Opening a session...", Icon::Listening, Stop, true, false)
        );

        m.note(&started(1), t);
        assert_eq!(
            shown(&m, t),
            row("Recording 00:00", Icon::Recording, Stop, true, true)
        );

        m.note(&Note::Stopping, t);
        assert_eq!(
            shown(&m, t),
            row("Finalizing...", Icon::Busy, Stop, true, false)
        );

        m.note(&recorded(1, None), t);
        m.note(&Note::Watching, t);
        assert_eq!(
            shown(&m, t),
            row("Listening", Icon::Listening, Stop, true, false)
        );
    }

    /// Stop This Recording while recording, Resume Recording after a hand stop while the call is
    /// up, and neither otherwise.
    #[test]
    fn stop_and_resume_recording_swap_and_never_show_together() {
        let t = Instant::now();
        let items = |m: &MenuModel| {
            let v = m.view(t);
            (v.stop_recording_enabled, v.resume_recording_enabled)
        };

        let mut m = MenuModel::new();
        assert_eq!(items(&m), (false, false), "off");
        m.run_started();
        m.note(&Note::Watching, t);
        assert_eq!(
            items(&m),
            (false, false),
            "watching, nothing stopped by hand"
        );
        m.note(&started(1), t);
        assert_eq!(items(&m), (true, false), "recording");
        m.note(&Note::Stopping, t);
        assert_eq!(items(&m), (false, false), "finalizing");
        m.note(&recorded(1, None), t);
        m.note(&Note::Watching, t);
        m.note(&Note::Resumable(true), t);
        assert_eq!(items(&m), (false, true), "hand-stopped with the call up");
        m.note(&Note::Resumable(false), t);
        assert_eq!(items(&m), (false, false), "the call ended");
        m.note(&Note::Resumable(true), t);
        m.note(&started(2), t);
        assert_eq!(items(&m), (true, false), "resumed as a new session");
    }

    #[test]
    fn the_clock_ticks_and_restarts_with_each_session() {
        let t = Instant::now();
        let mut m = running(&[Note::Watching, started(1)], t);
        assert_eq!(m.view(after(t, 754)).headline, "Recording 12:34");

        // A device change: one session ends and another opens, with no idle in between.
        m.note(&Note::DeviceChanged, after(t, 800));
        m.note(&recorded(1, None), after(t, 801));
        m.note(&started(2), after(t, 802));
        assert_eq!(m.view(after(t, 805)).headline, "Recording 00:03");
    }

    /// Stopping a run disables both items until it has ended, so a second run can never start
    /// while the first still holds the lock.
    #[test]
    fn a_stop_shows_as_under_way_until_the_run_ends() {
        use StartStop::{Start, Stop};
        let t = Instant::now();

        let mut idle = running(&[Note::Watching], t);
        idle.stop_requested();
        assert_eq!(
            shown(&idle, t),
            row("Stopping...", Icon::Busy, Stop, false, false)
        );

        let mut live = running(&[Note::Watching, started(1)], t);
        live.stop_requested();
        let finalizing = row("Finalizing...", Icon::Busy, Stop, false, false);
        assert_eq!(shown(&live, t), finalizing);
        live.note(&Note::Stopping, t);
        assert_eq!(shown(&live, t), finalizing);
        live.note(&recorded(1, None), t);
        live.run_ended(RunEnd::Clean);
        assert_eq!(shown(&live, t), row("Off", Icon::Off, Start, true, false));
    }

    /// Nothing of one run -- its session, its clock, its request to stop -- shows in the next,
    /// even when it ended without finishing its session.
    #[test]
    fn a_second_run_starts_clean() {
        let t = Instant::now();
        let mut m = running(&[Note::Watching, started(1)], t);
        m.stop_requested();
        m.note(&Note::FinishFailed("no audio".to_owned()), t);
        m.run_ended(RunEnd::Failed("broke".to_owned()));

        m.run_started();
        assert_eq!(m.view(t).headline, "Starting...");
        assert_eq!(m.view(t).detail, None);
        m.note(&Note::Watching, t);
        assert_eq!(
            shown(&m, t),
            row("Listening", Icon::Listening, StartStop::Stop, true, false)
        );
        m.note(&started(2), after(t, 60));
        assert_eq!(m.view(after(t, 61)).headline, "Recording 00:01");
    }

    #[test]
    fn a_held_lock_is_named_until_it_is_free() {
        let t = Instant::now();
        let mut m = running(&[], t);
        m.run_ended(RunEnd::LockTaken { pid: Some(123) });
        assert!(m.lock_is_taken());
        assert_eq!(
            m.view(t).detail.as_deref(),
            Some("Another meethook is recording (pid 123)")
        );
        assert_eq!(
            shown(&m, t),
            row("Off", Icon::Off, StartStop::Start, true, false)
        );

        m.lock_free();
        assert!(!m.lock_is_taken());
        assert_eq!(m.view(t).detail, None);

        m.run_ended(RunEnd::LockTaken { pid: None });
        assert_eq!(
            m.view(t).detail.as_deref(),
            Some("Another meethook is recording")
        );
    }

    /// A failed run lands on Off, saying why in one line; a free lock does not erase that.
    #[test]
    fn a_failed_run_says_why() {
        let t = Instant::now();
        let mut m = running(&[], t);
        m.run_ended(RunEnd::Failed(
            "cannot start: missing permissions.\n\n  - Microphone".to_owned(),
        ));
        m.lock_free();
        let view = m.view(t);
        assert_eq!(view.headline, "Off");
        assert_eq!(
            view.detail.as_deref(),
            Some("cannot start: missing permissions.")
        );
        assert!(view.start_stop_enabled);
    }

    /// Quitting waits for a run that may hold audio, and only for that: one still at a
    /// permission prompt is not worth waiting for, even after it was asked to stop.
    #[test]
    fn quitting_waits_only_for_a_run_that_is_under_way() {
        let t = Instant::now();
        let mut m = MenuModel::new();
        assert!(!m.quit_must_wait());
        m.run_started();
        assert!(!m.quit_must_wait());
        m.stop_requested();
        assert!(!m.quit_must_wait());
        m.note(&Note::Watching, t);
        assert!(m.quit_must_wait());
        m.run_ended(RunEnd::Clean);
        assert!(!m.quit_must_wait());
    }

    fn offered(ids: &[(&str, &str)], guess: Option<(&str, MeetingFit)>) -> Note {
        Note::MeetingOffered {
            offered: ids.iter().map(|(id, title)| offer_of(id, title)).collect(),
            guess: guess.map(|(id, fit)| {
                let title = ids.iter().find(|(i, _)| *i == id).unwrap().1;
                MeetingLabel::from(&meeting_of(id, title).with_fit(fit))
            }),
        }
    }

    fn recording(notes: &[Note]) -> MenuModel {
        let t = Instant::now();
        let mut m = running(&[Note::Watching, started(1)], t);
        for note in notes {
            m.note(note, t);
        }
        m
    }

    fn checked(view: &MeetingView) -> Vec<&str> {
        view.offers
            .iter()
            .filter(|row| row.checked)
            .map(|row| row.event_id.as_str())
            .collect()
    }

    #[test]
    fn the_guess_is_shown_by_title_and_a_weak_fit_carries_its_caveat() {
        let t = Instant::now();
        let both = [("A", "Standup"), ("B", "Retro")];
        let strong = recording(&[offered(&both, Some(("A", MeetingFit::Started)))]);
        let view = strong.view(t).meeting;
        assert_eq!(view.current.as_deref(), Some("Meeting: Standup"));
        assert_eq!(checked(&view), ["A"]);
        assert_eq!(view.offers.len(), 2);
        assert!(view.can_remove);
        assert_eq!(view.empty_note, None);

        let weak = recording(&[offered(&both, Some(("B", MeetingFit::JoinedLate)))]);
        let view = weak.view(t).meeting;
        let current = view.current.unwrap();
        assert!(
            current.starts_with("Meeting: Retro  (uncertain:"),
            "{current}"
        );
        assert_eq!(checked(&weak.view(t).meeting), ["B"]);

        let none = recording(&[offered(&both, None)]);
        let view = none.view(t).meeting;
        assert_eq!(view.current.as_deref(), Some("Meeting: none attached"));
        assert!(checked(&view).is_empty());
    }

    #[test]
    fn a_pick_moves_the_check_and_a_removal_is_stated_and_can_be_undone() {
        let t = Instant::now();
        let both = [("A", "Standup"), ("B", "Retro")];
        let mut m = recording(&[offered(&both, Some(("A", MeetingFit::Started)))]);

        let pick = MeetingLabel::from(&meeting_of("B", "Retro").with_fit(MeetingFit::Confirmed));
        m.note(
            &Note::MeetingSettled {
                label: pick.clone(),
            },
            t,
        );
        let view = m.view(t).meeting;
        assert_eq!(view.current.as_deref(), Some("Meeting: Retro"));
        assert_eq!(checked(&view), ["B"]);

        m.note(&Note::MeetingCleared, t);
        let view = m.view(t).meeting;
        assert_eq!(
            view.current.as_deref(),
            Some("Meeting: none (cleared by hand)")
        );
        assert!(checked(&view).is_empty());
        assert_eq!(view.offers.len(), 2, "offers stay so a re-pick works");
        assert!(!view.can_remove);

        m.note(&Note::MeetingSettled { label: pick }, t);
        assert_eq!(checked(&m.view(t).meeting), ["B"]);
        assert!(m.view(t).meeting.can_remove);

        // A new session forgets the lot.
        m.note(&recorded(1, None), t);
        m.note(&started(2), t);
        let view = m.view(t).meeting;
        assert_eq!(view.current.as_deref(), Some("Meeting: none attached"));
        assert!(view.offers.is_empty());
    }

    #[test]
    fn with_nothing_offered_the_menu_says_so_and_a_guess_can_still_be_removed() {
        let t = Instant::now();
        let m = recording(&[]);
        let view = m.view(t).meeting;
        assert_eq!(view.empty_note.as_deref(), Some("No meetings offered"));
        assert!(view.offers.is_empty());

        let guessed = recording(&[Note::MeetingOffered {
            offered: vec![],
            guess: Some(MeetingLabel::from(&meeting_of("A", "Standup"))),
        }]);
        let view = guessed.view(t).meeting;
        assert_eq!(view.empty_note.as_deref(), Some("No meetings offered"));
        assert!(view.can_remove);
    }

    #[test]
    fn the_section_is_empty_unless_a_session_is_recording() {
        let t = Instant::now();
        assert_eq!(MenuModel::new().view(t).meeting, MeetingView::default());

        let mut m = recording(&[offered(&[("A", "Standup")], None)]);
        m.note(&Note::Stopping, t);
        assert_eq!(m.view(t).meeting, MeetingView::default());

        let mut m = recording(&[offered(&[("A", "Standup")], None)]);
        m.stop_requested();
        assert_eq!(m.view(t).meeting, MeetingView::default());

        let idle = running(&[Note::Watching], t);
        assert_eq!(idle.view(t).meeting, MeetingView::default());
    }

    /// The calendar's name, the attendee count and the times are in an offer, and none of them
    /// may reach the menu. `MeetingView` has no field for them, and its whole text is checked.
    #[test]
    fn attendees_and_invite_contents_never_reach_the_menu() {
        let t = Instant::now();
        let mut offer = offer_of("EVENT-1", "Planning");
        offer.calendar = "CALENDAR-MARKER".to_owned();
        offer.attendee_count = 4242;
        let m = recording(&[Note::MeetingOffered {
            offered: vec![offer.clone()],
            guess: Some(MeetingLabel::from(&meeting_of("EVENT-1", "Planning"))),
        }]);
        let view = m.view(t);
        let shown = format!("{:?}", view.meeting);
        for secret in ["CALENDAR-MARKER", "4242", "attendee", "2026-08-15"] {
            assert!(!shown.contains(secret), "{secret} leaked: {shown}");
        }
        assert!(shown.contains("Planning"));
        // And not through the offer's own one-line form either.
        assert!(offer.line().contains("CALENDAR-MARKER"));
        assert_ne!(view.meeting.offers[0].title, offer.line());
    }

    #[test]
    fn a_long_title_is_cut_with_a_mark() {
        let t = Instant::now();
        let long = "x".repeat(200);
        let m = recording(&[offered(&[("A", long.as_str())], None)]);
        let title = &m.view(t).meeting.offers[0].title;
        assert_eq!(title.chars().count(), TITLE_CHARS);
        assert!(title.ends_with('…'));
    }

    fn missing(screen_recording: bool, microphone: bool) -> RunEnd {
        RunEnd::Permissions(MissingPermissions {
            screen_recording,
            microphone,
        })
    }

    /// A missing grant is named, said to be Meethook's (not a terminal's), and pointed at the
    /// pane that fixes it; Start stays available for the retry, and the retry starts clean.
    #[test]
    fn a_missing_grant_is_named_and_its_pane_offered() {
        let t = Instant::now();
        let mut m = running(&[], t);
        m.run_ended(missing(false, true));
        let view = m.view(t);
        assert_eq!(view.detail.as_deref(), Some("Meethook needs Microphone"));
        assert_eq!(view.settings_pane, Some(Pane::Microphone));
        assert!(view.start_stop_enabled);
        let hint = view.hint.unwrap();
        assert!(
            hint.contains("Meethook") && hint.contains("reopen"),
            "{hint}"
        );
        assert!(!hint.to_lowercase().contains("terminal"));

        m.run_ended(missing(true, true));
        let view = m.view(t);
        assert_eq!(
            view.detail.as_deref(),
            Some("Meethook needs Screen & System Audio Recording and Microphone")
        );
        assert_eq!(view.settings_pane, Some(Pane::ScreenRecording));
        assert!(
            Pane::ScreenRecording
                .url()
                .ends_with("Privacy_ScreenCapture")
        );
        assert!(Pane::Microphone.url().ends_with("Privacy_Microphone"));

        m.run_started();
        let view = m.view(t);
        assert_eq!(
            (view.detail, view.hint, view.settings_pane),
            (None, None, None)
        );
    }

    /// The CLI's wording is the CLI's: the menu's own words do not change it. macOS-only
    /// because the sentence lives in `meethook_record`, which does not compile elsewhere.
    #[cfg(target_os = "macos")]
    #[test]
    fn the_cli_permission_message_still_names_the_terminal() {
        let text = meethook_record::MissingPermissions {
            screen_recording: true,
            microphone: true,
        }
        .to_string();
        assert!(text.contains("terminal application"), "{text}");
    }

    /// A failure shows in the menu, stays after the run ends, and is gone with the next run.
    #[test]
    fn a_failure_is_shown_and_outlives_its_run() {
        let t = Instant::now();
        let mut m = running(&[Note::Watching], t);
        m.note(
            &Note::BeginFailed("no input device\nmore detail".to_owned()),
            t,
        );
        assert_eq!(m.view(t).trouble.as_deref(), Some("no input device"));
        m.note(&Note::FinishFailed("x".repeat(300)), t);
        let shown = m.view(t).trouble.unwrap();
        assert_eq!(shown.chars().count(), PROBLEM_CHARS);

        m.run_ended(RunEnd::Clean);
        assert!(m.view(t).trouble.is_some());
        m.run_started();
        assert_eq!(m.view(t).trouble, None);
    }

    #[test]
    fn an_overrun_is_stated_by_title_only_and_ends_with_its_session() {
        let t = Instant::now();
        let end: jiff::Timestamp = "2026-08-15T10:00:00Z".parse().unwrap();
        let mut m = recording(&[Note::Overrun {
            title: "Planning".to_owned(),
            end,
            over: Duration::from_secs(600),
            holders: vec![],
        }]);
        let early = end + jiff::SignedDuration::from_secs(30);
        assert_eq!(m.view_at(t, early).overrun, None, "inside the grace");
        let late = end + jiff::SignedDuration::from_secs(600);
        assert_eq!(
            m.view_at(t, late).overrun.as_deref(),
            Some("Recording is 10m past the end of Planning (does not stop on its own)")
        );
        m.stop_requested();
        assert_eq!(m.view_at(t, late).overrun, None);
    }

    fn transcribing(pending: usize, t: Instant) -> MenuModel {
        let mut m = MenuModel::new();
        m.pending_counted(pending);
        m.transcribe_started(t);
        m
    }

    #[test]
    fn the_pending_count_is_stated_and_starting_needs_something_pending() {
        let t = Instant::now();
        let mut m = MenuModel::new();
        let view = m.view(t).transcribe;
        assert_eq!(view.pending_line, "Nothing to transcribe");
        assert!(!view.action_enabled);

        m.pending_counted(1);
        assert_eq!(m.view(t).transcribe.pending_line, "1 session to transcribe");
        m.pending_counted(3);
        let view = m.view(t).transcribe;
        assert_eq!(view.pending_line, "3 sessions to transcribe");
        assert_eq!(view.action, TranscribeAction::Transcribe);
        assert!(view.action_enabled && !view.running && !view.cancel_enabled);
        assert_eq!(TranscribeAction::Transcribe.label(), "Transcribe Now");
    }

    #[test]
    fn a_running_job_shows_its_session_phase_and_percent() {
        let t = Instant::now();
        let mut m = transcribing(5, t);
        let view = m.view(t).transcribe;
        assert_eq!(view.progress_line.as_deref(), Some("Starting..."));
        assert!(view.running && view.cancel_enabled && !view.action_enabled);

        m.transcribe_event(
            &Progress::SessionStarted {
                index: 2,
                total: 5,
                id: "20261123-115624".to_owned(),
            },
            t,
        );
        m.transcribe_event(
            &Progress::Phase {
                label: "aligning".to_owned(),
                percent: 42,
            },
            t,
        );
        assert_eq!(
            m.view(t).transcribe.progress_line.as_deref(),
            Some("[2/5] 20261123-115624 - Aligning - 42%")
        );

        m.transcribe_event(
            &Progress::Download {
                name: "whisper".to_owned(),
                done: 25,
                total: 100,
            },
            t,
        );
        assert_eq!(
            m.view(t).transcribe.progress_line.as_deref(),
            Some("[2/5] 20261123-115624 - Downloading whisper - 25%")
        );

        m.transcribe_event(&Progress::SessionFinished, t);
        assert_eq!(
            m.view(t).transcribe.progress_line.as_deref(),
            Some("[2/5] 20261123-115624")
        );

        m.transcribe_ended(JobEnd::Finished {
            transcribed: 5,
            skipped: 0,
            failed: 0,
        });
        let view = m.view(t).transcribe;
        assert_eq!((view.progress_line, view.failure_line), (None, None));
        assert!(view.action_enabled);
    }

    #[test]
    fn a_silent_job_says_how_long_ago_it_last_spoke_and_any_line_resets_that() {
        let t = Instant::now();
        let mut m = transcribing(1, t);
        assert_eq!(m.view(after(t, 30)).transcribe.stalled_line, None);
        assert_eq!(
            m.view(after(t, 130)).transcribe.stalled_line.as_deref(),
            Some("No news for 02:10")
        );
        m.transcribe_event(&Progress::Heard, after(t, 130));
        assert_eq!(m.view(after(t, 131)).transcribe.stalled_line, None);
    }

    #[test]
    fn a_failed_job_says_why_and_offers_retry_until_the_next_one_starts() {
        let t = Instant::now();
        let mut m = transcribing(2, t);
        m.transcribe_ended(JobEnd::Failed(
            "the transcriber crashed (signal 11)\nmore".to_owned(),
        ));
        let view = m.view(t).transcribe;
        assert_eq!(
            view.failure_line.as_deref(),
            Some("the transcriber crashed (signal 11)")
        );
        assert_eq!(view.action, TranscribeAction::Retry);
        assert_eq!(view.action.label(), "Retry Transcription");
        assert!(view.action_enabled && view.progress_line.is_none());

        m.transcribe_started(t);
        let view = m.view(t).transcribe;
        assert_eq!(view.failure_line, None);
        assert_eq!(view.action, TranscribeAction::Transcribe);
    }

    #[test]
    fn sessions_that_failed_inside_a_finished_run_are_counted() {
        let t = Instant::now();
        let mut m = transcribing(2, t);
        m.transcribe_ended(JobEnd::Finished {
            transcribed: 1,
            skipped: 0,
            failed: 1,
        });
        let view = m.view(t).transcribe;
        assert_eq!(
            view.failure_line.as_deref(),
            Some("1 session failed to transcribe")
        );
        assert_eq!(view.action, TranscribeAction::Retry);
    }

    #[test]
    fn a_cancel_disables_itself_and_ends_idle() {
        let t = Instant::now();
        let mut m = transcribing(1, t);
        m.transcribe_cancelling();
        assert!(!m.view(t).transcribe.cancel_enabled);
        m.transcribe_ended(JobEnd::Cancelled);
        let view = m.view(t).transcribe;
        assert_eq!(view.failure_line, None);
        assert!(view.action_enabled && !view.running);
    }

    #[test]
    fn another_writer_is_named_and_blocks_starting_until_it_is_gone() {
        let t = Instant::now();
        let mut m = MenuModel::new();
        m.pending_counted(2);
        m.transcribe_lock_held(Some(321));
        let view = m.view(t).transcribe;
        assert_eq!(
            view.lock_note.as_deref(),
            Some("Another meethook is writing (pid 321)")
        );
        assert!(!view.action_enabled);

        m.transcribe_lock_held(None);
        assert_eq!(
            m.view(t).transcribe.lock_note.as_deref(),
            Some("Another meethook is writing")
        );

        m.transcribe_lock_free();
        let view = m.view(t).transcribe;
        assert_eq!(view.lock_note, None);
        assert!(view.action_enabled);
    }

    /// Transcribing neither waits a quit nor moves anything of the recorder's menu.
    #[test]
    fn a_transcription_does_not_touch_the_recorder() {
        let t = Instant::now();
        let mut m = running(&[Note::Watching, started(1)], t);
        let before = m.view(t);
        m.pending_counted(2);
        m.transcribe_started(t);
        m.transcribe_ended(JobEnd::Failed("boom".to_owned()));
        let mut after = m.view(t);
        after.transcribe = before.transcribe.clone();
        assert_eq!(after, before);

        let mut idle = MenuModel::new();
        idle.transcribe_started(t);
        assert!(!idle.quit_must_wait());
    }

    #[test]
    fn the_login_item_reads_as_the_system_says() {
        assert!(LoginItem::On.checked());
        for off in [
            LoginItem::Off,
            LoginItem::NeedsApproval,
            LoginItem::Unavailable,
        ] {
            assert!(!off.checked());
        }
        assert!(LoginItem::Off.enabled() && LoginItem::NeedsApproval.enabled());
        assert!(!LoginItem::Unavailable.enabled());
        assert!(LoginItem::NeedsApproval.title().contains("approve"));
        assert_eq!(LoginItem::On.title(), LoginItem::Off.title());
    }

    #[test]
    fn the_login_item_repaints_when_the_system_changes_without_a_click() {
        let mut painted = None;
        // First tick paints whatever the system says, even Off.
        assert_eq!(
            LoginItem::to_paint(&mut painted, LoginItem::Off),
            Some(LoginItem::Off)
        );
        // Unchanged ticks paint nothing.
        assert_eq!(LoginItem::to_paint(&mut painted, LoginItem::Off), None);
        // Changed in System Settings: the next tick repaints.
        assert_eq!(
            LoginItem::to_paint(&mut painted, LoginItem::On),
            Some(LoginItem::On)
        );
        assert_eq!(LoginItem::to_paint(&mut painted, LoginItem::On), None);
    }
}
