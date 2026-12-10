//! What the menu shows, decided without AppKit.
//!
//! [`MenuModel`] folds what happens -- a run starting and ending, the notes it says, a stop being
//! asked for -- and [`MenuModel::view`] says what the menu should read. The shell paints that and
//! decides nothing, so everything worth testing is here.
//!
//! The run's own sentences (`Note::composed`, `RunStatus::notice`) are written for a terminal and
//! mention Ctrl-C, so the menu has short words of its own.

use std::time::Instant;

use crate::record::{MEETING_CLEARED_CLAUSE, Note};
use crate::record_status::{Phase, RunStatus, format_elapsed};

/// How a run ended.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum RunEnd {
    /// It was asked to.
    Clean,
    /// It never began: another process is recording into this data directory.
    LockTaken { pid: Option<u32> },
    /// It could not start, or it broke.
    Failed(String),
}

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
    pub icon: Icon,
    pub start_stop: StartStop,
    pub start_stop_enabled: bool,
    pub stop_recording_enabled: bool,
    pub meeting: MeetingView,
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
}

impl MenuModel {
    pub fn new() -> Self {
        MenuModel {
            run: RunState::Off(RunEnd::Clean),
        }
    }

    pub fn run_started(&mut self) {
        self.run = RunState::On(Box::default());
    }

    /// The run said something.
    pub fn note(&mut self, note: &Note, now: Instant) {
        let RunState::On(live) = &mut self.run else {
            return;
        };
        live.heard = true;
        live.status.apply(note);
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
                },
                icon: Icon::Off,
                start_stop: StartStop::Start,
                start_stop_enabled: true,
                stop_recording_enabled: false,
                meeting: MeetingView::default(),
            },
            RunState::On(live) => {
                let (headline, icon) = live.headline(now);
                MenuView {
                    headline,
                    detail: None,
                    icon,
                    start_stop: StartStop::Stop,
                    start_stop_enabled: !live.stopping,
                    stop_recording_enabled: !live.stopping && live.status.can_stop_session(),
                    meeting: live.meeting_view(),
                }
            }
        }
    }
}

impl Live {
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
}
