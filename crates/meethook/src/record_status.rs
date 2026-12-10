//! What a run is doing, folded from the notes it says.
//!
//! One type for every presenter that shows a run rather than printing it: the full-screen frame
//! holds one inside its own state, and the menu bar app holds another. Each folds its own copy
//! from its own [`Note`] stream, so there is nothing shared to lock.
//!
//! Only facts about the run live here. What a presenter adds on top -- a cursor, an open pane, a
//! half-typed correction, a clock, how long a notice stays up -- stays with that presenter.
//!
//! # Wording
//!
//! Every sentence here comes off the composers in `crate::record`, verbatim. A presenter may lay
//! one out; neither it nor this type invents one.

use std::time::Duration;

use meethook_enroll::{MeetingLabel, MeetingOffer};
use meethook_session::SessionId;

use crate::record::{
    ALREADY_ACTIVE, DEVICE_CHANGED, MIC_STALLED, MicHolderText, NO_NEW_SESSION, Note, STOPPING,
    WATCHING, giving_up_line,
};

/// Which phase of the run is under way.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub enum Phase {
    /// Idle: nothing is being recorded, the run is waiting for a call.
    #[default]
    Idle,
    /// A start is in flight or being retried.
    Beginning,
    /// A session is open and delivering audio.
    Recording,
    /// A session is ending: the call ended, the device moved, the mic stalled, the user
    /// interrupted, or the frame's key ended this session by hand.
    Finalizing,
}

/// The word the header shows for each phase. UI chrome, not domain prose: it names what the
/// frame is doing, and only `render` ever sees it.
impl Phase {
    pub fn word(self) -> &'static str {
        match self {
            Phase::Idle => "watching",
            Phase::Beginning => "opening",
            Phase::Recording => "recording",
            Phase::Finalizing => "finalizing",
        }
    }
}

/// A session that is open right now: its identity and the rates both engines came up at.
///
/// The rates cross from the [`Note::SessionStarted`] note, where the live backend measured
/// them, rather than being re-read from the engine: the frame must show what the run actually
/// started, and the note is the run saying so.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ActiveSession {
    pub id: SessionId,
    pub dir: String,
    pub mic_rate: u32,
    pub mic_channels: u32,
    pub speaker_rate: u32,
}

/// The most recent finished session: enough to say what it was and what it matched.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FinishedSession {
    pub id: SessionId,
    /// The meeting it was attached to, projected to title and fit like everything else the
    /// run says about meetings. `None` when the session matched nothing.
    pub meeting: Option<MeetingLabel>,
    /// Whether a person removed the meeting, as opposed to none ever being found.
    pub cleared: bool,
}

/// What the frame needs to say, on every draw, that its live session has outrun its meeting.
///
/// The inputs rather than the sentence: the figure must tick with the shell's clock, and this
/// state machine has none, so the shell recomposes the block from these through the same
/// composer the plain run uses.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OverrunView {
    pub title: String,
    pub end: jiff::Timestamp,
    pub holders: Vec<MicHolderText>,
}

/// The run's status, as of the last note folded in.
#[derive(Debug, Default, Clone)]
pub(crate) struct RunStatus {
    pub phase: Phase,
    /// The live session, if one is open.
    pub session: Option<ActiveSession>,
    /// The most recent finish, kept so a presenter can still say what it was after the run
    /// goes back to watching.
    pub last: Option<FinishedSession>,
    /// What the run currently wants said about itself: the idle prompt, a device-change or
    /// mic-stall notice, the stopping line. Cleared when a session opens.
    pub notice: Option<String>,
    /// The overrun of the live session's meeting, once the run has announced one. Dies with the
    /// meeting: a new session, a hand pick and a hand removal all change what the session is
    /// measured against.
    pub overrun: Option<OverrunView>,
    /// The calendar's offers for the live session, projected so far as a presenter may show
    /// them. Empty when there is no grant or nothing nearby -- the degraded view, not an error.
    pub offered: Vec<MeetingOffer>,
    /// The one the automatic rule would attach, with the fit that rule decided -- or none.
    /// Shown through its clause, so a weak fit carries its caveat verbatim.
    pub guess: Option<MeetingLabel>,
    /// The offer the user confirmed by hand, if any: it supersedes the guess wherever the
    /// meeting is stated, and carries `MeetingFit::Confirmed` because that is what `finish`
    /// will write.
    pub settled: Option<MeetingLabel>,
    /// Whether the user removed the session's meeting by hand: that is then stated instead of a
    /// guess or a pick. Set by the run's [`Note::MeetingCleared`], not by the request, so a
    /// removal the run drops never reads as one; undone by a later pick.
    pub cleared: bool,
    /// A hand-stopped call may still be up, so recording can be asked for again. Set by
    /// [`Note::Resumable`], cleared by anything that starts or settles a session.
    pub resumable: bool,
    /// Stderr-class notes, in order. Held rather than shown on arrival: the full-screen frame
    /// cannot print over its alternate screen, and says them once the terminal is back.
    pub trouble: Vec<String>,
}

impl RunStatus {
    /// Folds one note in.
    ///
    /// Exhaustive with no wildcard on purpose: a new note owes a deliberate answer here.
    pub fn apply(&mut self, note: &Note) {
        // The debug notes fire at the re-check cadence and are nobody's trouble.
        if note.to_stderr() && !matches!(note, Note::ActivityDebug(_)) {
            self.trouble.push(note.composed());
        }

        match note {
            Note::CalendarProblem(problem) => {
                self.notice = Some(problem.clone());
            }
            Note::Watching => {
                self.phase = Phase::Idle;
                self.notice = Some(WATCHING.to_string());
            }
            Note::Resumable(resumable) => self.resumable = *resumable,
            Note::AlreadyActive => {
                self.resumable = false;
                self.phase = Phase::Beginning;
                self.notice = Some(ALREADY_ACTIVE.to_string());
            }
            Note::SessionStarted {
                id,
                dir,
                mic_rate,
                mic_channels,
                speaker_rate,
            } => {
                self.session = Some(ActiveSession {
                    id: id.clone(),
                    dir: dir.display().to_string(),
                    mic_rate: *mic_rate,
                    mic_channels: *mic_channels,
                    speaker_rate: *speaker_rate,
                });
                self.phase = Phase::Recording;
                self.resumable = false;
                self.notice = None;
                // A new session starts before its own offers have arrived, and showing the
                // predecessor's in the meantime would mislabel it.
                self.forget_meeting();
            }
            Note::MeetingOffered { offered, guess } => {
                // Replaced, not merged: whatever the predecessor showed is gone.
                self.offered = offered.clone();
                self.guess = guess.clone();
                self.settled = None;
                self.cleared = false;
            }
            Note::MeetingSettled { label } => {
                self.settled = Some(label.clone());
                self.overrun = None;
                self.cleared = false;
            }
            Note::MeetingCleared => {
                // The offers stay: choosing one afterwards is how the removal is undone.
                self.guess = None;
                self.settled = None;
                self.overrun = None;
                self.cleared = true;
            }
            Note::RosterAttached { .. } => {
                // The people are the presenter's to keep; that a meeting is attached at all is
                // the run's fact.
                self.cleared = false;
            }
            Note::DeviceChanged => self.finalizing(DEVICE_CHANGED),
            Note::MicStalled => self.finalizing(MIC_STALLED),
            Note::Stopping => self.finalizing(STOPPING),
            Note::Overrun {
                title,
                end,
                holders,
                ..
            } => {
                self.overrun = Some(OverrunView {
                    title: title.clone(),
                    end: *end,
                    holders: holders.clone(),
                });
            }
            Note::NoNewSession => {
                self.resumable = false;
                self.phase = Phase::Idle;
                self.notice = Some(NO_NEW_SESSION.to_string());
            }
            Note::Recorded {
                id,
                meeting,
                cleared,
                ..
            } => {
                self.last = Some(FinishedSession {
                    id: id.clone(),
                    meeting: meeting.clone(),
                    cleared: *cleared,
                });
                self.session = None;
                self.phase = Phase::Idle;
                self.resumable = false;
                // The outcome lives in `last.meeting` now; the offers die with the session
                // rather than lingering over an idle run.
                self.forget_meeting();
            }
            Note::GivingUp(attempts) => {
                self.resumable = false;
                self.phase = Phase::Idle;
                // The trailing newline is a print concern, not a notice concern.
                self.notice = Some(giving_up_line(*attempts).trim_end().to_string());
            }
            // Already in `trouble` above, or dropped. `BeginFailed` arriving while a previous
            // notice is up keeps that notice rather than blanking it.
            Note::BeginFailed(_) | Note::FinishFailed(_) | Note::ActivityDebug(_) => {}
        }
    }

    /// The session is ending. What it was named stays up while it finalizes.
    fn finalizing(&mut self, why: &str) {
        self.phase = Phase::Finalizing;
        self.notice = Some(why.to_string());
    }

    /// Everything known about the meeting dies with the session it described.
    fn forget_meeting(&mut self) {
        self.overrun = None;
        self.offered.clear();
        self.guess = None;
        self.settled = None;
        self.cleared = false;
    }

    /// Whether a live session exists for a hand stop to end.
    ///
    /// The one question `s` asks the state machine, and the phase answers it alone: `Idle` has
    /// nothing recording, `Beginning` has nothing recorded *yet* (the start is still being
    /// retried), and `Finalizing` is already ending -- a second stop there would be a press
    /// against audio the run is writing out right now. Only `Recording` has a session to end.
    ///
    /// A gate rather than a guard: the loop drops a stray `StopSession` in its idle wait too,
    /// so this keeps the channel clean and the hint honest rather than preventing a fault.
    pub fn can_stop_session(&self) -> bool {
        self.phase == Phase::Recording
    }

    /// Whether Resume Recording is on offer: the run is idle after a hand stop and has not
    /// seen the call end since. The mirror of [`RunStatus::can_stop_session`]; a request made
    /// when the call has in fact ended is refused by the loop, which asks the watcher.
    pub fn can_resume_recording(&self) -> bool {
        self.phase == Phase::Idle && self.resumable
    }

    /// Whether a meeting removal is on offer: a session is recording and its meeting is not
    /// already removed.
    ///
    /// Deliberately independent of the offers and of any guess: the removal has to be
    /// reachable when the selector lists nothing and the calendar could not be read, because
    /// that is exactly when a stale automatic guess may still be attached. The caller sends
    /// the removal to the run, and [`Note::MeetingCleared`] is what changes the frame.
    pub fn can_clear_meeting(&self) -> bool {
        self.phase == Phase::Recording && !self.cleared
    }
}

/// `mm:ss` under an hour, `h:mm:ss` beyond it: a meeting-length clock, not a stopwatch.
pub(crate) fn format_elapsed(elapsed: Duration) -> String {
    let secs = elapsed.as_secs();
    if secs >= 3600 {
        format!(
            "{:01}:{:02}:{:02}",
            secs / 3600,
            (secs % 3600) / 60,
            secs % 60
        )
    } else {
        format!("{:02}:{:02}", secs / 60, secs % 60)
    }
}

/// Notes the way the loop says them, for the tests of everything that folds them.
#[cfg(test)]
pub(crate) mod fixtures {
    use super::*;
    use meethook_session::Meeting;

    pub(crate) fn id(n: u8) -> SessionId {
        SessionId::parse(format!("20260809-05{n:02}00").as_str()).unwrap()
    }

    pub(crate) fn started(n: u8) -> Note {
        Note::SessionStarted {
            id: id(n),
            dir: std::path::PathBuf::from(format!("/tmp/meethook/sessions/20260809-05{n:02}00")),
            mic_rate: 48_000,
            mic_channels: 1,
            speaker_rate: 44_100,
        }
    }

    pub(crate) fn recorded(n: u8, meeting: Option<&Meeting>) -> Note {
        Note::Recorded {
            id: id(n),
            mic_secs: 7.5,
            speaker_secs: 7.5,
            dir: std::path::PathBuf::from(format!("/tmp/meethook/sessions/20260809-05{n:02}00")),
            meeting: meeting.map(MeetingLabel::from),
            cleared: false,
        }
    }

    /// A candidate meeting, the way the record crate's lookup would hand one over.
    pub(crate) fn meeting_of(event_id: &str, title: &str) -> Meeting {
        Meeting::new(
            event_id.to_owned(),
            title.to_owned(),
            "Work".to_owned(),
            "2026-08-15T10:00:00Z".parse().unwrap(),
            "2026-08-15T11:00:00Z".parse().unwrap(),
        )
    }

    /// Its projection, the way the loop projects every offer before it crosses.
    pub(crate) fn offer_of(event_id: &str, title: &str) -> MeetingOffer {
        MeetingOffer::from(&meeting_of(event_id, title))
    }

    pub(crate) fn overrun_note() -> Note {
        Note::Overrun {
            title: "Standup".to_owned(),
            end: "2026-08-15T11:00:00Z".parse().unwrap(),
            over: std::time::Duration::from_secs(600),
            holders: vec![],
        }
    }
}

#[cfg(test)]
mod tests {
    use super::fixtures::{id, meeting_of, offer_of, overrun_note, recorded, started};
    use super::*;
    use crate::record::{meeting_clause_line, session_id_line};
    use meethook_session::{Meeting, MeetingFit};

    /// The clock formats as a meeting length, not a stopwatch.
    #[test]
    fn the_clock_reads_as_a_meeting_length() {
        assert_eq!(format_elapsed(Duration::from_secs(5)), "00:05");
        assert_eq!(format_elapsed(Duration::from_secs(3600)), "1:00:00");
        assert_eq!(format_elapsed(Duration::from_secs(3661)), "1:01:01");
    }

    /// Feeds a note sequence the way the loop produces one, and asserts the phase walk.
    #[test]
    fn the_frame_walks_the_phases_the_loop_walks_them() {
        let mut s = RunStatus::default();

        s.apply(&Note::Watching);
        assert_eq!(s.phase, Phase::Idle);
        assert_eq!(s.notice.as_deref(), Some(WATCHING));

        s.apply(&Note::AlreadyActive);
        assert_eq!(s.phase, Phase::Beginning);
        assert_eq!(s.notice.as_deref(), Some(ALREADY_ACTIVE));

        s.apply(&started(1));
        assert_eq!(s.phase, Phase::Recording);
        assert!(s.notice.is_none(), "a live session replaces the notice");
        assert_eq!(s.session.as_ref().unwrap().id, id(1));

        s.apply(&Note::Stopping);
        assert_eq!(s.phase, Phase::Finalizing);
        assert_eq!(s.notice.as_deref(), Some(STOPPING));

        s.apply(&recorded(1, None));
        assert_eq!(s.phase, Phase::Idle);
        assert!(s.session.is_none());
        assert_eq!(s.last.as_ref().unwrap().id, id(1));

        s.apply(&Note::Watching);
        assert_eq!(s.phase, Phase::Idle);
    }

    /// The hand stop's gate follows the phase walk rather than a session field of its own: of
    /// the four phases the frame can show, exactly one has a live session for `s` to end.
    ///
    /// Driven through the notes the loop produces, so the answer cannot come apart from what the
    /// run actually says -- a predicate wired to `session.is_some()` would read true while the
    /// audio is still being written out.
    #[test]
    fn a_hand_stop_is_offered_only_while_a_session_is_live() {
        let mut s = RunStatus::default();
        assert!(!s.can_stop_session(), "nothing is recording yet");

        s.apply(&Note::AlreadyActive);
        assert!(
            !s.can_stop_session(),
            "a start still being retried has recorded nothing to end"
        );

        s.apply(&started(1));
        assert!(s.can_stop_session(), "a live session can be ended by hand");

        s.apply(&Note::Stopping);
        assert!(
            !s.can_stop_session(),
            "the session is already ending; a second stop would press against the finalize"
        );

        s.apply(&recorded(1, None));
        assert!(
            !s.can_stop_session(),
            "back to watching, with nothing on the next call yet"
        );
    }

    /// Resume is offered only after a hand stop, while idle, until the call is seen to end or a
    /// new session opens.
    #[test]
    fn resume_is_offered_only_between_a_hand_stop_and_the_next_session_or_call_end() {
        let mut s = RunStatus::default();
        assert!(!s.can_resume_recording(), "nothing was stopped by hand");

        s.apply(&started(1));
        assert!(
            !s.can_resume_recording(),
            "recording: Stop is on offer instead"
        );
        s.apply(&Note::Stopping);
        s.apply(&recorded(1, None));
        s.apply(&Note::Watching);
        s.apply(&Note::Resumable(true));
        assert!(
            s.can_resume_recording(),
            "a hand-stopped call may still be up"
        );

        s.apply(&Note::Resumable(false));
        assert!(!s.can_resume_recording(), "the call ended");

        s.apply(&Note::Resumable(true));
        s.apply(&started(2));
        assert!(!s.can_resume_recording(), "a new session is live");
        s.apply(&Note::Stopping);
        s.apply(&recorded(2, None));
        assert!(
            !s.can_resume_recording(),
            "a finish alone is not a hand stop"
        );
    }

    /// A device change or a stall finalizes the session and says why, in the composer's words.
    #[test]
    fn a_swap_says_why_in_the_composer_words() {
        for (note, words) in [
            (&Note::DeviceChanged, DEVICE_CHANGED),
            (&Note::MicStalled, MIC_STALLED),
        ] {
            let mut s = RunStatus::default();
            s.apply(&started(2));
            s.apply(note);
            assert_eq!(s.phase, Phase::Finalizing);
            assert_eq!(s.notice.as_deref(), Some(words));
        }
    }

    /// `NoNewSession` and give-up return the frame to idle with the run's own wording.
    #[test]
    fn an_empty_restart_and_a_give_up_land_back_in_idle() {
        let mut s = RunStatus::default();
        s.apply(&started(3));
        s.apply(&Note::DeviceChanged);
        s.apply(&Note::NoNewSession);
        assert_eq!(s.phase, Phase::Idle);
        assert_eq!(s.notice.as_deref(), Some(NO_NEW_SESSION));

        let mut s = RunStatus::default();
        s.apply(&Note::GivingUp(5));
        assert_eq!(s.phase, Phase::Idle);
        assert_eq!(
            s.notice.as_deref(),
            Some("Giving up on this call after 5 attempts; still watching.")
        );
    }

    /// The finished-session line carries the meeting clause through the same composer the
    /// plain run prints it with, and nothing more.
    #[test]
    fn the_last_session_carries_only_the_meeting_clause() {
        let meeting = Meeting::new(
            "EVENT-ABC".to_owned(),
            "Incident review".to_owned(),
            "Work".to_owned(),
            "2026-08-15T10:00:00Z".parse().unwrap(),
            "2026-08-15T11:00:00Z".parse().unwrap(),
        )
        .with_people(
            Some(meethook_session::Attendee {
                name: Some("Alan Turing".to_owned()),
                email: Some("alan@example.com".to_owned()),
                status: meethook_session::AttendeeStatus::Accepted,
                is_you: false,
            }),
            vec![],
        );

        let mut s = RunStatus::default();
        s.apply(&recorded(4, Some(&meeting)));
        let last = s.last.as_ref().unwrap();
        let label = last.meeting.as_ref().unwrap();
        assert_eq!(label.title, "Incident review");
        // The clause is what render prints; the rest of the meeting is not in the state at all.
        assert!(meeting_clause_line(label).contains("Incident review"));
        assert!(!format!("{label:?}").contains("Turing"));
    }

    /// Trouble is held, in order, and says nothing the plain run would not have said.
    #[test]
    fn trouble_is_held_in_order_until_teardown() {
        let mut s = RunStatus::default();
        s.apply(&Note::BeginFailed("first failure".to_string()));
        s.apply(&Note::FinishFailed("second failure".to_string()));
        assert_eq!(s.trouble, ["first failure\n", "second failure\n"]);
    }

    /// The active-session pane shows the lines the plain run printed, so a rate the run
    /// reported is the rate the frame shows.
    #[test]
    fn the_active_session_keeps_the_measured_rates() {
        let mut s = RunStatus::default();
        s.apply(&started(6));
        let session = s.session.as_ref().unwrap();
        assert_eq!(session.mic_rate, 48_000);
        assert_eq!(session.mic_channels, 1);
        assert_eq!(session.speaker_rate, 44_100);
        assert!(session_id_line(&session.id).starts_with("Session 20260809-050600"));
    }

    #[test]
    fn the_overrun_clears_when_the_next_session_starts() {
        let mut s = RunStatus::default();
        s.apply(&started(1));
        s.apply(&overrun_note());
        assert_eq!(
            s.overrun.as_ref().map(|o| o.title.as_str()),
            Some("Standup")
        );
        s.apply(&started(2));
        assert!(s.overrun.is_none());
    }

    #[test]
    fn a_hand_pick_or_removal_drops_the_overrun_of_the_meeting_it_replaces() {
        let mut s = RunStatus::default();
        s.apply(&started(1));
        s.apply(&overrun_note());
        s.apply(&Note::MeetingCleared);
        assert!(s.overrun.is_none());
    }

    /// The degraded view: no offers, no guess, no roster -- the removal is still offered, and
    /// it does nothing outside a recording.
    #[test]
    fn clearing_is_offered_with_nothing_on_the_calendar_and_only_while_recording() {
        let mut s = RunStatus::default();
        s.apply(&started(41));
        s.apply(&Note::MeetingOffered {
            offered: vec![],
            guess: None,
        });
        assert!(s.can_clear_meeting());
        s.apply(&Note::MeetingCleared);
        assert!(s.cleared);

        s.apply(&Note::Stopping);
        let mut idle = RunStatus::default();
        assert!(!idle.can_clear_meeting());
        idle.apply(&Note::Watching);
        assert!(!idle.can_clear_meeting());
        s.apply(&Note::Stopping);
        assert!(
            !s.can_clear_meeting(),
            "a finalizing session takes no removal"
        );
    }

    /// A finished session remembers that its meeting was removed by hand, and the next
    /// session starts clean.
    #[test]
    fn the_finish_remembers_the_removal_and_the_next_session_inherits_nothing() {
        let mut s = RunStatus::default();
        s.apply(&started(42));
        s.apply(&Note::MeetingCleared);
        s.apply(&Note::Recorded {
            id: id(42),
            mic_secs: 1.0,
            speaker_secs: 1.0,
            dir: "/tmp/x".into(),
            meeting: None,
            cleared: true,
        });
        assert!(s.last.as_ref().unwrap().cleared);
        assert!(!s.cleared);
        s.apply(&started(43));
        assert!(!s.cleared);
    }

    /// One whole call folded into a bare status, with no presenter's state in sight: what a menu
    /// with no cursor, pane or edit buffer has to show at each step.
    #[test]
    fn a_whole_call_folds_with_no_presenter_state() {
        let mut s = RunStatus::default();
        s.apply(&Note::Watching);
        s.apply(&Note::BeginFailed("could not open the input".to_string()));
        assert_eq!(s.notice.as_deref(), Some(WATCHING), "the notice survives");

        s.apply(&started(1));
        s.apply(&Note::MeetingOffered {
            offered: vec![
                offer_of("EVENT-A", "Standup"),
                offer_of("EVENT-B", "Planning"),
            ],
            guess: Some(MeetingLabel::from(&meeting_of("EVENT-A", "Standup"))),
        });
        assert_eq!(s.phase, Phase::Recording);
        assert_eq!(s.offered.len(), 2);
        assert_eq!(s.guess.as_ref().unwrap().title, "Standup");

        s.apply(&overrun_note());
        assert!(s.overrun.is_some());
        let picked = meeting_of("EVENT-B", "Planning").with_fit(MeetingFit::Confirmed);
        s.apply(&Note::MeetingSettled {
            label: MeetingLabel::from(&picked),
        });
        assert_eq!(s.settled.as_ref().unwrap().title, "Planning");
        assert!(s.overrun.is_none(), "a pick moves the deadline");

        s.apply(&Note::Stopping);
        assert_eq!(s.phase, Phase::Finalizing);
        assert!(s.settled.is_some(), "still named while it finalizes");
        s.apply(&recorded(1, Some(&picked)));
        assert_eq!(s.phase, Phase::Idle);
        assert!(s.session.is_none() && s.settled.is_none() && s.offered.is_empty());
        let last = s.last.as_ref().unwrap();
        assert_eq!(last.meeting.as_ref().unwrap().title, "Planning");

        s.apply(&Note::FinishFailed("no usable recording".to_string()));
        s.apply(&Note::ActivityDebug("[activity] frames 0".to_string()));
        assert_eq!(
            s.trouble,
            ["could not open the input\n", "no usable recording\n"]
        );
    }
}
