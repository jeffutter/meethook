//! The menu bar app's log file: what the run said that a terminal would have shown.
//!
//! `~/Library/Logs/Meethook/meethook.log`, one line per entry. It records failures and notices
//! only. Nothing about a meeting goes in: no titles, attendees, calendar names or invite
//! contents, so the file is safe to attach to a bug report. [`note_line`] is the one place that
//! decides, and it names the notes it logs instead of excluding the ones it must not, so a new
//! note is not logged until someone chooses to.

#[cfg(target_os = "macos")]
use std::fs::{self, OpenOptions};
#[cfg(target_os = "macos")]
use std::io::Write as _;
#[cfg(target_os = "macos")]
use std::path::PathBuf;

use super::model::{MissingPermissions, RunEnd};
use crate::record::{Note, overrun_figure};
#[cfg(target_os = "macos")]
use crate::transcriber::JobEnd;

// The file half is called only by the macOS shell; the line-formatting half below is pure and
// stays testable everywhere.
#[cfg(target_os = "macos")]
/// Past this size the log moves to `meethook.log.1` and starts afresh, so it cannot grow forever.
const MAX_BYTES: u64 = 1024 * 1024;

#[cfg(target_os = "macos")]
pub(crate) fn path() -> Option<PathBuf> {
    Some(
        std::env::home_dir()?
            .join("Library/Logs/Meethook")
            .join("meethook.log"),
    )
}

#[cfg(target_os = "macos")]
/// Creates the log if it is not there yet, and says where it is. For the menu's Open Log.
pub(crate) fn ensure() -> Option<PathBuf> {
    let path = path()?;
    fs::create_dir_all(path.parent()?).ok()?;
    OpenOptions::new()
        .create(true)
        .append(true)
        .open(&path)
        .ok()?;
    Some(path)
}

#[cfg(target_os = "macos")]
/// The log, opened for appending, as the stderr of a transcription child. `None` when it cannot
/// be opened: the child's notes are then dropped rather than the transcription refused.
///
/// Append mode makes each of the child's writes land at the end whatever else wrote meanwhile,
/// so the app's own lines and the child's do not overwrite each other.
pub(crate) fn child_stderr() -> Option<std::fs::File> {
    let path = ensure()?;
    OpenOptions::new().append(true).open(path).ok()
}

#[cfg(target_os = "macos")]
/// Appends `line` with a timestamp. A failure to write is dropped: the log is never the
/// recording's problem.
pub(crate) fn append(line: &str) {
    let _ = try_append(line);
}

#[cfg(target_os = "macos")]
fn try_append(line: &str) -> Option<()> {
    let path = path()?;
    fs::create_dir_all(path.parent()?).ok()?;
    if fs::metadata(&path).is_ok_and(|meta| meta.len() > MAX_BYTES) {
        let _ = fs::rename(&path, path.with_extension("log.1"));
    }
    let mut file = OpenOptions::new()
        .create(true)
        .append(true)
        .open(&path)
        .ok()?;
    writeln!(file, "{} {line}", jiff::Timestamp::now()).ok()
}

/// A log entry on one line: a message's lines joined, so an entry never spans several.
fn one_line(text: &str) -> String {
    text.lines()
        .map(str::trim)
        .filter(|line| !line.is_empty())
        .collect::<Vec<_>>()
        .join(" | ")
}

/// What to log for `note`, if anything.
pub(crate) fn note_line(note: &Note) -> Option<String> {
    match note {
        Note::CalendarProblem(text) => Some(format!("calendar: {}", one_line(text))),
        Note::BeginFailed(text) => Some(format!("could not open a session: {}", one_line(text))),
        Note::FinishFailed(text) => Some(format!("could not finish a session: {}", one_line(text))),
        Note::GivingUp(attempts) => {
            Some(format!("gave up opening a session after {attempts} tries"))
        }
        Note::DeviceChanged => Some("the input device changed; restarting the session".to_owned()),
        Note::MicStalled => Some("the microphone stopped delivering audio".to_owned()),
        // The figure only: the title is the meeting's.
        Note::Overrun { over, .. } => Some(format!("overrun of {}", overrun_figure(*over))),
        Note::Watching
        | Note::AlreadyActive
        | Note::SessionStarted { .. }
        | Note::Stopping
        | Note::NoNewSession
        | Note::MeetingOffered { .. }
        | Note::MeetingSettled { .. }
        | Note::MeetingCleared
        | Note::Resumable(_)
        | Note::RosterAttached { .. }
        | Note::Recorded { .. }
        | Note::ActivityDebug(_) => None,
    }
}

/// What to log for a run that ended, if anything.
pub(crate) fn end_line(end: &RunEnd) -> Option<String> {
    match end {
        RunEnd::Clean => None,
        RunEnd::LockTaken { pid } => Some(match pid {
            Some(pid) => format!("another recorder holds the lock (pid {pid})"),
            None => "another recorder holds the lock".to_owned(),
        }),
        RunEnd::Permissions(MissingPermissions {
            screen_recording,
            microphone,
        }) => Some(format!(
            "missing permissions: screen recording {}, microphone {}",
            if *screen_recording { "missing" } else { "ok" },
            if *microphone { "missing" } else { "ok" },
        )),
        RunEnd::Failed(message) => Some(format!("run failed: {}", one_line(message))),
    }
}

#[cfg(target_os = "macos")]
/// What to log for a transcription that ended, if anything.
pub(crate) fn transcribe_end_line(end: &JobEnd) -> Option<String> {
    match end {
        // Locked: the sessions wait for the lock and are tried again, and the menu says so.
        JobEnd::Finished { failed: 0, .. } | JobEnd::Cancelled | JobEnd::Locked => None,
        JobEnd::Finished { failed, .. } => Some(format!("transcription: {failed} failed")),
        JobEnd::Failed(message) => Some(format!("transcription failed: {}", one_line(message))),
    }
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use super::*;
    use crate::record_status::fixtures::{meeting_of, offer_of, recorded, started};
    use meethook_enroll::MeetingLabel;

    #[test]
    fn failures_and_overruns_are_logged_without_the_meeting() {
        let overrun = Note::Overrun {
            title: "CALENDAR-MARKER".to_owned(),
            end: jiff::Timestamp::UNIX_EPOCH,
            over: Duration::from_secs(600),
            holders: vec![],
        };
        assert_eq!(note_line(&overrun).as_deref(), Some("overrun of 10m"));
        assert_eq!(
            note_line(&Note::BeginFailed("no device\nsecond line".to_owned())).as_deref(),
            Some("could not open a session: no device | second line")
        );
        assert!(note_line(&Note::MicStalled).is_some());
        assert_eq!(
            end_line(&RunEnd::Permissions(MissingPermissions {
                screen_recording: false,
                microphone: true,
            }))
            .as_deref(),
            Some("missing permissions: screen recording ok, microphone missing")
        );
    }

    /// The notes that carry a meeting, its people or its invite log nothing at all.
    #[test]
    fn attendees_and_invite_contents_never_reach_the_log() {
        let mut offer = offer_of("EVENT-1", "CALENDAR-MARKER");
        offer.calendar = "CALENDAR-MARKER".to_owned();
        offer.attendee_count = 4242;
        let meeting = meeting_of("EVENT-1", "CALENDAR-MARKER");
        let label = MeetingLabel::from(&meeting);
        let notes = [
            Note::MeetingOffered {
                offered: vec![offer],
                guess: Some(label.clone()),
            },
            Note::MeetingSettled {
                label: label.clone(),
            },
            Note::RosterAttached {
                event_id: "EVENT-1".to_owned(),
                attendees: vec![],
            },
            started(1),
            recorded(1, Some(&meeting)),
        ];
        for note in &notes {
            assert_eq!(note_line(note), None);
        }
    }
}
