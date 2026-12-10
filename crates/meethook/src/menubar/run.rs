//! One run of the recorder on a thread of its own, so AppKit can have the main one.

use std::io;
use std::sync::mpsc::{self, Receiver, Sender, TryRecvError};
use std::thread::{self, JoinHandle};

use anyhow::Result;
use meethook_record::{Recorder, preflight};
use meethook_session::Paths;

use super::model::{MissingPermissions, RunEnd};
use crate::record::{Event, LockTaken, Note, Reporter, listen, with_record_lock};

/// A run under way.
pub(crate) struct Run {
    events: Sender<Event>,
    notes: Receiver<Note>,
    worker: JoinHandle<Result<()>>,
}

impl Run {
    pub fn start(paths: Paths) -> io::Result<Run> {
        let (events, rx) = mpsc::channel();
        let (note_tx, notes) = mpsc::channel();
        let tx = events.clone();
        let worker = thread::Builder::new()
            .name("record".to_owned())
            .spawn(move || {
                // Outside the lock, so that the note channel closing means the lock is free.
                let mut sink = Notes(note_tx);
                with_record_lock(&paths, || {
                    let recorder = Recorder::new(preflight()?)?;
                    if let Some(problem) = meethook_record::request_calendar_access() {
                        sink.note(Note::CalendarProblem(problem.to_string()));
                    }
                    // A stop asked for while a permission prompt was up. Left to the loop, it
                    // would be seen only after a call already in progress opened a session.
                    if rx.try_iter().any(|event| matches!(event, Event::Interrupt)) {
                        return Ok(());
                    }
                    listen(&paths, &recorder, &tx, rx, &mut sink)
                })
            })?;
        Ok(Run {
            events,
            notes,
            worker,
        })
    }

    /// The next thing the run has said: `Ok(None)` when there is nothing new, `Err` once it has
    /// ended and freed the recording lock.
    pub fn poll(&self) -> Result<Option<Note>, Ended> {
        match self.notes.try_recv() {
            Ok(note) => Ok(Some(note)),
            Err(TryRecvError::Empty) => Ok(None),
            Err(TryRecvError::Disconnected) => Err(Ended),
        }
    }

    /// Finalizes any live session and ends the run.
    pub fn stop(&self) {
        let _ = self.events.send(Event::Interrupt);
    }

    /// Ends the live session and keeps listening.
    pub fn stop_recording(&self) {
        let _ = self.events.send(Event::StopSession);
    }

    /// Asks to record the call that is up right now, after Stop This Recording. The run
    /// declines if the call has ended in the meantime.
    pub fn resume_recording(&self) {
        let _ = self.events.send(Event::ResumeRecording);
    }

    /// Attaches the offered meeting with this event id. The run drops an id it did not offer.
    pub fn pick_meeting(&self, event_id: String) {
        let _ = self.events.send(Event::MeetingPicked(event_id));
    }

    /// Removes the live session's meeting.
    pub fn clear_meeting(&self) {
        let _ = self.events.send(Event::MeetingCleared);
    }

    /// How a run that has [`Ended`] did so.
    pub fn outcome(self) -> RunEnd {
        match self.worker.join() {
            Ok(Ok(())) => RunEnd::Clean,
            Ok(Err(error)) => {
                if let Some(meethook_record::Error::Permissions(missing)) = error.downcast_ref() {
                    RunEnd::Permissions(MissingPermissions {
                        screen_recording: missing.screen_recording,
                        microphone: missing.microphone,
                    })
                } else if let Some(taken) = error.downcast_ref::<LockTaken>() {
                    RunEnd::LockTaken {
                        pid: taken.holder.pid,
                    }
                } else {
                    RunEnd::Failed(format!("{error:#}"))
                }
            }
            Err(_panic) => RunEnd::Failed("The recorder crashed".to_owned()),
        }
    }
}

/// The run is over and its lock is free.
pub(crate) struct Ended;

struct Notes(Sender<Note>);

impl Reporter for Notes {
    fn note(&mut self, note: Note) {
        // Nobody listening is not the recording's problem.
        let _ = self.0.send(note);
    }
}
