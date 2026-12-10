//! The meethook on-disk session contract.
//!
//! `record`, `transcribe`, and `enroll` share no process, no IPC, and no state other than
//! the directory layout described here. That makes this crate the single seam the whole
//! tool hangs off: every path, file name, id format, and metadata field lives here and
//! nowhere else, so a change to the layout is a change to one crate.
//!
//! Layout, rooted at `~/meethook` by default:
//!
//! ```text
//! <root>/
//!   speakers.json                 enrolled-speaker embedding DB
//!   vocabulary.toml               optional word lists for biasing recognition (user-authored)
//!   exclusions.json               apps excluded from the mic-activity trigger (user-authored)
//!   record.lock                   held by a live `record`; keeps a second one out.
//!                                   Liveness is queryable without taking it -- see
//!                                   [`RecordLock::probe`]
//!   write.lock                    held by a live `transcribe`, `enroll`, `forget --yes` or
//!                                   `meeting`; keeps their writes from overlapping
//!   transcript.md.jinja           optional template every transcript.md is rendered through
//!   models/                       lazily fetched model weights
//!   sessions/
//!     <YYYYMMDD-HHMMSS>[-N]/      local-time id, numeric suffix on same-second collision
//!       mic.flac                  raw microphone track: 16 kHz mono 16-bit FLAC, never modified
//!                                   after recording (a session recorded before FLAC holds mic.wav,
//!                                   mono 32-bit float at the capture rate)
//!       mic.cleaned.flac          echo-cancelled derivative (16 kHz, 16-bit FLAC), written by transcribe
//!                                   (a session transcribed before FLAC may still hold mic.cleaned.wav)
//!       speaker.flac              system/speaker track, same format (or speaker.wav)
//!       session.json              presence == "valid/complete session"
//!       speaker_clusters.json     diarization output reused by enroll
//!       speaker_names.json        voices named by hand in this session only
//!       cleaning.json             outcome of the AEC pre-pass
//!       transcript.json           presence == "already transcribed"
//!       transcript.md             human-readable rendering
//! ```

mod atomic;
mod cleaning;
mod discovery;
mod exclusions;
mod flac;
mod id;
mod metadata;
mod paths;
mod record_lock;
mod resample;
mod speaker_clusters;
mod speaker_names;
mod speakers;
mod transcript;
mod transcript_render;
mod vocabulary;
mod write_lock;

// The header spelling of the tracks named above. A module rather than a flat re-export
// because its surface is constructors: `wav::create` reads better than `create_wav`.
// (A plain comment, not a doc comment: outer docs on a `mod` item resolve their intra-doc
// links in *this* scope, which breaks the links in wav.rs's own module doc.)
mod interrupted;
pub mod wav;

pub use atomic::{write_atomic, write_atomic_with};
pub use cleaning::{
    CLEANING_SCHEMA_VERSION, CancellationFailure, Cleaning, CleaningRecord, IsolationOutcome,
    IsolationSkip, NotMeasurable, PassThrough,
};
pub use discovery::{Classification, DiscoveredSession, discover_sessions};
pub use exclusions::{AppExclusions, AppIdentities, EXCLUSIONS_SCHEMA_VERSION};
pub use flac::{
    FLAC_BLOCK_SAMPLES, FLAC_SCALE, FlacTrackWriter, TRACK_RATE, declared_samples, quantize_sample,
};
pub use id::{SessionId, create_session_dir, discard_session_dir};
pub use interrupted::{
    RootNow, UnfinishedNow, interrupted_brief, interrupted_detail, recording_in_progress,
    unfinished_now,
};
pub use metadata::{
    Attendee, AttendeeStatus, HandLabel, Meeting, MeetingFit, RosterEdit, SESSION_SCHEMA_VERSION,
    SessionMetadata, TrackSync, overrun_past,
};
pub use paths::{Paths, SessionPaths};
pub use record_lock::{Acquisition, Holder, LockState, RecordLock};
pub use resample::{ResampleError, Resampler};
pub use speaker_clusters::{
    MIN_REPRESENTATIVE_SECONDS, RepresentativeSegment, SPEAKER_CLUSTERS_SCHEMA_VERSION,
    SpeakerCluster, SpeakerClusters, unknown_labels,
};
pub use speaker_names::{AssignedName, DeniedName, SPEAKER_NAMES_SCHEMA_VERSION, SpeakerNames};
pub use speakers::{
    Displaced, ENROLLED_SPEAKERS_SCHEMA_VERSION, EnrolledSpeaker, EnrolledSpeakers,
    MAX_REFERENCES_PER_SPEAKER, Stored,
};
pub use transcript::{
    SourceTrack, TRANSCRIPT_SCHEMA_VERSION, TimestampError, Transcript, TranscriptContext,
    TranscriptTemplate, TranscriptTime, Turn, VocabularyRecord, VoiceAt, YOU as SPEAKER_YOU,
    unknown_speaker,
};
pub use write_lock::{WriteAcquisition, WriteLock};

pub use vocabulary::{Selection, Vocabulary};

use std::path::PathBuf;

/// Everything that can go wrong while working with the on-disk contract.
///
/// Note what is *not* in here: an orphaned session (tracks but no `session.json`) is a normal,
/// expected classification, never an error.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("malformed session id {0:?}: expected YYYYMMDD-HHMMSS with an optional -N suffix")]
    MalformedSessionId(String),

    #[error(
        "could not allocate a session directory for {base:?}: {tried} same-second ids already exist"
    )]
    SessionIdExhausted { base: String, tried: u32 },

    #[error("i/o error at {path}: {source}")]
    Io {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },

    /// `vocabulary.toml` that is malformed, or a `--vocab` that cannot be honoured. `detail`
    /// carries the line and column when the file is the problem.
    #[error("vocabulary file {path}: {detail}")]
    Vocabulary { path: PathBuf, detail: String },

    #[error("malformed JSON at {path}: {source}")]
    Json {
        path: PathBuf,
        #[source]
        source: serde_json::Error,
    },

    /// A `transcript.md` template that would not compile, or that failed while rendering.
    ///
    /// A *missing* or unreadable template file is [`Error::Io`], which already names the path
    /// and the reason; this is the file that was read and then could not be used.
    ///
    /// The `{source}` here must stay a plain `{}` and must never become `{:#}`, and nothing may
    /// call `minijinja::Error::display_debug_info`. minijinja's alternate form dumps the
    /// template's variables, and those include `Meeting::notes` -- the verbatim invite body,
    /// which that field's own documentation commits to never leaving `session.json`. The plain
    /// form is a syntax or undefined-value diagnosis with a line number and nothing else, which
    /// is all a user needs to fix a template.
    #[error("could not use the transcript template at {path}: {source}")]
    Template {
        path: PathBuf,
        #[source]
        source: minijinja::Error,
    },

    /// A file that parsed fine but claims a schema version this build has never heard of. In
    /// practice that means a newer meethook wrote it and this one has been downgraded onto it.
    ///
    /// Distinct from [`Error::Json`] on purpose: that is "these bytes are not the shape I
    /// expected", and a user's remedy is to look at the file. This is "these bytes are a shape
    /// I have no rule for", and the remedy is to move the binary rather than the data -- so the
    /// remedy is in the `Display` here rather than appended by each caller, because both
    /// readers of `speakers.json` reach it outside any per-session loop and simply `?` it.
    ///
    /// The wording covers a version below the readable range as well as above it, because the
    /// gate is a range check and a message that assumed "newer" would be a guess. `oldest` and
    /// `newest` are the range this build reads, inclusive.
    #[error(
        "{path} claims schema_version {found}, which this build does not understand (it reads \
         {oldest} through {newest}) -- upgrade meethook if a newer one wrote that file, or move \
         it aside to start a new database"
    )]
    UnsupportedSchema {
        path: PathBuf,
        found: u32,
        oldest: u32,
        newest: u32,
    },
}

pub type Result<T> = std::result::Result<T, Error>;

impl Error {
    pub(crate) fn io(path: impl Into<PathBuf>, source: std::io::Error) -> Self {
        Error::Io {
            path: path.into(),
            source,
        }
    }

    pub(crate) fn json(path: impl Into<PathBuf>, source: serde_json::Error) -> Self {
        Error::Json {
            path: path.into(),
            source,
        }
    }

    pub(crate) fn template(path: impl Into<PathBuf>, source: minijinja::Error) -> Self {
        Error::Template {
            path: path.into(),
            source,
        }
    }
}
