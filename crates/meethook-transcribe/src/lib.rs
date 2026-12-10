//! Turning recorded sessions into transcripts.
//!
//! Both captured tracks end up in one transcript. The microphone track is recognised and
//! labelled `You` -- there is exactly one local speaker, so it is never diarized -- while the
//! speaker track is diarized, recognised, and merged in chronologically with each
//! participant turn attributed to a distinct voice.
//!
//! The batch rules live here rather than in the CLI because they are the part with teeth --
//! never redo work silently, never let one bad session take down the rest, never fetch a
//! 1.6 GB model in order to do nothing -- and they need to be testable against a fake
//! recognizer rather than a real one.

mod aec;
mod align;
mod asr;
mod attribution;
mod audio;
mod diarize;
mod fbank;
mod gate;
mod gpu;
mod identify;
mod import;
mod levels;
mod loudness;
mod merge;
mod mic_isolation;
#[cfg(mlx_engine)]
mod mlx_isolator;
#[cfg(mlx_engine)]
mod mlx_kernels;
#[cfg(mlx_engine)]
mod mlx_metallib;
mod models;
// Not called by production code until TASK-088.08 diarizes with Nemotron.
#[allow(dead_code)]
mod nemotron_cache;
mod nemotron_diarize;
mod nemotron_mel;
// Reached through the re-export below until TASK-088.08 diarizes with it.
mod nemotron_stream;
mod nemotron_turns;
// Likewise not called until TASK-088.06 (the `nemotron-step` example reaches it through the
// re-exports below).
#[allow(dead_code)]
mod nemotron_graph;
// Public, unlike every other module here, for the same reason `meethook_session::wav` is: its
// two functions are called `mix` and `write`, and those names carry their meaning only next to
// the module's own.
//
// A plain comment rather than a doc comment deliberately: an outer doc comment on a `mod` item
// merges with that module's inner `//!` block and makes rustdoc resolve the whole thing in
// *this* scope, where `mix` is not a name -- so the module's own docs would fail
// `-D rustdoc::broken-intra-doc-links` for links that are correct where they are written.
pub mod mixdown;
mod onnx;
mod progress;
mod reference_policies;
mod speakers;
mod timeline;
mod trials;
mod vad;
mod voice_isolator;
mod voice_vectors;

use std::io::Write;
use std::path::PathBuf;

pub use aec::{Cleaned, Cleaning, PassThrough, cancel_bleed};
pub use align::{Alignment, NotMeasurable, measure_reference_lag};
pub use asr::{AsrEngine, AsrSegment, SpeechToText};
pub use attribution::{Attribution, Naming, attributions, resolve_denials};
pub use audio::{TARGET_RATE, read_track_16k_mono};
pub use diarize::{Diarization, Diarize, SpeakerTurn};
pub use gpu::{CPU_ENV_VAR, NoMetalDevice};
pub use identify::{
    IDENTIFY_DISTANCE, Identification, Resemblance, TENTATIVE_DISTANCE, TENTATIVE_FLOOR_SECONDS,
    TentativePair, heard_at_once, identify_clusters, rank_enrolled, tentative_identifications,
    tentative_pairs,
};
pub use import::{BuiltSession, ImportedSource, MIC_SILENCE_S, SPLICE_GAP_S, build_session};
pub use levels::{LevelSummary, RUN_BRIDGE_S, SILENCE_FLOOR};
pub use mic_isolation::{
    GateSpeechFinder, IsolatedMic, Isolation, IsolationReport, IsolationStage, SpeechFinder,
    VoiceIsolation,
};
// The measurement only, not the module: `loudness` stays private because its constants and
// block arithmetic are BS.1770's business rather than a caller's. The one number comes out so
// that `examples/session-mixdown.rs` can report a track's loudness in LUFS beside the gain
// `mixdown` gave it, instead of only the gain.
pub use loudness::integrated_lufs;
pub use merge::merge;
pub use models::{
    ASR_MODEL, EMBEDDING_MODEL, FIRERED_VAD_MODEL, NEMOTRON_DIARIZATION_DATA,
    NEMOTRON_DIARIZATION_GRAPH, NEMOTRON_DIARIZATION_MODELS, VOICE_ISOLATOR_MLX_MODEL,
    VOICE_ISOLATOR_MODEL,
};
pub use nemotron_diarize::NemotronDiarizer;
pub use nemotron_graph::{NemotronGraph, StepOutput, encoder_valid};
pub use nemotron_mel::NemotronMel;
pub use nemotron_stream::{SpeakerStep, speaker_probabilities};
pub use nemotron_turns::{SlotTurn, slot_turns};
pub use onnx::{Loaded, open_session};
pub use progress::{Download, emit, exit_when_stdin_closes, json_events, note, set_json_events};
pub use reference_policies::{
    ArmReport, ClosedSet, Misattribution, PolicyItem, PolicyReport, PolicySweep, PolicyVerdict,
    ReferencePolicy, policy_references, policy_sweep,
};
pub use speakers::SPEAKER_FLOOR_SECONDS;
pub use timeline::{mic_offset_seconds, speaker_offset_seconds};
pub use trials::{
    EqualError, Spread, Trial, TrialReport, ZeroFalseAccept, score_trials, wilson_interval,
};
pub use vad::{FireRedVad, SpeechRegion, VadTuning, regions_from};
pub use voice_isolator::VoiceIsolator;
pub use voice_vectors::{GroupDistance, cosine_distance, group_distance};

use meethook_session::{
    Classification, CleaningRecord, DiscoveredSession, EnrolledSpeakers, IsolationOutcome,
    IsolationSkip, Paths, SessionId, SessionMetadata, SpeakerClusters, SpeakerNames, Transcript,
    TranscriptContext, TranscriptTemplate, discover_sessions, unfinished_now,
};

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error(transparent)]
    Session(#[from] meethook_session::Error),

    /// `transparent` rather than `"{0}"`, matching `meethook_record::Error::Permissions`:
    /// the latter makes `anyhow` print this long, multi-line message twice -- once as the
    /// error and once as its own cause.
    #[error(transparent)]
    NoMetalDevice(#[from] NoMetalDevice),

    #[error("could not read {path} as audio: {source}")]
    Wav {
        path: PathBuf,
        #[source]
        source: hound::Error,
    },

    /// A FLAC track that would not decode, or a track that would not encode. One variant for
    /// both directions because the only thing a reader wants is the path and the sentence.
    #[error("FLAC error on {path}: {detail}")]
    Flac { path: PathBuf, detail: String },

    #[error("{path} is not a track this tool can read: {detail}")]
    UnsupportedAudio { path: PathBuf, detail: String },

    /// Anything that goes wrong producing `meeting.opus`: the Opus encoder, the Ogg framing
    /// around it, or the write underneath both. A `String` rather than a `#[source]` because
    /// the three failures arrive as three unrelated error types and the only thing a reader
    /// wants from any of them is the sentence they print.
    #[error("could not write {path}: {detail}")]
    Mixdown { path: PathBuf, detail: String },

    /// Audio that cannot produce a turn, a cluster or an embedding: a wav whose data chunk
    /// holds nothing, or no source files at all. Raised by [`build_session`] rather than
    /// tolerated, because a session assembled from it would be indistinguishable from a
    /// successful recording in which nobody spoke.
    #[error("cannot build a session: {detail}")]
    NoAudio { detail: String },

    #[error("resampling failed: {0}")]
    Resample(String),

    #[error("speech recognition failed: {source}")]
    Asr {
        #[source]
        source: Box<dyn std::error::Error + Send + Sync>,
    },

    /// The recorder asserts a sane timebase before it writes one, so this means a
    /// hand-edited or corrupted `session.json` rather than a real machine.
    #[error("session.json for {session} reports an unusable clock timebase {numer}/{denom}")]
    DegenerateTimebase {
        session: SessionId,
        numer: u32,
        denom: u32,
    },

    /// Everything that can go wrong once the embedding graph is loaded: inference through the
    /// embedding model, or an output that is not the 256-dimensional vector speakers are
    /// compared by.
    #[error("speaker embedding failed: {0}")]
    Embedding(String),

    /// Loading or running the voice-activity detector. A `String` so the message can say which
    /// stage failed (the embedded statistics, the graph's inputs, the cache it handed back)
    /// without a caller having to know that [`FireRedVad`] sits on ONNX Runtime.
    #[error("voice activity detection failed: {0}")]
    Vad(String),

    /// Inference through the Nemotron graph, or an input or output that does not match the
    /// contract in doc-015. Loading is [`Error::Onnx`].
    #[error("Nemotron diarization failed: {0}")]
    Nemotron(String),

    /// Loading or running the voice isolator, or an output that does not match its graph
    /// contract (see [`crate::VOICE_ISOLATOR_MODEL`]).
    #[error("voice isolation failed: {0}")]
    VoiceIsolator(String),

    /// The graph's rotary position table holds 5000 encoder frames and cannot grow, so a step
    /// whose cache, FIFO and chunk together exceed that cannot run at all.
    #[error(
        "a Nemotron step of {cached} cached + {chunk} chunk encoder frames exceeds the graph's \
         limit of {limit} encoder frames (400 s); the cache and FIFO are held to {cache_len} + \
         {fifo} frames and a chunk to {chunk_len} + {right} right-context frames, so a step \
         this long means the caller is not chunking"
    )]
    NemotronPositionLimit {
        cached: usize,
        chunk: usize,
        limit: usize,
        cache_len: usize,
        fifo: usize,
        chunk_len: usize,
        right: usize,
    },

    #[error("could not load the ONNX model at {path}: {source}")]
    Onnx {
        path: PathBuf,
        #[source]
        source: Box<ort::Error>,
    },

    /// No `{source}` in the message even though one is attached: `anyhow` already prints the
    /// cause under "Caused by", and interpolating it here as well prints it twice. Harmless
    /// for a one-line ort failure, unreadable for the several-line [`NoMetalDevice`] one that
    /// also arrives through here.
    #[error("could not load the speech recognition model")]
    Engine {
        #[source]
        source: Box<dyn std::error::Error + Send + Sync>,
    },

    #[error("could not write output: {0}")]
    Output(#[from] std::io::Error),
}

pub type Result<T> = std::result::Result<T, Error>;

impl Error {
    fn wav(path: impl Into<PathBuf>, source: hound::Error) -> Self {
        Error::Wav {
            path: path.into(),
            source,
        }
    }

    fn mixdown(path: impl Into<PathBuf>, detail: impl Into<String>) -> Self {
        Error::Mixdown {
            path: path.into(),
            detail: detail.into(),
        }
    }
}

/// Everything transcription needs a model for, opened together.
///
/// One value rather than two factories because the laziness has to be a single decision.
/// Three separate "have we opened this yet" states would each need the same guard, and the
/// invariant that matters -- a batch with nothing to do downloads nothing at all -- would
/// then be three invariants, any one of which could quietly stop holding.
pub struct Engines {
    pub asr: Box<dyn SpeechToText>,
    pub diarizer: Box<dyn Diarize>,
    /// Isolates the mic track's speech before recognition, or says why it does not.
    pub isolation: Isolation,
    /// How each session's vocabulary is chosen; `None` applies no vocabulary at all.
    pub vocabulary: Option<VocabularyChoice>,
}

/// The parsed `vocabulary.toml` and the explicit `--vocab` name, if any. The profile is picked
/// per session because a title-matched profile depends on that session's calendar event.
pub struct VocabularyChoice {
    pub vocabulary: meethook_session::Vocabulary,
    pub explicit: Option<String>,
}

/// Opens both engines. Boxed and fallible so the caller owns model acquisition, and so the
/// batch can decide whether opening them is worth doing at all.
pub type EngineFactory<'a> =
    dyn FnMut() -> std::result::Result<Engines, Box<dyn std::error::Error + Send + Sync>> + 'a;

/// What a batch did, so the caller can pick an exit status without re-deriving it.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct BatchReport {
    pub transcribed: usize,
    pub skipped: usize,
    pub failed: usize,
}

/// Transcribes one session, returning the transcript without writing it.
///
/// Not writing the *transcript* is deliberate: the caller decides, which is what keeps skip
/// and `--force` logic in one place instead of spread between here and there. The two files
/// that *are* written here -- `mic.cleaned.flac` and `speaker_clusters.json` -- are not
/// results the caller chooses to keep but by-products of the work: one is the audio
/// recognition actually ran on, the other is what spares `enroll` from re-running diarization
/// over the whole meeting later. `speaker_clusters.json` lands before this returns, so a
/// crash between here and the caller's write leaves clusters with no transcript -- which the
/// next run simply overwrites -- rather than a transcript naming clusters nobody stored.
///
/// The speaker track is read once and used three times: as the echo canceller's reference,
/// as diarization's input, and as the second recognition pass. A long meeting resampled
/// three times over would cost seconds for nothing.
///
/// `progress` receives one line about the echo-cancellation pre-pass. A user whose sessions
/// quietly stopped being cleaned should be able to see that from normal output rather than
/// from a mysteriously worse transcript.
///
/// A session with no `speaker.wav`, or an empty one, degrades to a mic-only transcript
/// rather than failing. A recording with nothing on the far end is a normal recording.
///
/// `speakers` is the enrolled database, handed in already loaded rather than read from
/// `paths` here. The read belongs to the batch -- one file, one read, however many sessions
/// -- and passing the values keeps this function testable against a hand-built database with
/// no filesystem in the way.
pub fn transcribe_session(
    session: &DiscoveredSession,
    asr: &mut dyn SpeechToText,
    diarizer: &mut dyn Diarize,
    speakers: &EnrolledSpeakers,
    mixdown_settings: mixdown::Settings,
    progress: &mut dyn Write,
) -> Result<Transcript> {
    transcribe_session_isolating(
        session,
        asr,
        diarizer,
        &mut Isolation::Off,
        speakers,
        mixdown_settings,
        progress,
    )
}

/// [`transcribe_session`] with an optional mic-isolation stage.
///
/// With [`Isolation::Ready`], the voice isolator runs over the speech regions of the AEC-cleaned mic track
/// after the cleaned track is written and before recognition, and recognition hears the
/// isolated track (same length and timeline). `meeting.opus` is mixed from the isolated speech
/// with silence between regions ([`IsolatedMic`]) rather than from the recognition track:
/// splicing isolated regions into a noisy track would make the background noise step on and
/// off in the mix. `mic.cleaned.flac` stays pre-isolation. The speaker track, the
/// echo canceller's reference, diarization's input and the speaker pass are never touched.
/// One progress line says what the stage did. With [`Isolation::Off`] this is exactly
/// [`transcribe_session`]. With [`Isolation::Unavailable`] recognition hears the un-isolated
/// track and a progress line says so. Either way the outcome is recorded in `cleaning.json`
/// ([`IsolationOutcome`]), so a later rewrite can tell which audio the transcript came from.
pub fn transcribe_session_isolating(
    session: &DiscoveredSession,
    asr: &mut dyn SpeechToText,
    diarizer: &mut dyn Diarize,
    isolation: &mut Isolation,
    speakers: &EnrolledSpeakers,
    mixdown_settings: mixdown::Settings,
    progress: &mut dyn Write,
) -> Result<Transcript> {
    let metadata = session.load_metadata()?;

    // An unreadable or absent `speaker.wav` is not fatal here, unlike `mic.wav`: it is the
    // far end of the call, and a call with no far end recorded is still a call.
    let speaker_track =
        audio::read_track_16k_mono(&session.paths.speaker_track()).unwrap_or_default();
    let (mic_track, cleaning) = clean_mic_track(
        session,
        &speaker_track,
        crate::timeline::mic_minus_speaker_seconds(&metadata)?,
        progress,
    )?;

    let label = session.id.to_string();
    let (mic_for_asr, gated_mic, isolation_outcome) = match isolation {
        Isolation::Ready(stage) => {
            let (tracks, report) = stage.run_reporting(&mic_track, &label, progress)?;
            let outcome = if report.regions == 0 {
                IsolationOutcome::Skipped {
                    reason: IsolationSkip::NoSpeech,
                }
            } else {
                IsolationOutcome::Ran {
                    regions: report.regions,
                    isolated_s: report.isolated_s,
                    total_s: report.total_s,
                }
            };
            (tracks.for_recognition, Some(tracks.for_mixdown), outcome)
        }
        Isolation::Off => (mic_track, None, IsolationOutcome::DisabledByFlag),
        Isolation::Unavailable(reason) => {
            writeln!(
                progress,
                "{label}  mic isolation skipped: {reason}; using the un-isolated mic track"
            )?;
            (
                mic_track,
                None,
                IsolationOutcome::Skipped {
                    reason: IsolationSkip::ModelUnavailable {
                        detail: reason.clone(),
                    },
                },
            )
        }
    };
    // Written before recognition, the slow part, so a run stopped during it still leaves a
    // listenable recording. Without isolation the mix takes the same track recognition hears.
    write_mixdown(
        session,
        gated_mic.as_deref().unwrap_or(&mic_for_asr),
        &speaker_track,
        &metadata,
        mixdown_settings,
    )?;
    CleaningRecord::new(session.id.clone(), cleaning)
        .with_isolation(isolation_outcome)
        .write(&session.paths)?;
    let mic_segments = asr.transcribe(&mic_for_asr)?;

    // Diarize before recognising the speaker track, so a diarization failure costs a
    // recognition pass over the meeting that would have been thrown away anyway.
    let (diarization, speaker_segments) = if speaker_track.is_empty() {
        (Diarization::default(), Vec::new())
    } else {
        let diarization = diarizer.diarize(&speaker_track)?;
        let segments = asr.transcribe(&speaker_track)?;
        (diarization, segments)
    };

    // Names are decided here rather than inside `merge`, and are never written back into
    // `speaker_clusters.json`: that file is what diarization honestly knows about the audio,
    // and `enroll` reads it expecting to find no names in it.
    let clusters = SpeakerClusters::new(session.id.clone(), diarization.clusters);
    clusters.write(&session.paths)?;

    let identified = identify::identify_clusters(&clusters.clusters, speakers);
    // The second band runs after the strict pass and guesses only from its image: fragments
    // below the floor that clear the looser cut against a name this session already confirmed
    // elsewhere. Vacuous when the strict pass named nobody, which is the short-recording case.
    let tentative = identify::tentative_identifications(&clusters.clusters, speakers, &identified);
    // Voices the user named by hand in an earlier `enroll` run over this session. Read here
    // rather than passed in like `speakers` because it is one file per session, so there is no
    // batch-level read to hoist it into -- and reading it is what makes a `--force`
    // re-transcribe keep the names a person gave instead of silently reverting them. Its
    // denials resolve through the same bit-exact rule as its affirmations, so a refused guess
    // stays refused on every rewrite rather than coming back on the next force run.
    let assigned = SpeakerNames::read_or_empty(&session.paths, &session.id)?;

    let turns = merge::merge(
        mic_segments,
        mic_offset_seconds(&metadata)?,
        speaker_segments,
        speaker_offset_seconds(&metadata)?,
        &diarization.turns,
        Naming::new(&clusters.clusters, &identified, &assigned.names)
            .with_one_remote_speaker(metadata.one_remote_speaker.as_deref())
            .with_tentative(&tentative)
            .with_denials(&attribution::resolve_denials(
                &clusters.clusters,
                &assigned.denied,
            )),
    );

    Ok(Transcript::new(session.id.clone(), turns))
}

/// Runs transcription over a selection of sessions, reporting progress to `out`.
///
/// Reads nothing from stdin and prompts for nothing, on every path. That is not incidental:
/// this command is meant to be pointed at a directory of meetings and left alone, which is
/// why naming unrecognized speakers lives in a separate `enroll` command instead.
///
/// `open_engine` is called at most once, and only when there is real work -- a rerun over an
/// already-transcribed directory must not trigger a multi-gigabyte model download in order
/// to then do nothing.
///
/// `isolate` is the requested mic-isolation setting. The factory is what acts on it; here it
/// is only compared with what an already-transcribed session recorded, so a re-run without
/// `--force` under a different setting reports the mismatch instead of silently mixing them.
///
/// `template` is handed in already compiled rather than resolved here, so a template with a
/// syntax error costs the caller a millisecond at start-up instead of an hour of recognition
/// followed by a batch that can write nothing.
///
/// `mixdown_settings` is validated by the same argument: a bitrate or pan the encoder would
/// reject is refused where the user typed it, not partway through the batch.
#[allow(clippy::too_many_arguments)] // one flat call per CLI option; a settings struct would only rename them
pub fn run_batch(
    paths: &Paths,
    requested: &[SessionId],
    force: bool,
    isolate: bool,
    template: &TranscriptTemplate,
    mixdown_settings: mixdown::Settings,
    open_engine: &mut EngineFactory<'_>,
    out: &mut dyn Write,
) -> Result<BatchReport> {
    let discovered = discover_sessions(paths)?;
    let mut report = BatchReport::default();

    // An id the user named that is not on disk is worth reporting individually; transcribing
    // three of four requested sessions and exiting 0 would look like success.
    for id in requested {
        if !discovered.iter().any(|session| &session.id == id) {
            writeln!(out, "{id}  not found")?;
            progress::emit(serde_json::json!({
                "event": "session_failed", "id": id.to_string(), "error": "not found",
            }));
            report.failed += 1;
        }
    }

    let selected: Vec<&DiscoveredSession> = if requested.is_empty() {
        discovered.iter().collect()
    } else {
        discovered
            .iter()
            .filter(|session| requested.contains(&session.id))
            .collect()
    };

    if selected.is_empty() && requested.is_empty() {
        writeln!(
            out,
            "No sessions found in {}",
            paths.sessions_dir().display()
        )?;
        return Ok(report);
    }

    // Partitioned before the model is touched, so the "nothing to do" case costs nothing.
    let mut work = Vec::new();
    for session in selected {
        match session.classification {
            Classification::Orphaned => {
                // The body is enroll's pass-over body verbatim -- one event, named one way -- and
                // it comes from a chooser that asked the kernel first, so a call being captured
                // right now is never described as one that stopped.
                writeln!(
                    out,
                    "{}  skipped: {}",
                    session.id,
                    unfinished_now(paths, &session.paths).brief()
                )?;
                progress::emit(serde_json::json!({
                    "event": "session_skipped", "id": session.id.to_string(), "reason": "unfinished",
                }));
                report.skipped += 1;
            }
            Classification::Transcribed if !force => {
                // A transcript made from different mic audio than this run would use is not
                // quietly accepted as current, and not quietly redone either: the skip names
                // the difference. A record that predates isolation (`None`) says nothing, so
                // it reads as the plain case.
                let recorded = CleaningRecord::read_if_present(&session.paths)?
                    .and_then(|record| record.isolation)
                    .map(|outcome| outcome.was_requested());
                match recorded {
                    Some(was_on) if was_on != isolate => writeln!(
                        out,
                        "{}  skipped: already transcribed with mic isolation {}; this run asked \
                         for {} (use --force to redo)",
                        session.id,
                        if was_on { "on" } else { "off" },
                        if isolate { "on" } else { "off" },
                    )?,
                    _ => writeln!(
                        out,
                        "{}  skipped: already transcribed (use --force to redo)",
                        session.id
                    )?,
                }
                progress::emit(serde_json::json!({
                    "event": "session_skipped",
                    "id": session.id.to_string(),
                    "reason": "already transcribed",
                }));
                report.skipped += 1;
            }
            _ => work.push(session),
        }
    }

    if work.is_empty() {
        writeln!(out, "Nothing to transcribe.")?;
        return Ok(report);
    }

    // After the partition, so a batch with nothing to do reads nothing it does not need, and
    // once for the batch rather than once per session: `write.lock` (taken by the caller in
    // `meethook`'s commands.rs) keeps `enroll` from running concurrently with
    // `transcribe`, so re-reading between sessions would only make a batch's output depend on
    // when each session happened to be reached.
    let speakers = EnrolledSpeakers::read_or_empty(paths)?;

    let mut engines = open_engine().map_err(|source| Error::Engine { source })?;

    let session_count = work.len();
    for (index, session) in work.into_iter().enumerate() {
        // Held to the end of this iteration, so every phase inside it is headed by the
        // session it belongs to, and the next session's phases are not.
        let _scope = progress::session(index + 1, session_count, &session.id);
        writeln!(out, "{}  transcribing...", session.id)?;
        match transcribe_and_write(
            session,
            &mut engines,
            &speakers,
            template,
            mixdown_settings,
            out,
        ) {
            Ok(turns) => {
                writeln!(out, "{}  {turns} turn(s)", session.id)?;
                progress::emit(serde_json::json!({
                    "event": "session_finished", "id": session.id.to_string(), "turns": turns,
                }));
                report.transcribed += 1;
            }
            // One unreadable session must not cost the user the rest of the batch.
            Err(e) => {
                writeln!(out, "{}  failed: {e}", session.id)?;
                progress::emit(serde_json::json!({
                    "event": "session_failed", "id": session.id.to_string(), "error": e.to_string(),
                }));
                report.failed += 1;
            }
        }
    }

    Ok(report)
}

fn transcribe_and_write(
    session: &DiscoveredSession,
    engines: &mut Engines,
    speakers: &EnrolledSpeakers,
    template: &TranscriptTemplate,
    mixdown_settings: mixdown::Settings,
    progress: &mut dyn Write,
) -> Result<usize> {
    // Before the (long) transcription, so an ambiguous title fails the session at once. Only
    // the title of a strongly-fitted event is used, and only to pick a profile: it is neither
    // printed nor stored.
    let early_metadata = session.load_metadata()?;
    let vocabulary_profile = if let Some(choice) = &engines.vocabulary {
        let title = early_metadata
            .meeting
            .as_ref()
            .filter(|m| m.fit.is_strong())
            .map(|m| m.title.as_str());
        let selection = choice
            .vocabulary
            .select(choice.explicit.as_deref(), title)?;
        let dropped = engines.asr.set_vocabulary(&selection.terms);
        // A recognizer with no vocabulary option (the Cohere Nano engine) ignores the terms and
        // reports no prompt. Say so once, and record nothing: a record claiming a profile
        // biased a transcript it never touched would be false.
        if !selection.terms.is_empty() && engines.asr.vocabulary_prompt().is_none() {
            writeln!(
                progress,
                "{}  Note: this speech model has no vocabulary biasing; vocabulary.toml is not applied.",
                session.id
            )?;
            None
        } else {
            if dropped > 0 {
                writeln!(
                    progress,
                    "{}  Note: {dropped} vocabulary terms did not fit the prompt window.",
                    session.id
                )?;
            }
            if let Some(profile) = &selection.profile {
                writeln!(progress, "{}  vocabulary profile: {profile}", session.id)?;
            }
            Some(selection.profile)
        }
    } else {
        None
    };
    let transcript = transcribe_session_isolating(
        session,
        engines.asr.as_mut(),
        engines.diarizer.as_mut(),
        &mut engines.isolation,
        speakers,
        mixdown_settings,
        progress,
    )?;
    // Re-read rather than returned from `transcribe_session`, which stays a function of the
    // audio and returns only the transcript. One small JSON read beside a recognition pass over a
    // whole meeting is not a cost worth widening that signature for.
    let metadata = session.load_metadata()?;
    // Read back from the engine: the recorded text must be the text the recognizer got.
    let record = match (vocabulary_profile, engines.asr.vocabulary_prompt()) {
        (Some(profile), Some(prompt)) => Some(meethook_session::VocabularyRecord {
            profile,
            prompt: prompt.to_owned(),
        }),
        _ => None,
    };
    let transcript = transcript.with_vocabulary(record);
    transcript.write(&session.paths, template, &TranscriptContext::now(&metadata))?;
    Ok(transcript.turns.len())
}

/// Removes speaker bleed from the mic track, writes the result to `mic.cleaned.flac`, and
/// returns it for recognition.
///
/// The cleaned track is written on every path, including the ones where nothing was
/// cancelled. That is what lets everything downstream read one file with no branch to get
/// wrong, and it means `mic.wav` is never the thing being transcribed -- so nobody can
/// accidentally re-point ASR at the uncleaned track.
///
/// An empty `speaker` is not fatal here, unlike an unreadable `mic.wav`. A session with no
/// reference is a session with nothing to cancel, which is a normal recording, not a broken
/// one.
fn clean_mic_track(
    session: &DiscoveredSession,
    speaker: &[f32],
    mic_minus_speaker_s: f64,
    progress: &mut dyn Write,
) -> Result<(Vec<f32>, meethook_session::Cleaning)> {
    let mic = audio::read_track_16k_mono(&session.paths.mic_track())?;

    let mut cleaned = aec::cancel_bleed(&mic, speaker, mic_minus_speaker_s);
    writeln!(progress, "{}  {}", session.id, cleaned.cleaning)?;
    // The file holds 16-bit samples, so recognition is handed the same ones rather than the
    // float original: a rerun then hears exactly what this run did.
    audio::quantize_to_16_bit(&mut cleaned.audio);
    audio::write_cleaned_track_flac(&session.paths.mic_cleaned_flac(), &cleaned.audio)?;
    let record = meethook_session::Cleaning::from(cleaned.cleaning);
    // Written now with the isolation choice still unknown, so a crash in the (long) isolation
    // pass leaves the AEC outcome behind; the caller rewrites it once the choice is settled.
    CleaningRecord::new(session.id.clone(), record.clone()).write(&session.paths)?;

    Ok((cleaned.audio, record))
}

/// Writes `meeting.opus`: both tracks on the transcript's own timeline, panned apart, as one
/// compressed file any player opens.
///
/// Three things are decided by where this is called from rather than by anything inside it.
///
/// *The cleaned mic track, not the raw one.* Both are in memory here, and the raw one still
/// carries the far end bleeding back in through the microphone, delayed by the acoustic path.
/// Summing that into a partly-panned mix is comb filtering and audible echo. When mic isolation
/// ([`transcribe_session_isolating`]) ran, `mic` is its gated track instead: the isolated speech
/// with silence between regions, so the recording has the isolated voice and none of the noise
/// it removed. Either way the mix is made from the mic audio recognition hears inside speech
/// regions, so the recording and the text tell the same story.
///
/// *The 16 kHz tracks already in memory, not a second read at the native rate.* Both are
/// already loaded and resampled by this point, so the mixdown costs one pass over memory and
/// no file I/O; re-reading the originals for a 48 kHz mix would cost another ~460 MB of
/// reading for a band a far end already through a conferencing codec may not even have.
///
/// *Before recognition, not after.* An hour of recognition interrupted halfway still leaves a
/// listenable recording behind, which is the same argument that puts `mic.cleaned.flac` where
/// it is.
///
/// The offsets are the ones `merge` puts into the transcript, taken from the recorded host
/// ticks, so "the audio agrees with the timeline the transcript states" is true by
/// construction rather than by two call sites happening to agree.
fn write_mixdown(
    session: &DiscoveredSession,
    mic: &[f32],
    speaker: &[f32],
    metadata: &SessionMetadata,
    settings: mixdown::Settings,
) -> Result<()> {
    let sources = [
        mixdown::Source {
            samples: mic,
            offset_s: mic_offset_seconds(metadata)?,
            pan: -settings.pan,
        },
        mixdown::Source {
            samples: speaker,
            offset_s: speaker_offset_seconds(metadata)?,
            pan: settings.pan,
        },
    ];

    mixdown::write(
        &session.paths.meeting_opus(),
        &mixdown::mix_with(&sources, TARGET_RATE, Some(settings.normalization)),
        TARGET_RATE,
        settings.bitrate_bps,
    )
}

#[cfg(test)]
mod tests {
    use std::path::Path;

    use crate::timeline::mic_minus_speaker_seconds;
    use crate::timeline::tests::metadata;
    use hound::{SampleFormat, WavSpec, WavWriter};
    use jiff::Timestamp;
    use meethook_session::{
        Acquisition, EnrolledSpeaker, RecordLock, SPEAKER_YOU, SessionPaths, SourceTrack, Turn,
    };

    use super::*;

    /// Writes both transcript files the way `transcribe` does, through the built-in template.
    ///
    /// The render instant is pinned rather than taken from the clock. `updated:` in the
    /// frontmatter is the one input to a rendering that is deliberately *not* a function of the
    /// session, so fixing it is what keeps "re-running produces the same file" a byte-for-byte
    /// claim about everything else -- the labels, the numbering, the tie-breaks -- rather than a
    /// claim weakened to "identical apart from one line".
    fn write_transcript(transcript: &Transcript, session: &DiscoveredSession) {
        let metadata = session.load_metadata().unwrap();
        transcript
            .write(
                &session.paths,
                &TranscriptTemplate::builtin(),
                &TranscriptContext::at(&metadata, rendered_at()),
            )
            .unwrap();
    }

    fn rendered_at() -> Timestamp {
        "2026-08-09T07:00:00Z".parse().unwrap()
    }

    /// A recognizer that answers from a script and remembers what it was asked.
    ///
    /// One session means two calls -- the cleaned mic track, then the speaker track, in that
    /// order -- so both sides of the fake are per-call. Recording every buffer rather than
    /// only the last is what lets a test assert on *which* audio reached the recognizer,
    /// which is the only version of "ASR reads the cleaned track" that a refactor cannot
    /// quietly break.
    #[derive(Default)]
    struct FakeAsr {
        /// One canned response per call, in call order. Calls past the end answer nothing.
        responses: Vec<Vec<AsrSegment>>,
        heard: Vec<Vec<f32>>,
        /// The "prompt" a fake would have built: the terms joined with commas.
        prompt: Option<String>,
    }

    impl FakeAsr {
        fn saying(mic: Vec<AsrSegment>, speaker: Vec<AsrSegment>) -> FakeAsr {
            FakeAsr {
                responses: vec![mic, speaker],
                heard: Vec::new(),
                prompt: None,
            }
        }
    }

    impl SpeechToText for FakeAsr {
        fn set_vocabulary(&mut self, terms: &[String]) -> usize {
            self.prompt = (!terms.is_empty()).then(|| terms.join(", "));
            0
        }

        fn vocabulary_prompt(&self) -> Option<&str> {
            self.prompt.as_deref()
        }

        fn transcribe(&mut self, audio: &[f32]) -> Result<Vec<AsrSegment>> {
            self.heard.push(audio.to_vec());
            Ok(self
                .responses
                .get(self.heard.len() - 1)
                .cloned()
                .unwrap_or_default())
        }
    }

    /// Diarization without a model: whatever the test says was on the speaker track.
    ///
    /// Every buffer it was handed is kept, so "the mic track is never diarized" is
    /// assertable against the samples themselves rather than trusted.
    #[derive(Default)]
    struct FakeDiarizer {
        diarization: Diarization,
        heard: Vec<Vec<f32>>,
    }

    impl Diarize for FakeDiarizer {
        fn diarize(&mut self, speaker_16k_mono: &[f32]) -> Result<Diarization> {
            self.heard.push(speaker_16k_mono.to_vec());
            Ok(self.diarization.clone())
        }
    }

    /// A distinct unit vector per cluster id, so a test can enroll one of these voices and
    /// have it match that cluster and nobody else's.
    fn voice(id: u32) -> Vec<f32> {
        let mut embedding = vec![0.0f32; 4];
        embedding[id as usize % 4] = 1.0;
        embedding
    }

    /// `first_spoke` is seconds into the speaker track, and every caller below keeps it
    /// consistent with the turns it hands the same fake diarizer -- that agreement is what
    /// production computes, so a fixture that broke it would be testing nothing.
    fn cluster(id: u32, seconds: f64, first_spoke: f64) -> meethook_session::SpeakerCluster {
        meethook_session::SpeakerCluster {
            id,
            embedding: voice(id),
            speech_seconds: seconds,
            first_spoke_seconds: first_spoke,
            heard_at_once_with: Vec::new(),
            representatives: vec![meethook_session::RepresentativeSegment {
                start: 0.0,
                end: 2.0,
            }],
        }
    }

    fn fake_engines() -> Engines {
        Engines {
            asr: Box::new(FakeAsr::saying(
                vec![segment(0.0, 1.0, "hello")],
                vec![segment(0.0, 1.0, "hi")],
            )),
            diarizer: Box::new(FakeDiarizer {
                diarization: Diarization {
                    clusters: vec![cluster(0, 1.0, 0.0)],
                    turns: vec![SpeakerTurn {
                        start_s: 0.0,
                        end_s: 1.0,
                        cluster: 0,
                    }],
                },
                heard: Vec::new(),
            }),
            isolation: Isolation::Off,
            vocabulary: None,
        }
    }

    /// Progress output no test is asserting on.
    fn quiet() -> std::io::Sink {
        std::io::sink()
    }

    /// Every install before anybody has run `enroll`, which is what all the tests that are
    /// not about identification want.
    fn nobody_enrolled() -> EnrolledSpeakers {
        EnrolledSpeakers::new(Vec::new())
    }

    /// A database naming each person after the cluster whose voice they were enrolled from,
    /// so `enrolled(&[("Alice", 0)])` is "Alice is cluster 0".
    fn enrolled(people: &[(&str, u32)]) -> EnrolledSpeakers {
        EnrolledSpeakers::new(
            people
                .iter()
                .map(|&(name, from_cluster)| EnrolledSpeaker {
                    name: name.to_string(),
                    embedding: voice(from_cluster),
                    clip_seconds: None,
                })
                .collect(),
        )
    }

    fn transcript_of(paths: &Paths, id: &str) -> Transcript {
        let session = paths.session(&SessionId::parse(id).unwrap());
        Transcript::read(&session.transcript_json()).unwrap()
    }

    fn segment(start: f64, end: f64, text: &str) -> AsrSegment {
        AsrSegment {
            start_s: start,
            end_s: end,
            text: text.to_string(),
        }
    }

    fn write_silence(path: &Path, seconds: f32) {
        let spec = WavSpec {
            channels: 1,
            sample_rate: 48_000,
            bits_per_sample: 32,
            sample_format: SampleFormat::Float,
        };
        let mut writer = WavWriter::create(path, spec).unwrap();
        for _ in 0..(48_000.0 * seconds) as usize {
            writer.write_sample(0.0f32).unwrap();
        }
        writer.finalize().unwrap();
    }

    /// Builds a valid session directory. `mic_lag_ticks` is how much later than the speaker
    /// track the mic track delivered its first sample.
    fn make_session(paths: &Paths, id: &str, mic_lag_ticks: u64) -> DiscoveredSession {
        let id = SessionId::parse(id).unwrap();
        let session_paths = paths.session(&id);
        std::fs::create_dir_all(session_paths.dir()).unwrap();
        write_silence(&session_paths.mic_wav(), 0.25);
        write_silence(&session_paths.speaker_wav(), 0.25);

        // A tick magnitude large enough that an accidental f64 round-trip would lose bits.
        let base = 900_000_000_000u64;
        metadata(&id, base + mic_lag_ticks, base)
            .write(&session_paths.session_json())
            .unwrap();

        DiscoveredSession {
            id,
            paths: session_paths,
            classification: Classification::Valid,
        }
    }

    /// A session whose microphone genuinely heard its own speakers: 30 s of far-end speech
    /// played into the room 120 ms late, over a local talker on a different schedule.
    ///
    /// Written at 16 kHz so what lands on disk is exactly what the pre-pass will work with,
    /// leaving nothing between the fixture and the assertion but the code under test.
    fn make_bleeding_session(paths: &Paths, id: &str) -> DiscoveredSession {
        let rate = TARGET_RATE as usize;
        let len = rate * 30;
        let lag = rate * 120 / 1000;

        // Deterministic band-limited noise, gated into bursts: speech-shaped enough that the
        // delay estimator has something to lock onto, and reproducible so a marginal
        // threshold fails every time rather than once a month.
        let speech = |seed: u64, cycle_s: usize, talk_s: usize| -> Vec<f32> {
            let mut state = seed;
            let (mut low, mut previous, mut high) = (0.0f32, 0.0f32, 0.0f32);
            (0..len)
                .map(|i| {
                    state ^= state << 13;
                    state ^= state >> 7;
                    state ^= state << 17;
                    low = 0.6 * low + 0.4 * ((state >> 40) as f32 / 8_388_608.0 - 1.0);
                    high = 0.99 * high + low - previous;
                    previous = low;
                    if i % (rate * cycle_s) < rate * talk_s {
                        high * 0.3
                    } else {
                        0.0
                    }
                })
                .collect()
        };

        let speaker = speech(11, 4, 3);
        let near = speech(29, 5, 2);
        let mut mic: Vec<f32> = near.iter().map(|n| n * 0.7).collect();
        for (tap, gain) in [(0usize, 0.55f32), (rate * 3 / 1000, 0.30)] {
            for (i, played) in speaker.iter().enumerate() {
                if let Some(sample) = mic.get_mut(i + lag + tap) {
                    *sample += played * gain;
                }
            }
        }

        let id = SessionId::parse(id).unwrap();
        let session_paths = paths.session(&id);
        std::fs::create_dir_all(session_paths.dir()).unwrap();
        audio::write_track_16k_mono(&session_paths.mic_wav(), &mic).unwrap();
        audio::write_track_16k_mono(&session_paths.speaker_wav(), &speaker).unwrap();
        metadata(&id, 900_000_000_000, 900_000_000_000)
            .write(&session_paths.session_json())
            .unwrap();

        DiscoveredSession {
            id,
            paths: session_paths,
            classification: Classification::Valid,
        }
    }

    /// WAVs but no `session.json`: the shape an unfinished session directory has on disk.
    fn make_orphan(paths: &Paths, id: &str) {
        let session_paths = paths.session(&SessionId::parse(id).unwrap());
        std::fs::create_dir_all(session_paths.dir()).unwrap();
        write_silence(&session_paths.mic_wav(), 0.25);
    }

    // The shape of the mixed-rate session below, spelled out once so the fixture and the test
    // that reads it cannot disagree about what was written.

    /// Seconds of audio on each of the two tracks.
    const MIXED_SECONDS: f32 = 4.0;
    /// What a macOS call actually puts on disk: the microphone at whatever rate the call
    /// negotiated, the system tap at the 48 kHz ScreenCaptureKit pins it to.
    const MIXED_MIC_RATE: u32 = 24_000;
    const MIXED_SPEAKER_RATE: u32 = 48_000;
    /// When the tone begins, *relative to each track's own first sample* -- identical on both
    /// sides on purpose, so "the same instant arrives at the same index" is an assertion rather
    /// than a coincidence.
    const MIXED_TONE_START_S: f32 = 1.0;
    /// Two tones far enough apart to tell which track a buffer came from, far below the 8 kHz
    /// Nyquist of the 16 kHz target, far above `align`'s 80 Hz floor, and low enough to survive
    /// Opus at 32 kbps -- the same reasons the mixdown tests reach for 300 and 900.
    const MIXED_MIC_TONE_HZ: f32 = 300.0;
    const MIXED_SPEAKER_TONE_HZ: f32 = 900.0;
    const MIXED_TONE_AMPLITUDE: f32 = 0.4;
    /// The mic's first sample lands 0.6 s after the speaker's: 14_400_000 ticks at the Apple
    /// timebase `timeline::tests::metadata` reports (125/3 ns per tick) is exactly 0.6 s.
    const MIXED_MIC_LAG_TICKS: u64 = 14_400_000;

    /// A session whose two tracks were captured at *different* rates: the microphone at 24 kHz
    /// against the system tap at 48 kHz, which is what a real macOS call produces -- the input
    /// device runs at whatever rate the call negotiated while ScreenCaptureKit stays at 48 kHz
    /// (`meethook-record`'s `mic.rs` reads the device rate, `speaker.rs` pins 48).
    /// Byte-for-byte the two files grow at different speeds for the same seconds, which is why
    /// nothing may assume one rate for both.
    ///
    /// Each track is digital silence until its own `MIXED_TONE_START_S`, then a continuous sine,
    /// at a different frequency per side so a buffer can be traced back to the track it came
    /// from after everything downstream of reading the file.
    ///
    /// The tracks go through [`audio::fixtures::write_wav`], which is bare `hound` and therefore
    /// carries hound's default front-left mono channel mask where production writes through
    /// `meethook_session::wav::create`. Nothing on the read path consults the mask. Do *not*
    /// "fix" this by routing through [`audio::write_track_16k_mono`] instead: that stamps a
    /// 16 kHz header on both files and voids the entire fixture.
    fn make_mixed_rate_session(paths: &Paths, id: &str, mic_lag_ticks: u64) -> DiscoveredSession {
        let id = SessionId::parse(id).unwrap();
        let session_paths = paths.session(&id);
        std::fs::create_dir_all(session_paths.dir()).unwrap();

        // Built here rather than by asking `audio::fixtures::tone` for more parameters: that
        // fixture is a continuous tone and has four callers that want exactly that.
        let gated_tone = |rate: u32, hz: f32| -> Vec<f32> {
            let start = (rate as f32 * MIXED_TONE_START_S) as usize;
            let tau = std::f32::consts::TAU;
            (0..(rate as f32 * MIXED_SECONDS) as usize)
                .map(|index| {
                    if index < start {
                        0.0
                    } else {
                        // Phase measured from the gate, so the sine opens at zero crossing and
                        // the onset is not preceded by a discontinuity to ring the resampler.
                        let t = (index - start) as f32 / rate as f32;
                        (t * hz * tau).sin() * MIXED_TONE_AMPLITUDE
                    }
                })
                .collect()
        };

        audio::fixtures::write_wav(
            &session_paths.mic_wav(),
            MIXED_MIC_RATE,
            &gated_tone(MIXED_MIC_RATE, MIXED_MIC_TONE_HZ),
        );
        audio::fixtures::write_wav(
            &session_paths.speaker_wav(),
            MIXED_SPEAKER_RATE,
            &gated_tone(MIXED_SPEAKER_RATE, MIXED_SPEAKER_TONE_HZ),
        );

        // A tick magnitude large enough that an accidental f64 round-trip would lose bits.
        let base = 900_000_000_000u64;
        metadata(&id, base + mic_lag_ticks, base)
            .write(&session_paths.session_json())
            .unwrap();

        DiscoveredSession {
            id,
            paths: session_paths,
            classification: Classification::Valid,
        }
    }

    /// Runs a batch against a single set of fake engines, reporting how many times they were
    /// opened so "no work means no model" can be asserted.
    fn run(paths: &Paths, ids: &[&str], force: bool) -> (BatchReport, usize, String) {
        let requested: Vec<SessionId> =
            ids.iter().map(|id| SessionId::parse(id).unwrap()).collect();
        let mut opened = 0usize;
        let mut out = Vec::new();
        let report = {
            let mut factory = || {
                opened += 1;
                Ok(fake_engines())
            };
            run_batch(
                paths,
                &requested,
                force,
                false,
                &TranscriptTemplate::builtin(),
                mixdown::Settings::default(),
                &mut factory,
                &mut out,
            )
            .unwrap()
        };
        (report, opened, String::from_utf8(out).unwrap())
    }

    /// Transcribes one session with nobody on the far end: the shape every test that is
    /// about the microphone side wants.
    fn mic_only(session: &DiscoveredSession, asr: &mut FakeAsr) -> Result<Transcript> {
        transcribe_session(
            session,
            asr,
            &mut FakeDiarizer::default(),
            &nobody_enrolled(),
            mixdown::Settings::default(),
            &mut quiet(),
        )
    }

    /// An isolator that visibly changes what it is given, so "recognition heard the isolated
    /// track" is assertable, and a finder that reports one region over the first 0.2 s.
    fn offset_stage() -> IsolationStage {
        struct Offset;
        impl VoiceIsolation for Offset {
            fn isolate(&mut self, audio: &[f32]) -> Result<Vec<f32>> {
                Ok(audio.iter().map(|s| s + 0.1).collect())
            }
        }
        struct OneRegion;
        impl SpeechFinder for OneRegion {
            fn speech_regions(&mut self, _: &[f32]) -> Result<Vec<crate::vad::SpeechRegion>> {
                Ok(vec![crate::vad::SpeechRegion {
                    start_s: 0.0,
                    end_s: 0.2,
                }])
            }
        }
        IsolationStage {
            isolator: Box::new(Offset),
            finder: Box::new(OneRegion),
        }
    }

    fn snapshot(dir: &Path) -> std::collections::BTreeMap<String, Vec<u8>> {
        std::fs::read_dir(dir)
            .unwrap()
            .map(|entry| {
                let path = entry.unwrap().path();
                (
                    path.file_name().unwrap().to_string_lossy().into_owned(),
                    std::fs::read(&path).unwrap(),
                )
            })
            .collect()
    }

    #[test]
    fn isolation_changes_what_the_mic_pass_hears_and_the_mix_and_nothing_else() {
        let root = tempfile::tempdir().unwrap();
        let paths = Paths::new(root.path());
        let session = make_session(&paths, "20260809-052600", 1_000_000);
        let run = |stage: &mut Isolation, progress: &mut Vec<u8>| {
            let mut asr = FakeAsr::default();
            let mut diarizer = FakeDiarizer::default();
            transcribe_session_isolating(
                &session,
                &mut asr,
                &mut diarizer,
                stage,
                &nobody_enrolled(),
                mixdown::Settings::default(),
                progress,
            )
            .unwrap();
            (asr.heard, diarizer.heard)
        };

        let mut off_progress = Vec::new();
        let (off_asr, off_diarizer) = run(&mut Isolation::Off, &mut off_progress);
        let mut off_files = snapshot(session.paths.dir());

        let mut on_progress = Vec::new();
        let mut stage = Isolation::Ready(offset_stage());
        let (on_asr, on_diarizer) = run(&mut stage, &mut on_progress);
        let mut on_files = snapshot(session.paths.dir());
        // `cleaning.json` differs on purpose: it records the isolation choice. So does
        // `meeting.opus`, which is mixed from the isolated speech (asserted below).
        let off_opus = off_files.remove("meeting.opus").unwrap();
        let on_opus = on_files.remove("meeting.opus").unwrap();
        assert_ne!(off_opus, on_opus, "the mix must come from the isolated mic");
        off_files.remove("cleaning.json");
        on_files.remove("cleaning.json");

        // AC 6/5: every other file written is identical, and the speaker side heard the same
        // audio.
        assert_eq!(off_files, on_files);
        let speaker = audio::read_track_16k_mono(&session.paths.speaker_wav()).unwrap();
        assert_eq!(off_diarizer, vec![speaker.clone()]);
        assert_eq!(on_diarizer, vec![speaker.clone()]);
        assert_eq!(on_asr[1], speaker, "the speaker pass hears the plain track");
        assert_eq!(off_asr[1], speaker);

        // AC 1/2: the mic pass heard the isolated track, on the cleaned track's timeline.
        let cleaned = audio::read_track_16k_mono(&session.paths.mic_cleaned_flac()).unwrap();
        assert_eq!(off_asr[0], cleaned);
        assert_eq!(on_asr[0].len(), cleaned.len());
        assert_ne!(on_asr[0], cleaned);
        let tail = cleaned.len() - 1;
        assert_eq!(
            on_asr[0][tail], cleaned[tail],
            "outside the region is untouched"
        );

        // AC 8: one extra line, only when the stage ran.
        let off_text = String::from_utf8(off_progress).unwrap();
        let on_text = String::from_utf8(on_progress).unwrap();
        assert!(!off_text.contains("mic isolation"), "{off_text}");
        assert!(
            on_text.contains("mic isolation: 1 regions, 0 s of 0 s processed in 1 batches"),
            "{on_text}"
        );
    }

    #[test]
    fn every_turn_is_labelled_you_on_the_mic_track_with_no_confidence() {
        let root = tempfile::tempdir().unwrap();
        let paths = Paths::new(root.path());
        let session = make_session(&paths, "20260809-052600", 1_000_000);

        let mut asr = FakeAsr::saying(
            vec![segment(2.0, 3.0, "second"), segment(0.5, 1.0, "first")],
            Vec::new(),
        );
        let transcript = mic_only(&session, &mut asr).unwrap();

        assert_eq!(transcript.turns.len(), 2);
        // Sorted, and every timestamp shifted by the mic's 41.67 ms late start.
        assert_eq!(transcript.turns[0].text, "first");
        assert!((transcript.turns[0].start - 0.541_666_6).abs() < 1e-5);
        assert!((transcript.turns[1].start - 2.041_666_6).abs() < 1e-5);
        for turn in &transcript.turns {
            assert_eq!(turn.speaker, SPEAKER_YOU);
            assert_eq!(turn.source_track, SourceTrack::Mic);
            assert_eq!(turn.speaker_id_confidence, None);
        }
    }

    #[test]
    fn a_session_with_no_recognized_speech_still_produces_both_files() {
        let root = tempfile::tempdir().unwrap();
        let paths = Paths::new(root.path());
        let session = make_session(&paths, "20260809-052600", 0);

        let mut asr = FakeAsr::default();
        let transcript = mic_only(&session, &mut asr).unwrap();
        assert!(transcript.turns.is_empty());

        write_transcript(&transcript, &session);
        assert!(session.paths.transcript_json().is_file());
        assert!(session.paths.transcript_md().is_file());
    }

    /// Two clusters and a diarized speaker track: the fixture the two-track tests below run
    /// against, with the mic starting 41.67 ms after the speaker track so session time zero
    /// is the *speaker* track's first sample.
    fn two_party(paths: &Paths, id: &str) -> (DiscoveredSession, FakeAsr, FakeDiarizer) {
        let session = make_session(paths, id, 1_000_000);
        let asr = FakeAsr::saying(
            vec![
                segment(1.0, 2.0, "morning"),
                segment(5.0, 6.0, "sounds good"),
            ],
            vec![
                segment(0.0, 0.9, "hi there"),
                segment(3.0, 4.0, "and from me"),
                segment(7.0, 8.0, "let us start"),
            ],
        );
        let diarizer = FakeDiarizer {
            diarization: Diarization {
                clusters: vec![cluster(0, 1.9, 0.0), cluster(1, 1.0, 3.0)],
                turns: vec![
                    SpeakerTurn {
                        start_s: 0.0,
                        end_s: 0.9,
                        cluster: 0,
                    },
                    SpeakerTurn {
                        start_s: 3.0,
                        end_s: 4.0,
                        cluster: 1,
                    },
                    SpeakerTurn {
                        start_s: 7.0,
                        end_s: 8.0,
                        cluster: 0,
                    },
                ],
            },
            heard: Vec::new(),
        };
        (session, asr, diarizer)
    }

    /// Acceptance criteria #1, #2, #3 and #9, at the level a user meets them: one transcript
    /// holding both tracks in order, the local speaker labelled "You" and never diarized,
    /// and two participants told apart rather than pooled into one "Unknown".
    #[test]
    fn a_two_party_session_produces_one_chronological_transcript_of_both_tracks() {
        let root = tempfile::tempdir().unwrap();
        let paths = Paths::new(root.path());
        let (session, mut asr, mut diarizer) = two_party(&paths, "20260809-052600");

        let transcript = transcribe_session(
            &session,
            &mut asr,
            &mut diarizer,
            &nobody_enrolled(),
            mixdown::Settings::default(),
            &mut quiet(),
        )
        .unwrap();

        let said: Vec<(&str, &str)> = transcript
            .turns
            .iter()
            .map(|turn| (turn.speaker.as_str(), turn.text.as_str()))
            .collect();
        assert_eq!(
            said,
            [
                ("Unknown 1", "hi there"),
                ("You", "morning"),
                ("Unknown 2", "and from me"),
                ("You", "sounds good"),
                ("Unknown 1", "let us start"),
            ]
        );
        assert!(
            transcript
                .turns
                .windows(2)
                .all(|w| w[0].start <= w[1].start),
            "{:?}",
            transcript.turns
        );

        // "You" and the mic track are the same set of turns, in both directions.
        for turn in &transcript.turns {
            assert_eq!(
                turn.speaker == SPEAKER_YOU,
                turn.source_track == SourceTrack::Mic,
                "{turn:?}"
            );
        }
        // The other half of AC #2, and the one a label check cannot make: the microphone
        // samples never reached diarization at all.
        let speaker_track = audio::read_track_16k_mono(&session.paths.speaker_wav()).unwrap();
        assert_eq!(
            diarizer.heard,
            [speaker_track],
            "diarization must be run on the speaker track and on nothing else"
        );

        // AC #9: one line per run of consecutive same-speaker turns, in transcript order. Read
        // out of the rendered file below its frontmatter, which is the template's business
        // rather than this test's. Nobody speaks twice in a row in this fixture, so the runs
        // are the turns -- counted as runs anyway, since "== turns.len()" would be a
        // coincidence of the fixture rather than the claim.
        let metadata = session.load_metadata().unwrap();
        let rendered = transcript
            .render_markdown(
                &TranscriptTemplate::builtin(),
                &TranscriptContext::at(&metadata, rendered_at()),
            )
            .unwrap();
        let body = rendered.split_once("\n---\n").unwrap().1.trim_start();
        let runs = transcript
            .turns
            .windows(2)
            .filter(|w| w[0].speaker != w[1].speaker)
            .count()
            + 1;
        assert_eq!(body.lines().count(), runs, "{rendered}");
        assert!(
            body.starts_with("**[00:00] Unknown 1:** hi there\n"),
            "{rendered}"
        );
    }

    /// Acceptance criterion #5, and the reason this file is written here rather than by the
    /// caller: `enroll` has to be able to name these speakers later without re-running
    /// diarization over the whole meeting.
    #[test]
    fn a_transcribed_session_gets_a_clusters_file_enroll_can_work_from() {
        let root = tempfile::tempdir().unwrap();
        let paths = Paths::new(root.path());
        let (session, mut asr, mut diarizer) = two_party(&paths, "20260809-052600");

        transcribe_session(
            &session,
            &mut asr,
            &mut diarizer,
            &nobody_enrolled(),
            mixdown::Settings::default(),
            &mut quiet(),
        )
        .unwrap();

        let stored =
            meethook_session::SpeakerClusters::read(&session.paths.speaker_clusters_json())
                .unwrap();
        assert_eq!(stored.session_id, session.id);
        assert_eq!(stored.clusters.len(), 2);
        for cluster in &stored.clusters {
            assert!(!cluster.embedding.is_empty(), "{cluster:?}");
            assert!(!cluster.representatives.is_empty(), "{cluster:?}");
        }

        // The one thing in here that cannot be recovered from the rest of the file, and the
        // whole reason `enroll` can map an "Unknown N" back to a cluster: `unknown_labels`
        // over these has to reproduce the labels the transcript was just written with.
        assert_eq!(
            stored
                .clusters
                .iter()
                .map(|c| (c.id, c.first_spoke_seconds))
                .collect::<Vec<_>>(),
            [(0, 0.0), (1, 3.0)]
        );
        let recovered = meethook_session::unknown_labels(
            stored
                .clusters
                .iter()
                .map(|c| (c.id, c.first_spoke_seconds)),
        );
        assert_eq!(recovered[&0], "Unknown 1");
        assert_eq!(recovered[&1], "Unknown 2");
    }

    /// The file is written on every path, including the one where there was nobody to find.
    /// One file with no branch downstream beats an absent file every consumer has to handle.
    #[test]
    fn a_session_with_no_participants_still_gets_an_empty_clusters_file() {
        let root = tempfile::tempdir().unwrap();
        let paths = Paths::new(root.path());
        let session = make_session(&paths, "20260809-052600", 0);

        mic_only(&session, &mut FakeAsr::default()).unwrap();

        let stored =
            meethook_session::SpeakerClusters::read(&session.paths.speaker_clusters_json())
                .unwrap();
        assert!(stored.clusters.is_empty());
    }

    /// Re-running must produce the same transcript, byte for byte. Labels that moved between
    /// runs would mean "Unknown 2" is not a thing a user can act on -- and `--force` exists
    /// precisely so a transcript can be regenerated.
    ///
    /// Run with one speaker enrolled as well as with none, because substituting a name is a
    /// new way for a rerun to stop being byte-identical: a tie between two references, or a
    /// number handed out in a different order, would show up here and nowhere else.
    #[test]
    fn re_transcribing_the_same_session_produces_an_identical_transcript() {
        let root = tempfile::tempdir().unwrap();
        let paths = Paths::new(root.path());

        let transcribe = |id: &str, speakers: &EnrolledSpeakers| {
            let (session, mut asr, mut diarizer) = two_party(&paths, id);
            let transcript = transcribe_session(
                &session,
                &mut asr,
                &mut diarizer,
                speakers,
                mixdown::Settings::default(),
                &mut quiet(),
            )
            .unwrap();
            write_transcript(&transcript, &session);
            (
                std::fs::read(session.paths.transcript_json()).unwrap(),
                std::fs::read(session.paths.transcript_md()).unwrap(),
            )
        };

        // Compared as bytes rather than as parsed turns, because what a user diffs is the
        // file: a re-ordered tie or a renumbered label would show up here and nowhere else.
        for speakers in [nobody_enrolled(), enrolled(&[("Alice", 0)])] {
            let first = transcribe("20260809-052600", &speakers);
            let second = transcribe("20260809-052600", &speakers);
            assert_eq!(first, second);
        }
    }

    /// Diarizers number their clusters differently, but
    /// all feed the same files. A fake diarizer stands in for any of them: the schema versions in
    /// the files a session carries are the constants, whoever produced the clusters.
    #[test]
    fn the_session_files_keep_their_schema_versions_whatever_the_diarizer() {
        let root = tempfile::tempdir().unwrap();
        let paths = Paths::new(root.path());
        let (session, mut asr, mut diarizer) = two_party(&paths, "20260809-052600");

        let transcript = transcribe_session(
            &session,
            &mut asr,
            &mut diarizer,
            &nobody_enrolled(),
            mixdown::Settings::default(),
            &mut quiet(),
        )
        .unwrap();
        write_transcript(&transcript, &session);

        let clusters =
            meethook_session::SpeakerClusters::read(&session.paths.speaker_clusters_json())
                .unwrap();
        assert_eq!(
            clusters.schema_version,
            meethook_session::SPEAKER_CLUSTERS_SCHEMA_VERSION
        );
        assert_eq!(
            transcript_of(&paths, "20260809-052600").schema_version,
            meethook_session::TRANSCRIPT_SCHEMA_VERSION
        );
    }

    /// A name given by hand survives a `--force` re-run by a different diarizer, as long as
    /// the voice is the same. The second fake numbers the same two voices the other way round,
    /// which is what switching diarizers does to cluster ids.
    #[test]
    fn a_hand_given_name_survives_a_re_run_with_a_differently_numbered_diarizer() {
        let root = tempfile::tempdir().unwrap();
        let paths = Paths::new(root.path());
        let id = "20260809-052600";

        let (session, mut asr, mut first) = two_party(&paths, id);
        let transcript = transcribe_session(
            &session,
            &mut asr,
            &mut first,
            &nobody_enrolled(),
            mixdown::Settings::default(),
            &mut quiet(),
        )
        .unwrap();
        write_transcript(&transcript, &session);

        let mut names = SpeakerNames::new(session.id.clone(), Vec::new());
        names.assign(1, "Bob", voice(1));
        names.write(&session.paths).unwrap();

        // Same voices, opposite ids: voice(1) is now cluster 0.
        let (session, mut asr, mut second) = two_party(&paths, id);
        second.diarization = Diarization {
            clusters: vec![
                meethook_session::SpeakerCluster {
                    id: 0,
                    ..cluster(1, 1.0, 3.0)
                },
                meethook_session::SpeakerCluster {
                    id: 1,
                    ..cluster(0, 1.9, 0.0)
                },
            ],
            turns: vec![
                SpeakerTurn {
                    start_s: 0.0,
                    end_s: 0.9,
                    cluster: 1,
                },
                SpeakerTurn {
                    start_s: 3.0,
                    end_s: 4.0,
                    cluster: 0,
                },
                SpeakerTurn {
                    start_s: 7.0,
                    end_s: 8.0,
                    cluster: 1,
                },
            ],
        };
        let transcript = transcribe_session(
            &session,
            &mut asr,
            &mut second,
            &nobody_enrolled(),
            mixdown::Settings::default(),
            &mut quiet(),
        )
        .unwrap();

        let said: Vec<(&str, &str)> = transcript
            .turns
            .iter()
            .map(|turn| (turn.speaker.as_str(), turn.text.as_str()))
            .collect();
        assert!(said.contains(&("Bob", "and from me")), "{said:?}");
        assert!(said.contains(&("Unknown 1", "hi there")), "{said:?}");
    }

    /// Acceptance criteria #1 and #5, at the level a user meets them: a hand-written
    /// `speakers.json` turns "Unknown 1" into a name, the similarity that decided it lands on
    /// those turns, and nothing that makes no identity claim carries a number.
    ///
    /// The vacated "Unknown 1" is the visible half of numbering over every voice and
    /// substituting afterwards: the second speaker stays "Unknown 2" rather than being
    /// promoted, so naming Alice does not silently relabel the person nobody has named.
    #[test]
    fn an_enrolled_speaker_is_named_in_the_transcript_with_the_similarity_that_matched_them() {
        let root = tempfile::tempdir().unwrap();
        let paths = Paths::new(root.path());
        let (session, mut asr, mut diarizer) = two_party(&paths, "20260809-052600");

        let transcript = transcribe_session(
            &session,
            &mut asr,
            &mut diarizer,
            &enrolled(&[("Alice", 0)]),
            mixdown::Settings::default(),
            &mut quiet(),
        )
        .unwrap();

        let said: Vec<(&str, &str, Option<f32>)> = transcript
            .turns
            .iter()
            .map(|t| (t.speaker.as_str(), t.text.as_str(), t.speaker_id_confidence))
            .collect();
        assert_eq!(
            said,
            [
                ("Alice", "hi there", Some(1.0)),
                ("You", "morning", None),
                ("Unknown 2", "and from me", None),
                ("You", "sounds good", None),
                ("Alice", "let us start", Some(1.0)),
            ]
        );
    }

    /// `speaker_clusters.json` is what diarization honestly knows about the audio, and
    /// `enroll` reads it back expecting to find no names in it -- so identification must not
    /// leak into the file even when it succeeded.
    #[test]
    fn naming_a_speaker_leaves_the_clusters_file_anonymous() {
        let root = tempfile::tempdir().unwrap();
        let paths = Paths::new(root.path());
        let (session, mut asr, mut diarizer) = two_party(&paths, "20260809-052600");

        transcribe_session(
            &session,
            &mut asr,
            &mut diarizer,
            &enrolled(&[("Alice", 0)]),
            mixdown::Settings::default(),
            &mut quiet(),
        )
        .unwrap();

        let raw = std::fs::read_to_string(session.paths.speaker_clusters_json()).unwrap();
        assert!(!raw.contains("Alice"), "{raw}");
        let stored =
            meethook_session::SpeakerClusters::read(&session.paths.speaker_clusters_json())
                .unwrap();
        assert_eq!(
            stored.clusters.iter().map(|c| c.id).collect::<Vec<_>>(),
            [0, 1]
        );
        assert_eq!(stored.clusters[0].embedding, voice(0));
    }

    /// Acceptance criterion #6, at the level a first-run user meets it: a fresh install has no
    /// `speakers.json` at all, and that has to be an ordinary all-Unknown transcript rather
    /// than a failed batch.
    #[test]
    fn a_first_run_with_no_speakers_file_transcribes_everyone_as_unknown() {
        let root = tempfile::tempdir().unwrap();
        let paths = Paths::new(root.path());
        make_session(&paths, "20260809-052600", 0);
        assert!(!paths.speakers_json().exists());

        let (report, _, output) = run(&paths, &[], false);

        assert_eq!(report.failed, 0, "{output}");
        assert_eq!(report.transcribed, 1, "{output}");
        let transcript = transcript_of(&paths, "20260809-052600");
        assert!(
            transcript.turns.iter().any(|t| t.speaker == "Unknown 1"),
            "{:?}",
            transcript.turns
        );
        assert!(
            transcript
                .turns
                .iter()
                .all(|t| t.speaker_id_confidence.is_none()),
            "{:?}",
            transcript.turns
        );
    }

    /// The ticket's own manual check, mechanized: a `speakers.json` written by hand at the
    /// root, an ordinary batch over an ordinary session, and the cluster comes back named.
    /// This is the only test that proves `run_batch` reads the file at all.
    #[test]
    fn a_batch_reads_speakers_json_from_the_root_and_names_the_matching_cluster() {
        let root = tempfile::tempdir().unwrap();
        let paths = Paths::new(root.path());
        make_session(&paths, "20260809-052600", 0);
        enrolled(&[("Alice", 0)]).write(&paths).unwrap();

        let (report, _, output) = run(&paths, &[], false);

        assert_eq!(report.transcribed, 1, "{output}");
        let transcript = transcript_of(&paths, "20260809-052600");
        let alice: Vec<&Turn> = transcript
            .turns
            .iter()
            .filter(|t| t.speaker == "Alice")
            .collect();
        assert_eq!(alice.len(), 1, "{:?}", transcript.turns);
        assert_eq!(alice[0].speaker_id_confidence, Some(1.0));
    }

    /// A database that exists and does not parse is not the first-run case and must not be
    /// silently downgraded into one: ten enrolled people quietly coming back as ten Unknowns
    /// is the failure worth interrupting a batch for. The message has to name the file, or the
    /// user has no way to find what to fix.
    #[test]
    fn a_malformed_speakers_file_fails_the_batch_by_name() {
        let root = tempfile::tempdir().unwrap();
        let paths = Paths::new(root.path());
        make_session(&paths, "20260809-052600", 0);
        std::fs::write(paths.speakers_json(), b"{ not json at all").unwrap();

        let mut out = Vec::new();
        let error = run_batch(
            &paths,
            &[],
            false,
            false,
            &TranscriptTemplate::builtin(),
            mixdown::Settings::default(),
            &mut || Ok(fake_engines()),
            &mut out,
        )
        .unwrap_err();

        assert!(error.to_string().contains("speakers.json"), "{error}");
        assert!(
            !paths
                .session(&SessionId::parse("20260809-052600").unwrap())
                .transcript_json()
                .exists(),
            "a batch that could not read the database must not write half-named transcripts"
        );
    }

    /// The same rule for a database this build has no rule for rather than one it cannot parse:
    /// a `speakers.json` from a newer meethook read as though it were this one would silently
    /// name nobody, so the batch fails by name instead. An *older* one is migrated rather than
    /// refused -- references cannot be regenerated from audio that may be deleted -- which is
    /// why this is the only version that stops a run.
    #[test]
    fn a_speakers_file_from_a_newer_meethook_fails_the_batch_by_name() {
        let root = tempfile::tempdir().unwrap();
        let paths = Paths::new(root.path());
        make_session(&paths, "20260809-052600", 0);
        std::fs::write(
            paths.speakers_json(),
            b"{\"schema_version\": 99, \"speakers\": []}",
        )
        .unwrap();

        let mut out = Vec::new();
        let error = run_batch(
            &paths,
            &[],
            false,
            false,
            &TranscriptTemplate::builtin(),
            mixdown::Settings::default(),
            &mut || Ok(fake_engines()),
            &mut out,
        )
        .unwrap_err();

        assert!(error.to_string().contains("speakers.json"), "{error}");
        assert!(error.to_string().contains("upgrade meethook"), "{error}");
        assert!(
            !paths
                .session(&SessionId::parse("20260809-052600").unwrap())
                .transcript_json()
                .exists(),
            "a batch that could not read the database must not write half-named transcripts"
        );
    }

    /// Acceptance criterion #1. The derived track appears; the recording it was derived from
    /// is not touched, compared byte for byte rather than by size or mtime.
    #[test]
    fn transcribing_produces_a_cleaned_track_and_leaves_the_raw_mic_track_byte_identical() {
        let root = tempfile::tempdir().unwrap();
        let paths = Paths::new(root.path());
        let session = make_bleeding_session(&paths, "20260809-052600");
        let before = std::fs::read(session.paths.mic_wav()).unwrap();

        let mut asr = FakeAsr::default();
        mic_only(&session, &mut asr).unwrap();

        assert!(session.paths.mic_cleaned_flac().is_file());
        assert_eq!(
            std::fs::read(session.paths.mic_wav()).unwrap(),
            before,
            "mic.wav must survive transcription unmodified"
        );
    }

    /// The mixdown appears, and it costs the recording nothing: all three tracks a session
    /// holds are still there and byte for byte what they were.
    ///
    /// The sizes are the other half of the point. `meeting.opus` carries *both* tracks and is
    /// still an order of magnitude smaller than either WAV alone, which is the entire reason
    /// it exists.
    #[test]
    fn transcribing_adds_a_compressed_mixdown_and_leaves_every_source_track_intact() {
        let root = tempfile::tempdir().unwrap();
        let paths = Paths::new(root.path());
        let session = make_bleeding_session(&paths, "20260809-052600");

        // Transcribed once so `mic.cleaned.flac` exists to be compared across the second run.
        let mut asr = FakeAsr::default();
        mic_only(&session, &mut asr).unwrap();

        let tracks = [
            session.paths.mic_wav(),
            session.paths.speaker_wav(),
            session.paths.mic_cleaned_flac(),
        ];
        let before: Vec<Vec<u8>> = tracks.iter().map(|p| std::fs::read(p).unwrap()).collect();

        let mut asr = FakeAsr::default();
        mic_only(&session, &mut asr).unwrap();

        let opus = session.paths.meeting_opus();
        assert!(opus.is_file(), "transcribing must leave a meeting.opus");
        for (track, before) in tracks.iter().zip(&before) {
            assert_eq!(
                &std::fs::read(track).unwrap(),
                before,
                "{} must survive transcription unmodified",
                track.display()
            );
        }

        let compressed = std::fs::metadata(&opus).unwrap().len();
        let mic = std::fs::metadata(session.paths.mic_wav()).unwrap().len();
        assert!(
            compressed * 10 < mic,
            "meeting.opus is {compressed} bytes against mic.wav's {mic}; \
             it holds both tracks and should still be far smaller than either"
        );
    }

    /// A 24 kHz microphone track against a 48 kHz system-audio track survives resampling to
    /// 16 kHz at the right length, pitch, tempo and relative offset, and mixes down correctly.
    ///
    /// This is the shape of *every real macOS call*, not an edge case: the input device runs at
    /// whatever rate the call negotiated (24 kHz was observed on hardware) while
    /// ScreenCaptureKit's system-audio tap stays at 48 kHz, so the two WAVs in one session grow
    /// at different byte rates for the same seconds. Nothing on the read path may assume one
    /// rate for both, and every other fixture in this workspace writes its tracks at the same
    /// rate -- so making the two rates here match would void the test outright. TASK-078.
    #[test]
    fn a_24khz_mic_track_against_a_48khz_speaker_track_arrives_at_16khz_aligned_and_panned() {
        use crate::audio::fixtures::{first_onset, projection};
        use crate::mixdown::PAN_POSITION;
        use crate::mixdown::fixtures::decode;

        let root = tempfile::tempdir().unwrap();
        let paths = Paths::new(root.path());
        let session = make_mixed_rate_session(&paths, "20260809-052600", MIXED_MIC_LAG_TICKS);

        // Both tracks are heard from 1.0 s to 3.8 s in their own time, which is where the tone
        // is, so the transcript's timestamps become a statement about the tick-derived 0.6 s.
        let mut asr = FakeAsr::saying(
            vec![segment(1.0, 3.8, "from the mic")],
            vec![segment(1.0, 3.8, "from the call")],
        );
        let mut diarizer = FakeDiarizer {
            diarization: Diarization {
                clusters: vec![cluster(0, 2.8, 1.0)],
                turns: vec![SpeakerTurn {
                    start_s: 1.0,
                    end_s: 3.8,
                    cluster: 0,
                }],
            },
            heard: Vec::new(),
        };
        let mut progress = Vec::new();
        let transcript = transcribe_session(
            &session,
            &mut asr,
            &mut diarizer,
            &nobody_enrolled(),
            mixdown::Settings::default(),
            &mut progress,
        )
        .unwrap();

        // 1. The pre-pass must not have touched the microphone. Four-second tracks cannot
        // supply the three spaced 3 s windows `align` wants, so nothing was cancelled and the
        // buffer ASR saw is the raw track. If this ever reports `Cancelled`, stop and report:
        // the fixture has become alignable, and every tone assertion below it needs rethinking.
        let record = CleaningRecord::read_if_present(&session.paths)
            .unwrap()
            .expect("cleaning.json must exist after a transcribe run");
        assert!(
            matches!(
                record.outcome,
                meethook_session::Cleaning::PassedThrough {
                    reason: meethook_session::PassThrough::Unalignable(_),
                }
            ),
            "four-second tracks cannot align, so the mic must reach the recognizer untouched; \
             got {:?}",
            record.outcome
        );
        let mut raw_mic = audio::read_track_16k_mono(&session.paths.mic_track()).unwrap();
        // On the 16-bit grid, which is what the recognizer is handed since MH-40.2.
        audio::quantize_to_16_bit(&mut raw_mic);
        assert_eq!(
            asr.heard[0], raw_mic,
            "with nothing cancellable, the recognizer must see the raw mic track verbatim"
        );

        // 2. Length: four seconds of either track is four seconds at 16 kHz. A rate confusion
        // in either direction gives 32_000 or 128_000, not something nearby.
        assert_eq!(asr.heard.len(), 2, "one call per track, mic first");
        let expected_frames = (MIXED_SECONDS * TARGET_RATE as f32) as usize;
        assert_eq!(
            (asr.heard[0].len(), asr.heard[1].len()),
            (expected_frames, expected_frames),
            "96_000 frames at 24 kHz and 192_000 at 48 kHz are both exactly 4 s at 16 kHz"
        );
        assert_eq!(
            diarizer.heard.len(),
            1,
            "only the speaker track is diarized"
        );
        assert_eq!(
            diarizer.heard[0], asr.heard[1],
            "the diarizer and the recognizer must be handed the same speaker buffer"
        );

        // 3. Pitch, steady state only (skip the gate at 1.0 s and the resampler's settling).
        // Measured against the real code: 0.4000 at the tone's own frequency and 0.0000 at both
        // aliases from either source rate, so these bounds carry ~18x slack on the pass and ~20x
        // on the reject -- while a 2x rate error lands the tone exactly on the reject bound.
        let (from, to) = (19_200usize, 60_800usize);
        for (buffer, hz, which) in [
            (&asr.heard[0], MIXED_MIC_TONE_HZ, "mic"),
            (&asr.heard[1], MIXED_SPEAKER_TONE_HZ, "speaker"),
        ] {
            let measured = projection(buffer, TARGET_RATE, hz, from, to);
            assert!(
                measured > MIXED_TONE_AMPLITUDE * 0.875,
                "{which} lost its {hz} Hz tone: measured {measured}, expected ~{MIXED_TONE_AMPLITUDE}"
            );
            for alias in [hz / 2.0, hz * 2.0] {
                let leaked = projection(buffer, TARGET_RATE, alias, from, to);
                assert!(
                    leaked < 0.02,
                    "{which} carries {alias} Hz, which it was never written with: measured {leaked}"
                );
            }
        }

        // 4. Onset. Each tone gates on at 1.0 s in its *own* file, so both must arrive at the
        // same 16 kHz index -- which is only true because `Resample` drains rubato's
        // `output_delay()` per track. Measured deviation: one sample from either source rate, so
        // the 16-sample (1 ms) margin below buys 16x. The clause comparing the two onsets to
        // each other is the actual cross-rate claim: treat one track as though it had been
        // recorded at the other's rate and it is false by hundreds of samples.
        let onsets: Vec<usize> = asr
            .heard
            .iter()
            .map(|buffer| {
                first_onset(buffer, MIXED_TONE_AMPLITUDE / 10.0).expect("a tone must start")
            })
            .collect();
        for (buffer_index, onset) in onsets.iter().enumerate() {
            let which = if buffer_index == 0 { "mic" } else { "speaker" };
            assert!(
                (*onset as isize - TARGET_RATE as isize).unsigned_abs() <= 16,
                "{which}'s tone arrived at sample {onset} instead of {} +- 16",
                TARGET_RATE
            );
        }
        assert!(
            onsets[0].abs_diff(onsets[1]) <= 16,
            "the two source rates mapped the same instant to different positions: mic at {}, \
             speaker at {}",
            onsets[0],
            onsets[1]
        );

        // 5. The same 0.6 s of host ticks, showing up in the transcript as text -- computed from
        // `session.json`, not from either track's sample count.
        assert_eq!(transcript.turns.len(), 2);
        assert!(
            (transcript.turns[0].start - 1.0).abs() < 1e-5,
            "the speaker track starts at zero on the session timeline: {:?}",
            transcript.turns[0]
        );
        assert_eq!(transcript.turns[0].source_track, SourceTrack::Speaker);
        assert!(
            (transcript.turns[1].start - 1.6).abs() < 1e-5,
            "the mic's 1.0 s segment rides the 0.6 s tick offset to 1.6 s: {:?}",
            transcript.turns[1]
        );
        assert_eq!(transcript.turns[1].source_track, SourceTrack::Mic);

        // 6. `meeting.opus`, from the mixer's view: two already-resampled tracks, so everything
        // above has to show through the codec too.
        let (_pre_skip, channels, stereo) = decode(&session.paths.meeting_opus());
        assert_eq!(channels, 2);
        let mixed = stereo.len() / 2;
        // Derived from the recorded ticks rather than restating them: the mixer lays the two
        // tracks down `mic_offset_seconds` apart, so the file must run to the later track's end.
        let mic_lag_s = mic_minus_speaker_seconds(&session.load_metadata().unwrap()).unwrap();
        let expected_mixed = ((f64::from(MIXED_SECONDS) + mic_lag_s) * 48_000.0) as usize;
        assert!(
            mixed.abs_diff(expected_mixed) <= 960,
            "the mix runs to the longer of the two offsets-plus-lengths: {mixed} frames per \
             channel against {expected_mixed} expected (one 20 ms packet of tolerance)"
        );
        let left: Vec<f32> = stereo.iter().step_by(2).copied().collect();
        let right: Vec<f32> = stereo.iter().skip(1).step_by(2).copied().collect();

        // Constant-power pan, derived from the same constant the mixer used: a source at `pan`
        // gets gains (cos theta, sin theta) with theta = (pan + 1) * pi/4, so the left/right
        // magnitude ratio for a tone is cot(theta). Measured through Opus at 32 kbps: 1.6236
        // against 1.6320 near-left and 0.6172 against 0.6128 near-right -- well under a percent,
        // and comparing one tone across channels cancels the per-source loudness gain, which is
        // why this is the only amplitude-shaped claim made here.
        // Constant-power pan, derived from the same constant the mixer used: a source at `pan`
        // gets gains (cos theta, sin theta) with theta = (pan + 1) * pi/4, so its left-to-right
        // magnitude ratio is cot(theta). Measured through Opus at 32 kbps over this window:
        // 1.6118 against the 1.6319 ideal for the near-left tone and 0.6251 against 0.6128 for
        // the near-right one -- 1.2% and 2.0%, against the 10% bound below. Comparing one tone
        // across channels cancels the per-source loudness gain, which is why this is the only
        // amplitude-shaped claim made here.
        //
        // The window matters: it has to sit where *both* tones are sounding. Widen it back to
        // cover the speaker's gate and the codec's own leakage from the loud 900 Hz tone raises
        // the quiet channel's reading during the seconds before the mic's tone starts, and the
        // ratio for 300 Hz drifts to 1.457 -- still directionally right, but a third of the
        // margin gone for a reason that has nothing to do with the pan.
        let pan_ratio = |pan: f32| {
            let theta = (pan + 1.0) * std::f32::consts::FRAC_PI_4;
            theta.cos() / theta.sin()
        };
        let (tone_from, tone_to) = ((2.0 * 48_000.0) as usize, (3.0 * 48_000.0) as usize);
        for (hz, pan, which) in [
            (MIXED_MIC_TONE_HZ, -PAN_POSITION, "mic"),
            (MIXED_SPEAKER_TONE_HZ, PAN_POSITION, "speaker"),
        ] {
            let near_channel = if pan < 0.0 { "left" } else { "right" };
            let on_left = projection(&left, 48_000, hz, tone_from, tone_to);
            let on_right = projection(&right, 48_000, hz, tone_from, tone_to);
            let measured = on_left / on_right;
            let ideal = pan_ratio(pan);
            assert!(
                (measured / ideal - 1.0).abs() < 0.1,
                "the {which}'s {hz} Hz tone sits {measured}:1 left-to-right against the \
                 constant-power {ideal}:1 that puts it in the {near_channel} channel"
            );
        }

        // And the offsets themselves, in the mix: the mic's tone starts 0.6 s later than the
        // speaker's, because that is what the recorded ticks say. Drop the tick offset entirely
        // and the mic's tone walks back to 1.0 s, an order of magnitude past this bound.
        // Measured: 0.000009 and 0.000000 in the two silent windows, 0.204 and 0.192 once each
        // tone is sounding. So the reject bound carries ~2000x while the pass bound carries
        // ~2x -- which is fine, because "is the tone there at all" is a presence check, not a
        // measurement; the measurement of the offset is the reject side. All of these are
        // post-codec numbers: hand the same two buffers to `mix_with` without the encoder and
        // the pan ratio comes back 1.631852, six digits of the constant-power ideal.
        let (mic_before_from, mic_before_to) =
            ((0.2 * 48_000.0) as usize, (1.5 * 48_000.0) as usize);
        let (mic_after_from, mic_after_to) = ((1.7 * 48_000.0) as usize, (3.8 * 48_000.0) as usize);
        assert!(
            projection(
                &left,
                48_000,
                MIXED_MIC_TONE_HZ,
                mic_before_from,
                mic_before_to
            ) < 0.02,
            "the mic's tone is audible before its 0.6 s offset has elapsed"
        );
        assert!(
            projection(
                &left,
                48_000,
                MIXED_MIC_TONE_HZ,
                mic_after_from,
                mic_after_to
            ) > 0.1,
            "the mic's tone is missing once its offset has elapsed"
        );
        let (speaker_before_from, speaker_before_to) =
            ((0.2 * 48_000.0) as usize, (0.9 * 48_000.0) as usize);
        let (speaker_after_from, speaker_after_to) =
            ((1.1 * 48_000.0) as usize, (3.8 * 48_000.0) as usize);
        assert!(
            projection(
                &right,
                48_000,
                MIXED_SPEAKER_TONE_HZ,
                speaker_before_from,
                speaker_before_to
            ) < 0.02,
            "the speaker's tone is audible before its own 1.0 s gate"
        );
        assert!(
            projection(
                &right,
                48_000,
                MIXED_SPEAKER_TONE_HZ,
                speaker_after_from,
                speaker_after_to
            ) > 0.1,
            "the speaker's tone is missing after its own gate"
        );
    }

    /// Acceptance criterion #2. Not "a cleaned file exists" -- that the samples the
    /// recognizer actually saw are the cleaned ones, which is the only version of this claim
    /// that a future refactor cannot quietly break.
    #[test]
    fn the_recognizer_is_handed_the_cleaned_track_rather_than_the_raw_one() {
        let root = tempfile::tempdir().unwrap();
        let paths = Paths::new(root.path());
        let session = make_bleeding_session(&paths, "20260809-052600");

        let mut asr = FakeAsr::default();
        mic_only(&session, &mut asr).unwrap();

        let raw = audio::read_track_16k_mono(&session.paths.mic_wav()).unwrap();
        let cleaned = audio::read_track_16k_mono(&session.paths.mic_cleaned_flac()).unwrap();
        assert_eq!(asr.heard[0], cleaned, "ASR must read mic.cleaned.flac");
        assert_ne!(
            asr.heard[0], raw,
            "on a session with real bleed the cleaned track must differ from the raw one, \
             otherwise this test would pass without any cancellation happening at all"
        );
    }

    /// Acceptance criterion #3, from the outside: the pre-pass is reference-based against
    /// `speaker.wav`, so removing that file has to change the outcome to a pass-through.
    #[test]
    fn without_a_speaker_track_there_is_nothing_to_cancel_and_the_mic_passes_through() {
        let root = tempfile::tempdir().unwrap();
        let paths = Paths::new(root.path());
        let session = make_bleeding_session(&paths, "20260809-052600");
        std::fs::remove_file(session.paths.speaker_wav()).unwrap();

        let mut asr = FakeAsr::default();
        let mut diarizer = FakeDiarizer::default();
        let mut progress = Vec::new();
        transcribe_session(
            &session,
            &mut asr,
            &mut diarizer,
            &nobody_enrolled(),
            mixdown::Settings::default(),
            &mut progress,
        )
        .unwrap();

        let mut raw = audio::read_track_16k_mono(&session.paths.mic_track()).unwrap();
        // On the 16-bit grid, which is what the recognizer is handed since MH-40.2.
        audio::quantize_to_16_bit(&mut raw);
        assert_eq!(
            asr.heard,
            std::slice::from_ref(&raw),
            "only the mic track exists to hear"
        );
        assert!(
            diarizer.heard.is_empty(),
            "there is no speaker track to diarize, so the models must not be run at all"
        );
        // Still written, and still what ASR read: one input file, no branch downstream.
        assert_eq!(
            audio::read_track_16k_mono(&session.paths.mic_cleaned_flac()).unwrap(),
            raw
        );
        let progress = String::from_utf8(progress).unwrap();
        assert!(progress.contains("no echo cancellation"), "{progress}");
    }

    /// The per-session record is exactly one line about the pre-pass, and nothing else may be
    /// routed into it. Every phase heartbeat goes to stderr instead -- see [`progress`] -- so
    /// this asserts the *absence* of that output as well as the presence of the cleaning line:
    /// a later change that pointed a phase at this writer would put percentages into the
    /// greppable batch log, and that is what this test exists to fail on.
    #[test]
    fn the_per_session_record_carries_the_cleaning_line_and_no_progress_reporting() {
        let root = tempfile::tempdir().unwrap();
        let paths = Paths::new(root.path());
        let session = make_bleeding_session(&paths, "20260809-052600");

        let mut progress = Vec::new();
        transcribe_session(
            &session,
            &mut FakeAsr::default(),
            &mut FakeDiarizer::default(),
            &nobody_enrolled(),
            mixdown::Settings::default(),
            &mut progress,
        )
        .unwrap();

        let progress = String::from_utf8(progress).unwrap();
        let lines: Vec<&str> = progress.lines().collect();
        assert_eq!(lines.len(), 1, "{progress}");
        assert!(lines[0].contains("speaker bleed cancelled"), "{progress}");
        assert!(!progress.contains('%'), "{progress}");
    }

    /// AC #1 and #2: after a real transcribe run, `cleaning.json` exists and reports the same
    /// cancelled outcome the progress line does. The expected numbers come from an independent
    /// call to `cancel_bleed` over the same tracks rather than from hard-coded values, so this
    /// test does not need to know what the bleed fixture measures; the progress-line check is
    /// then a straight comparison against that value's own `Display`, its ground truth.
    #[test]
    fn cleaning_json_records_the_cancelled_outcome_matching_the_progress_line() {
        let root = tempfile::tempdir().unwrap();
        let paths = Paths::new(root.path());
        let session = make_bleeding_session(&paths, "20260809-052600");

        let mut progress = Vec::new();
        transcribe_session(
            &session,
            &mut FakeAsr::default(),
            &mut FakeDiarizer::default(),
            &nobody_enrolled(),
            mixdown::Settings::default(),
            &mut progress,
        )
        .unwrap();

        let metadata = session.load_metadata().unwrap();
        let mic = audio::read_track_16k_mono(&session.paths.mic_wav()).unwrap();
        let speaker = audio::read_track_16k_mono(&session.paths.speaker_wav()).unwrap();
        let expected = cancel_bleed(
            &mic,
            &speaker,
            mic_minus_speaker_seconds(&metadata).unwrap(),
        );
        let Cleaning::Cancelled {
            lag_samples: expected_lag,
            erle_db: expected_erle,
            ..
        } = expected.cleaning
        else {
            panic!("the bleed fixture must cancel, got {}", expected.cleaning);
        };

        let progress = String::from_utf8(progress).unwrap();
        assert!(
            progress.contains(&expected.cleaning.to_string()),
            "progress line {progress:?} does not match the independently recomputed outcome \
             {expected}",
            expected = expected.cleaning
        );

        let record = CleaningRecord::read_if_present(&session.paths)
            .unwrap()
            .expect("cleaning.json must exist after a transcribe run");
        assert_eq!(record.session_id, session.id);
        let meethook_session::Cleaning::Cancelled {
            lag_samples,
            erle_db,
            ..
        } = record.outcome
        else {
            panic!("expected a cancelled outcome, got {:?}", record.outcome);
        };
        assert_eq!(lag_samples, expected_lag);
        assert_eq!(erle_db, expected_erle);
    }

    /// AC #4: the pass-through case is as legible in the record as the cancelled case.
    #[test]
    fn cleaning_json_records_a_pass_through_reason_when_there_is_no_reference() {
        let root = tempfile::tempdir().unwrap();
        let paths = Paths::new(root.path());
        let session = make_bleeding_session(&paths, "20260809-052600");
        std::fs::remove_file(session.paths.speaker_wav()).unwrap();

        transcribe_session(
            &session,
            &mut FakeAsr::default(),
            &mut FakeDiarizer::default(),
            &nobody_enrolled(),
            mixdown::Settings::default(),
            &mut quiet(),
        )
        .unwrap();

        let record = CleaningRecord::read_if_present(&session.paths)
            .unwrap()
            .expect("cleaning.json must exist after a transcribe run");
        assert_eq!(
            record.outcome,
            meethook_session::Cleaning::PassedThrough {
                reason: meethook_session::PassThrough::NoReference
            }
        );
    }

    /// A `--force` re-run replaces `cleaning.json` rather than leaving a stale copy, mirroring
    /// `transcribing_adds_a_compressed_mixdown_and_leaves_every_source_track_intact` above.
    #[test]
    fn a_second_transcribe_run_replaces_cleaning_json_rather_than_leaving_it_stale() {
        let root = tempfile::tempdir().unwrap();
        let paths = Paths::new(root.path());
        let session = make_bleeding_session(&paths, "20260809-052600");

        let mut asr = FakeAsr::default();
        mic_only(&session, &mut asr).unwrap();
        std::fs::remove_file(session.paths.speaker_wav()).unwrap();

        let mut asr = FakeAsr::default();
        mic_only(&session, &mut asr).unwrap();

        let record = CleaningRecord::read_if_present(&session.paths)
            .unwrap()
            .expect("cleaning.json must exist after the second run");
        assert_eq!(
            record.outcome,
            meethook_session::Cleaning::PassedThrough {
                reason: meethook_session::PassThrough::NoReference
            },
            "the second run's pass-through outcome must replace the first run's cancelled one"
        );
    }

    fn isolation_recorded(session: &DiscoveredSession) -> Option<IsolationOutcome> {
        CleaningRecord::read_if_present(&session.paths)
            .unwrap()
            .expect("cleaning.json must exist after a transcribe run")
            .isolation
    }

    /// Transcribes one session under `isolation`, returning the progress text.
    fn transcribe_under(
        session: &DiscoveredSession,
        isolation: &mut Isolation,
    ) -> (String, Vec<f32>) {
        let mut asr = FakeAsr::default();
        let mut progress = Vec::new();
        transcribe_session_isolating(
            session,
            &mut asr,
            &mut FakeDiarizer::default(),
            isolation,
            &nobody_enrolled(),
            mixdown::Settings::default(),
            &mut progress,
        )
        .unwrap();
        (
            String::from_utf8(progress).unwrap(),
            asr.heard.swap_remove(0),
        )
    }

    #[test]
    fn the_isolation_outcome_is_recorded_for_each_setting() {
        let root = tempfile::tempdir().unwrap();
        let paths = Paths::new(root.path());
        let session = make_session(&paths, "20260809-052600", 1_000_000);
        let cleaned = || audio::read_track_16k_mono(&session.paths.mic_cleaned_flac()).unwrap();

        let (_, heard) = transcribe_under(&session, &mut Isolation::Off);
        assert_eq!(
            isolation_recorded(&session),
            Some(IsolationOutcome::DisabledByFlag)
        );
        assert_eq!(
            heard,
            cleaned(),
            "off: the mic pass hears the un-isolated track"
        );

        let (progress, heard) = transcribe_under(&session, &mut Isolation::Ready(offset_stage()));
        assert!(
            matches!(
                isolation_recorded(&session),
                Some(IsolationOutcome::Ran { regions: 1, .. })
            ),
            "{:?}",
            isolation_recorded(&session)
        );
        assert_ne!(heard, cleaned());
        assert!(progress.contains("mic isolation: 1 regions"), "{progress}");

        let (progress, heard) = transcribe_under(
            &session,
            &mut Isolation::Unavailable("model download failed".into()),
        );
        assert_eq!(
            isolation_recorded(&session),
            Some(IsolationOutcome::Skipped {
                reason: IsolationSkip::ModelUnavailable {
                    detail: "model download failed".into()
                }
            })
        );
        assert_eq!(
            heard,
            cleaned(),
            "unavailable: falls back to the plain track"
        );
        assert!(
            progress.contains(
                "20260809-052600  mic isolation skipped: model download failed; using the \
                 un-isolated mic track"
            ),
            "{progress}"
        );
    }

    /// Runs a batch whose engines carry `Isolation::Off` or a ready stage, as the CLI would for
    /// the requested setting.
    fn run_isolating(paths: &Paths, force: bool, isolate: bool) -> (usize, String) {
        let mut opened = 0usize;
        let mut out = Vec::new();
        {
            let mut factory = || {
                opened += 1;
                let mut engines = fake_engines();
                if isolate {
                    engines.isolation = Isolation::Ready(offset_stage());
                }
                Ok(engines)
            };
            run_batch(
                paths,
                &[],
                force,
                isolate,
                &TranscriptTemplate::builtin(),
                mixdown::Settings::default(),
                &mut factory,
                &mut out,
            )
            .unwrap();
        }
        (opened, String::from_utf8(out).unwrap())
    }

    fn give_meeting(session: &DiscoveredSession, title: &str, fit: meethook_session::MeetingFit) {
        let meeting = meethook_session::Meeting::new(
            "evt".into(),
            title.into(),
            "Home".into(),
            "2026-08-09T05:00:00Z".parse().unwrap(),
            "2026-08-09T06:00:00Z".parse().unwrap(),
        )
        .with_fit(fit);
        let metadata = session.load_metadata().unwrap().with_meeting(Some(meeting));
        metadata.write(&session.paths.session_json()).unwrap();
    }

    #[test]
    fn the_vocabulary_profile_follows_each_sessions_event_title() {
        use meethook_session::MeetingFit::{Confirmed, JoinedLate};
        let root = tempfile::tempdir().unwrap();
        let paths = Paths::new(root.path());
        std::fs::write(
            paths.vocabulary_toml(),
            "[global]\nterms = [\"meethook\"]\n[profile.dnd]\nterms = [\"Strahd\"]\n\
             match_title = \"(?i)curse of strahd\"\n[profile.rival]\nterms = [\"Rival\"]\n\
             match_title = \"(?i)rival\"\n",
        )
        .unwrap();
        let ids = [
            "20260809-052600",
            "20260809-052700",
            "20260809-052800",
            "20260809-052900",
            "20260809-053000",
        ];
        let sessions: Vec<_> = ids
            .iter()
            .map(|id| make_session(&paths, id, 1_000_000))
            .collect();
        give_meeting(&sessions[0], "Curse of Strahd, session 9", Confirmed);
        // No match, a weak fit that would match, and two profiles matching at once.
        give_meeting(&sessions[1], "Sprint planning", Confirmed);
        give_meeting(&sessions[2], "Curse of Strahd, session 10", JoinedLate);
        give_meeting(&sessions[3], "Rival of Curse of Strahd", Confirmed);
        // sessions[4] has no meeting at all.

        let mut factory = || {
            let mut engines = fake_engines();
            engines.vocabulary = Some(VocabularyChoice {
                vocabulary: meethook_session::Vocabulary::load(&paths).unwrap(),
                explicit: None,
            });
            Ok(engines)
        };
        let ids: Vec<_> = ids.iter().map(|i| SessionId::parse(i).unwrap()).collect();
        let report = run_batch(
            &paths,
            &ids,
            true,
            false,
            &TranscriptTemplate::builtin(),
            mixdown::Settings::default(),
            &mut factory,
            &mut Vec::new(),
        )
        .unwrap();
        assert_eq!((report.transcribed, report.failed), (4, 1));

        let record = |id: &str| transcript_of(&paths, id).vocabulary.unwrap();
        let first = record("20260809-052600");
        assert_eq!(first.profile.as_deref(), Some("dnd"));
        assert_eq!(first.prompt, "meethook, Strahd");
        for id in ["20260809-052700", "20260809-052800", "20260809-053000"] {
            let r = record(id);
            assert_eq!((r.profile, r.prompt.as_str()), (None, "meethook"), "{id}");
        }
        // The ambiguous session failed rather than picking one, and wrote nothing.
        let ambiguous = paths.session(&SessionId::parse("20260809-052900").unwrap());
        assert!(!ambiguous.transcript_json().exists());

        // The title is used to choose, never stored.
        for id in ["20260809-052600", "20260809-052700", "20260809-052800"] {
            let session = paths.session(&SessionId::parse(id).unwrap());
            let json = std::fs::read_to_string(session.transcript_json()).unwrap();
            assert!(!json.contains("Strahd, session"), "{json}");
        }
    }

    #[test]
    fn no_vocabulary_choice_records_no_vocabulary() {
        let root = tempfile::tempdir().unwrap();
        let paths = Paths::new(root.path());
        make_session(&paths, "20260809-052700", 1_000_000);
        let mut factory = || Ok(fake_engines());
        run_batch(
            &paths,
            &[SessionId::parse("20260809-052700").unwrap()],
            true,
            false,
            &TranscriptTemplate::builtin(),
            mixdown::Settings::default(),
            &mut factory,
            &mut Vec::new(),
        )
        .unwrap();
        let session = paths.session(&SessionId::parse("20260809-052700").unwrap());
        let json = std::fs::read_to_string(session.transcript_json()).unwrap();
        assert!(!json.contains("vocabulary"), "{json}");
    }

    #[test]
    fn a_rerun_under_a_different_isolation_setting_is_skipped_loudly_and_force_redoes_it() {
        let root = tempfile::tempdir().unwrap();
        let paths = Paths::new(root.path());
        let session = make_session(&paths, "20260809-052600", 1_000_000);

        let (opened, _) = run_isolating(&paths, false, true);
        assert_eq!(opened, 1);
        assert!(matches!(
            isolation_recorded(&session),
            Some(IsolationOutcome::Ran { .. })
        ));

        // Same setting: the plain skip, nothing opened.
        let (opened, out) = run_isolating(&paths, false, true);
        assert_eq!(opened, 0);
        assert!(
            out.contains("skipped: already transcribed (use --force"),
            "{out}"
        );

        // Different setting: the mismatch is named, nothing opened, record untouched.
        let (opened, out) = run_isolating(&paths, false, false);
        assert_eq!(opened, 0, "a mismatch skip must not open any model");
        assert!(
            out.contains(
                "skipped: already transcribed with mic isolation on; this run asked for off \
                 (use --force to redo)"
            ),
            "{out}"
        );
        assert!(matches!(
            isolation_recorded(&session),
            Some(IsolationOutcome::Ran { .. })
        ));

        // --force redoes it under the new setting.
        let (opened, _) = run_isolating(&paths, true, false);
        assert_eq!(opened, 1);
        assert_eq!(
            isolation_recorded(&session),
            Some(IsolationOutcome::DisabledByFlag)
        );

        let (_, out) = run_isolating(&paths, false, true);
        assert!(
            out.contains("with mic isolation off; this run asked for on"),
            "{out}"
        );
    }

    #[test]
    fn a_session_whose_record_predates_isolation_is_plainly_already_transcribed() {
        let root = tempfile::tempdir().unwrap();
        let paths = Paths::new(root.path());
        let session = make_session(&paths, "20260809-052600", 1_000_000);
        run_isolating(&paths, false, false);
        let mut record = CleaningRecord::read_if_present(&session.paths)
            .unwrap()
            .unwrap();
        record.isolation = None;
        record.write(&session.paths).unwrap();

        let (opened, out) = run_isolating(&paths, false, true);

        assert_eq!(opened, 0);
        assert!(
            out.contains("skipped: already transcribed (use --force"),
            "{out}"
        );
    }

    #[test]
    fn multiple_sessions_transcribe_in_one_invocation() {
        let root = tempfile::tempdir().unwrap();
        let paths = Paths::new(root.path());
        make_session(&paths, "20260809-052600", 0);
        make_session(&paths, "20260809-052700", 0);

        let (report, opened, _) = run(&paths, &["20260809-052600", "20260809-052700"], false);

        assert_eq!(report.transcribed, 2);
        assert_eq!(report.failed, 0);
        // One model load for the whole batch, not one per session.
        assert_eq!(opened, 1);
    }

    #[test]
    fn an_already_transcribed_session_is_skipped_until_force_is_passed() {
        let root = tempfile::tempdir().unwrap();
        let paths = Paths::new(root.path());
        make_session(&paths, "20260809-052600", 0);

        let (first, _, _) = run(&paths, &[], false);
        assert_eq!(first.transcribed, 1);

        let (second, opened, output) = run(&paths, &[], false);
        assert_eq!(second.transcribed, 0);
        assert_eq!(second.skipped, 1);
        assert!(output.contains("already transcribed"), "{output}");
        // The sharp edge: a no-op rerun must not fetch 1.7 GB of models in order to do
        // nothing. One factory for all three is what keeps this a single decision.
        assert_eq!(opened, 0, "a fully skipped batch must not open any model");

        let (third, _, _) = run(&paths, &[], true);
        assert_eq!(third.transcribed, 1);
        assert_eq!(third.skipped, 0);
    }

    #[test]
    fn an_orphaned_session_is_warned_about_while_its_neighbours_still_transcribe() {
        let root = tempfile::tempdir().unwrap();
        let paths = Paths::new(root.path());
        make_orphan(&paths, "20260809-052500");
        make_session(&paths, "20260809-052600", 0);

        let (report, _, output) = run(&paths, &[], false);

        // The whole line, not a substring: an orphan here has a finalized mic track and no
        // speaker track at all, which is the shape the renderer must describe per track rather
        // than as one blended complaint.
        assert_eq!(
            output
                .lines()
                .find(|line| line.starts_with("20260809-052500"))
                .unwrap(),
            "20260809-052500  skipped: no session.json: no transcript is possible; the speaker \
             track never reached disk"
        );
        assert_eq!(report.skipped, 1);
        assert_eq!(report.transcribed, 1);
        // An orphan is a normal state, not a failure.
        assert_eq!(report.failed, 0);

        assert!(
            SessionPaths::new(paths.sessions_dir().join("20260809-052600"))
                .transcript_json()
                .is_file()
        );
        assert!(
            !SessionPaths::new(paths.sessions_dir().join("20260809-052500"))
                .transcript_json()
                .exists(),
            "an orphan must never get a transcript built from unverifiable audio"
        );
    }

    /// The same directory under a held root is a different fact, and gets different words: while
    /// a recorder holds `record.lock`, a session directory with WAVs and no `session.json` may be
    /// the call happening now. `enroll` is built to run during one, so this branch is not exotic.
    /// A second descriptor in this process is a distinct holder as far as the kernel is concerned,
    /// which is what lets the live case be driven with no hardware and no spawned process.
    #[test]
    fn an_unfinished_directory_under_a_held_lock_is_not_called_interrupted() {
        let root = tempfile::tempdir().unwrap();
        let paths = Paths::new(root.path());
        make_orphan(&paths, "20260809-052500");
        // Bound to a name: `let _ = acquire(..)` drops the guard immediately and would probe a
        // free root, testing the wording it means to rule out.
        let lock = RecordLock::acquire(&paths).unwrap();
        assert!(
            matches!(lock, Acquisition::Held(_)),
            "a test that silently failed to hold the lock proves nothing"
        );

        let (report, opened, output) = run(&paths, &[], false);

        assert!(
            output.contains("a recorder holds this root right now"),
            "{output}"
        );
        assert!(output.contains("may be"), "{output}");
        assert!(
            !output.contains("no transcript is possible"),
            "the live answer says nothing about what a transcript can do: {output}"
        );
        // Only the words differ. It is still skipped, still counted, still no work and no model.
        assert_eq!(report.skipped, 1, "{output}");
        assert_eq!(report.failed, 0, "{output}");
        assert_eq!(opened, 0, "a skipped orphan must not open any model");
        assert!(
            !SessionPaths::new(paths.sessions_dir().join("20260809-052500"))
                .transcript_json()
                .exists(),
            "a hedge about liveness is not a licence to build a transcript"
        );
    }

    #[test]
    fn a_session_that_fails_does_not_take_the_batch_down_with_it() {
        let root = tempfile::tempdir().unwrap();
        let paths = Paths::new(root.path());
        let broken = make_session(&paths, "20260809-052500", 0);
        std::fs::write(broken.paths.mic_wav(), b"not a wav file at all").unwrap();
        make_session(&paths, "20260809-052600", 0);

        let (report, _, output) = run(&paths, &[], false);

        assert_eq!(report.failed, 1, "{output}");
        assert_eq!(report.transcribed, 1, "{output}");
    }

    #[test]
    fn a_requested_session_that_does_not_exist_is_named_rather_than_ignored() {
        let root = tempfile::tempdir().unwrap();
        let paths = Paths::new(root.path());
        make_session(&paths, "20260809-052600", 0);

        let (report, _, output) = run(&paths, &["20260809-052600", "20260809-999999"], false);

        assert!(output.contains("20260809-999999  not found"), "{output}");
        assert_eq!(report.transcribed, 1);
        assert_eq!(report.failed, 1);
    }
}
