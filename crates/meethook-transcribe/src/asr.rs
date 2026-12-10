//! Speech recognition: the [`SpeechToText`] seam, and the transcribe.cpp engine behind it.

use std::path::Path;
use std::sync::Once;

use transcribe_cpp::{
    Backend, Feature, Model, ModelOptions, RunOptions, Session, TimestampKind, TranscriptStyle,
};

use crate::audio::TARGET_RATE;
use crate::gate;
use crate::gpu;
use crate::vad::{FireRedVad, VadTuning};
use crate::{Error, Result};

/// One stretch of recognized speech, timed from the start of the audio that was handed to
/// the engine.
///
/// Deliberately not a `Turn`: turns carry a speaker and a session timeline, neither of
/// which an ASR engine knows anything about.
#[derive(Debug, Clone, PartialEq)]
pub struct AsrSegment {
    pub start_s: f64,
    pub end_s: f64,
    pub text: String,
}

/// The one thing transcription needs from a recognizer.
///
/// One method wide on purpose. It exists so batch behaviour -- skipping, `--force`, orphan
/// handling -- can be tested without a 528 MB model download, and so a future engine can be
/// swapped in without touching the orchestration; it is not a plugin framework.
pub trait SpeechToText {
    /// Recognizes `audio_16k_mono`, which must be 16 kHz mono `f32`.
    fn transcribe(&mut self, audio_16k_mono: &[f32]) -> Result<Vec<AsrSegment>>;

    /// Biases recognition toward `terms`, replacing any earlier vocabulary. Returns how many
    /// terms were dropped to fit the prompt window. Recognizers with no vocabulary option
    /// ignore it, and say so by reporting no [`vocabulary_prompt`](Self::vocabulary_prompt).
    fn set_vocabulary(&mut self, _terms: &[String]) -> usize {
        0
    }

    /// The prompt [`set_vocabulary`](Self::set_vocabulary) built, if any: the one place the
    /// text the recognizer got can be read back, so what is recorded is what was used.
    fn vocabulary_prompt(&self) -> Option<&str> {
        None
    }
}

/// Fixed to English in v1.
///
/// Automatic language detection decides from the opening seconds, which in a meeting recording
/// are often silence or keyboard noise; a whole meeting transcribed as the wrong language is
/// a much worse failure than not supporting a language this user does not speak. A flag can
/// be added the day someone needs one.
const LANGUAGE: &str = "en";

/// The engine refuses input shorter than one second, so a very short (or silent) track is
/// padded rather than rejected.
const MIN_SAMPLES: usize = TARGET_RATE as usize;

/// The detector settings the speech gate runs at.
///
/// `min_silence_s` is raised from the detector's 0.1 s default. Measured with
/// `examples/vad-regions` on `20260810-093047`'s `mic.cleaned.flac` under the previous detector
/// (Silero): 0.1 s gave 463 regions holding 713.4 s of speech, 0.5 s gave 315 regions holding
/// 791.6 s. That is 148 fewer seams for 78 s more audio -- roughly three more 30 s decoder
/// windows -- and a seam is the only place rule 4 of [`gate::Splice::to_original`] can fire, so
/// fewer of them is the axis worth buying on. It also keeps one speaker's turn in one piece
/// across a short pause. Re-measure before treating those two numbers as FireRed's.
///
/// `threshold` is [`VadTuning::default`]'s 0.35, chosen by listening to this corpus; see
/// [`crate::FireRedVad`].
pub(crate) fn gate_tuning() -> VadTuning {
    VadTuning {
        min_silence_s: 0.5,
        ..VadTuning::default()
    }
}

/// Routes ggml's and transcribe.cpp's own log output through Rust, once per process.
///
/// Without this, both write their progress and load messages straight to stderr, interleaved
/// with whatever the CLI or a diagnostic is printing. Every entry point in this crate that loads
/// a model has to call it first -- which is why the `Once` lives here rather than inside `load`.
/// One global gets one piece of state; a second `Once` elsewhere would be two states for one
/// global, and that is how a global ends up half-initialised.
pub(crate) fn install_logging_hooks() {
    static HOOKS: Once = Once::new();
    HOOKS.call_once(transcribe_cpp::init_logging);
}

/// A loaded speech-recognition model, reusable across sessions.
///
/// Loading is the expensive part -- the weights read and uploaded to the GPU -- so a batch
/// builds one of these and runs every session through it.
///
/// The voice-activity detector is part of the engine rather than something a caller may attach.
///
/// Why the gate stays with Cohere Nano, measured on this machine's sessions (MH-53, see
/// decision-015): on a real, mostly-silent mic track (7.2% speech) the model does not
/// hallucinate ungated, but it does on *digital* silence -- 300 s of exact zeros, what a muted
/// input device records, came back as "I'm gonna go ahead and do this." ten times over. A gate
/// that quietly stopped gating would let a muted mic produce that transcript, and there is no
/// caller that wants that state to be reachable -- so
/// [`Self::load`] requires the VAD weights and there is no builder to forget.
pub struct AsrEngine {
    session: Session,
    vad: FireRedVad,
    tuning: VadTuning,
    accelerated: bool,
    style: TranscriptStyle,
}

impl AsrEngine {
    /// Loads a GGUF speech-recognition checkpoint.
    ///
    /// On macOS, Metal is used via the `metal` cargo feature of `transcribe-cpp`. Off macOS the
    /// build is CPU-only by design: the platform *is* the opt-in to slowness, chosen at build
    /// time rather than runtime.
    ///
    /// The GPU decision is taken here rather than at CLI entry because this is the exact call
    /// that crashes without a device, and because the CLI opens engines lazily -- a check at
    /// entry would fail a run that had nothing to transcribe, on a machine it was never going
    /// to touch. See the `gpu` module for why a missing device is an error rather than a silent
    /// CPU fallback.
    ///
    /// `vad_model_path` is [`crate::FIRERED_VAD_MODEL`], and it is loaded **first**: 2.3 MB on
    /// the CPU, so a missing or truncated file fails in under a second rather than after the
    /// checkpoint has been read and uploaded to the GPU.
    ///
    /// `clean` asks the model to drop fillers, repetitions and false starts; otherwise the
    /// model's shipped default is used (verbatim for Cohere Transcribe 2). A checkpoint that
    /// cannot honour `clean` is an error here: the library would only log a warning and hand
    /// back verbatim text, which would silently ignore what the caller asked for.
    pub fn load(model_path: &Path, vad_model_path: &Path, clean: bool) -> Result<AsrEngine> {
        install_logging_hooks();

        let vad = FireRedVad::load(vad_model_path)?;

        let backend = gpu::backend();
        let options = ModelOptions {
            backend,
            ..ModelOptions::default()
        };
        let asr = |e: transcribe_cpp::Error| Error::Asr {
            source: Box::new(e),
        };
        let model =
            Model::load_with(model_path, &options).map_err(|e| gpu::load_error(backend, e))?;
        let style = if clean {
            if !model.supports(Feature::TranscriptStyle) {
                return Err(Error::Asr {
                    source: "this speech model has no clean transcript style".into(),
                });
            }
            TranscriptStyle::Clean
        } else {
            TranscriptStyle::Default
        };
        let session = model.session().map_err(asr)?;

        Ok(AsrEngine {
            session,
            vad,
            tuning: gate_tuning(),
            accelerated: backend != Backend::Cpu,
            style,
        })
    }

    /// False when recognition is running on the CPU because `MEETHOOK_CPU` asked it to.
    ///
    /// Mirrors [`crate::NemotronDiarizer::accelerated`], for the same reason and with the same
    /// rule: a CPU run is correct and many times slower, and reporting is the caller's job,
    /// so loading prints on no path at all.
    pub fn accelerated(&self) -> bool {
        self.accelerated
    }
}

impl SpeechToText for AsrEngine {
    // No `set_vocabulary`: the Cohere Nano model has no vocabulary option. Checked with
    // `Model::supports(Feature::Vocabulary)` and `Feature::ContextPrompt` on the pinned Q8_0
    // checkpoint, both false, so `RunOptions::vocabulary` and `prompt` would be ignored with a
    // warning. The trait's default (ignore, report no prompt) is what tells the batch not to
    // record a vocabulary profile.

    /// Recognizes only the stretches of `audio_16k_mono` that hold speech.
    ///
    /// The gate is here, below the [`SpeechToText`] seam, rather than in the orchestration
    /// above it. That keeps the trait one method wide, keeps [`crate::merge()`] and the batch
    /// tests running against a fake recogniser, and means both of a session's tracks are gated
    /// by one code path with no branch to get wrong.
    fn transcribe(&mut self, audio_16k_mono: &[f32]) -> Result<Vec<AsrSegment>> {
        // Opens the bracket the detector's own heartbeat ticks inside (a `Phase`, silent unless
        // the scan is slow) and the `report` line below closes with the answer.
        crate::note!(
            "speech gate: scanning {:.0} s for speech...",
            audio_16k_mono.len() as f64 / f64::from(TARGET_RATE)
        );
        let regions = self.vad.speech_regions(audio_16k_mono, self.tuning)?;
        let plan = gate::Splice::plan(&regions, audio_16k_mono.len());
        report(audio_16k_mono.len(), plan.as_ref());

        // Before the recognition call, deliberately: "a track with no speech is not handed to
        // the recogniser at all" is then a property of the order of these lines rather than of
        // a comment claiming it.
        let Some(splice) = plan else {
            return Ok(Vec::new());
        };

        let mut spliced = splice.build(audio_16k_mono);
        // Padding the *spliced* buffer, not the track. The no-speech case returned above, so
        // this is only ever reached with real speech in the buffer. A timestamp that lands in
        // the pad maps to the last piece's end by rule 3 of `Splice::to_original`.
        if spliced.len() < MIN_SAMPLES {
            spliced.resize(MIN_SAMPLES, 0.0);
        }

        let transcript = self.recognize(&spliced)?;
        Ok(sentences(&transcript)
            .into_iter()
            .map(|(t0, t1, text)| {
                // The engine reports seconds against the spliced buffer it was handed.
                // Everything above this seam expects seconds on the original track.
                let (start_s, end_s) = splice.to_original(t0, t1);
                AsrSegment {
                    start_s,
                    end_s,
                    text,
                }
            })
            .collect())
    }
}

/// A pause between two words this long ends a segment even without punctuation: a gap that big
/// is a seam in the gate's spliced buffer or a change of speaker, and one segment must not
/// bridge it.
const SEGMENT_GAP_S: f64 = 1.5;

/// No segment is longer than this, so one run-on sentence cannot swallow a speaker change.
const SEGMENT_MAX_S: f64 = 30.0;

/// Turns the model's word rows into sentence-sized `(start_s, end_s, text)` segments.
///
/// The model's own segment rows are whole decoder windows (about 30 s each, several speakers
/// deep in a meeting), which is too coarse to attribute to a speaker. Its word rows carry
/// timestamps and punctuation, so a segment ends after a word that ends a sentence, at a long
/// pause, or at [`SEGMENT_MAX_S`]. A transcript with no word rows falls back to its segment
/// rows.
fn sentences(transcript: &transcribe_cpp::Transcript) -> Vec<(f64, f64, String)> {
    if transcript.words.is_empty() {
        return transcript
            .segments
            .iter()
            .map(|s| {
                (
                    s.t0_ms as f64 / 1000.0,
                    s.t1_ms as f64 / 1000.0,
                    s.text.trim().to_string(),
                )
            })
            .filter(|(_, _, text)| !text.is_empty())
            .collect();
    }
    let mut out = Vec::new();
    let mut current: Option<(f64, f64, String)> = None;
    for word in &transcript.words {
        let text = word.text.trim();
        if text.is_empty() {
            continue;
        }
        let (t0, t1) = (word.t0_ms as f64 / 1000.0, word.t1_ms as f64 / 1000.0);
        if let Some((start, end, _)) = &current
            && (t0 - *end > SEGMENT_GAP_S || t1 - *start > SEGMENT_MAX_S)
        {
            out.extend(current.take());
        }
        match &mut current {
            Some((_, end, joined)) => {
                *end = t1;
                joined.push(' ');
                joined.push_str(text);
            }
            None => current = Some((t0, t1, text.to_string())),
        }
        if text.ends_with(['.', '?', '!']) {
            out.extend(current.take());
        }
    }
    out.extend(current);
    out
}

impl AsrEngine {
    /// One recognition call over `audio`, with progress shown as one phase.
    fn recognize(&mut self, audio: &[f32]) -> Result<transcribe_cpp::Transcript> {
        let options = RunOptions {
            language: Some(LANGUAGE.to_string()),
            // Word rows are what `sentences` builds segments from.
            timestamps: TimestampKind::Word,
            transcript_style: self.style,
            ..RunOptions::default()
        };
        let phase = crate::progress::Phase::start("transcribing speech");
        let result = self.session.run(audio, &options);
        phase.done();
        match result {
            Ok(transcript) => Ok(transcript),
            // A partial transcript is still the best account of the audio. Say so rather than
            // fail a whole session over a loop in one stretch.
            Err(
                e @ (transcribe_cpp::Error::OutputRepetition {
                    partial: Some(_), ..
                }
                | transcribe_cpp::Error::OutputTruncated {
                    partial: Some(_), ..
                }),
            ) => {
                crate::note!("speech recognition stopped early ({e}); keeping what it produced");
                match e {
                    transcribe_cpp::Error::OutputRepetition { partial, .. }
                    | transcribe_cpp::Error::OutputTruncated { partial, .. } => {
                        Ok(*partial.expect("matched Some above"))
                    }
                    _ => unreachable!(),
                }
            }
            Err(e) => Err(Error::Asr {
                source: Box::new(e),
            }),
        }
    }
}

/// Says how much of the track the gate is about to decode, one line per call on stderr.
///
/// A track with nothing to decode gets a line too, rather than silence: "no speech detected" is
/// the answer a user most needs to see, since it is the one case where an empty transcript is
/// the gate's doing rather than the recogniser's.
///
/// A gate that quietly stopped gating is the same class of failure as a mic track that quietly
/// stopped being cleaned, which [`crate::transcribe_session`] already reports a line about --
/// and the number that makes it visible is how much of each track was actually decoded.
///
/// stderr rather than the `progress` writer the cleaning note uses, and that is a considered
/// second best. The gate sits below the [`SpeechToText`] seam so that the trait stays one method
/// wide; getting these numbers to the orchestration would mean either widening the trait or
/// giving the engine a sink that every construction site has to remember to set, and a report
/// that can be forgotten is the failure this one exists to prevent. stderr is where this tool
/// already puts operational notes that are not the batch's per-session record -- download
/// progress and both accelerator notes -- and it cannot corrupt the greppable stdout log.
///
/// The line cannot name its track, because the seam never tells the engine which one it holds.
/// They arrive in a fixed order instead: cleaned mic track, then speaker track, because that is
/// the order [`crate::transcribe_session`] calls in.
fn report(total_samples: usize, plan: Option<&gate::Splice>) {
    match plan {
        Some(splice) => {
            let total = splice.total_duration_s();
            let speech = splice.speech_duration_s();
            crate::note!(
                "speech gate: {total:.1} s in, {speech:.1} s of speech in {} region(s) ({:.1}%), \
                 {} window(s) to decode",
                splice.piece_count(),
                speech / total.max(f64::MIN_POSITIVE) * 100.0,
                splice.decode_windows()
            );
        }
        // `total_samples` is the argument rather than the plan's, because there is no plan on
        // this path: a track with no speech is exactly the case that produced no `Splice`.
        None => {
            let total = total_samples as f64 / f64::from(TARGET_RATE);
            crate::note!("speech gate: {total:.1} s in, no speech detected; nothing decoded");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use transcribe_cpp::{Transcript, Word};

    fn word(t0: f64, t1: f64, text: &str) -> Word {
        Word {
            t0_ms: (t0 * 1000.0) as i64,
            t1_ms: (t1 * 1000.0) as i64,
            text: text.to_string(),
            ..Word::default()
        }
    }

    fn of(words: Vec<Word>) -> Transcript {
        Transcript {
            words,
            ..Transcript::default()
        }
    }

    #[test]
    fn a_segment_ends_after_a_sentence_ending_word() {
        let t = of(vec![
            word(1.0, 1.2, "Hello"),
            word(1.2, 1.5, "there."),
            word(1.6, 1.9, "How"),
            word(1.9, 2.2, "are"),
            word(2.2, 2.5, "you?"),
        ]);
        assert_eq!(
            sentences(&t),
            vec![
                (1.0, 1.5, "Hello there.".to_string()),
                (1.6, 2.5, "How are you?".to_string())
            ]
        );
    }

    #[test]
    fn a_long_pause_ends_a_segment_without_punctuation() {
        let t = of(vec![word(1.0, 1.2, "and"), word(5.0, 5.2, "so")]);
        assert_eq!(sentences(&t).len(), 2);
    }

    #[test]
    fn a_run_on_sentence_is_cut_at_the_cap() {
        let words = (0..80)
            .map(|i| word(i as f64 * 0.5, i as f64 * 0.5 + 0.4, "word"))
            .collect();
        let segs = sentences(&of(words));
        assert!(segs.len() >= 2);
        assert!(segs.iter().all(|s| s.1 - s.0 <= SEGMENT_MAX_S));
    }

    #[test]
    fn without_word_rows_the_segment_rows_are_used() {
        let t = Transcript {
            segments: vec![transcribe_cpp::Segment {
                t0_ms: 500,
                t1_ms: 2500,
                text: " Hi. ".to_string(),
                ..Default::default()
            }],
            ..Transcript::default()
        };
        assert_eq!(sentences(&t), vec![(0.5, 2.5, "Hi.".to_string())]);
    }
}
