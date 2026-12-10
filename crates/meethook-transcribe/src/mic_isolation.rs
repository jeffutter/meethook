//! Mic isolation: runs RNNoise over the speech regions of the mic track, for `meeting.opus` only.
//!
//! Denoising a whole track costs time proportional to the meeting, nearly all of it spent on
//! silence. Denoising only the speech regions makes the cost proportional to speech. RNNoise
//! (through the pure-Rust `nnnoiseless` crate) runs at hundreds of times realtime on the CPU,
//! so the stage costs seconds and needs no model download.
//!
//! # What goes in and what comes out
//!
//! The input is the AEC-cleaned 16 kHz mic track (`mic.cleaned.flac`), not the raw `mic.wav`:
//! the raw track still holds the far end that [`crate::cancel_bleed`] removed, a denoiser
//! keeps voices, and remote speech would come back into the recording. Each span is upsampled
//! to RNNoise's 48 kHz, denoised, and decimated back. One track comes out, the cleaned track's
//! length and timeline by construction: the denoised audio with silence everywhere else, for
//! `meeting.opus`. Splicing denoised speech into a still-noisy track would make the background
//! noise step on and off at every region edge, so the mix gets the denoised regions alone,
//! crossfaded in from silence over [`FADE_S`]. With no regions at all nothing was denoised, so
//! the whole cleaned track is kept rather than a silent one.
//!
//! Recognition never hears this track: it keeps hearing the AEC-cleaned one, and
//! `mic.cleaned.flac` keeps it too. Transcription quality is not what this stage is for.
//!
//! # Context, batching and edges
//!
//! Each region is widened by [`CONTEXT_S`] on both sides before it is run, so RNNoise's state
//! has settled by the time the region starts (a fresh state fades in over its first frames,
//! and those fall in the context, which is discarded). Widened regions that touch, or lie
//! within [`MERGE_GAP_S`] of one another, are merged into one span and each span is one
//! [`Denoise::denoise`] call on a fresh state. Spans never exceed [`MAX_SPAN_S`]: a longer run
//! is closed and a new span started, and a single region longer than that is split with
//! [`CONTEXT_S`] of overlap, the seam written back with full weight. Memory is thereby bounded
//! by the cap, not the meeting. Only the original region samples are written back, with a
//! [`FADE_S`] linear crossfade from silence into the denoised audio at each region edge (the
//! weight is 0 at the edge sample itself), so the mix does not click or step.

use std::io::Write;

use nnnoiseless::{DenoiseState, FRAME_SIZE};

use crate::audio::{TARGET_RATE, resample_between};
use crate::progress::Phase;
use crate::vad::{FireRedVad, SpeechRegion};
use crate::{Result, asr};

/// RNNoise's sample rate.
const DENOISE_RATE: u32 = 48_000;
/// Seconds of surrounding audio given to the denoiser on each side of a region.
const CONTEXT_S: f64 = 1.0;
/// Widened regions closer than this are merged into one span.
const MERGE_GAP_S: f64 = 3.0;
/// Longest span (context included) denoised in one call. The span is held upsampled to 48 kHz,
/// so memory is bounded by this rather than by the meeting. A single region longer than this is
/// split into several spans.
const MAX_SPAN_S: f64 = 60.0;
/// Length of the crossfade at each region edge.
const FADE_S: f64 = 0.015;

/// The denoiser. A seam like [`crate::SpeechToText`], so the stage is tested with a fake.
pub trait Denoise {
    /// `audio_48k` is mono at 48 kHz in the range -1..1; the result has the same length. Each
    /// call starts from a fresh state.
    fn denoise(&mut self, audio_48k: &[f32]) -> Vec<f32>;
}

/// RNNoise through `nnnoiseless`.
#[derive(Debug, Default)]
pub struct Rnnoise;

impl Denoise for Rnnoise {
    fn denoise(&mut self, audio_48k: &[f32]) -> Vec<f32> {
        // RNNoise works in the i16 range, in frames of exactly `FRAME_SIZE` samples.
        let mut state = DenoiseState::new();
        let mut out = Vec::with_capacity(audio_48k.len().next_multiple_of(FRAME_SIZE));
        let mut input = [0.0f32; FRAME_SIZE];
        let mut frame = [0.0f32; FRAME_SIZE];
        for chunk in audio_48k.chunks(FRAME_SIZE) {
            // The last chunk may be short: zero-pad it, and truncate the result below.
            for (slot, sample) in input
                .iter_mut()
                .zip(chunk.iter().copied().chain(std::iter::repeat(0.0)))
            {
                *slot = sample * 32768.0;
            }
            state.process_frame(&mut frame, &input);
            out.extend(frame.iter().map(|s| s / 32768.0));
        }
        out.truncate(audio_48k.len());
        out
    }
}

/// Finds the speech in 16 kHz mono audio. A seam for the same reason as [`Denoise`].
pub trait SpeechFinder {
    fn speech_regions(&mut self, audio_16k: &[f32]) -> Result<Vec<SpeechRegion>>;
}

/// The detector speech recognition gates with, at the gate's own settings, so the regions
/// denoised are the regions recognition will look at.
pub struct GateSpeechFinder(pub FireRedVad);

impl SpeechFinder for GateSpeechFinder {
    fn speech_regions(&mut self, audio_16k: &[f32]) -> Result<Vec<SpeechRegion>> {
        self.0.speech_regions(audio_16k, asr::gate_tuning())
    }
}

/// A denoiser and the speech finder that tells it where to work.
pub struct IsolationStage {
    pub denoiser: Box<dyn Denoise>,
    pub finder: Box<dyn SpeechFinder>,
}

/// Whether the mic track is denoised for a run.
pub enum Isolation {
    /// Switched off by the user (`--no-isolate`).
    Off,
    /// On, with the stage loaded.
    Ready(IsolationStage),
}

/// What one pass did.
#[derive(Debug, Clone, PartialEq)]
pub struct IsolationReport {
    /// Speech regions the finder returned.
    pub regions: usize,
    /// Calls made to the denoiser.
    pub batches: usize,
    /// Seconds of audio sent through the denoiser, context included.
    pub isolated_s: f64,
    /// Seconds in the whole track.
    pub total_s: f64,
}

impl std::fmt::Display for IsolationReport {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "mic isolation: {} regions, {:.0} s of {:.0} s processed in {} batches",
            self.regions, self.isolated_s, self.total_s, self.batches
        )
    }
}

impl IsolationStage {
    /// Denoises the speech in `cleaned_16k`, returning the gated track for the mix: the same
    /// length, silent between regions.
    pub fn run(&mut self, cleaned_16k: &[f32]) -> Result<(Vec<f32>, IsolationReport)> {
        isolate_mic(
            self.denoiser.as_mut(),
            self.finder.as_mut(),
            cleaned_16k,
            Phase::start("isolating mic"),
        )
    }

    /// [`Self::run`], writing the report line (prefixed with `label`) to `progress`.
    pub(crate) fn run_reporting(
        &mut self,
        cleaned_16k: &[f32],
        label: &str,
        progress: &mut dyn Write,
    ) -> Result<(Vec<f32>, IsolationReport)> {
        let (gated, report) = self.run(cleaned_16k)?;
        writeln!(progress, "{label}  {report}")?;
        Ok((gated, report))
    }
}

fn to_samples(seconds: f64, len: usize) -> usize {
    ((seconds * f64::from(TARGET_RATE)).round().max(0.0) as usize).min(len)
}

/// A stretch of the track whose denoised audio is written back, and which of its edges are real
/// region edges (crossfaded) rather than seams inside a region that was split to fit
/// [`MAX_SPAN_S`] (written back with full weight, so the seam is not pulled toward the original).
#[derive(Debug, Clone, Copy, PartialEq)]
struct Piece {
    start: usize,
    end: usize,
    fade_start: bool,
    fade_end: bool,
}

/// One [`Denoise::denoise`] call: the context-widened `(start, end)` samples sent in and
/// the pieces written back from the result.
#[derive(Debug, Clone, PartialEq)]
struct Span {
    start: usize,
    end: usize,
    pieces: Vec<Piece>,
}

/// The spans to run, from `regions` (sorted by start) widened by [`CONTEXT_S`]. Nearby regions
/// merge into one span, but no span exceeds [`MAX_SPAN_S`]; a region too long to fit is split
/// into pieces whose context overlaps the neighbouring span.
fn plan_spans(regions: &[SpeechRegion], len: usize) -> Vec<Span> {
    let context = to_samples(CONTEXT_S, usize::MAX);
    let merge_gap = to_samples(MERGE_GAP_S, usize::MAX);
    let max_span = to_samples(MAX_SPAN_S, usize::MAX);
    let max_owned = max_span.saturating_sub(2 * context).max(1);
    let mut spans: Vec<Span> = Vec::new();
    for region in regions {
        let start = to_samples(region.start_s, len);
        let end = to_samples(region.end_s, len);
        let mut from = start;
        while from < end {
            let to = end.min(from + max_owned);
            let piece = Piece {
                start: from,
                end: to,
                fade_start: from == start,
                fade_end: to == end,
            };
            let wide_start = from.saturating_sub(context);
            let wide_end = (to + context).min(len);
            match spans.last_mut() {
                Some(last)
                    if wide_start < last.end + merge_gap
                        && last.end.max(wide_end) - last.start <= max_span =>
                {
                    last.end = last.end.max(wide_end);
                    last.pieces.push(piece);
                }
                _ => spans.push(Span {
                    start: wide_start,
                    end: wide_end,
                    pieces: vec![piece],
                }),
            }
            from = to;
        }
    }
    spans
}

fn isolate_mic(
    denoiser: &mut dyn Denoise,
    finder: &mut dyn SpeechFinder,
    cleaned_16k: &[f32],
    mut phase: Phase,
) -> Result<(Vec<f32>, IsolationReport)> {
    let regions = finder.speech_regions(cleaned_16k)?;
    let spans = plan_spans(&regions, cleaned_16k.len());
    // Silent until a region writes into it. With no regions nothing is denoised and nothing is
    // gated: the mix keeps the whole cleaned track rather than a silent one.
    let mut gated = if regions.is_empty() {
        cleaned_16k.to_vec()
    } else {
        vec![0.0; cleaned_16k.len()]
    };
    let fade = to_samples(FADE_S, usize::MAX).max(1);
    let mut isolated_samples = 0usize;

    for (index, span) in spans.iter().enumerate() {
        phase.at(index, spans.len());
        let audio = &cleaned_16k[span.start..span.end];
        let up = resample_between(audio, TARGET_RATE, DENOISE_RATE)?;
        let voice = resample_between(&denoiser.denoise(&up), DENOISE_RATE, TARGET_RATE)?;
        isolated_samples += audio.len();

        for piece in &span.pieces {
            let (start, end) = (piece.start, piece.end);
            // Half the piece at most on each side, so the two ramps of a short region meet
            // instead of overlapping.
            let ramp = fade.min((end - start).div_ceil(2)) as f32;
            for i in start..end {
                let into = if piece.fade_start {
                    (i - start) as f32 / ramp
                } else {
                    1.0
                };
                let outof = if piece.fade_end {
                    (end - i) as f32 / ramp
                } else {
                    1.0
                };
                let weight = into.min(outof).min(1.0);
                // A resampler may come up a sample short at the span's end: keep the cleaned
                // audio there rather than lose it.
                gated[i] = weight * voice.get(i - span.start).copied().unwrap_or(cleaned_16k[i]);
            }
        }
    }
    phase.done();

    let report = IsolationReport {
        regions: regions.len(),
        batches: spans.len(),
        isolated_s: isolated_samples as f64 / f64::from(TARGET_RATE),
        total_s: cleaned_16k.len() as f64 / f64::from(TARGET_RATE),
    };
    Ok((gated, report))
}

#[cfg(test)]
mod tests {
    use super::*;

    struct CountingDenoiser {
        gain: f32,
        calls: usize,
    }

    impl Denoise for CountingDenoiser {
        fn denoise(&mut self, audio: &[f32]) -> Vec<f32> {
            self.calls += 1;
            audio.iter().map(|s| s * self.gain).collect()
        }
    }

    struct FixedRegions(Vec<SpeechRegion>);

    impl SpeechFinder for FixedRegions {
        fn speech_regions(&mut self, _: &[f32]) -> Result<Vec<SpeechRegion>> {
            Ok(self.0.clone())
        }
    }

    fn region(start_s: f64, end_s: f64) -> SpeechRegion {
        SpeechRegion { start_s, end_s }
    }

    /// A 220 Hz tone with a little deterministic noise.
    fn signal(len: usize) -> Vec<f32> {
        (0..len)
            .map(|i| {
                let t = i as f32 / TARGET_RATE as f32;
                0.4 * (2.0 * std::f32::consts::PI * 220.0 * t).sin()
                    + 0.02 * ((i * 7919 % 101) as f32 / 101.0 - 0.5)
            })
            .collect()
    }

    fn run(
        gain: f32,
        regions: Vec<SpeechRegion>,
        audio: &[f32],
    ) -> (Vec<f32>, IsolationReport, usize) {
        let mut denoiser = CountingDenoiser { gain, calls: 0 };
        let mut finder = FixedRegions(regions);
        let (gated, report) =
            isolate_mic(&mut denoiser, &mut finder, audio, Phase::start("t")).unwrap();
        (gated, report, denoiser.calls)
    }

    #[test]
    fn the_mix_is_silent_outside_regions_and_denoised_inside() {
        let audio = signal(20 * 16_000);
        let (gated, _, _) = run(0.5, vec![region(5.0, 8.0), region(14.0, 15.0)], &audio);
        assert_eq!(gated.len(), audio.len());
        for (i, &sample) in gated.iter().enumerate() {
            let s = i as f64 / 16_000.0;
            let inside = (5.0..8.0).contains(&s) || (14.0..15.0).contains(&s);
            if !inside {
                assert_eq!(sample, 0.0, "sample {i} should be silent");
            }
        }
        let mid = 6 * 16_000;
        assert!((gated[mid] - 0.5 * audio[mid]).abs() < 0.01);
    }

    #[test]
    fn the_mix_fades_in_from_silence_at_a_region_edge() {
        let audio = vec![0.5; 4 * 16_000];
        let (gated, _, _) = run(1.0, vec![region(1.0, 3.0)], &audio);
        let edge = 16_000;
        assert_eq!(gated[edge], 0.0, "weight is 0 at the edge sample");
        assert!(gated[edge + 1] > 0.0);
        assert!(gated[edge + 1] < gated[edge + 100]);
        assert!((gated[edge + 16_000] - 0.5).abs() < 1e-6);
    }

    #[test]
    fn no_regions_leaves_the_mix_as_the_cleaned_track_not_silence() {
        let audio = signal(3 * 16_000);
        let (gated, report, calls) = run(0.5, Vec::new(), &audio);
        assert_eq!((report.regions, calls), (0, 0));
        assert_eq!(gated, audio);
        assert_eq!(report.isolated_s, 0.0);
    }

    #[test]
    fn region_edges_do_not_step() {
        // Gain zero is the harshest denoiser: without a crossfade the edge would jump by the
        // signal's whole amplitude. Here the track is silent outside, so the largest step
        // must stay near the signal's own.
        let audio = signal(10 * 16_000);
        let (gated, _, _) = run(1.0, vec![region(3.0, 6.0)], &audio);
        let worst = gated
            .windows(2)
            .map(|w| (w[1] - w[0]).abs())
            .fold(0.0f32, f32::max);
        let natural = audio
            .windows(2)
            .map(|w| (w[1] - w[0]).abs())
            .fold(0.0f32, f32::max);
        assert!(
            worst <= natural * 1.5,
            "largest step {worst} vs the signal's own {natural}"
        );
    }

    #[test]
    fn length_is_preserved_at_awkward_lengths_and_the_track_ends() {
        for len in [16_000 * 10 + 1, 16_000 * 10 + 2, 16_000 * 7 + 5] {
            let audio = signal(len);
            let end = len as f64 / 16_000.0;
            let (gated, _, _) = run(0.5, vec![region(0.0, 2.0), region(end - 2.0, end)], &audio);
            assert_eq!(gated.len(), audio.len());
        }
    }

    #[test]
    fn many_close_regions_cost_few_invocations() {
        let audio = signal(60 * 16_000);
        let regions: Vec<_> = (0..200)
            .map(|k| region(1.0 + k as f64 * 0.2, 1.1 + k as f64 * 0.2))
            .collect();
        let (_, report, calls) = run(1.0, regions, &audio);
        assert_eq!(report.regions, 200);
        assert_eq!(calls, 1);
        assert_eq!(report.batches, 1);
    }

    #[test]
    fn continuous_speech_is_capped_into_several_calls() {
        let audio = signal(600 * 16_000);
        let regions = vec![region(0.0, 600.0)];
        let spans = plan_spans(&regions, audio.len());
        let cap = (MAX_SPAN_S * 16_000.0) as usize;
        assert!(spans.len() > 1);
        assert!(spans.iter().all(|s| s.end - s.start <= cap));
        // Many back-to-back regions merge, but still respect the cap.
        let many: Vec<_> = (0..600).map(|k| region(k as f64, k as f64 + 0.9)).collect();
        let spans = plan_spans(&many, audio.len());
        assert!(spans.len() > 1);
        assert!(spans.iter().all(|s| s.end - s.start <= cap));
        let (_, report, calls) = run(1.0, many, &audio);
        assert!(calls > 1);
        assert_eq!(report.batches, calls);
    }

    #[test]
    fn a_forced_split_leaves_no_seam() {
        // Identity denoiser: output must equal the input wherever a region covers it,
        // including across the seams of a region split to fit the cap.
        let audio = signal(150 * 16_000);
        let (gated, _, calls) = run(1.0, vec![region(10.0, 140.0)], &audio);
        assert!(calls > 1);
        let worst = (10 * 16_000 + 400..140 * 16_000 - 400)
            .map(|i| (gated[i] - audio[i]).abs())
            .fold(0.0f32, f32::max);
        assert!(worst < 0.02, "worst deviation {worst}");
    }

    #[test]
    fn distant_regions_are_separate_invocations() {
        let audio = signal(60 * 16_000);
        let (_, _, calls) = run(1.0, vec![region(5.0, 6.0), region(30.0, 31.0)], &audio);
        assert_eq!(calls, 2);
    }

    #[test]
    fn the_round_trip_does_not_shift_timing() {
        // An identity denoiser: whatever moves, the rate conversion moved.
        let mut audio = vec![0.0f32; 8 * 16_000];
        let onset = 4 * 16_000;
        for (k, sample) in audio[onset..onset + 8000].iter_mut().enumerate() {
            *sample = 0.8 * (k as f32 * 0.3).sin().signum();
        }
        let (gated, _, _) = run(1.0, vec![region(3.0, 6.0)], &audio);
        let before = crate::audio::fixtures::first_onset(&audio, 0.4).unwrap();
        let after = crate::audio::fixtures::first_onset(&gated, 0.4).unwrap();
        assert!(before.abs_diff(after) <= 1, "{before} -> {after}");
    }

    #[test]
    fn report_text_names_regions_and_seconds() {
        let audio = signal(20 * 16_000);
        let (_, report, _) = run(1.0, vec![region(5.0, 8.0)], &audio);
        let text = report.to_string();
        assert!(text.contains("1 regions"), "{text}");
        assert!(text.contains("of 20 s processed in 1 batches"), "{text}");
    }

    #[test]
    fn rnnoise_preserves_length_at_awkward_sizes_and_attenuates_noise() {
        for len in [
            0,
            1,
            FRAME_SIZE - 1,
            FRAME_SIZE,
            FRAME_SIZE + 1,
            3 * FRAME_SIZE + 17,
        ] {
            assert_eq!(Rnnoise.denoise(&vec![0.1; len]).len(), len);
        }
        // Two seconds of steady white noise with no speech in it: RNNoise must turn it down once
        // its state has settled. How far it goes on speech plus noise is measured in
        // `tests/mic_isolation_e2e.rs`; steady noise alone is not what RNNoise is tuned for.
        // xorshift64, so the fixture is the same on every run and is genuinely white: a
        // multiplicative hash of the index is a regular pattern RNNoise may treat as a tone.
        let mut state = 0x9E37_79B9_7F4A_7C15u64;
        let noise: Vec<f32> = (0..96_000)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                ((state >> 40) as f32 / 8_388_608.0 - 1.0) * 0.05
            })
            .collect();
        let out = Rnnoise.denoise(&noise);
        let rms = |x: &[f32]| (x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32).sqrt();
        let (before, after) = (rms(&noise[48_000..]), rms(&out[48_000..]));
        assert!(after < before * 0.8, "noise rms {before} -> {after}");
    }
}
