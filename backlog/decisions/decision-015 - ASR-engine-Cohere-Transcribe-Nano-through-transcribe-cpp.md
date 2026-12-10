---
updated_date: '2026-12-09T00:00:00Z'
id: decision-015
title: ASR engine (Cohere Transcribe 2.0 Nano through transcribe-cpp)
date: '2026-12-09 00:00'
status: accepted
supersedes: decision-002 (the engine choice and its Whisper-specific parts only)
---
Transcription runs on the `transcribe-cpp` crate (Rust bindings to transcribe.cpp, built on ggml, Metal on macOS) with Cohere Transcribe 2.0 Nano, replacing `whisper-rs` and Whisper large-v3-turbo (MH-53). `whisper-rs` is removed from the workspace in the same change, and must stay out: linking it beside `transcribe-cpp` gives duplicate ggml symbols, and a run with both linked segfaulted. `cargo tree -i whisper-rs` reports that the package is not in the graph. The rest of decision-002 stands. Metal runs without Core ML, FireRedVAD stays as the speech gate, and timestamps still map back to the original timeline by exact sample translation.

## Why

Same audio, same machine (M1 Pro, Metal, release build), `AsrEngine::transcribe` against the previous `WhisperEngine::transcribe`, both with the speech gate and both including the gate's VAD scan:

| Track | Whisper large-v3-turbo | Nano Q8_0 |
|---|---|---|
| 20261120-125850 `mic.cleaned.wav`, 4972 s | 146.4 s, RTFx 34.0 | 42.6 s, RTFx 116.8 |
| 20261118-195036 `mic.cleaned.wav`, 7729 s | 69.7 s, RTFx 110.8 | 38.0 s, RTFx 203.2 |

Model load is 0.05 s once the file is cached (Whisper: 0.7 to 8.7 s). Word counts agree: 5840 against 5636 on the first track, 1867 against 1830 on the second. No accuracy score was taken. The model card's figures (5.77% WER on the Open ASR Leaderboard English sets) are Cohere's own.

## Quantization

Q8_0 (528 MB; `cohere-transcribe-2.0-nano-Q8_0.gguf` at repository revision `e964315c`, sha256 `2afb16bc...`, 527,797,280 bytes). Speed does not depend on the quantization (MH-53 ticket measurement on a 10 minute AMI meeting clip, not repeated here: F16 7.8-8.3 s, Q8_0 7.4 s, Q4_K_M 7.1-7.6 s). The model card on the repository reports LibriSpeech test-clean WER 1.59 for Q8_0 against 1.60 for F16 and BF16, so Q8_0 costs no published accuracy at 56% of F16's size. Not measured here: any accuracy difference between quantizations on this corpus. A fresh `--root` with no ASR file downloaded the model and verified its hash and size through `meethook-models`, then transcribed a real 129 minute session end to end (1511 turns, no "Thank you." turns, longest run of identical consecutive turns 2).

## The speech gate stays

Is the VAD splice from decision-002 still needed? Measured with a scratch probe that ran Nano over a whole track in one call and compared it with the gated engine:

- Real tracks do not hallucinate. 20261118-195036's mic track is 7.2% speech (553 s of 7729 s): ungated 1851 words, no "Thank you.", longest run of identical segments 1. The same track gated: 1867 words. 20261120-125850's mic track ungated 5835 words, gated 5840.
- Digital silence does. 300 s of exact zeros, which is what a muted input device records, came back as "I'm gonna go ahead and do this." repeated ten times. 1 s of zeros gave "I'm not sure." and 0.5 s gave "Okay.". White noise at -60, -40 and -30 dB produced no text. The gate sends a track with no detected speech to no recognition call at all, so it removes this case.
- Speed is a wash: gated mic track 38.0 s against 50.5 s ungated (the track is mostly silence), but gated speaker track 81.0 s against 73.6 s ungated (52.5% speech: the gate saves little and its 26 s scan costs more), and the gated speaker track has 0.9% fewer words (11980 against 12084).

The gate is kept on the evidence of the muted-microphone case, not of the decision-002 "Thank you." case, which did not reproduce on real audio. The session that decision measured, 20260810-093047, is not on this machine, The reproduction used the two sessions that are. The 30 s "decoder window" wording in `gate.rs` is Whisper's; Nano decodes up to 35 s windows, and `Splice::decode_windows` is now an estimate used for the report line only. The 0.5 s `min_silence_s` was not re-measured.

## Segments and timestamps

Nano's own segment rows are whole decoder windows, about 30 s each and several speakers deep in a meeting, which is too coarse to attribute to a speaker. Its word rows hold millisecond timestamps and punctuation, so `asr::sentences` builds segments from them: a segment ends after a word ending in `.`, `?` or `!`, at a pause over 1.5 s, or at 30 s. Word times are against the spliced buffer and map back through `gate::Splice::to_original` unchanged, since only segment starts and ends are mapped.

## Removed with Whisper

- `repair_loops` and `loop_run_len`: Whisper's greedy decoder looped; no run of three or more identical segments appeared in any Nano output measured here (longest 1 ungated, 2 in the merged 1511-turn transcript), and transcribe.cpp stops a repeating decode itself and returns the partial transcript, which the engine keeps with a note.
- The Whisper decoder flags (`suppress_nst`, `logprob_thold`, `no_context`), the `[BLANK_AUDIO]` comparison, the thread count, and the per-window progress callback. transcribe.cpp has none, so one phase brackets the call.

## Vocabulary biasing is removed

`Model::supports(Feature::Vocabulary)`, `Feature::ContextPrompt` and `Feature::InitialPrompt` are all false for the pinned Cohere Nano model, so `RunOptions::vocabulary` and `prompt` would be ignored with a warning. `AsrEngine` does not override `set_vocabulary`, `build_vocabulary_prompt` and its byte budget are deleted, and `vocabulary.toml` and `--vocab` still parse and validate. A session with terms to apply prints one note that they were not applied and writes no `vocabulary` into `transcript.json`, so the record stays "what was used". This is a real loss for names and jargon that Whisper's prompt fixed ("Brog"). Recovering it needs a model that supports it or a post-pass over the text.

## CPU fallback

With the GPU hidden from the process (`sandbox-exec` denying `iokit-open`), `Backend::Auto` falls back to the CPU silently (RTFx 31.2 against 116 on Metal, 4x slower), and `Backend::Metal` fails at load with a clean `Error::Backend` rather than segfaulting as whisper.cpp did. The NULL-buffer probe and the `objc2-metal` dependency behind it are gone, and the policy is unchanged: macOS requests `Backend::Metal` and turns that failure into the existing "no usable Metal device ... set MEETHOOK_CPU=1" message; `MEETHOOK_CPU` (any non-empty value) requests `Backend::Cpu`. Off macOS the build is CPU-only and the variable has no effect.

## Costs

- transcribe.cpp compiles from C++ with CMake, as `whisper-rs-sys` did, but does not use bindgen, so Linux no longer needs libclang (macOS still does, for `mlx-sys`).
- Output style differs from Whisper's (verbatim by default, keeping backchannel such as "yeah, yeah"). Text-golden fixtures would need regenerating, and none existed.
- The licenses for transcribe.cpp, ggml, miniz and Silero VAD (compiled into `transcribe-cpp-sys`) replace whisper.cpp's in `THIRD_PARTY_LICENSES.md`.
