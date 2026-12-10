---
id: decision-016
title: Diarization runtime (Nemotron-3-Diarization GGUF through transcribe-cpp)
date: '2026-12-10 00:00'
status: accepted
supersedes: decision-014 (the runtime and the turn decoding only)
---
Diarization runs the Nemotron-3-Diarization GGUF (`handy-computer/Nemotron-3-Diarization-gguf`, F16, revision `dfb4385f`, sha256 starting `8d697d9e`, 200,706,784 bytes) on `transcribe-cpp` (MH-54), in the same crate and on the same backend as speech recognition. The ONNX graph, the Rust mel front end, the speaker-cache port and the streaming loop (`nemotron_graph`, `nemotron_mel`, `nemotron_cache`, `nemotron_stream`) are deleted, with their parity fixtures and examples.

## What stays from decision-014

- Slot semantics: eight slots, one speaker per slot. Two slots active at once are provably two people (`heard_at_once_with`).
- One cluster per slot, with a WeSpeaker ResNet34 embedding per turn on `ort`. `transcribe-cpp` returns speaker segments, not voice fingerprints.
- No clustering step.
- The gap merge (`MERGE_GAP_S` = 1.0 s, the gap counts as speech) and minimum turn length (`MIN_TURN_S` = 0.5 s), now applied to the segments the library returns. Speaker ids from the library are 1-based. `SlotTurn::slot` is 0-based.

## Why

M1 Pro, release build, Metal. The 10 minute AMI EN2002a clip named in the ticket is not on this machine, Measurements below use sessions in `~/meethook/sessions`: `20261120-125850` (first 600 s of `speaker.wav`, "A10"), `20261118-195036` (first 600 s, "B10", and the whole 7729 s, "B129"). Old numbers are the ONNX `NemotronDiarizer` at commit 9a43168, run before it was deleted. The old runs shared the CPU with other work, so their times are only indicative. The ticket's own table (12.1 s for 10 minutes) is the cleaner old figure.

| Track | New: Nemotron step | New: whole diarization (with WeSpeaker) | New peak memory | Old peak memory |
|---|---|---|---|---|
| A10 | 1.45 s | 1.98 s | 872 MB | 1.17 GB |
| B10 | 1.45 s | 2.28 s | 979 MB | 1.30 GB |
| B129 | 18.6 s | 26.6 s | 1.01 GB | 1.27 GB |
| A10, `MEETHOOK_CPU=1` | 8.0 s | 8.6 s | 1.27 GB | |

Peak memory is the process peak footprint with the track already read into memory, so most of it is the audio, not the model. It does not grow with duration: B10 and B129 differ by 30 MB for a 13 times longer track.

## One `run` against a stream

`DiarizeSession::run` over the whole 129 minute track peaked at 3.78 GB (B129). A 10 minute track peaked at about 1.05 GB. That is memory that grows with the recording at about 23 MB per minute. So the engine passes the track to a diarize stream 30 s at a time and takes the result from `flush`, which the library documents as equal to a `run` over the same audio. Same clusters and same speech seconds, 1.01 GB peak on B129, and the Nemotron step is not slower (18.6 s against 20.1 s).

## Speech seconds against the ONNX output

Per cluster (ranked by talk time, which both engines assign), seconds of speech old / new:

| Track | 1st | 2nd | 3rd | Total | Clusters | Turns |
|---|---|---|---|---|---|---|
| A10 | 166 / 165 | 91 / 85 | 36 / 35 | 293 / 285 (-2.7%) | 3 / 3 | 40 / 39 |
| B10 | 163 / 162 | 128 / 127 | 87 / 86 | 378 / 375 (-0.8%) | 3 / 3 | 108 / 105 |
| B129 | 2351 / 2335 | 919 / 909 | 466 / 458 | 3736 / 3702 (-0.9%) | 3 / 3 | 1088 / 1079 |

The largest per-speaker difference is the second speaker on A10 at -6.6%; every other one is under 2%, so none is over the 10% bar. Ranks matched, and so did the first-spoke times to 0.1 s, so the slots are the same people.

## The 0.25 stay hysteresis is gone

The library returns thresholded segments (probability above 0.5), not probabilities, so the old "stay until below 0.25" rule cannot be reproduced. Its cost is the difference above, since the merge and minimum length are unchanged: 0.8% to 2.7% of total speech, under the roughly 4% the ticket guessed. It is a small loss, and the part of it that is hysteresis rather than library thresholds or segment edges was not isolated.

## Precision

F16, the precision of the ONNX graph it replaces, so numbers recorded before the switch remain comparable. Q8_0 (109 MB) is available at the same revision. It was not compared on speech seconds here, so it is untested rather than rejected.

## Consequences

- `MEETHOOK_CPU` now also moves diarization. The CPU run takes about 5.5 times as long (8.0 s against 1.45 s for 10 minutes) and finds the same three clusters (165 / 86 / 35 s).
- ONNX Runtime stays for the WeSpeaker embedder and the voice isolator's fallback path. The Nemotron graph's `com.microsoft` contrib ops and the CoreML handling for that graph are gone, and with it the "CoreML declined this graph" note for diarization.
- The first-run download is 201 MB, as before.
- The `transcribe-cpp` dependency set is unchanged, so `THIRD_PARTY_LICENSES.md` regenerates to the same text (checked with `python3 scripts/gen_licenses.py`).
- Weights license is still OpenMDW-1.1.
