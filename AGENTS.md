# AGENTS.md

This file provides guidance to AI coding agents (including Claude Code, via `CLAUDE.md`)
when working with code in this repository.

## What this is

`meethook` is a local-first macOS/Linux meeting recorder and transcriber: it records both
sides of a call to independent 16 kHz mono 16-bit FLAC tracks (`mic.flac`, `speaker.flac`;
sessions recorded before that hold float WAVs; the old promise of a lossless native-rate
capture is dropped on purpose, since every stage downstream works at 16 kHz and 16 bits), diarizes and transcribes them, matches speakers
against an enrolled-voice database, and renders a `transcript.md`. The design record for
*why* lives in the numbered files in `backlog/decisions/` - read the relevant one, including
its `## Consequences` section, before making an architectural change in that area (ASR,
diarization, speaker matching, reference lifecycle, echo cancellation, calendar fit,
transcript rendering, mixdown, interactive enroll UI, tentative identification). A changed
mind amends the decision that owns the territory rather than spawning a new number, so the
highest number is not the last word on anything.

## Commands

Enter the dev environment first — it provides the pinned Rust toolchain, `cargo-nextest`,
`lefthook`, and (off macOS) the C/C++ toolchain the native deps need:

```sh
nix develop        # `.envrc` also does this automatically via direnv
```

```sh
cargo build --workspace
cargo nextest run --all-features --workspace     # full suite (matches the pre-push gate)
cargo nextest run -p meethook-transcribe          # one crate
cargo nextest run -p meethook-session -- speakers # one test by substring
cargo clippy --all-targets --all-features --workspace -- -D warnings
rustfmt --edition 2024 <files>                    # pre-commit uses bare rustfmt, not `cargo fmt`
cargo fmt --all --check                           # what pre-push actually runs
cargo doc --no-deps --document-private-items --all-features --workspace   # RUSTDOCFLAGS=-D warnings at push time
cargo run -p meethook -- transcribe --help
```

`crates/meethook-record` is **excluded** from the root workspace (see the comment in
`Cargo.toml`) because it's pure Apple-framework bindings that don't compile off macOS. On
Darwin it roots its own workspace and its own gates run from inside its directory:

```sh
cd crates/meethook-record && cargo fmt --all --check && cargo clippy --all-targets --workspace -- -D warnings && cargo nextest run --workspace && RUSTDOCFLAGS=-D\ warnings cargo doc --no-deps --document-private-items --workspace
```

`lefthook.yml` encodes the exact gates and their order (fmt → clippy → test → doc → audit,
plus the record-crate variants, each skipped with a printed notice off Darwin). Read it
before assuming what "the gates" check. `lefthook install` runs automatically on `nix
develop` entry. `cargo audit` needs real network/fs access and is expected to fail in a
sandboxed agent run — use `LEFTHOOK_EXCLUDE=audit lefthook run pre-push` there.

The third thing a Mac developer sees here, next to the record-crate notice, is the *live*
record proof: `crates/meethook/tests/live_record_hand_stop.rs` drives the built binary through a
real pty and ends a real session with `s`. It is `#[ignore]`d by default because it can only run
where a terminal app holds both TCC grants (Microphone, Screen & System Audio Recording) and some
other process is genuinely capturing through the default input device - the recorder triggers on
*which processes are capturing*, never on loudness, so nothing shorter will do. On macOS:

```sh
cargo build --manifest-path crates/meethook-record/Cargo.toml --example mic-hold   # the stand-in capturing process
cargo nextest run -p meethook --run-ignored only -E 'binary(live_record_hand_stop)' --nocapture
```

`MEETHOOK_LIVE_PROOF=1 git push` turns that pair into a blocking pre-push gate instead of a
printed notice; see the two `live-proof*` commands in `lefthook.yml` for why it cannot simply join
the automatic suite (CI's macOS runner has no such grant, and editing its system TCC database is
not on the table).

Useful runtime env vars: `MEETHOOK_ROOT` (data dir, default `~/meethook`; `--root` overrides
it), `MEETHOOK_TEMPLATE` (transcript template override), `MEETHOOK_CPU` set to any non-empty
value (`0` included; run speech recognition and diarization on the CPU instead of Metal, leaving the
ONNX Runtime graphs (speaker embedding, voice isolation) on whatever CoreML decides -- see `meethook-transcribe::gpu`, which requests Metal by default and fails with an
explanation, rather than silently falling back, when no device is reachable).

See `LINUX.md` for what does and doesn't work off macOS (no `record`, no calendar
correction, no accelerators, clip playback falls back through `paplay`/`aplay`/`ffplay`/`mpv`).

### Releasing

`scripts/release.sh <patch|minor|major|VERSION> [cargo-release flags...]` cuts a release.
Preview it first (no `--execute`, the `cargo-release` default), then run it for real:

```sh
scripts/release.sh minor            # dry run: shows what would change
scripts/release.sh minor --execute  # commits the version bumps, tags, and pushes
```

It runs `cargo-release` twice: once against `crates/meethook-record` (which roots its own
workspace and so is invisible to the root's release), then against the root, both to the
same level/version. Only the root's run tags and pushes (`v{{version}}`, matching
`cd.yml`'s release trigger) — `meethook-record`'s `[package.metadata.release]` disables its
own tag/push so its version-bump commit rides along in the root's push rather than racing
it. Run them in the other order, or independently, and you either push meethook-record's
bump under no tag or tag a commit that doesn't include it.

The pushed tag is what triggers `cd.yml`: it builds and publishes release binaries for both
platforms. `publish = false` is set workspace-wide, so nothing here ever reaches crates.io —
this is tagging and packaging a binary release, not a library release.

## Architecture

Five crates, one binary. **`record`, `transcribe`, and `enroll` run as entirely separate
processes with no IPC and no shared state — they only ever communicate through the on-disk
session directory.** That contract is the thing to understand before touching any of them.

- **`meethook-session`** — the on-disk contract itself: session directory layout, ids,
  atomic writes, and every JSON schema (`session.json`, `speaker_clusters.json`,
  `speaker_names.json`, `speakers.json`, `transcript.json`/`.md`, `cleaning.json`) and the user-authored
  `vocabulary.toml` (`[global]` plus `[profile.<name>]` term lists, user data under
  `MEETHOOK_ROOT`; `transcribe --vocab <name>` picks one profile per run, and the applied profile
  and prompt are recorded in `transcript.json`). Its
  module doc lays out the full directory tree. Every other crate depends on this one and on
  nothing else in the workspace for shared state — a layout change is a change to this one
  crate.
- **`meethook-record`** (macOS only, own workspace) — dual-track capture via ScreenCaptureKit
  (speaker/system audio) and a separate `AVAudioEngine` input tap (mic), plus calendar
  lookup via EventKit for meeting-fit guessing. Deliberately two independent streams rather
  than one unified capture, both to dodge a known macOS 15 corruption bug and because echo
  cancellation later needs the speaker track as an independent reference signal.
- **`meethook-transcribe`** — the batch pipeline: AEC pre-pass, VAD (FireRedVAD, via ONNX), diarization
  (Nemotron-3-Diarization GGUF through `transcribe-cpp`, fed to a diarize stream in one pass over the track; WeSpeaker fingerprints stay on ONNX), speaker embedding/matching, ASR (Cohere Transcribe 2.0 Nano through `transcribe-cpp`, i.e. transcribe.cpp on ggml; `whisper-rs` is gone and must not come back, because two ggml copies in one binary crash), turn merging, and
  the `mixdown` module (public, unlike its siblings) that produces `meeting.opus`. The mic
  track is never diarized — there's exactly one local speaker, always labelled `You`; the
  speaker track is diarized and each turn attributed to a distinct voice.
  A mic-isolation stage (`mic_isolation`, `Engines::isolation: Isolation`) runs the voice isolator
  over the VAD speech regions of the AEC-cleaned mic track just before ASR. It is on by default for
  `transcribe`; `--no-isolate` turns it off for a run. `mic.cleaned.flac` stays pre-isolation;
  the speaker track is never isolated. Pipeline position: AEC pre-pass, then VAD finds the speech
  regions of the *cleaned* mic track, then the isolator runs over those regions only, then the
  mixdown is written from the isolated speech with silence between regions (ASR hears the
  isolated speech spliced into the cleaned track instead), then ASR runs. It is mic only because the
  speaker track is the AEC reference, the diarizer's input and far-end audio the isolator (which
  keeps one dominant voice) is not meant to clean: isolating it would delete exactly the other
  voices diarization must tell apart. `tests/mic_isolation_e2e.rs` proves the model ran
  (noise floor in speech regions at least 6 dB lower, `--no-isolate` identical to
  `mic.cleaned.flac`, outcome recorded, two runs identical); it is `#[ignore]` because it loads the
  real model: `cargo test --release -p meethook-transcribe --test mic_isolation_e2e -- --ignored`.
  `examples/isolate-voice.rs --stage` times the whole stage (`--track` on a real recorder track).
  `VoiceIsolator` owns the STFT, the 8 s windows (the last one ends at the end of the audio,
  never zero-padded, as the official package does it) and the crossfades, and hands each window's
  spectrum to an engine: on macOS the same network on the GPU through `mlx-rs`
  (`mlx_isolator`, a port of starkdmi/VoiceIsolatorMLX; the `mlx` cargo feature, on by default,
  about 11x faster through the whole stage), elsewhere the ONNX graph on the CPU.
  `VoiceIsolator::required_model()` says which weights the build needs (152 MiB MLX fp16, or
  260 MB ONNX). A window that fails on the GPU is retried, and a span that still fails is left
  un-isolated and counted in `IsolationReport`, never failing the session. **How it was ported, how
  to update it, and how it builds in nix and CI: `MLX.md`** (kernel sources are generated by
  `scripts/sync_mlx_kernels.py`). The compiled shaders (`mlx.metallib`, which MLX can only read from a file) are embedded zstd-compressed in the binary and unpacked on first use (`build.rs`, `mlx_metallib`), so the macOS release is one file. **Third-party notices** are built into the binary (`meethook licenses`, `THIRD_PARTY_LICENSES.md`), generated by `scripts/gen_licenses.py` and checked in CI; adding a dependency means regenerating (see `licenses/README.md`). MLX needs Xcode's Metal Toolchain at build time: the flake's dev
  shell has an `xcrun` shim for it (`nix/xcrun-metal-shim.sh`), CI installs the toolchain
  (`.github/scripts/ensure-metal-toolchain.sh`), and the flake's macOS package uses the shim in an
  unsandboxed build (`__noChroot`); `meethook-cpu` is the pure ONNX-engine package. CoreML through ONNX Runtime does not
  work for this graph in any configuration; the `voice_isolator` module docs have the
  measurements. The model is fetched inside the lazy
  engine factory, so only when isolation is on and there is work; if it cannot be fetched or loaded the
  session uses the plain mic track, prints `mic isolation skipped: ...`, and records it.
  `cleaning.json` (schema v2) records the outcome in `isolation` (`Ran`, `DisabledByFlag`,
  `Skipped`); v1 files read as `None`. Re-running `transcribe` without `--force` on a session
  recorded under the other setting skips it with a message naming both settings, rather than mixing
  them; `--force` redoes it. `enroll` never touches audio or `cleaning.json`, so a rewrite it makes is
  what `transcribe --force` with the recorded setting would produce.
- **`meethook-enroll`** — the one interactive path in the tool, but built so almost none of
  it actually is: which sessions/voices to ask about, what an answer writes, and what a
  correction costs are all decided here against two one-method seams (`Interviewer` for
  naming, `MeetingSource` for calendar correction) with no terminal or audio device on this
  side. The live terminal implementation lives in the CLI crate; enroll's own tests answer
  from a script. Also owns the `speakers`/`forget` read/report and removal logic, and
  `resolve()`, which decides what a typed name means (exact/case-sensitive match, shortlist,
  or new person — never an automatic pick between two candidates).
- **`meethook-models`** — lazy, hash-verified download of model weights into
  `<root>/models/`. Knows nothing about ASR engines, ONNX, sessions, or transcripts; just turns a
  `ModelSpec` into a verified local path, with progress reported through a callback rather
  than printed directly (batch commands must never prompt).
- **`meethook`** (bin crate) — the CLI (`clap`) and everything that can't be tested without a
  terminal: printing, prompting, playing audio clips, and the full-screen `enroll` TUI
  (`ratatui`, under `src/screen/`) plus the `record` TUI (`src/record_screen/`), which is the
  screen presenter behind the same typed-note seam `record`'s line output prints through.
  `src/menubar/` (macOS) is the third presenter on it: `model` decides what the menu says with no
  AppKit, `run` is the recorder on a worker thread, `transcribe` is one `meethook transcribe
  --json-progress` child (a process, not a thread, so a ggml crash in C code cannot end a
  recording; the child ends when the app's stdin pipe closes, however the app died), `shell` is
  AppKit on the main thread.
  `meethook` with no arguments on macOS runs `menubar`; that is what `Meethook.app` (the flake's
  `meethook-app` output) launches.
  Subcommand bodies in `commands.rs` are thin dispatch onto the library crates above.

### Invariants worth knowing before changing code

- A rewritten transcript is always exactly what `transcribe --force` would now produce —
  `enroll` and `transcribe` must never become two sources of truth about a transcript.
  `enroll` brings any stale transcript up to date on the way past, even for sessions where
  nothing was asked.
- "Unresolved" is decided against `speakers.json` as it stands *right now*, never against
  transcript text — deduplication of who's who across sessions is enrollment itself.
- Every enroll answer/removal is preceded by a preview path (`Voice::preview`,
  `Consequence`, `Forget`'s cost report) that runs the same logic as the real write over a
  copy, so a preview and a write can't drift apart. Prefer extending that shared path over
  adding a second computation for `--dry-run`/`--list`/report output.
- An orphaned session (raw tracks with no `session.json`) is a normal, expected classification
  throughout the codebase, never an error.
- Numeric CLI options that come from measured/settled constants (mixdown pan, LUFS target,
  boost cap, bitrate) are range-refused at the parser edge rather than clamped — clamping a
  user-typed value silently changes what they asked for.

### Code style already in force here

This codebase writes unusually long, load-bearing comments — module docs and inline comments
routinely explain *why* a decision was made (a measurement, a rejected alternative, a bug
worked around), not just what the code does. Match that when the reasoning is genuinely
non-obvious; don't add narration for things the code already states plainly. Read a module's
top-of-file doc comment before editing it — the constraints it exists under are usually
recorded there rather than rediscoverable from the code alone.
