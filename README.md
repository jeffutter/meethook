# meethook

A local-first meeting recorder and transcriber. `meethook` records both sides of a call to
independent audio tracks, transcribes and diarizes them, matches speakers against voices you've
enrolled, and renders a `transcript.md` — all on your own machine, with no audio or transcript
ever leaving it.

- **Record** (macOS only) — watches the default microphone and records each call as a session,
  capturing your mic and the system/speaker audio as two independent tracks.
- **Transcribe** (macOS and Linux) — runs voice-activity detection, diarization, speaker
  matching, and speech recognition (Cohere Transcribe Nano) over a recorded session, then renders `transcript.md` and a
  compressed `meeting.opus` mixdown.
- **Enroll** — names the voices transcription couldn't identify, either interactively (a
  full-screen terminal UI) or by scripted answer, and keeps every existing transcript in sync
  as you do.

Recording depends on Apple's ScreenCaptureKit and EventKit frameworks and is macOS-only.
Transcription runs on both macOS and Linux — see [LINUX.md](./LINUX.md) for exactly what does
and doesn't come along off macOS.

## Installing

### With Nix (recommended)

The flake resolves `meethook`'s runtime dependency (onnxruntime) from the Nix store, so the binary it produces doesn't
depend on anything already being installed on the target machine:

```sh
nix profile install github:jeffutter/meethook
# or, to try it without installing:
nix run github:jeffutter/meethook -- --help
```

On Apple Silicon the flake also provides the menu bar recorder as an app, `Meethook.app` (no Dock icon):

```sh
nix build github:jeffutter/meethook#meethook-app   # result/Applications/Meethook.app
```

`meethook-app` installs the release build of the app, which CD signs with the project's self-signed
certificate. macOS ties the microphone, screen recording and calendar grants to the app's
designated requirement, which for that signature is the bundle id plus the certificate: the same for
every release, so the grants survive updates. The app is not notarized; the Nix install does not add
the quarantine flag, so Gatekeeper does not block it (not tested on a clean Mac). A zip downloaded
in a browser would be blocked.

With home-manager, add `inputs.meethook.packages.${pkgs.system}.meethook-app` to `home.packages`; it lands in
`~/Applications/Home Manager Apps` the way other Nix-installed apps do. The prompts then name Meethook.

**Pin the flake input to the `-nix` tag, e.g. `github:jeffutter/meethook/v1.2.3-nix`.** The flake
fetches the signed zip by hash, and that hash does not exist until the `v1.2.3` tag has been built,
so that tag's own flake cannot contain it. CD adds one commit on top of it that records the hash and
tags it `v1.2.3-nix`; the source is otherwise identical. `main` keeps an empty hash, so
`meethook-app` does not build there. Change the tag in your flake input to move to a new release.

`meethook-app-unsigned` builds the app locally with an ad-hoc signature. macOS identifies that by
the hash of the build, so the permissions must be granted again after every update. It builds
unsandboxed, because of the Metal Toolchain.

### Release binaries

Prebuilt binaries for macOS (arm64) and Linux (x86_64) are attached to each
[GitHub release](https://github.com/jeffutter/meethook/releases).

- **macOS (arm64)** is a single file: ONNX Runtime is linked statically, the GPU shaders for the
  voice isolator are embedded (and unpacked into the models directory on first use), and the only
  other libraries it loads are the ones macOS ships. There is nothing to install beside it.
- **Linux (x86_64)** is built with a plain `cargo build --release` and is **not** self-contained:
  the machine running it needs `libonnxruntime` on the loader path already, or the binary will
  fail to start with a dynamic-linker error. Prefer the Nix install above unless you already have
  libonnxruntime from somewhere else (Nix, or your distro's package manager).

```sh
tar xzf meethook-vX.Y.Z-<os>-<arch>.tar.gz
./meethook --help
```

### From source

```sh
git clone https://github.com/jeffutter/meethook.git
cd meethook
nix develop            # pulls in the pinned Rust toolchain and every native dependency
cargo build --release --workspace
./target/release/meethook --help
```

Building without Nix is possible but means installing the native toolchain (cmake, a C/C++
compiler, libonnxruntime) yourself — see
[LINUX.md](./LINUX.md#without-nix) for the full list and why each one is needed.

Model weights (speech recognition, diarization, speaker embedding) are downloaded on first use into
`<data dir>/models/` rather than bundled. Diarization uses Nemotron-3-Diarization, a one-time
201 MB download on the first `transcribe` — see [Data directory](#data-directory) below.

## Usage

A typical session looks like:

```sh
meethook record                    # macOS: leave running, join your calls as usual
# ... later, once you've recorded some meetings ...
meethook transcribe                # transcribe every session that doesn't have one yet
meethook enroll                    # name any voices it couldn't identify
```

`transcribe` and `enroll` both work over every discovered session by default, or over specific
sessions if you pass session ids (the directory name each one is recorded under, e.g.
`20260809-052600`).

### `meethook record`

*macOS only.* Watches the default microphone and records each call as a session — your mic and
the system/speaker audio as two independent tracks. Two ways out, because "end this call" and
"stop the recorder" are different questions: in the full-screen UI `s` ends the session that is
recording, finalizes it, and goes back to watching for the next call, while Ctrl-C or Ctrl-D
stops and exits. Run with `--plain`, which prints one line per event and reads no keys, Ctrl-C is
the only stop.

It starts a session whenever *another* app opens the microphone, so an app that does that
without it being a meeting — a dictation tool, say — can be named as one that never counts,
in `<data dir>/exclusions.json`:

```json
{
  "schema_version": 1,
  "bundle_ids": ["com.example.voiceink"],
  "executables": ["/Applications/VoiceInk.app/Contents/MacOS/VoiceInk"]
}
```

Entries match exactly — no wildcards or prefixes, so a near-miss spelling excludes nothing.
A bundle id names a bundled app; an executable entry is the real binary inside
`.app/Contents/MacOS/` (not the bundle directory), which is what plain binaries that report
no bundle id are matched by. Find an app's bundle id with `mdls -name kMDItemCFBundleIdentifier
/path/to/App.app`. The file is read once when `meethook record` starts, so restart `record`
after editing it; with no file, or empty lists, nothing is excluded.

You don't have to look any of that up yourself. Every session records the apps that held the
microphone while it ran, under `mic_apps` in its `session.json`, spelled in exactly the two keys
above:

```json
"mic_apps": {
  "bundle_ids": ["com.example.voiceink"],
  "executables": ["/opt/homebrew/bin/some-dictation-tool"]
}
```

When a session turns out not to be a meeting, copy those two lists into `exclusions.json` and
restart `record` — the words are the same because both files are written from one type, so the
remedy is paste rather than transcription. Only the apps the trigger *counted* appear there: your
own recorder, Apple's capture helper, and anything already excluded are facts about the run rather
than about the call. A session that observed nothing omits the key entirely.

#### Troubleshooting: the recording will not stop

The orange microphone dot in the menu bar is a weak instrument. It lights when any input device
is initialized — a virtual device included, audible sound not required — and it has been seen to
stay lit some twenty seconds after the app that held the mic let go, Apple's own Voice Memos
among them. Clicking Control Center names the app macOS blames, which makes the dot a good first
look and a poor measurement. To find out whether meethook is recording, ask the lock:

```sh
ROOT="${MEETHOOK_ROOT:-$HOME/meethook}"
lsof "$ROOT/record.lock"
```

That prints COMMAND and PID for whoever has the file open, and `record` keeps it open for exactly
as long as it holds the lock; with nobody recording it prints nothing at all. The `ROOT=` line is
not decoration: without it an unset `MEETHOOK_ROOT` leaves the path as a literal `/sessions/*`,
and an empty data directory then looks like a healthy one. On a machine where `meethook record`
has never run there is no `record.lock` yet, and `lsof` reports that rather than staying quiet.
This beats `ps | grep meethook`, which answers "has meethook ever run here?" instead — tried
here, it matched the shell doing the matching and a ten-day-old leftover `enroll`. With a pid in
hand, say what it is:

```sh
ps -p <pid> -o pid,ppid,lstart,etime,args
```

A PPID of 1 means no terminal owns that process any more. Then check that it is still capturing
rather than merely alive:

```sh
ls -l "$ROOT"/sessions/<id>/mic.flac
sleep 5
ls -l "$ROOT"/sessions/<id>/mic.flac
```

A size that grew is the proof (the recorder pushes what it has to disk about once a second).
`du -sh "$ROOT"/sessions/*` sizes the damage instead — a raw track is 16 kHz 16-bit FLAC and runs
to tens of megabytes an hour (a 79 minute mic track measured 55 MB), where the float WAVs
earlier versions wrote ran close to 690 MB an hour each — and says nothing about
liveness. `lsof "$ROOT"/sessions/<id>/mic.flac` asks the same question in one shot: it names the
writer, and prints nothing once no process holds the file. Read sizes with `ls -l` or `wc -c <`;
inside the dev shell GNU coreutils `stat` shadows BSD `stat`, where `-f` means "file system".

With the full-screen UI on that terminal, `s` ends just that session: the audio is finalized and
the recorder stays up, watching for the next call. If the call is still up, `r` resumes: it
records the rest of the call as a new session (the hint shows `[r] resume recording` only then). To stop the whole run instead, use Ctrl-C in its
terminal, or `kill -INT <pid>` from another shell. A plain `kill` (SIGTERM) and a closed terminal
(SIGHUP) reach the same quit path and finalize the session too. What does not finalize is
`kill -9`, an abort, or a crash. Deleting `record.lock` accomplishes nothing: the lock is held by
the operating system, not by the file.

In the same UI, `c` removes the meeting the session is attached to, whether the calendar guessed it
or you picked it, and works even when the selector lists nothing or the calendar cannot be read. It
is the live form of `meethook meeting <session> --clear`: the session is marked as cleared by hand
and no later pass attaches a meeting. The frame then shows the meeting as `none (cleared by hand)`
and drops the roster pane; Enter afterwards picks an event again, which undoes the removal.

What you get back depends on how it ended. An interrupted run writes `session.json` and
transcribes normally. A panicked or unwound run leaves an orphan whose tracks were finalized on the
way out anyway, complete to the last sample. A `kill -9` leaves an orphan whose FLAC tracks decode
up to the last frame that reached disk, about a second short of what was recorded: every frame is
self-contained, and the header written when the track was opened declares no length (FLAC's
"unknown"), which is also what it says about audio that is there. `afinfo` and ffmpeg both read such
a file up to its last whole frame. A clean stop replaces that header with the real length and
checksum. Either orphan is skipped, never repaired. The line below is for a float-WAV orphan from
before FLAC (a FLAC one says "holds 4.3 s with no length declared" in the same place):

```text
20260818-143027  skipped: no session.json: no transcript is possible; the speaker track holds 4.3 s past the end its header declares
```

`transcribe` prints that and exits 0; `enroll` passes the session over in the same words; `meethook
sessions` lists every such directory at once, without running either. For an orphan from before
raw tracks became FLAC (`mic.wav` and `speaker.wav`, float WAVs at the capture rate), the header
declares what the last five-second checkpoint reached and what lies past it plays depending on the
reader: ffmpeg reads past a zero declaration by default and prints `Ignoring maximum wav data size`,
`-ignore_length` is needed only for a header that declares a short nonzero length, and a header
declaring `0xFFFFFFFF` says "unknown length" - which CoreAudio honours by playing to the end.
Nothing here repairs a header to make any of that moot.

To keep it from happening again, name whatever keeps the trigger true:

```sh
MEETHOOK_ACTIVITY_DEBUG=1 meethook record --plain 2>activity.log
```

Run this after stopping the runaway, not instead of it: `record` takes the lock before it checks
permissions or prints anything, so while a runaway holds it this command refuses and not one
`[activity]` line appears. It is `record`, so it needs the same permissions and starts capturing
the moment something opens the mic. Its `[activity]` lines go to stderr — one summary per
recomputation, then one per holder with its pid, bundle id, `exe=`, `devices=[...]` and
`on-default=`. Browsers capture through helpers (`com.google.Chrome.helper`), any WebKit
embedder reports `com.apple.WebKit.GPU`, and a plain binary reports `(no bundle id)` and is
matched by its `exe=` path. `com.apple.CoreSpeech` beside `devices=[]` holds no device at all and
is a bystander; `on-default=no` is not an acquittal, because aggregate and virtual devices are
objects of their own that can contain the built-in microphone. When a session finalizes, one more
line names every app it watched holding the microphone over its whole lifetime —
`[activity] session apps: com.example.voiceink, /opt/homebrew/bin/some-dictation-tool` — which is
the same list `session.json` records, so you get it even for a session already finished. Names
worth excluding go in `exclusions.json` above, followed by a `record` restart. Two ways to see the
same list without capturing anything: the probe in the source tree, which opens no device and needs
no permission but does need the checkout,

```sh
cd crates/meethook-record && MEETHOOK_ACTIVITY_DEBUG=1 cargo run --example mic-activity -- 60
```

and `lsaudio`, a third-party tool that lists the processes holding audio devices and can kill
them by pid.

Why it happens comes down to what the trigger counts: a session stays open while *another*
process has registered input IO, not while anyone is audible. An always-on dictation tool, an
assistant daemon, or a virtual-device companion app can therefore hold a session open
indefinitely, and nothing in the recording itself will end it. Ending one is something you do:
`s` in the full-screen UI closes that session and leaves the watcher watching, and a signal to the
run finalizes and quits.

### `meethook menubar`

*macOS only.* The same recorder as `meethook record`, shown as a menu bar item instead of in a
terminal. It starts listening when it launches, and the menu shows whether it is off, listening,
recording (with a clock) or finalizing:

- **Stop Listening** finalizes any recording under way and stops watching the microphone; **Start
  Listening** starts again.
- **Stop This Recording** ends the current session and goes back to listening, like `s` in the
  full-screen UI. While it is recording it is the only per-recording item; after you use it
  and the call is still up, it is replaced by **Resume Recording**, which records the rest of
  the call as a new session, like `r` in the full-screen UI. Neither shows otherwise, and
  Resume Recording does nothing if the call has ended by then. Stop This Recording never
  restarts by itself.
- **Launch at Login** registers `Meethook.app` as a login item (`SMAppService`). The checkmark is
  read from the system each time, so turning it off in System Settings > General > Login Items
  clears it here. If macOS asks for approval the item says so and opens that pane. It is disabled
  when `meethook menubar` runs outside an installed `.app`. Registration is by bundle, so a new build
  installed at the same path stays registered; moving the app to another path means toggling it again.
- **Quit** finalizes a recording first. So do logging out, and Ctrl-C in the terminal it was
  started from.

The menu also shows how many sessions wait for a transcript. **Transcribe Now** starts `meethook
transcribe` for all of them and shows the session, phase and percent as it goes; **Cancel
Transcription** stops it. A failed or crashed run is shown with **Retry Transcription**, and if the
transcriber says nothing for 30 seconds the menu says how long it has been quiet. If another
`meethook` command is writing to the data directory the menu says so and waits. Transcription runs
as a separate process, because the native speech-recognition code can crash in C code that nothing in the app could catch,
and that must never end a recording. Quitting the app, or killing it, ends the transcriber too;
the files it writes are written atomically, so stopping it loses nothing but the time.

Only one recorder can use a data directory at a time. If another one has it, the menu says so, and
Start Listening works again once that one has quit. Run from a terminal, permissions are the
terminal's, as with `record`; launched as `Meethook.app` (which runs `meethook` with no arguments),
they belong to Meethook.

### `meethook transcribe [SESSION_ID...]`

Transcribes recorded sessions: an AEC pre-pass, voice-activity detection, diarization, speaker
matching against your enrolled voices, speech recognition, and turn merging, then writes
`transcript.md`/`transcript.json` and a `meeting.opus` mixdown. With no session ids, every
discovered session that doesn't already have a transcript is considered.

| Flag | Default | Meaning |
| --- | --- | --- |
| `--force` | off | Re-transcribe sessions that already have a transcript |
| `--bitrate <BPS>` | 32000 | Bitrate of the `meeting.opus` mixdown, in bits per second |
| `--pan <WIDTH>` | 0.3 | How far each track is panned from centre: `0.0` is mono, `1.0` is hard left/right |
| `--target-lufs <LUFS>` | -16 | Loudness each track is normalized to before mixing, in LUFS |
| `--max-boost-db <DB>` | 18 | Most a quiet track may be turned up on its way to the target, in dB |
| `--no-isolate` | off (isolation is on) | Skip mic isolation for this run; see below |
| `--json-progress` | off | Print progress as JSON lines on stdout for a parent program (events: `session_started`, `phase` at most every 5 s, `session_finished`, `session_failed`, `session_skipped`, `download`, `run_finished`, `run_failed`). The process exits when stdin reaches end of file, so the parent must hold stdin open as a pipe; `/dev/null` ends the run at once |
| `--vocab <NAME>` | none | Apply the `[profile.<NAME>]` word list from `vocabulary.toml` on top of `[global]`; overrides `match_title` matching; see below |

**Mic isolation.** By default, before the recognizer hears your microphone, a voice-isolator model
removes background noise from the speech regions of the (echo-cancelled) mic track. Only the mic
track is affected: `mic.cleaned.flac` and the speaker track are never changed, and the speaker
track is never isolated. `meeting.opus` takes its mic side from the isolated speech, with silence
between speech regions. The weights are downloaded once on first use (only when
there is something to transcribe) into `models/`: 152 MiB on macOS, where the isolator runs on the
GPU through MLX, or 260 MB where it runs on the CPU (Linux, or a macOS binary built without the
`mlx` feature, such as `nix build .#meethook-cpu`). `--no-isolate` avoids the download. If the model cannot be
fetched or loaded, `transcribe` says so and uses the plain mic track; if the GPU refuses part of
the work, that stretch is left as it was and the progress line says how many batches failed. What
each run did is recorded in the session's `cleaning.json`.

Cost, measured on an Apple M1 Pro (32 GB) with the real speech detector through the whole stage
(`cargo run --release --example isolate-voice mic.cleaned.wav --stage --track --minutes 30`, on the
first 30 minutes of a real recording, 117 speech regions, 433 s of audio sent through the
isolator): **106 s on the GPU (17x realtime, 2.3 GB peak) against 1,191 s on the CPU (1.5x
realtime, 12.3 GB peak)**, so about 11x. Only speech regions are isolated, so the cost follows
how much you talk, not how long the meeting is; a track that is all speech from start to finish is
the worst case, at about 4x realtime on the GPU and 0.33x on the CPU. How the GPU engine was
ported and how to build it: [`MLX.md`](MLX.md). Pass `--no-isolate` if you would rather not pay
it.

**Vocabulary.** Not applied at present. The speech model (Cohere Transcribe 2.0 Nano) has no
vocabulary or prompt option, so `vocabulary.toml` and `--vocab` still parse and are validated, and
`transcribe` prints one note per session saying the file was not applied. Nothing is recorded in
`transcript.json` for a session that was not biased. The file format below is kept so the lists
work again if the speech model changes. `~/meethook/vocabulary.toml` (under `--root` /
`MEETHOOK_ROOT`, beside `speakers.json`; optional) lists words to bias recognition toward. It has
an optional `[global]` list that always applies and any number of `[profile.<name>]` lists:

```toml
[global]
terms = ["meethook", "Kubernetes"]

# D&D game: character and place names
[profile.dnd]
terms = ["Strahd", "Barovia", "Ireena", "Vallaki"]
match_title = "(?i)curse of strahd|d&d"

# Work meetings: product and internal jargon
[profile.work]
terms = ["Grafana", "Terraform", "SLO", "Quokka"]
```

`meethook transcribe --vocab dnd` applies `[global]` plus the `dnd` profile. At most one profile
applies per session and profiles are never merged.

**Choosing a profile without a flag.** A profile may declare `match_title`, an unanchored
[Rust regex](https://docs.rs/regex) (write `(?i)` for case-insensitive). Per session the order is:
`--vocab` if given, else the one profile whose `match_title` matches the title of the calendar
event the session was fitted to, else `[global]` only. The event is the one already stored in the
session's `session.json` at record time; `transcribe` never reads the calendar, so a session with
no event (every session recorded off macOS, or without calendar access) behaves exactly as with
no `match_title`. Only a confidently fitted event counts (it started with the recording, or you
confirmed it); a merely nearby one is ignored. If two profiles match the same title, that session
fails naming both profiles and the rest of the batch continues; pass `--vocab` or narrow the
patterns. The title only picks the profile: it is not printed (the profile name is) and not
written to `transcript.json`. An invalid `match_title` fails the run at load, naming the profile. A
missing file means no vocabulary. An unknown key, a non-string term or malformed TOML fails the
run with the file and line; an unknown profile name fails it listing the profiles that exist.
When a speech model does apply it, the profile and the exact prompt it was handed are written to the session's `transcript.json`
under `vocabulary`, so a re-transcribe after editing the file is explainable.

`--pan`, `--target-lufs`, and `--max-boost-db` are refused outside the range the mixdown
arithmetic admits, rather than silently clamped, so a mistyped value is reported instead of
quietly reinterpreted.

A process that cannot reach the GPU stops rather than quietly degrading: `transcribe` reports
`no usable Metal device` and exits nonzero. Set `MEETHOOK_CPU` to any non-empty value (`0`
counts, an empty value does not) to choose the CPU deliberately, which `transcribe` confirms
once at startup with a `Note:` line on stderr. The switch covers speech recognition and
diarization; speaker embedding and voice isolation run on ONNX Runtime and keep whatever CoreML decided. Off macOS
there is nothing to opt out of.

### `meethook enroll [SESSION_ID...]`

Names speakers that transcription couldn't identify. With no session ids, every session with
unresolved speakers is considered. Opens a full-screen terminal UI by default, or a plain
line-by-line prompt when run from a script or without `--plain` on a real terminal (a
non-terminal stdin/stdout falls back to plain automatically).

| Flag | Meaning |
| --- | --- |
| `--voice <VOICE>` | Ask about one voice only — either its number (`"Unknown 3"` → `3`) or its current name. Requires exactly one session id. |
| `--at <MM:SS>` | Ask about whoever was speaking at this timestamp, exactly as `transcript.md` prints it. Requires exactly one session id; conflicts with `--voice`. |
| `--name <NAME>` | Answer with this name instead of prompting. Requires `--voice` or `--at`. |
| `--all` | Ask about every unresolved voice, including ones normally too quiet to be offered. |
| `--correct` | Also ask about voices already named, to fix a wrong identification. |
| `--force-reference` | Store a reference even from a voice too short to make a reliable one (otherwise such a voice is named for that session only). |
| `--plain` | Ask line by line instead of opening the full-screen UI. |
| `--one-speaker <NAME>` | Assert the whole session's speaker track is one person and name every voice on it, without asking. Requires exactly one session id; conflicts with `--voice`/`--at`/`--name`. |
| `--list` | Print every voice this run would offer, ranked by resemblance to enrolled speakers, and write nothing. |
| `--dry-run` | Show what answering with `--name` would do, without writing it. Requires `--name`. |
| `--json` | Print `--list`/`--dry-run` output as versioned JSON instead of text. |

### `meethook speakers`

Reports who is enrolled and which stored voice recording is naming them — useful before
`forget`, since a person can hold several recordings that are otherwise indistinguishable.
Takes no options; reads every transcribed session and writes nothing.

### `meethook sessions`

Reports what every session directory under the data directory became — the standing answer to
"which of my recordings survived?", which you'd otherwise have to ask by running `transcribe` or
`enroll` over everything. Each session is listed with the state it's actually in: `transcribed`,
`valid` (recorded cleanly, not yet transcribed), or `orphaned`. An orphan says which of its two
tracks reached disk, how far short of its own declaration either one stops when the header shows
it - those seconds are on disk but undeclared, so whether a listener reaches them depends on the
reader - and why no transcript can be built
from it: `session.json`, the single clock both tracks share, was never written. An orphan is an
expected shape, not a failure, and nothing here offers to repair one.

```text
4 session(s) in /Users/you/meethook/sessions: 1 transcribed, 1 valid, 2 orphaned

20260809-052500  orphaned
    no session.json: no transcript is possible.
    That file held the single clock both tracks share, so neither can be placed on a common timeline however much of either one plays.
    The mic track declares 0.2 s more audio than the file holds, and that part is not on disk.
    The speaker track holds 0.1 s past the end its header declares; a player that trusts that number stops there, so that part does not play.
    Nothing about this needs fixing: the audio that reached disk is kept as recorded.
20260809-052600  orphaned
    …
20260809-052700  transcribed
20260809-052800  valid
```

While a `record` holds the root, the report says so once at the top and declines to say that any
unfinished directory was left behind — one in that shape may be the call happening now. Takes
no options, like `speakers`; reads only, writes nothing, and reports a missing or empty `sessions/`
rather than treating it as an error — the one thing that exits nonzero is a `sessions/` it cannot
scan at all. It works on Linux too, where `record` does not exist: that
asymmetry is exactly why this is a command rather than something printed when recording starts.
The same line at the top is also what you get when the filesystem under the root will not
answer the lock query at all, a network-mounted root being how you reach that, and printing it
rather than naming a directory interrupted is the safer error.

### `meethook forget <NAME> [--reference N] [--yes]`

Removes a stored recording of somebody, or removes them entirely. `<NAME>` is the name exactly
as `meethook speakers` prints it.

| Flag | Meaning |
| --- | --- |
| `--reference <N>` | Remove only this one recording (the number `meethook speakers` gives it), instead of every recording of that person. |
| `--yes` | Perform the removal. Without it, the consequences are printed — voices that stop being named, ones that start reading somebody else, ones that gain a name — and nothing is written. |

A removed reference can't be rebuilt: the audio it was built from isn't consulted and may be
long gone. Every affected session's transcript is brought in line in the same run.

### `meethook meeting <SESSION_ID> [--event N | --clear]`

Corrects, or clears, the calendar meeting a session was labelled with — the automatic match is
a guess over start/end time, and sometimes it's wrong. With neither flag, prints the label the
session currently carries and the candidate meetings around it, numbered, and writes nothing.

| Flag | Meaning |
| --- | --- |
| `--event <N>` | Attach the Nth meeting from that numbered list. |
| `--clear` | Record that the session wasn't recorded during any meeting. Works without calendar access, unlike `--event`. |

### Global options

| Flag / env var | Default | Meaning |
| --- | --- | --- |
| `--root <PATH>` / `MEETHOOK_ROOT` | `~/meethook` | The meethook data directory (`sessions/`, `models/`, `speakers.json`, `vocabulary.toml`) |
| `--template <PATH>` / `MEETHOOK_TEMPLATE` | built-in | Jinja template every `transcript.md` is rendered through |
| `MEETHOOK_ACTIVITY_DEBUG` | unset | Print which processes hold the microphone, and why `record` started or stayed running, to stderr. Setting it at all counts, an empty value included |
| `MEETHOOK_CPU` | unset | Run speech recognition on the CPU rather than Metal, many times slower for the same transcript. Any non-empty value counts, `0` included |
| `MEETHOOK_CALENDAR_DEBUG` | unset | Print each calendar lookup to stderr: the access status, the candidates found, and which one matched, counting attendees without naming them. Honoured by `record` and `meeting`, on macOS only. Setting it at all counts, an empty value included |

### Data directory

Everything meethook writes lives under one root (`~/meethook` by default, override with
`--root` or `MEETHOOK_ROOT`):

- `sessions/<id>/` — one directory per recorded session: raw tracks, `session.json`,
  `transcript.md`/`.json`, `meeting.opus`
- `models/` — downloaded model weights (speech recognition, diarization, speaker embedding, voice isolator), fetched and
  hash-verified on first use
- `speakers.json` — enrolled voice references, shared across every session
- `vocabulary.toml` — word lists for `transcribe --vocab`, not applied by the current speech model (see Vocabulary);
  user-authored, absent by default
- `exclusions.json` — apps excluded from the mic-activity trigger (`record` only); user-
  authored, absent by default
- `record.lock` — held by a live `meethook record` so a second one refuses to start; written by
  `record`, never deleted, and its presence alone does not mean something is recording. Whether
  one is held is the kernel's own answer, not a reading of the file, and every macOS that can
  run this tool had that lock long before anything else it needs; where the answer goes silent,
  or the lock refuses outright, is a network-mounted root - there the guard holds against local
  processes only, so a second machine can start a second recorder
- `write.lock` - held by a live `transcribe`, `enroll`, `forget --yes` or `meeting` (anything that
  rewrites `speakers.json` or a transcript) so two of them never write at once; the second one
  refuses and names the first. `record` never takes it, so enrolling works during a call

Nothing here is ever uploaded anywhere; recording, transcription, and enrollment all run
entirely on-device.

## Developing

```sh
nix develop                                                  # pinned toolchain + native deps
cargo build --workspace
cargo nextest run --all-features --workspace                 # full test suite
cargo clippy --all-targets --all-features --workspace -- -D warnings
rustfmt --edition 2024 <files>                                # what pre-commit runs
cargo fmt --all --check                                       # what pre-push runs
```

`nix develop` (or `direnv`, via `.envrc`) installs [lefthook](https://github.com/evilmartians/lefthook)
hooks automatically, so `fmt`/`clippy`/`test` run on commit/push the same way CI does —
`lefthook.yml` is the source of truth for the exact gates.

`crates/meethook-record` (macOS capture) roots its own Cargo workspace and is excluded from the
root's, because it can't compile off macOS — see the comment at the top of the root `Cargo.toml`.
On Darwin, gate it separately:

```sh
cd crates/meethook-record && cargo fmt --all --check && cargo clippy --all-targets --workspace -- -D warnings && cargo nextest run --workspace
```

See [AGENTS.md](./AGENTS.md) for the full architecture (how the five crates divide
responsibility, and the invariants worth knowing before changing any of them), and
[`backlog/decisions/`](./backlog/decisions/) for the design record behind specific choices (ASR,
diarization, speaker matching, echo cancellation, calendar fit, transcript rendering, interrupted
sessions, and more).

## Releasing

1. `scripts/release.sh <patch|minor|major>` previews; add `--execute` to bump, tag and push.
2. The tag starts CD (`.github/workflows/cd.yml`). It builds the CLI tarballs and, on macOS, builds
   `Meethook.app`, signs it with `scripts/sign-app.sh`, and fails if its designated requirement is not
   `identifier "com.jeffutter.meethook" and certificate leaf = H"<sha1 of nix/signing/meethook-codesign.pem>"`
   (`scripts/verify-app.sh`). The release gets `Meethook-vX.Y.Z-macos-arm64.zip`.
3. The `pin-app` job writes that zip's URL and hash to `nix/app-release.json` in a commit on top of the
   tagged one, tags it `vX.Y.Z-nix` and pushes only the tag. Nothing is pushed to `main`, so branch
   protection is not involved. `.#meethook-app` fails on `main` with a message saying so.

Without the signing secrets (a fork, say) CD skips the app, the pin and the signed check; the CLI
release is unaffected.

### Signing certificate

`nix/signing/meethook-codesign.pem` is the public half of the self-signed certificate (`nix/signing/cert.cnf`
generates one). The private key never goes in the repository (`*.p12` and `key.pem` are ignored). To set
it up, once:

```sh
openssl req -x509 -newkey rsa:2048 -nodes -days 3650 -config nix/signing/cert.cnf -keyout key.pem -out cert.pem
openssl pkcs12 -export -inkey key.pem -in cert.pem -out meethook.p12 -passout pass:<password>
base64 < meethook.p12 | gh secret set MEETHOOK_SIGNING_P12
gh secret set MEETHOOK_SIGNING_P12_PASSWORD --body '<password>'
cp cert.pem nix/signing/meethook-codesign.pem   # commit this one
```

then delete `key.pem` and `meethook.p12` from the checkout. Rotating the certificate changes the
designated requirement, so every user has to grant the microphone, screen recording and calendar
permissions once more.

## License

[MIT](./LICENSE). The third-party code it includes (ONNX Runtime, MLX, transcribe.cpp and the Rust
crates) is under its own licenses: `meethook licenses` prints the notices from the binary, and the
same text is [`THIRD_PARTY_LICENSES.md`](./THIRD_PARTY_LICENSES.md), attached to each release too.
