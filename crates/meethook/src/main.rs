//! The `meethook` CLI.
//!
//! One binary, nine subcommands on macOS, seven off it (`record` and `menubar` need the Apple
//! frameworks and do not exist elsewhere; see the target gates below). The spec describes
//! `record` and `transcribe` as "two binaries" meaning they share no process, no IPC, and no
//! state -- only the on-disk session contract. Subcommands preserve that: everything below
//! talks to [`meethook_session`] and to nothing else.
//!
//! With no arguments on macOS the binary starts the menu bar app, which is what launching
//! `Meethook.app` from Finder does.

mod clips;
mod commands;
mod headless;
// What the menu shows is plain Rust, so its tests run everywhere; the AppKit half is gated inside.
#[cfg(any(target_os = "macos", test))]
mod menubar;
mod record;
// Off macOS the whole interface would reference the record crate's types through a dependency
// that does not compile there; under `test` it stays, because its state and render halves are
// exactly what the platform-neutral test suite exercises.
#[cfg(any(target_os = "macos", test))]
mod record_screen;
// Folded from the same notes as the frame, and gated with it.
#[cfg(any(target_os = "macos", test))]
mod record_status;
mod screen;
// The menu bar app and `record --auto-transcribe` share it; both are macOS only.
#[cfg(any(target_os = "macos", test))]
mod transcriber;
mod tui_kit;

use std::path::PathBuf;

use anyhow::{Context, Result};
use clap::{Args, Parser, Subcommand};
use meethook_session::{Paths, TranscriptTime};
use meethook_transcribe::{CPU_ENV_VAR, mixdown};
// The two debug variables the capture path reads live in the crate that reads them, and that
// crate exists only where its Apple frameworks compile. The help blocks below are gated the same
// way: off macOS neither the constants nor a line advertising a variable that cannot print
// anything there is compiled in (`LINUX.md` already says the calendar var "has nothing to print
// here", and `record` itself is absent).
#[cfg(target_os = "macos")]
use meethook_record::{ACTIVITY_DEBUG_ENV_VAR, CALENDAR_DEBUG_ENV_VAR};

/// Parses a pan width, refusing one outside the range rather than clamping it.
///
/// The mixdown's constant-power panning clamps internally, which is right for a value that
/// crate computed and wrong for one a user typed: clamping turns `--pan 30` into a hard pan
/// and says nothing about having done so. NaN falls out as a refusal too, because a range
/// never contains it.
fn parse_pan(value: &str) -> Result<f32, String> {
    let pan: f32 = value
        .parse()
        .map_err(|_| format!("`{value}` is not a number"))?;
    if !(mixdown::PAN_MIN..=mixdown::PAN_MAX).contains(&pan) {
        return Err(format!(
            "`{value}` is outside {}..={}",
            mixdown::PAN_MIN,
            mixdown::PAN_MAX
        ));
    }
    Ok(pan)
}

/// Parses a loudness target, refusing one the measurement could never reach.
///
/// Same posture as [`parse_pan`]: the bounds are what the arithmetic admits, not what sounds
/// sensible, so an unwise-but-meaningful target is the user's to choose and an impossible one is
/// refused where it was typed. NaN falls out as a refusal because a range never contains it.
fn parse_target_lufs(value: &str) -> Result<f64, String> {
    parse_bounded(
        value,
        mixdown::TARGET_MIN_LUFS,
        mixdown::TARGET_MAX_LUFS,
        "LUFS",
    )
}

/// Parses a boost cap, refusing one outside the span any target could ask for.
fn parse_max_boost_db(value: &str) -> Result<f64, String> {
    parse_bounded(
        value,
        mixdown::MAX_BOOST_MIN_DB,
        mixdown::MAX_BOOST_MAX_DB,
        "dB",
    )
}

/// The shared body of the two levelling parsers: parse, range-check, and name the range and the
/// unit in the refusal.
fn parse_bounded(value: &str, min: f64, max: f64, unit: &str) -> Result<f64, String> {
    let parsed: f64 = value
        .parse()
        .map_err(|_| format!("`{value}` is not a number"))?;
    if !(min..=max).contains(&parsed) {
        return Err(format!("`{value}` is outside {min}..={max} {unit}"));
    }
    Ok(parsed)
}

#[derive(Debug, Parser)]
#[command(
    name = "meethook",
    version,
    about = "Local meeting recorder and transcriber",
    long_about = None,
    // Off macOS there is no default action, so a bare `meethook` prints the help like a
    // required subcommand would.
    arg_required_else_help = !cfg!(target_os = "macos"),
)]
struct Cli {
    /// meethook data directory holding sessions/, models/, and speakers.json
    /// (default: ~/meethook)
    #[arg(long, global = true, value_name = "PATH", env = "MEETHOOK_ROOT")]
    root: Option<PathBuf>,

    /// Template every transcript.md is rendered through
    /// (default: transcript.md.jinja in the data directory, else meethook's built-in one)
    ///
    /// Global rather than an option of `transcribe`, deliberately: `enroll` and `forget`
    /// rewrite transcripts they did not write, and a per-command flag would let one of them
    /// silently revert a transcript to the built-in shape. A template named here that is
    /// missing or malformed is an error; it never falls back.
    #[arg(long, global = true, value_name = "PATH", env = "MEETHOOK_TEMPLATE")]
    template: Option<PathBuf>,

    /// With no subcommand, macOS starts the menu bar app (what launching `Meethook.app` runs);
    /// elsewhere clap's help is printed.
    #[command(subcommand)]
    command: Option<Command>,
}

/// The `ENVIRONMENT:` block that closes `meethook transcribe --help`.
///
/// `MEETHOOK_CPU` has no flag, and clap renders `[env: ...]` only beside one -- upstream
/// closed the request to render an env-only variable (`clap-rs/clap#6039`, wontfix) -- so an
/// env-only knob reaches help as text or not at all. It goes here rather than into the variant's
/// doc comment because clap splits a doc comment into `about` and `long_about`, which leaves `-h`
/// showing nothing; `after_help` on the subcommand is the one placement that covers `-h`,
/// `--help` and `help transcribe` alike. Raw epilogues print verbatim and are never reflowed, so
/// the wrapping below is the wrapping a user gets, kept inside 80 columns for the terminals that
/// would otherwise break it mid-sentence.
///
/// The name comes from [`CPU_ENV_VAR`] rather than restating it, so this cannot advertise a
/// variable nothing reads even momentarily: a rename in `meethook-transcribe` changes the help and
/// the read site together. The padding keeps the description in one column whatever the name costs.
fn cpu_env_help() -> String {
    format!(
        "\
ENVIRONMENT:

  {CPU_ENV_VAR:<12}  Run speech recognition and diarization on the CPU rather than
                Metal, many times slower for the same transcript. It is the way forward
                when a run stops with `no usable Metal device` -- usually a
                sandbox, CI, an SSH session with no window server, or a VM
                without GPU passthrough hiding the GPU this machine has. Any
                non-empty value counts, 0 included; an empty one is the same
                as leaving it unset. Speaker embedding stays on
                ONNX Runtime and keep whatever CoreML decided. Off
                macOS the CPU is already the only path, so setting it changes
                nothing there."
    )
}

/// The sentence both record-side `ENVIRONMENT:` entries end with.
///
/// Stated once because both variables share the rule and a block that phrased it twice
/// differently would read as two rules. It is deliberately not the sentence above: these enable
/// on *presence*, so an empty value turns them on, which is the opposite of [`CPU_ENV_VAR`] --
/// `var_os(..).is_some()` at every read site (`meethook_record::MicActivityWatcher::start`,
/// `crates/meethook/src/record.rs`, the calendar module's `debugging`). A reader who has seen
/// `transcribe`'s block is exactly the reader who would assume the house rule, so the contrast
/// gets named rather than left to inference. README's Global options rows say the same thing in
/// table register.
#[cfg(target_os = "macos")]
fn presence_rule() -> String {
    format!(
        "      Presence turns it on, whatever it holds -- an empty value prints as
      surely as `=1`, the opposite of {CPU_ENV_VAR}, whose empty value means
      unset."
    )
}

/// One `ENVIRONMENT:` entry: the name on its own line, the explanation indented under it.
///
/// Not the column layout `cpu_env_help` uses: these names are twenty-three characters wide, so
/// aligning a description beside them leaves barely half a line of prose per row. The heading
/// form also survives a rename without rewrapping anything.
#[cfg(target_os = "macos")]
fn activity_debug_entry() -> String {
    format!(
        "  {ACTIVITY_DEBUG_ENV_VAR}
      Print which processes hold the default microphone, and why this run
      started or stayed running: one `[activity]` summary per recomputation,
      then one line per holder with its pid, bundle id and executable. All of
      it goes to stderr, so `2>activity.log` keeps the diagnostics away from
      the status lines.
{}",
        presence_rule()
    )
}

/// The calendar entry, built once because two commands honour the variable and clap propagates
/// nothing but `version`, so two placements have to come from one builder or they drift.
#[cfg(target_os = "macos")]
fn calendar_debug_entry() -> String {
    format!(
        "  {CALENDAR_DEBUG_ENV_VAR}
      Print each calendar lookup to stderr: whether access was granted, the
      candidates considered and which one matched, counting attendees without
      naming them. Set it when a session gets the wrong meeting attached, or
      none at all.
{}",
        presence_rule()
    )
}

/// The `ENVIRONMENT:` block that closes `meethook record --help`: both variables the capture path
/// reads, since `record` is the command that honours each of them.
///
/// `MEETHOOK_TIMING_DEBUG` is deliberately absent. Its output exists only at the end of a real
/// recording, nobody has read it off a real Mac yet (TASK-075), and help that described figures no
/// one has reproduced is worse than silence about them.
#[cfg(target_os = "macos")]
fn record_env_help() -> String {
    format!(
        "ENVIRONMENT:\n\n{}\n\n{}",
        activity_debug_entry(),
        calendar_debug_entry()
    )
}

/// The same calendar entry on the other command that honours it. `meeting` exists off macOS but
/// consults no calendar there, so the attribute carries the platform gate rather than the help
/// text carrying a clause about a platform where the block itself is gone.
#[cfg(target_os = "macos")]
fn meeting_env_help() -> String {
    format!("ENVIRONMENT:\n\n{}", calendar_debug_entry())
}

#[derive(Debug, Subcommand)]
enum Command {
    /// Record meetings until interrupted
    ///
    /// Watches the default microphone and records each call as a session. On a real terminal
    /// it opens a full-screen interface showing what it is doing; piped or redirected runs --
    /// scripts, CI, `meethook record | tee log` -- get the plain status lines instead, decided
    /// before anything session-specific happens.
    ///
    /// Apps that should never count as a meeting (a dictation tool opening the microphone,
    /// say) can be named in `<root>/exclusions.json`; the README documents the format.
    ///
    /// macOS only: the capture backend is built from Apple frameworks that do not compile
    /// anywhere else, so the subcommand is absent rather than stubbed on other platforms.
    #[cfg(target_os = "macos")]
    #[command(after_help = record_env_help())]
    Record {
        /// Record line by line, never opening the full-screen interface
        ///
        /// What you get anyway when either end of the command is a pipe rather than a
        /// terminal, so a script, a shell pipeline or CI needs nothing here. Give it on a real
        /// terminal to keep the plain status lines, or to leave the interface out of a bug
        /// report.
        #[arg(long)]
        plain: bool,

        /// Transcribe each session in the background as soon as it is recorded
        ///
        /// Recording carries on while it runs, and sessions that finish meanwhile wait their
        /// turn. Only sessions recorded by this run are picked up. Quitting while one is still
        /// being transcribed waits for it; press Ctrl-C again to quit without it.
        #[arg(long)]
        auto_transcribe: bool,
    },

    /// Record meetings from the menu bar
    ///
    /// Does what `record` does, shown as a menu bar item instead of in a terminal: it starts
    /// listening at once, and its menu stops and starts listening, ends the recording under
    /// way, and quits. Quitting or logging out finalizes a recording first.
    ///
    /// macOS only, like `record`.
    #[cfg(target_os = "macos")]
    Menubar,

    /// Transcribe recorded sessions
    ///
    /// With no session ids, every discovered session is considered.
    // Negative numbers reach the value parsers rather than clap's argument scanner. `--pan -0.1`
    // needs this to be refused by the range check and name the range, instead of being reported
    // as an unexpected argument `-0` -- and `--target-lufs -16` needs it simply to work, since a
    // loudness target is negative every time anyone types one. Safe because session ids never
    // begin with a hyphen, so nothing positional can be swallowed by it.
    #[command(allow_negative_numbers = true, after_help = cpu_env_help())]
    Transcribe {
        /// Session ids to transcribe; omit to consider all discovered sessions
        #[arg(value_name = "SESSION_ID")]
        session_ids: Vec<String>,

        /// Re-transcribe sessions that already have a transcript
        #[arg(long)]
        force: bool,

        /// Do not denoise the mic track in the recording
        ///
        /// Denoising is on by default: RNNoise cleans the speech regions of the mic side of
        /// meeting.opus and silences the rest. Recognition always hears the echo-cancelled
        /// track, denoised or not. The choice is
        /// recorded in the session's cleaning.json, and `enroll` leaves it alone. Re-running
        /// without --force on a session transcribed under the other setting skips it and says
        /// so; use --force to redo it with this run's setting.
        #[arg(long)]
        no_isolate: bool,

        /// Remove fillers, repetitions and false starts from the transcript
        ///
        /// By default the speech model transcribes verbatim, keeping what was said as said.
        /// With --clean it drops disfluencies ("um", repeated words, false starts). It applies
        /// to this run only and is not recorded in the session, so re-running without --force
        /// skips a session that already has a transcript whichever style made it.
        #[arg(long)]
        clean: bool,

        /// Report progress as JSON lines on stdout, for a parent program to read
        ///
        /// Stdout then carries only one JSON object per line, tagged by "event":
        /// session_started, phase, session_finished, session_failed, session_skipped,
        /// download, run_finished and run_failed. A phase reports at most every 5 seconds
        /// while it runs (and once more at 100%), so silence much longer than that means
        /// a hang. Human-readable notes still go to stderr.
        ///
        /// The process also exits (code 2) when its stdin reaches end of file, so the parent
        /// must hold stdin open as a pipe for as long as it wants the run to continue; a
        /// stdin of /dev/null ends the run at once. Without this flag stdin is never read.
        #[arg(long)]
        json_progress: bool,

        /// Vocabulary profile from vocabulary.toml, on top of `[global]` (not applied by the current speech model)
        ///
        /// One profile per run, never a merge. Without this only `[global]` applies. Naming a
        /// profile the file does not have is an error that lists the ones it does.
        #[arg(long, value_name = "NAME")]
        vocab: Option<String>,

        /// Bitrate of the meeting.opus mixdown, in bits per second
        ///
        /// The default was settled by listening to a real meeting rather than taken from a
        /// table: the step below it was already clean, and this sits one above for margin.
        ///
        /// An option of `transcribe` rather than a global one, unlike --template: nothing
        /// re-writes meeting.opus after the fact, so there is no second command that could
        /// silently disagree with the one that produced it.
        #[arg(
            long,
            value_name = "BPS",
            default_value_t = mixdown::BITRATE_BPS,
            value_parser = clap::value_parser!(u32)
                .range(i64::from(mixdown::BITRATE_MIN_BPS)..=i64::from(mixdown::BITRATE_MAX_BPS)),
        )]
        bitrate: u32,

        /// How far from centre each track is panned: 0.0 is mono, 1.0 is hard left and right
        ///
        /// Also settled by listening. Wide enough to tell the two sides apart, narrow enough
        /// that neither ear is ever doing the listening alone over an hour.
        #[arg(
            long,
            value_name = "WIDTH",
            default_value_t = mixdown::PAN_POSITION,
            value_parser = parse_pan,
        )]
        pan: f32,

        /// Loudness each track is brought to before mixing, in LUFS
        ///
        /// Negative, always: 0 is digital full scale. The default is the podcast convention
        /// rather than EBU R 128's -23, which arrives too quiet on headphones and on a laptop
        /// speaker.
        #[arg(
            long,
            value_name = "LUFS",
            default_value_t = mixdown::TARGET_LUFS,
            value_parser = parse_target_lufs,
            allow_negative_numbers = true,
        )]
        target_lufs: f64,

        /// Most a quiet track may be turned up on its way to the target, in dB
        ///
        /// The ceiling exists because gain applied to a quiet track brings its hiss and room
        /// rumble up with the voice. Raise it to match a very quiet microphone at the cost of
        /// its noise floor; a track needing more than this is left short of the target rather
        /// than amplified past it.
        #[arg(
            long,
            value_name = "DB",
            default_value_t = mixdown::MAX_BOOST_DB,
            value_parser = parse_max_boost_db,
        )]
        max_boost_db: f64,
    },

    /// Name speakers that transcription could not identify
    ///
    /// With no session ids, every session with unresolved speakers is considered.
    Enroll(EnrollArgs),

    /// Report who is enrolled and what each stored recording of them is naming
    ///
    /// A person can hold several recordings, and in speakers.json they are indistinguishable
    /// from each other -- which is a problem at the point one of them has to go. For each
    /// recording this names the voices, by session and by the label they read as, that would
    /// stop reading that person if it were removed; one naming nothing in any session on disk
    /// is the one to drop. Reads every transcribed session under --root and writes nothing.
    ///
    /// Takes no options on purpose: the report's whole claim is the scope it scanned, so it
    /// also prints how many sessions it read and names any it could not.
    Speakers,

    /// Report what every recorded session under --root became
    ///
    /// The standing answer to a question you can otherwise only ask by running a batch job over
    /// everything: which recordings survived, and which never got a transcript. Every session
    /// directory is printed with the state it is actually in -- transcribed, valid, or orphaned
    /// -- and an orphaned one says which of its tracks reached disk, how far short of its own
    /// declaration either stops when the header shows it, and why no transcript can be built from
    /// it. An orphan is an expected shape, not a failure, and the report says so in those terms.
    ///
    /// While a recorder holds the root the report says that once at the top and refuses to call
    /// any unfinished directory one that stopped, because a directory in that shape may be the
    /// call happening now.
    ///
    /// Takes no options on purpose, like speakers: the report's whole claim is the scope it
    /// scanned, so it names the directory it read and counts what it found there. Reads only;
    /// writes nothing; a missing or empty `sessions/` is reported rather than treated as an
    /// error, and a path it cannot scan at all is the one thing that exits nonzero.
    Sessions,

    /// Print the third-party license notices
    ///
    /// meethook includes open-source code -- ONNX Runtime, RNNoise, transcribe.cpp and the Rust crates
    /// it is built from -- whose licenses require their notices to travel with the binary. This
    /// prints them, from a copy built in, so a release that is a single file still carries them.
    /// The same text is THIRD_PARTY_LICENSES.md in the repository. Needs no data directory and
    /// touches nothing.
    Licenses,

    /// Remove a stored recording of somebody, or remove them entirely
    ///
    /// With --reference, drops the one recording that number addresses in meethook speakers;
    /// without it, drops every recording of that person, which is that person removed. Prints
    /// what the removal costs first -- the voices that stop reading them, the ones that start
    /// reading somebody else, and the ones that gain a name -- and writes nothing until --yes.
    ///
    /// A removed reference cannot be rebuilt: the audio it was made from is not consulted and
    /// may be long deleted. The transcripts of every session whose labelling changes are brought
    /// in line in the same run.
    Forget {
        /// Who to remove, exactly as meethook speakers prints the name
        #[arg(value_name = "NAME")]
        name: String,

        /// Remove only this one of their recordings, by the number meethook speakers gives it
        #[arg(long, value_name = "N")]
        reference: Option<usize>,

        /// Perform the removal; without this the consequences are printed and nothing is written
        #[arg(long)]
        yes: bool,
    },

    /// Correct, or clear, the meeting a session was labelled with
    ///
    /// The calendar match is a guess over start and end times, and a guess is sometimes wrong:
    /// a session that began twenty minutes into a booked hour is either a late join or an
    /// unrelated call, and a double-booked hour resolves to whichever invite the recorder
    /// preferred. This is how a person who was there settles it.
    ///
    /// With neither flag, prints the label the session carries and the meetings around it,
    /// numbered, and writes nothing. --event attaches one of them; --clear records that the
    /// session was not recorded during a meeting at all and needs no calendar access. Either
    /// way the label is marked as one a human chose, so nothing guesses over it afterwards,
    /// and the session's transcript.md is brought in line in the same run.
    #[cfg_attr(target_os = "macos", command(after_help = meeting_env_help()))]
    Meeting {
        /// The session to relabel, exactly as its directory is named
        #[arg(value_name = "SESSION_ID")]
        session_id: String,

        /// Attach the Nth meeting of the list this command prints when given neither flag
        ///
        /// The number beside the meeting in that list, not a calendar identifier: nothing
        /// shows you one of those, and they are not typeable.
        #[arg(long, value_name = "N", value_parser = clap::value_parser!(u32).range(1..))]
        event: Option<u32>,

        /// Record that this session was not recorded during any meeting
        ///
        /// The other half of a correction, and the half that needs no calendar: a session
        /// matched to a meeting that was never held is fixed on a machine with the grant
        /// refused.
        #[arg(long, conflicts_with = "event")]
        clear: bool,
    },
}

/// `enroll`'s options.
///
/// A struct rather than fields on the variant because there are eight of them and four are
/// bools: named at the one call site below, they cannot be transposed, which two adjacent
/// `Option<String>`s passed positionally certainly could be.
#[derive(Debug, Args)]
pub struct EnrollArgs {
    /// Session ids to enroll speakers for; omit to consider all sessions
    #[arg(value_name = "SESSION_ID")]
    session_ids: Vec<String>,

    /// Ask about one voice and nothing else
    ///
    /// Either the number in "Unknown 3" -- not the cluster id, which nothing else shows
    /// you -- or the name that voice currently reads as. Needs exactly one session id,
    /// since a voice belongs to one session. Reaches a voice that is too quiet to be
    /// offered or that already has a name, so --all and --correct add nothing to it.
    #[arg(long, value_name = "VOICE")]
    voice: Option<String>,

    /// Ask about whoever was speaking at this moment of the session, and nothing else
    ///
    /// A timestamp exactly as transcript.md prints it -- MM:SS, minutes not wrapped at 60, so
    /// 90:05 is an hour and a half in -- for naming somebody you can see in the transcript
    /// without working out which "Unknown N" they are. Names the whole voice and not just that
    /// turn, and says how much it renamed. Needs exactly one session id, like --voice, which it
    /// is the alternative to rather than a companion of.
    #[arg(long, value_name = "MM:SS", conflicts_with = "voice")]
    at: Option<TranscriptTime>,

    /// Answer with this name instead of prompting
    ///
    /// Needs --at or --voice: a name given up front is never shown the voice it lands on, so
    /// there has to be exactly one voice, chosen by you. Everything it writes -- the reference,
    /// the session-scoped name, the transcript -- is what typing the same name at the prompt
    /// would have written.
    #[arg(long, value_name = "NAME")]
    name: Option<String>,

    /// Ask about every unresolved voice, including ones too quiet to be offered by default
    #[arg(long)]
    all: bool,

    /// Also ask about voices already named, so a wrong identification can be corrected
    #[arg(long)]
    correct: bool,

    /// Store a reference for every name given, even from a voice too short to make a
    /// reliable one; without this a quiet voice is named in its own session only
    #[arg(long)]
    force_reference: bool,

    /// Ask line by line, never opening the full-screen interface
    ///
    /// What you get anyway when either end of the command is a pipe rather than a terminal,
    /// so a script, a shell pipeline or CI needs nothing here. Give it on a real terminal to
    /// keep the plain question-and-answer prompt, or to leave the interface out of a bug
    /// report. --name outranks it: a name given up front is not asked about at all.
    #[arg(long)]
    plain: bool,

    /// Assert that this session's speaker track is one person, and give that person a name
    ///
    /// Names every voice on the track with that name -- the quiet ones included -- without
    /// asking about any of them, and reports each one the heard-at-once veto would have
    /// refused instead of silently overriding it. Needs exactly one session id, since the
    /// assertion is about one session's track. Prompt-free however the terminal looks: a
    /// scripted driver reaches the same writes the full-screen key will.
    #[arg(
        long,
        value_name = "NAME",
        conflicts_with_all = ["voice", "at", "name"]
    )]
    one_speaker: Option<String>,

    /// Report every voice this run would offer, each with the enrolled speakers it resembles
    /// ranked nearest first -- and write nothing
    ///
    /// The read-only half of enrolment, for deciding before answering: which voices are
    /// unresolved, how much each said, and who each sounds like. Honours the session ids,
    /// --voice/--at, --all and --correct exactly as a real run does; writes no file on any
    /// path, and needs no terminal. A scripted driver reads this to decide what --dry-run
    /// should then ask about.
    #[arg(long, conflicts_with_all = ["name", "one_speaker"])]
    list: bool,

    /// Work out what answering the selected voice with --name would do, without doing it
    ///
    /// Runs the answer through the same dry run the full-screen interface shows before a
    /// choice is made -- the refusal the heard-at-once veto or another voice would make, what
    /// speakers.json would record, who would lose a reference -- and prints it instead of
    /// writing anything. Needs --name, and a voice to put it on: --voice or --at beside
    /// exactly one session id, like a plain named run.
    #[arg(long, requires = "name", conflicts_with = "one_speaker")]
    dry_run: bool,

    /// Print the result of --list or --dry-run as a versioned JSON document instead of lines
    ///
    /// One pretty-printed object on stdout, tagged with its schema (meethook.enroll.list.v1,
    /// meethook.enroll.dry-run.v1): fields may be added without a tag bump, meaning changes
    /// take the next .vN. Run commentary still goes to stderr, so stdout stays pipeable.
    #[arg(long)]
    json: bool,
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    // Before the data directory is resolved: printing a notice must not depend on $HOME.
    if matches!(cli.command, Some(Command::Licenses)) {
        return commands::licenses();
    }
    let paths = Paths::new(resolve_root(cli.root)?);
    let template = cli.template.as_deref();

    // Finder and `open` launch the bundle's executable with no arguments: that is the menu bar.
    #[cfg(target_os = "macos")]
    let command = cli.command.unwrap_or(Command::Menubar);
    #[cfg(not(target_os = "macos"))]
    let Some(command) = cli.command else {
        use clap::CommandFactory;
        Cli::command().print_help()?;
        std::process::exit(2);
    };

    match command {
        #[cfg(target_os = "macos")]
        Command::Record {
            plain,
            auto_transcribe,
        } => record::record(&paths, plain, auto_transcribe),
        #[cfg(target_os = "macos")]
        Command::Menubar => menubar::menubar(paths),
        Command::Transcribe {
            session_ids,
            force,
            no_isolate,
            clean,
            json_progress,
            vocab,
            bitrate,
            pan,
            target_lufs,
            max_boost_db,
        } => commands::transcribe(
            &paths,
            &session_ids,
            force,
            !no_isolate,
            clean,
            template,
            mixdown::Settings {
                bitrate_bps: bitrate,
                pan,
                normalization: mixdown::Normalization {
                    target_lufs,
                    max_boost_db,
                },
            },
            vocab.as_deref(),
            json_progress,
        ),
        Command::Enroll(args) => commands::enroll(&paths, &args, template),
        Command::Licenses => unreachable!("printed before the root was resolved"),
        Command::Speakers => commands::speakers(&paths),
        Command::Sessions => commands::sessions(&paths),
        Command::Forget {
            name,
            reference,
            yes,
        } => commands::forget(&paths, &name, reference, yes, template),
        Command::Meeting {
            session_id,
            event,
            clear,
        } => commands::meeting(&paths, &session_id, event, clear, template),
    }
}

/// Resolves the data directory: `--root`, else `$MEETHOOK_ROOT` (applied by clap), else
/// `~/meethook`.
///
/// The override exists so tests and manual checks can point at a scratch directory instead
/// of the user's real recordings.
fn resolve_root(explicit: Option<PathBuf>) -> Result<PathBuf> {
    if let Some(root) = explicit {
        return Ok(root);
    }
    let home =
        std::env::home_dir().context("could not determine the home directory; pass --root")?;
    Ok(home.join("meethook"))
}

/// Serialises the tests that hold or probe a `record.lock` with the tests that spawn a process.
///
/// A process being created briefly co-owns every OFD lock in its parent, so a lock another
/// thread just released reads as held (the same effect `meethook-session`'s `record_lock` tests
/// guard against; observed there as a 37% failure rate). Without this, a spawn in the menu bar's
/// transcribe tests turned the record-lock tests here red on most full runs of this binary.
#[cfg(test)]
pub(crate) fn os_lock_serial() -> std::sync::MutexGuard<'static, ()> {
    static SERIAL: std::sync::Mutex<()> = std::sync::Mutex::new(());
    SERIAL
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The mixdown settings `meethook transcribe` would run with, given these arguments.
    fn transcribe_mixdown(args: &[&str]) -> mixdown::Settings {
        match Cli::try_parse_from(args)
            .expect("should parse")
            .command
            .expect("a subcommand")
        {
            Command::Transcribe {
                bitrate,
                pan,
                target_lufs,
                max_boost_db,
                ..
            } => mixdown::Settings {
                bitrate_bps: bitrate,
                pan,
                normalization: mixdown::Normalization {
                    target_lufs,
                    max_boost_db,
                },
            },
            other => panic!("expected a transcribe command, got {other:?}"),
        }
    }

    /// Asserts the refusal happened at the edge, and mentions the offending value.
    fn refused(args: &[&str]) -> String {
        let error = Cli::try_parse_from(args).expect_err("should have been refused");
        error.to_string()
    }

    /// The options `meethook enroll` would run with, given these arguments.
    fn enroll_args(args: &[&str]) -> EnrollArgs {
        match Cli::try_parse_from(args)
            .expect("should parse")
            .command
            .expect("a subcommand")
        {
            Command::Enroll(args) => args,
            other => panic!("expected an enroll command, got {other:?}"),
        }
    }

    #[test]
    fn transcribe_vocab_takes_a_profile_name() {
        let vocab = |args: &[&str]| match Cli::try_parse_from(args)
            .unwrap()
            .command
            .expect("a subcommand")
        {
            Command::Transcribe { vocab, .. } => vocab,
            _ => unreachable!(),
        };
        assert_eq!(vocab(&["meethook", "transcribe"]), None);
        assert_eq!(
            vocab(&["meethook", "transcribe", "--vocab", "dnd"]).as_deref(),
            Some("dnd")
        );
    }

    #[test]
    fn transcribe_isolates_by_default_and_no_isolate_turns_it_off() {
        let no_isolate = |args: &[&str]| match Cli::try_parse_from(args)
            .unwrap()
            .command
            .expect("a subcommand")
        {
            Command::Transcribe { no_isolate, .. } => no_isolate,
            other => panic!("expected a transcribe command, got {other:?}"),
        };
        assert!(!no_isolate(&["meethook", "transcribe"]));
        assert!(no_isolate(&["meethook", "transcribe", "--no-isolate"]));
    }

    #[test]
    fn the_mixdown_defaults_are_the_constants_the_listening_run_settled() {
        // Compared against `Settings::default()` rather than against `32000`, `0.3`, `-16` and
        // `18`, so that changing a value settled by listening stays a one-line edit in
        // `mixdown.rs` and does not need this test edited to match. This is also what pins
        // "omitting every flag encodes exactly what the previous build encoded".
        assert_eq!(
            transcribe_mixdown(&["meethook", "transcribe"]),
            mixdown::Settings::default()
        );
    }

    #[test]
    fn every_mixdown_setting_is_overridable() {
        let settings = transcribe_mixdown(&[
            "meethook",
            "transcribe",
            "--bitrate",
            "48000",
            "--pan",
            "0.5",
            "--target-lufs",
            "-20",
            "--max-boost-db",
            "24",
        ]);
        assert_eq!(settings.bitrate_bps, 48_000);
        assert!(
            (settings.pan - 0.5).abs() < f32::EPSILON,
            "{}",
            settings.pan
        );
        assert_eq!(settings.normalization.target_lufs, -20.0);
        assert_eq!(settings.normalization.max_boost_db, 24.0);
    }

    #[test]
    fn a_negative_loudness_target_is_a_value_rather_than_a_flag() {
        // The ordinary way this option gets typed: a loudness target is negative every time.
        // Without `allow_negative_numbers` on the subcommand, clap reads `-20` as an unknown
        // short flag and the option is unusable, so this pins the setting rather than leaving
        // it resting on the comment beside it.
        for value in ["-16", "-23.5", "-0.5"] {
            let settings = transcribe_mixdown(&["meethook", "transcribe", "--target-lufs", value]);
            assert_eq!(
                settings.normalization.target_lufs,
                value.parse::<f64>().unwrap(),
                "--target-lufs {value} did not survive parsing"
            );
        }
    }

    #[test]
    fn a_levelling_value_outside_what_the_measurement_admits_is_refused_at_the_edge() {
        // Both ends of both options. The floor on a target is the loudness gate: below it no
        // block survives measurement, so the target names a loudness nothing can be brought to.
        // The ceiling on a cap is the widest correction any legal target can ask for, above
        // which the cap can never bind.
        for (option, value) in [
            ("--target-lufs", mixdown::TARGET_MIN_LUFS - 1.0),
            ("--target-lufs", mixdown::TARGET_MAX_LUFS + 1.0),
            ("--max-boost-db", mixdown::MAX_BOOST_MIN_DB - 1.0),
            ("--max-boost-db", mixdown::MAX_BOOST_MAX_DB + 1.0),
        ] {
            let typed = value.to_string();
            let message = refused(&["meethook", "transcribe", option, &typed]);
            assert!(
                message.contains(&typed),
                "{option} {typed} not named in: {message}"
            );
        }
    }

    #[test]
    fn a_levelling_value_that_is_not_a_number_is_refused() {
        for option in ["--target-lufs", "--max-boost-db"] {
            let message = refused(&["meethook", "transcribe", option, "NaN"]);
            assert!(message.contains("NaN"), "{option}: {message}");
        }
    }

    #[test]
    fn a_bitrate_outside_what_opus_accepts_is_refused_at_the_edge() {
        // Both ends, because a range check that only guards one is the usual way this is got
        // wrong -- and being refused here is the whole point: the alternative is the encoder
        // failing partway through a batch that has already spent an hour on recognition.
        let under = mixdown::BITRATE_MIN_BPS - 1;
        let over = mixdown::BITRATE_MAX_BPS + 1;
        assert!(
            refused(&["meethook", "transcribe", "--bitrate", &under.to_string()]).contains("6000")
        );
        assert!(
            refused(&["meethook", "transcribe", "--bitrate", &over.to_string()]).contains("510000")
        );
    }

    #[test]
    fn a_pan_outside_the_range_is_refused_rather_than_clamped() {
        // `constant_power` would happily clamp all three of these into a legal pan, which is
        // exactly the silence this refusal exists to break.
        for value in ["1.5", "-0.1", "NaN"] {
            let message = refused(&["meethook", "transcribe", "--pan", value]);
            assert!(message.contains(value), "{value} not named in: {message}");
        }
    }

    #[test]
    fn transcribe_refuses_a_cpu_flag_because_the_knob_stays_env_only() {
        // Naming the variable in help is deliberately not the same as giving it a flag: a flag
        // reads as a per-run choice, while this is a standing answer to an environment that hides
        // the GPU (see the module doc of `meethook_transcribe::gpu`). Pinned as a refusal so the
        // decision cannot be reversed by someone adding `--cpu` beside it later -- clap's own env
        // binding could not even express the shipped rule, where any non-empty value including `0`
        // opts in.
        let message = refused(&["meethook", "transcribe", "--cpu"]);
        assert!(message.contains("unexpected argument"), "{message}");
    }

    /// What `meethook meeting` would do, given these arguments: the session, and the two flags
    /// that decide between showing, attaching and clearing.
    fn meeting_args(args: &[&str]) -> (String, Option<u32>, bool) {
        match Cli::try_parse_from(args)
            .expect("should parse")
            .command
            .expect("a subcommand")
        {
            Command::Meeting {
                session_id,
                event,
                clear,
            } => (session_id, event, clear),
            other => panic!("expected a meeting command, got {other:?}"),
        }
    }

    /// The preview is what you get for typing the least, which is the shape this command is
    /// built around: nothing is written until a flag says which correction to make.
    #[test]
    fn a_meeting_command_with_no_flag_is_the_listing() {
        assert_eq!(
            meeting_args(&["meethook", "meeting", "20260809-052600"]),
            ("20260809-052600".to_owned(), None, false)
        );
    }

    #[test]
    fn a_meeting_can_be_attached_by_number_or_cleared() {
        assert_eq!(
            meeting_args(&["meethook", "meeting", "20260809-052600", "--event", "2"]),
            ("20260809-052600".to_owned(), Some(2), false)
        );
        assert_eq!(
            meeting_args(&["meethook", "meeting", "20260809-052600", "--clear"]),
            ("20260809-052600".to_owned(), None, true)
        );
    }

    /// Attaching a meeting and recording that there was none are contradictory, and a run that
    /// silently picked one of them would write the wrong answer to `session.json` -- so clap
    /// refuses the pair rather than this being an ordering decision inside the command.
    #[test]
    fn attaching_and_clearing_at_once_is_refused() {
        let message = refused(&[
            "meethook",
            "meeting",
            "20260809-052600",
            "--event",
            "1",
            "--clear",
        ]);
        assert!(message.contains("--clear"), "{message}");
        assert!(message.contains("--event"), "{message}");
    }

    /// The listing is 1-based, as it prints. `--event 0` is refused where the range can be
    /// named rather than reaching the library as an index nobody offered.
    #[test]
    fn an_event_number_below_the_first_one_is_refused_at_the_edge() {
        let message = refused(&["meethook", "meeting", "20260809-052600", "--event", "0"]);
        assert!(message.contains('0'), "{message}");
        assert!(message.contains('1'), "the range is not named: {message}");
    }

    /// A session id is required: there is no "all sessions" reading of a correction, and
    /// guessing one would be a write to a session nobody named.
    #[test]
    fn a_meeting_command_needs_a_session() {
        let message = refused(&["meethook", "meeting"]);
        assert!(message.contains("SESSION_ID"), "{message}");
    }

    /// What `meethook record` would run with, given these arguments: whether the plain flag was
    /// set. `record` is the only subcommand with a single bool option, so the flag itself is
    /// the whole parse result worth asserting.
    #[cfg(target_os = "macos")]
    fn record_args(args: &[&str]) -> bool {
        match Cli::try_parse_from(args)
            .expect("should parse")
            .command
            .expect("a subcommand")
        {
            Command::Record { plain, .. } => plain,
            other => panic!("expected a record command, got {other:?}"),
        }
    }

    /// Typing the least still means exactly what it meant before `--plain` existed: a bare
    /// `record` opens the interface on a terminal and asks for nothing else.
    #[cfg(target_os = "macos")]
    #[test]
    fn a_bare_record_is_unchanged_by_the_plain_flag_existing() {
        assert!(!record_args(&["meethook", "record"]));
    }

    /// `--plain` composes with the global flags, the way enroll's does: a driver that points at
    /// a scratch root and passes `--plain` unconditionally for safety must parse.
    #[cfg(target_os = "macos")]
    #[test]
    fn record_plain_composes_with_root() {
        assert!(record_args(&[
            "meethook",
            "--root",
            "/tmp/scratch",
            "record",
            "--plain"
        ]));
    }

    /// `menubar` takes the data directory like every other command, and nothing else.
    #[cfg(target_os = "macos")]
    #[test]
    fn menubar_takes_only_the_global_options() {
        let parsed =
            Cli::try_parse_from(["meethook", "menubar", "--root", "/tmp/scratch"]).unwrap();
        assert!(matches!(parsed.command, Some(Command::Menubar)));
        assert_eq!(parsed.root, Some(PathBuf::from("/tmp/scratch")));
        assert!(Cli::try_parse_from(["meethook", "menubar", "extra"]).is_err());
    }

    /// Launching `Meethook.app` passes no arguments; `main` turns that `None` into the menu bar.
    #[cfg(target_os = "macos")]
    #[test]
    fn no_arguments_parse_to_no_subcommand() {
        assert!(Cli::try_parse_from(["meethook"]).unwrap().command.is_none());
    }

    /// Typing the least still means exactly what it meant before `--plain` existed. Every
    /// field is asserted rather than the new one alone, so a stray `default_value` or a
    /// reordering that changed what a bare `enroll` does would be caught here.
    #[test]
    fn a_bare_enroll_is_unchanged_by_the_plain_flag_existing() {
        let args = enroll_args(&["meethook", "enroll", "20260809-052600"]);
        assert_eq!(args.session_ids, ["20260809-052600"]);
        assert_eq!(args.voice, None);
        assert_eq!(args.at, None);
        assert_eq!(args.name, None);
        assert!(!args.all);
        assert!(!args.correct);
        assert!(!args.force_reference);
        assert!(!args.plain, "--plain is on without being asked for");
    }

    /// `--plain` is compatible with everything, deliberately: `--plain --name Alice` is
    /// contradictory but harmless -- the name wins and nothing prompts -- and refusing it
    /// would break a driver that passes `--plain` unconditionally for safety and adds
    /// `--name` when it happens to know the answer, which is the caller this flag is for.
    #[test]
    fn plain_sits_alongside_every_other_enroll_flag() {
        let args = enroll_args(&[
            "meethook",
            "enroll",
            "20260809-052600",
            "--voice",
            "Unknown 2",
            "--name",
            "Alice",
            "--all",
            "--correct",
            "--force-reference",
            "--plain",
        ]);
        assert_eq!(args.voice.as_deref(), Some("Unknown 2"));
        assert_eq!(args.name.as_deref(), Some("Alice"));
        assert!(args.all);
        assert!(args.correct);
        assert!(args.force_reference);
        assert!(args.plain);

        // `--at` is the other selector, so it gets its own run rather than sharing that one.
        let args = enroll_args(&[
            "meethook",
            "enroll",
            "20260809-052600",
            "--at",
            "12:34",
            "--plain",
        ]);
        assert!(args.at.is_some(), "--at did not survive --plain");
        assert!(args.plain);
    }

    /// The one conflict `enroll` does have, pinned so that adding a flag beside it did not
    /// quietly drop it: two selectors would name two different voices.
    #[test]
    fn a_voice_and_a_timestamp_at_once_is_still_refused() {
        let message = refused(&[
            "meethook",
            "enroll",
            "20260809-052600",
            "--voice",
            "2",
            "--at",
            "12:34",
        ]);
        assert!(message.contains("--voice"), "{message}");
        assert!(message.contains("--at"), "{message}");
    }

    /// The assertion is about every voice in the session, so a selector or an up-front name
    /// beside it would give the run two different answers: each pairing is refused at the
    /// edge, and the flag alone parses with its name.
    #[test]
    fn the_one_speaker_flag_conflicts_with_every_selector_and_the_upfront_name() {
        let args = enroll_args(&[
            "meethook",
            "enroll",
            "20260809-052600",
            "--one-speaker",
            "Grace",
        ]);
        assert_eq!(args.one_speaker.as_deref(), Some("Grace"));

        for other in [
            &["--voice", "Unknown 2"],
            &["--at", "12:34"],
            &["--name", "Alice"],
        ] {
            let mut command = vec![
                "meethook",
                "enroll",
                "20260809-052600",
                "--one-speaker",
                "Grace",
            ];
            command.extend_from_slice(other);
            let message = refused(&command);
            assert!(
                message.contains("--one-speaker") && message.contains(other[0]),
                "--one-speaker beside {other:?} was not refused: {message}"
            );
        }
    }

    /// The read-only faces refuse to share a run with an answer: `--list` beside a name would
    /// report and act in one invocation, and either beside `--one-speaker` would give the
    /// assertion two doors into it. Each pairing is refused at the edge.
    #[test]
    fn the_read_only_flags_refuse_to_share_a_run_with_an_answer() {
        for other in [
            &[
                "meethook",
                "enroll",
                "20260809-052600",
                "--list",
                "--name",
                "Alice",
            ],
            &[
                "meethook",
                "enroll",
                "20260809-052600",
                "--list",
                "--one-speaker",
                "Grace",
            ],
            &[
                "meethook",
                "enroll",
                "20260809-052600",
                "--dry-run",
                "--one-speaker",
                "Grace",
            ],
        ] {
            let message = refused(other);
            assert!(
                message.contains("--list") || message.contains("--dry-run"),
                "{message}"
            );
        }

        // `--dry-run` previews an answer, so it needs the answer itself; without `--name`
        // there is nothing to preview.
        let message = refused(&[
            "meethook",
            "enroll",
            "20260809-052600",
            "--voice",
            "2",
            "--dry-run",
        ]);
        assert!(
            message.contains("--dry-run") && message.contains("--name"),
            "{message}"
        );

        // And each flag alone parses with what it does need: `--list` stands on its own, and
        // `--dry-run` with a selector and a name.
        let args = enroll_args(&["meethook", "enroll", "20260809-052600", "--list"]);
        assert!(args.list);
        let args = enroll_args(&[
            "meethook",
            "enroll",
            "20260809-052600",
            "--voice",
            "2",
            "--dry-run",
            "--name",
            "Alice",
        ]);
        assert!(args.dry_run);
        assert_eq!(args.name.as_deref(), Some("Alice"));

        // `--json` alone is refused later, where the pairing can be checked against both of
        // its companions at once; at the edge it parses, like any output-shape flag.
        let args = enroll_args(&["meethook", "enroll", "20260809-052600", "--json"]);
        assert!(args.json);
        assert!(!args.list && !args.dry_run);
    }
}
