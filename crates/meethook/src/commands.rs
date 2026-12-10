//! Subcommand bodies.
//!
//! All seven are thin: the rules they enforce live in `meethook-record`,
//! `meethook-transcribe` and `meethook-enroll`, where they can be tested without a terminal.
//! What is left here is the terminal itself -- printing, prompting, and playing audio --
//! which is exactly the part no test can decide.

use std::io::{self, IsTerminal, Write};
use std::path::{Path, PathBuf};

use anyhow::{Result, bail};
use meethook_enroll::{
    Answer, Confirm, EnrollReport, EnrollRules, Enrolment, Forgotten, GivenName, Interviewer,
    Labelled, Lines, MeetingChoice, MeetingSource, Offer, Selection, Sessions, Target, Voice,
    VoiceSelector, incomplete, run_enroll, run_forget, run_meeting, run_speakers, speech,
};
use meethook_models::{ModelSpec, ensure_model};
use meethook_session::{
    Classification, Holder, Paths, RootNow, SessionId, TranscriptTemplate, WriteAcquisition,
    WriteLock, discover_sessions,
};

use crate::EnrollArgs;
use crate::clips::Clips;
use crate::screen::{Interface, Shared};
#[cfg(target_os = "macos")]
use meethook_transcribe::CPU_ENV_VAR;
use meethook_transcribe::{
    ASR_MODEL, AsrEngine, Attribution, Diarize, Download, EMBEDDING_MODEL, Engines,
    FIRERED_VAD_MODEL, FireRedVad, GateSpeechFinder, Isolation, IsolationStage,
    NEMOTRON_DIARIZATION_DATA, NEMOTRON_DIARIZATION_GRAPH, NemotronDiarizer, VocabularyChoice,
    VoiceIsolator, note, run_batch,
};

/// Takes `<root>/write.lock`, or refuses naming whoever holds it.
///
/// Called by every command that rewrites `speakers.json` or a transcript, after its read-only
/// early exits. It is never waited on: `enroll` is interactive, and a refusal that names the
/// holder beats a silent hang. `record` never calls this, so enrolling works during a call.
pub(crate) fn take_write_lock(paths: &Paths, command: &str) -> Result<WriteLock> {
    match WriteLock::acquire(paths)? {
        WriteAcquisition::Held(lock) => Ok(lock),
        WriteAcquisition::Taken(holder) => bail!(write_refusal(paths, command, &holder)),
    }
}

/// The sentence for a refused write: what cannot run, who is in the way, and what to do.
fn write_refusal(paths: &Paths, command: &str, holder: &Holder) -> String {
    let mut message = format!(
        "meethook {command} cannot start: another meethook command is writing to {}.\n\n",
        paths.root().display()
    );
    match holder.pid {
        Some(pid) => message.push_str(&format!(
            "  {} is held by pid {pid}\n",
            paths.write_lock().display()
        )),
        None => message.push_str(&format!(
            "  {} is held by a live process whose pid is unknown\n",
            paths.write_lock().display()
        )),
    }
    if let Some(started) = &holder.started {
        message.push_str(&format!(
            "  started {}\n",
            started.strftime("%Y-%m-%d %H:%M:%S %:z")
        ));
    }
    if let Some(argv) = &holder.argv {
        message.push_str(&format!("  command {argv}\n"));
    }
    message.push_str(
        "\nTry again when it finishes. Deleting write.lock does nothing: the lock is held by the \
         running process, not by the file.",
    );
    message
}

/// Transcribes recorded sessions.
///
/// Fully non-interactive, deliberately: this is meant to be aimed at a directory of
/// meetings and left alone. All four models are acquired lazily through the one factory
/// below, so a run that turns out to have nothing to do never pays for a download.
#[allow(clippy::too_many_arguments)] // one flat call per CLI option; a settings struct would only rename them
pub fn transcribe(
    paths: &Paths,
    session_ids: &[String],
    force: bool,
    isolate: bool,
    template: Option<&Path>,
    mixdown_settings: meethook_transcribe::mixdown::Settings,
    vocab: Option<&str>,
    json_progress: bool,
) -> Result<()> {
    if json_progress {
        // First, so the mode is in force before anything can print or draw, and the watcher is
        // running before the first long step. Ordinary runs never reach this: their stdin may
        // be closed or /dev/null.
        meethook_transcribe::set_json_events(true);
        meethook_transcribe::exit_when_stdin_closes();
    }
    // Inside the result so a refusal still emits `run_failed` under `--json-progress`.
    let result = take_write_lock(paths, "transcribe").and_then(|_write_lock| {
        transcribe_inner(
            paths,
            session_ids,
            force,
            isolate,
            template,
            mixdown_settings,
            vocab,
        )
    });
    if json_progress && let Err(e) = &result {
        meethook_transcribe::emit(
            serde_json::json!({"event": "run_failed", "error": format!("{e:#}")}),
        );
    }
    result
}

#[allow(clippy::too_many_arguments)] // see `transcribe`
fn transcribe_inner(
    paths: &Paths,
    session_ids: &[String],
    force: bool,
    isolate: bool,
    template: Option<&Path>,
    mixdown_settings: meethook_transcribe::mixdown::Settings,
    vocab: Option<&str>,
) -> Result<()> {
    let requested = parse_session_ids(session_ids)?;
    let template = TranscriptTemplate::resolve(paths, template)?;
    // Before any engine or download, so a bad file or an unknown profile fails the run at once.
    // Selection itself happens per session (a title-matched profile depends on the session's
    // calendar event), but the file and an explicit name are validated here.
    let vocabulary = meethook_session::Vocabulary::load(paths)?;
    if let Some(name) = vocab {
        vocabulary.check_explicit(name)?;
    }
    let mut vocabulary = Some(vocabulary);

    let models_dir = paths.models_dir();
    let mut open_engine =
        || -> std::result::Result<Engines, Box<dyn std::error::Error + Send + Sync>> {
            // Smallest first, so that a first run reaches its slowest download last -- by which
            // point everything else is known to be in place. The VAD weights are 2.3 MB, the
            // WeSpeaker embedder is 26 MB, and the speech model is 528 MB. The Nemotron diarizer's
            // 199 MB is the visible reason the first default run is slow, so it is announced.
            let vad = fetch(&models_dir, &FIRERED_VAD_MODEL)?;
            let embedding = fetch(&models_dir, &EMBEDDING_MODEL)?;
            if !models_dir
                .join(NEMOTRON_DIARIZATION_DATA.file_name)
                .is_file()
            {
                note!(
                    "Note: first run downloads 199 MB of diarization weights; later runs do not."
                );
            }
            fetch(&models_dir, &NEMOTRON_DIARIZATION_GRAPH)?;
            fetch(&models_dir, &NEMOTRON_DIARIZATION_DATA)?;
            let diarizer = NemotronDiarizer::load(&models_dir, &embedding)?;
            let accelerated = diarizer.accelerated();
            let diarizer: Box<dyn Diarize> = Box::new(diarizer);
            let asr_model = fetch(&models_dir, &ASR_MODEL)?;
            // Only meaningful where a CoreML EP was compiled in: off macOS `accelerated` is
            // always false by construction of the build, and printing "CoreML declined"
            // there would name a component the platform never had.
            #[cfg(target_os = "macos")]
            if !accelerated {
                // Correct but several times slower. Worth a line: the alternative is a user
                // wondering why transcribing a meeting suddenly takes minutes.
                note!("Note: CoreML declined these graphs; diarization is running on CPU.");
            }
            #[cfg(not(target_os = "macos"))]
            let _ = accelerated;

            let asr = AsrEngine::load(&asr_model, &vad)?;
            // Only when isolation is on, and after everything cheaper: the factory only runs
            // when there is real work, so `--no-isolate` and nothing-to-do runs fetch nothing.
            // Failure here never fails the batch; sessions fall back to the plain mic track
            // and say so.
            let isolation = if isolate {
                open_isolation(&models_dir, &vad)
            } else {
                Isolation::Off
            };
            // Same reasoning: off macOS the CPU is the only path, so a non-accelerated
            // engine is not a reportable choice -- it is the build.
            #[cfg(target_os = "macos")]
            if !asr.accelerated() {
                // Only reachable via MEETHOOK_CPU, so this confirms an explicit choice rather
                // than reporting a surprise -- and says out loud what that choice costs.
                note!(
                    "Note: {CPU_ENV_VAR} is set; speech recognition is running on the CPU and \
                     will be much slower."
                );
            }

            Ok(Engines {
                asr: Box::new(asr),
                diarizer,
                isolation,
                vocabulary: vocabulary.take().map(|vocabulary| VocabularyChoice {
                    vocabulary,
                    explicit: vocab.map(str::to_owned),
                }),
            })
        };

    let stdout = io::stdout();
    // In machine-readable mode stdout is JSON only, so the human per-session lines are dropped;
    // the same facts arrive as events.
    let mut out: Box<dyn Write> = if meethook_transcribe::json_events() {
        Box::new(io::sink())
    } else {
        Box::new(stdout.lock())
    };
    let report = run_batch(
        paths,
        &requested,
        force,
        isolate,
        &template,
        mixdown_settings,
        &mut open_engine,
        &mut out,
    )?;
    meethook_transcribe::emit(serde_json::json!({
        "event": "run_finished",
        "transcribed": report.transcribed,
        "skipped": report.skipped,
        "failed": report.failed,
    }));

    // Skips -- including orphans -- are normal and stay at exit 0; a session that genuinely
    // failed is what makes the run unsuccessful.
    if report.failed > 0 {
        bail!(
            "{} of {} session(s) failed to transcribe",
            report.failed,
            report.failed + report.transcribed
        );
    }
    Ok(())
}

/// Loads the voice-isolator stage, or reports why it cannot be had.
fn open_isolation(models_dir: &Path, vad: &Path) -> Isolation {
    let load = || -> std::result::Result<IsolationStage, Box<dyn std::error::Error>> {
        let model = VoiceIsolator::required_model();
        if !models_dir.join(model.file_name).is_file() {
            note!(
                "Note: first run with mic isolation downloads {} MB of weights; later runs \
                 do not. Pass --no-isolate to skip it.",
                model.size_bytes / 1_000_000
            );
        }
        fetch(models_dir, model)?;
        let isolator = VoiceIsolator::open(models_dir)?;
        let finder = GateSpeechFinder(FireRedVad::load(vad)?);
        Ok(IsolationStage {
            isolator: Box::new(isolator),
            finder: Box::new(finder),
        })
    };
    match load() {
        Ok(stage) => Isolation::Ready(stage),
        Err(e) => {
            note!("Note: mic isolation unavailable ({e}); using the un-isolated mic track.");
            Isolation::Unavailable(e.to_string())
        }
    }
}

/// Acquires one model, reporting its download identically to every other model's.
///
/// The bar is made when the first byte arrives, so a model already on disk (which calls the
/// callback never, or once with everything done) draws nothing.
fn fetch(
    models_dir: &std::path::Path,
    spec: &'static ModelSpec,
) -> meethook_models::Result<PathBuf> {
    let mut download: Option<Download> = None;
    ensure_model(models_dir, spec, &mut |done, total| {
        download
            .get_or_insert_with(|| Download::start(spec.file_name, total))
            .update(done, total)
    })
}

pub fn enroll(paths: &Paths, args: &EnrollArgs, template: Option<&Path>) -> Result<()> {
    let requested = parse_session_ids(&args.session_ids)?;
    let template = TranscriptTemplate::resolve(paths, template)?;
    // The read-only faces take over before any answerer is chosen: neither prompts nor opens
    // a frame, and neither prints the run summary below -- stdout carries only their document.
    if args.list || args.dry_run {
        return crate::headless::run(paths, &requested, args, &template);
    }
    // Which answerer this run has, by the rule in `answerer`. Decided here and passed in so that
    // this function's only remaining job is the summary below -- which has to print with nothing
    // of `ask`'s still holding the screen.
    let chosen = answerer(args.name.is_some(), args.plain, Tty::current());
    // Named, never `_`: released when `enroll` returns.
    let _write_lock = take_write_lock(paths, "enroll")?;
    let report = ask(paths, &requested, args, &template, chosen)?;
    // The last thing the command writes, so the lock on stdout dies with the function.
    let mut out = io::stdout().lock();
    run_summary(&mut out, &report)
}

/// What a finished run says about itself, off the report alone.
///
/// A function rather than inline because every clause is conditional on its own count and the
/// wording of each one is pinned by test -- including the ones this ticket added -- and a seam
/// is what lets a test hold the whole block without a terminal behind it. The `bail!` at the
/// end is the exit status: a request that could not be served makes the run unsuccessful,
/// exactly as in `transcribe`.
fn run_summary(out: &mut dyn Write, report: &EnrollReport) -> Result<()> {
    writeln!(
        out,
        "\n{} named, {} skipped, {} session(s) passed over",
        report.named, report.skipped, report.passed_over
    )?;
    // A sub-count of `named` rather than a separate outcome, so this reads as a qualification
    // of the line above rather than as more voices. Says where the name went, because "named"
    // on its own would leave a user expecting those people to be recognised in the next
    // meeting -- which is exactly what a session-scoped name does not do.
    if report.session_only > 0 {
        writeln!(
            out,
            "{} of those named in their own session only, with no reference stored -- \
             each said why on its own line above",
            report.session_only
        )?;
    }
    // A voice left as it was found is a kept identification, not an unanswered question, and
    // only ever arises under `--correct`.
    if report.kept > 0 {
        writeln!(out, "{} identification(s) kept as they were", report.kept)?;
    }
    // Only when there were any: a run that asked about everything should not end on a line
    // about the nothing it held back.
    if report.held_back > 0 {
        writeln!(
            out,
            "{} quieter voice(s) not offered -- meethook enroll --all asks about those too",
            report.held_back
        )?;
    }
    // An answer declined because honouring it would have taken a name off another voice. Only
    // when there were any, like the two above, and worth its own line rather than being folded
    // into the skips: those voices are still unnamed *and* the user has already answered them,
    // so the next step is to read the refusal lines rather than to answer again.
    if report.refused > 0 {
        writeln!(
            out,
            "{} answer(s) refused: honouring them would have un-named another voice",
            report.refused
        )?;
    }
    // Tentative guesses the user turned down. Honoured answers that wrote something -- the
    // suppression row and the demoted label -- so they are neither refused nor skipped, and
    // worth their own line rather than disappearing into the named count they are not in.
    if report.denied > 0 {
        writeln!(out, "{} guess(es) denied", report.denied)?;
    }
    // The run-wide half of the veto override, beside the per-session lines the narration
    // already printed: an assertion that never hit a pair it overrode says nothing here, which
    // is the same as saying nothing happened.
    if report.vetoes_overridden > 0 {
        writeln!(
            out,
            "overrode the heard-at-once veto on {} voice(s)",
            report.vetoes_overridden
        )?;
    }
    // Skips and pass-overs are ordinary; a request that could not be served -- a session that
    // could not be read, an id that is not on disk, a `--voice` matching no voice or several --
    // is what makes the run unsuccessful, exactly as in `transcribe`. Each has already printed
    // the line saying which it was, so this only has to make the exit status say so too.
    if report.failed > 0 {
        bail!("{} enroll request(s) could not be served", report.failed);
    }
    Ok(())
}

/// How a run is configured, off the flags alone: the one place that reads each flag into the
/// rules bundle, so the ordinary run and the read-only ones cannot configure the same flags
/// differently.
///
/// `screen` is the frame's self-widening: it asks about every voice and every named one for its
/// queue pane, so `Offer` is widened for it rather than for `--all`/`--correct`. The read-only
/// paths pass `false` -- the frame is not among their answerers.
pub(crate) fn enroll_rules<'a>(
    args: &'a EnrollArgs,
    screen: bool,
    template: &'a TranscriptTemplate,
) -> EnrollRules<'a> {
    // Unlike a session id there is nothing to validate about a `--voice`: a selector that matches
    // nothing is answered against the session's actual voices, which is a better message than
    // anything this edge could produce without having read them. `--at` is the other way round --
    // a malformed timestamp has nothing to be compared against -- so clap has already parsed it.
    let selector = args.voice.as_deref().map(VoiceSelector::from);
    EnrollRules {
        selector: match (selector, args.at) {
            (Some(selector), _) => Some(Selection::Voice(selector)),
            (None, Some(at)) => Some(Selection::At(at)),
            (None, None) => None,
        },
        // Which flag answers which question, readable here rather than positional.
        offer: Offer {
            quiet: args.all || screen,
            named: args.correct || screen,
        },
        // The other half of what `--correct` means, and a separate axis from `offer` for the
        // reason `Sessions` gives: `offer` says which voices a session asks about, this says
        // whether a session with nothing unresolved is opened at all. Not widened for the frame:
        // a session with nothing left to answer is one the user did not ask to revisit, and
        // opening it would put an empty queue on the screen for every finished meeting on disk.
        sessions: if args.correct {
            Sessions::Every
        } else {
            Sessions::Unresolved
        },
        // A separate axis from `offer`: that one decides which voices are asked about, this
        // one what an answer to a quiet voice writes.
        enrolment: if args.force_reference {
            Enrolment::Always
        } else {
            Enrolment::AboveTheFloor
        },
        // Every run this function serves may write answers, so every one of them brings a stale
        // transcript in line first; the read-only faces decline it where they take over.
        relabel_transcript: true,
        // The CLI refuses this flag alongside any selector or up-front name (see the flag), so
        // none of them can be set beside it: the assertion stands in for the queue and its
        // gates alike, and composing it with a selector would give every voice two answers.
        one_speaker: args.one_speaker.as_deref(),
        template,
    }
}

/// Runs the questions and returns what they came to, with nothing on the screen afterwards.
///
/// Split out of [`enroll`] rather than inlined for one reason: the full-screen answerer holds the
/// terminal for as long as it is alive, and the run summary has to land on the restored screen
/// below the narration. A function boundary is what makes that ordering structural -- the frame
/// cannot outlive this call -- instead of a `drop` somebody has to remember not to move.
fn ask(
    paths: &Paths,
    requested: &[SessionId],
    args: &EnrollArgs,
    template: &TranscriptTemplate,
    chosen: Answerer,
) -> Result<meethook_enroll::EnrollReport> {
    // The frame navigates rather than being fed a queue, so it takes every voice the session has
    // and decides for itself which to show; `--all` and `--correct` are how the *line* prompt
    // widens what it is offered, and AC #2 is that the frame needs neither.
    let rules = enroll_rules(args, chosen == Answerer::Screen, template);

    // Prompt-free by construction: the assertion names every voice without asking about any,
    // so the full-screen interface has nothing to show -- and a scripted driver must reach the
    // same writes from either terminal. This is the seam the key handler reaches mid-run;
    // one body of work, two doors into it. The answerer below is a `Terminal` rather than a
    // silent one on purpose: the run never consults it, and if a future change ever did, a
    // question appearing on screen beats a fabricated answer.
    if args.one_speaker.is_some() {
        return Ok(run_enroll(
            paths,
            requested,
            rules,
            &mut Terminal::default(),
            &mut Lines::new(&mut io::stdout()),
        )?);
    }

    // `--name` is refused without a selector by `run_enroll`, which is where both halves of that
    // rule are in hand. A match rather than `expect(..)`: `answerer` returns `Given` only when
    // `named` is true, and `named` is `args.name.is_some()`, so the pairing cannot fail -- and
    // were it ever to, falling through to the line prompt is better than a panic in a command
    // that may already have written names to disk.
    match (chosen, args.name.as_deref()) {
        (Answerer::Given, Some(name)) => Ok(run_enroll(
            paths,
            requested,
            rules,
            &mut GivenName::new(name),
            &mut Lines::new(&mut io::stdout()),
        )?),
        (Answerer::Screen, _) => {
            // A frame cannot share stdout with `Lines`, so the two share a buffer instead and
            // the frame draws the narration in a pane. `finish` writes the whole buffer out once
            // the terminal is back, so a full-screen run leaves the same scrollback a plain one
            // does -- and it runs whether or not the run itself succeeded, because narration
            // already written describes work already done to the disk.
            let narration = Shared::default();
            let mut narrator = narration.clone();
            let mut frame = Interface::new(narration, paths.clone());
            let outcome = run_enroll(
                paths,
                requested,
                rules,
                &mut frame,
                &mut Lines::new(&mut narrator),
            );
            let flushed = frame.finish(&mut io::stdout());
            let report = outcome?;
            flushed?;
            Ok(report)
        }
        _ => Ok(run_enroll(
            paths,
            requested,
            rules,
            &mut Terminal::default(),
            &mut Lines::new(&mut io::stdout()),
        )?),
    }
}

/// Reports who is enrolled and what each of their stored recordings is currently naming.
///
/// The thinnest of the five, and read-only: everything printed comes back from one call, and
/// the only decision left here is the exit status.
pub fn speakers(paths: &Paths) -> Result<()> {
    let scan = run_speakers(paths, &mut io::stdout())?;

    // A report whose entire claim is its completeness must not exit 0 while admitting it could
    // not read three sessions. The same rule `enroll` and `transcribe` apply to a request they
    // could not serve, and as there, each one has already printed the line saying which it was
    // -- above the whole listing, which is still printed.
    //
    // The sentence itself comes from `meethook-enroll`, not from here: the enrolment frame draws
    // the same fact about the same scan, and one wording is what stops the two from disagreeing.
    if !scan.unreadable.is_empty() {
        bail!("{}", incomplete(scan.unreadable.len()));
    }
    Ok(())
}

/// The third-party notices, generated from the dependency graph and `licenses/native/` by
/// `scripts/gen_licenses.py`, which CI checks is current. Built in so that a release that is one
/// file still carries the notices its dependencies' licenses require.
const THIRD_PARTY_LICENSES: &str = include_str!("../../../THIRD_PARTY_LICENSES.md");

/// Prints the third-party license notices.
pub fn licenses() -> Result<()> {
    write_licenses(&mut io::stdout().lock(), THIRD_PARTY_LICENSES)
}

/// [`licenses`] off a writer and a text, so a test holds the behaviour without the 500 KiB.
///
/// A closed pipe is a success: `meethook licenses | head` stops reading on purpose, and the
/// reader that went away got what it asked for.
fn write_licenses(out: &mut dyn Write, text: &str) -> Result<()> {
    match out.write_all(text.as_bytes()).and_then(|()| out.flush()) {
        Err(e) if e.kind() != io::ErrorKind::BrokenPipe => Err(e.into()),
        _ => Ok(()),
    }
}

/// Prints every session directory under `--root` and what became of it. Read-only.
pub fn sessions(paths: &Paths) -> Result<()> {
    let mut out = io::stdout().lock();
    sessions_report(&mut out, paths)
}

/// The report itself, off a writer so a test holds the whole block without a terminal behind it.
///
/// Every sentence below the header comes back from `meethook-session`: the classification from
/// [`discover_sessions`], the loss figures from [`meethook_session::wav`], and the prose from
/// [`RootNow`], which is also what asked the kernel whether anything is recording right now. What
/// is left here is the census and the layout of a listing.
fn sessions_report(out: &mut dyn Write, paths: &Paths) -> Result<()> {
    // Propagated rather than swallowed, exactly as `speakers` refuses to report a scope it could
    // not read: this command's whole claim is the directory it scanned, so a `sessions/` that
    // cannot be opened at all -- not a directory, no permission -- has to leave a nonzero status
    // rather than an empty-looking success. An absent `sessions/` is the opposite case and needs
    // no handling here: discovery answers it with an empty list.
    let found = discover_sessions(paths)?;

    if found.is_empty() {
        // Its own sentence rather than `0 session(s) ... 0 transcribed, 0 valid, 0 orphaned`,
        // following the one `speakers` prints when nobody is enrolled: fact, path, and where to go
        // next. An absent `sessions/` and an empty one reach here identically because they reach
        // the command identically, so the report does not pretend to tell them apart.
        writeln!(
            out,
            "no sessions under {} -- meethook record writes one",
            paths.sessions_dir().display()
        )?;
        return Ok(());
    }

    let count = |kind: Classification| {
        found
            .iter()
            .filter(|session| session.classification == kind)
            .count()
    };
    let (transcribed, valid, orphaned) = (
        count(Classification::Transcribed),
        count(Classification::Valid),
        count(Classification::Orphaned),
    );

    // The scope above the entries, as `speakers` puts it above its listing: every
    // "names nothing"-shaped claim below has to be read against how much was scanned.
    writeln!(
        out,
        "{} session(s) in {}: {transcribed} transcribed, {valid} valid, {orphaned} orphaned",
        found.len(),
        paths.sessions_dir().display(),
    )?;

    // Asked once for the run, not once per directory: the hedge is one sentence about the root,
    // and repeating it under every unfinished id is the kind of repetition that trains a reader
    // to stop reading it. Suppressed entirely when there is nothing it could apply to -- hedging
    // about a live recorder above a root holding no unfinished directory is noise that dilutes the
    // sentence for the run where it matters.
    let now = RootNow::ask(paths);
    if orphaned > 0
        && let Some(note) = now.note()
    {
        writeln!(out, "{note}")?;
    }
    writeln!(out)?;

    // Discovery's own order, which is ascending id and therefore chronological: neither re-sorted
    // nor grouped by state, because a reader asking what became of their recordings is asking in
    // the order they made them.
    for session in &found {
        writeln!(out, "{}  {}", session.id, session.classification)?;
        if session.classification != Classification::Orphaned {
            continue;
        }
        // The label still prints above while a recorder may be live -- it names only what is on
        // disk, that neither marker is present, and the census has to account for every id -- but
        // the block does not. The block is where `no transcript is possible` lives, and a
        // directory that may be tonight's call has not earned that claim; `detail_for` returns
        // nothing in that state, which is the module's rule rather than this loop's.
        for line in now.detail_for(&session.paths) {
            // Four spaces, so a terminal that wraps the prose leaves the continuation visibly
            // attached to the id above it. One logical line per fact, unreflowed, so grep and awk
            // still work on this output.
            writeln!(out, "    {line}")?;
        }
    }
    Ok(())
}

/// Removes one stored recording of somebody, or all of them, having first printed what that costs.
///
/// Thin for the same reason `speakers` is: every line, including the one telling the user that
/// nothing was written and how to confirm, comes back from `run_forget`, which is what makes the
/// wording decidable in `cargo test`. The one decision left here is the exit status.
pub fn forget(
    paths: &Paths,
    name: &str,
    reference: Option<usize>,
    yes: bool,
    template: Option<&Path>,
) -> Result<()> {
    let template = TranscriptTemplate::resolve(paths, template)?;
    let target = Target {
        name: name.to_string(),
        reference,
    };
    // `--yes` is the only thing that lets a write happen, and it is read here rather than passed
    // through as a bool so the library's own type says which of the two a run is.
    let confirm = if yes {
        Confirm::Confirmed
    } else {
        Confirm::Preview
    };

    // Only a confirmed removal writes; the preview must keep working while a writer is running.
    let _write_lock = match confirm {
        Confirm::Confirmed => Some(take_write_lock(paths, "forget")?),
        Confirm::Preview => None,
    };
    let removal = match run_forget(paths, &target, confirm, &template, &mut io::stdout())? {
        // The detail -- the path, and what *is* stored -- has already been printed, so this only
        // has to make the exit status say the request was not served.
        Forgotten::NotStored => match reference {
            Some(handle) => bail!("{name} holds no reference {handle}"),
            None => bail!("nobody called {name} is enrolled"),
        },
        Forgotten::Previewed(removal) | Forgotten::Removed(removal) => removal,
    };

    // The rule `enroll`, `transcribe` and `speakers` already apply: a request that could not be
    // fully served makes the run unsuccessful, having first printed the line saying which part it
    // was. A removal that happened alongside an incomplete scope is not a new shape of outcome --
    // `enroll` already exits non-zero on a failed session after writing the names it did take.
    if !removal.unreadable.is_empty() || !removal.unwritable.is_empty() {
        bail!(
            "{} session(s) could not be read and {} transcript(s) could not be brought in line, \
             so this removal is not complete",
            removal.unreadable.len(),
            removal.unwritable.len()
        );
    }
    Ok(())
}

/// Corrects, or clears, the meeting a session was labelled with.
///
/// Thin like `speakers` and `forget`: every printed line, including the numbered offer and the
/// instruction for acting on it, comes back from `run_meeting`, which is what makes the whole
/// wording decidable in `cargo test` on a machine with no calendar grant. Left here are the
/// three things that genuinely need this crate -- the real calendar, the optional grant prompt,
/// and the exit status.
///
/// The grant is asked for only when a listing is needed. `--clear` reaching a calendar prompt
/// would be the opposite of the point: it is the path for the user whose calendar is refused,
/// unreadable, or simply does not contain the meeting they were in.
pub fn meeting(
    paths: &Paths,
    session_id: &str,
    event: Option<u32>,
    clear: bool,
    template: Option<&Path>,
) -> Result<()> {
    // Before any filesystem work, so a typo fails as a typo, exactly as the positional ids of
    // `transcribe` and `enroll` do.
    let session = match SessionId::parse(session_id) {
        Ok(session) => session,
        Err(e) => bail!(e),
    };
    let template = TranscriptTemplate::resolve(paths, template)?;
    let choice = match (clear, event) {
        // clap refuses the two flags together, so this order decides nothing a user can reach.
        (true, _) => MeetingChoice::Clear,
        (false, Some(nth)) => MeetingChoice::Event(nth as usize),
        (false, None) => MeetingChoice::Show,
    };

    // The grant is asked for only when a listing is needed, and only where a calendar exists
    // to grant access to: off macOS there is no backend at all, so the prompt would ask for
    // nothing. `--clear` reaching a calendar prompt anywhere would be the opposite of the
    // point: it is the path for the user whose calendar is refused, unreadable, or simply
    // does not contain the meeting they were in.
    #[cfg(target_os = "macos")]
    if !matches!(choice, MeetingChoice::Clear)
        && let Some(problem) = meethook_record::request_calendar_access()
    {
        // Guidance, not an error: a refused grant means an empty offer, which `run_meeting`
        // prints as a sentence pointing at `--clear`. Never fatal, for the reason `record`
        // gives at its own call to this -- the calendar is an enrichment, not a prerequisite.
        println!("{problem}");
    }

    // `Show` only reads, so it runs while a writer holds the lock.
    let _write_lock = match choice {
        MeetingChoice::Show => None,
        _ => Some(take_write_lock(paths, "meeting")?),
    };

    match run_meeting(
        paths,
        &session,
        choice,
        &Calendar,
        &template,
        &mut io::stdout(),
    )? {
        // The count and the way to see the list have already been printed; this only makes the
        // exit status say the request was not served, as `forget` does for a name nobody holds.
        Labelled::NoSuchEvent { offered } => bail!(
            "there is no meeting {} to attach: {offered} were offered around {session}",
            event.unwrap_or_default()
        ),
        Labelled::Shown | Labelled::Written(_) => Ok(()),
    }
}

/// The real calendar, behind `meethook-enroll`'s one-method seam.
///
/// The whole of what the correction command needs a calendar for, and the only place in this
/// binary that knows where meetings come from. Total by construction on the other side: a
/// refused grant, an unreadable store and a session with nothing booked around it are all an
/// empty list, so no correction fails because the calendar was unavailable.
struct Calendar;

#[cfg(target_os = "macos")]
impl MeetingSource for Calendar {
    fn around(&self, at: jiff::Timestamp) -> Vec<meethook_session::Meeting> {
        meethook_record::meetings_around(at)
    }
}

// Off macOS there is no calendar backend at all -- EventKit is one of the frameworks the
// capture crate cannot compile without -- so the seam answers the total-by-construction
// empty list rather than an error: `meeting <id>` lists nothing and points at `--clear`,
// which remains fully functional because clearing never consults the calendar.
#[cfg(not(target_os = "macos"))]
impl MeetingSource for Calendar {
    fn around(&self, _at: jiff::Timestamp) -> Vec<meethook_session::Meeting> {
        Vec::new()
    }
}

/// Whether the run is attached to a person, as the two streams `enroll` and `record` actually
/// use.
///
/// A struct rather than two bools passed positionally, for the reason [`crate::EnrollArgs`] gives
/// for itself: adjacent bools transpose silently, and a transposed one here would open a
/// full-screen interface onto a pipe.
///
/// Not stderr. Narration goes to stdout, through `Lines::new(&mut io::stdout())` in [`enroll`],
/// and [`Terminal::identify`] asks its question with `println!` -- so stdout is the stream a
/// full-screen frame would have to fight over, and stderr says nothing about whether it could.
/// `record`'s line-based output is the same story: its status lines and its finish summary all
/// go to stdout.
///
/// Shared with `record` rather than duplicated there: "is this run attached to a person" is one
/// fact about the process, and reading `is_terminal()` twice in two modules is where the two
/// answers drift apart.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Tty {
    pub(crate) stdin: bool,
    pub(crate) stdout: bool,
}

impl Tty {
    /// What this process is actually attached to. The one line of this decision no test can
    /// decide, which is why it is the only thing in here that reads the process. Shared with
    /// `record` rather than re-read there: both presenters must answer the same question about
    /// the same two streams.
    pub(crate) fn current() -> Tty {
        Tty {
            stdin: io::stdin().is_terminal(),
            stdout: io::stdout().is_terminal(),
        }
    }

    /// Whether both ends are attached to a terminal: the only case a full-screen interface may
    /// open in. A pipe on either end keeps the run on its line output.
    ///
    /// Only `record` calls this, and only under its macOS-only presenter, so a non-macOS,
    /// non-test build never reaches it -- hence the same cfg as that call site, or clippy
    /// reports it dead.
    #[cfg(any(target_os = "macos", test))]
    pub(crate) fn is_attached(self) -> bool {
        self.stdin && self.stdout
    }
}

/// Which of `enroll`'s answerers a run gets.
///
/// Three distinct answerers: [`GivenName`], the line-based [`Terminal`], and the full-screen
/// [`Interface`]. Keeping the choice in its own type is what lets [`answerer`] state the rule
/// once and be tested against it without a terminal, while [`enroll`] does the constructing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Answerer {
    /// `--name`: the answer was given up front, so nothing is asked at all.
    Given,
    /// The line-based prompt: a question printed to stdout, an answer read from stdin.
    Prompt,
    /// The full-screen interface.
    Screen,
}

/// Which answerer a run gets, given `--name`, `--plain`, and what the streams are attached to.
///
/// The order is the rule, and it is deliberate:
///
/// 1. `--name` wins over everything. A name given up front is never shown the voice it lands
///    on, so there is no question to ask on any path and no interface to open.
/// 2. A pipe on *either* end is the line prompt. Both streams, not either: the prompt writes
///    the question and the snippets to stdout and reads the answer from stdin, so a run being
///    driven -- by CI, by a shell pipeline, by a subprocess -- must not write escape sequences
///    into a captured buffer, and must not wait for a keypress that a script cannot send.
/// 3. `--plain` is the explicit override, for somebody on a real terminal who wants the old
///    prompt back, or who needs the interface out of a reproduction.
///
/// A function rather than an inline `if` for the reason `meeting_line` is one: the rule is
/// then decidable in `cargo test` with no terminal in front of it.
fn answerer(named: bool, plain: bool, tty: Tty) -> Answerer {
    if named {
        Answerer::Given
    } else if !tty.stdin || !tty.stdout || plain {
        Answerer::Prompt
    } else {
        Answerer::Screen
    }
}

/// How many of a voice's lines this prompt shows before asking who it is.
///
/// Enough to hear a person in the words -- what they said, what they were asked -- without
/// turning a prompt into a page of transcript that hides the question at the bottom of it.
///
/// Here rather than in `meethook-enroll`, which hands over every snippet a voice has: this is a
/// fact about one screenful of scrollback, and so about *this* answerer. A frame that can scroll
/// takes a different number.
const SNIPPETS: usize = 3;

/// The interactive half of `enroll`: what a prompt looks like, and how a clip gets played.
///
/// Everything about *which* voice is asked about, and what an answer writes, is on the other
/// side of the `Interviewer` seam in `meethook-enroll`. What is left here needs a person in
/// front of it, so none of it is tested; keeping it this small is what makes that acceptable.
#[derive(Default)]
struct Terminal {
    clips: Clips,
}

impl Terminal {
    /// Plays a clip, reporting anything that stopped it under the snippets.
    fn play(&mut self, clip: &[f32]) {
        if clip.is_empty() {
            println!("    (no audio for this voice)");
            return;
        }
        if let Err(e) = self.clips.play(clip) {
            println!("    (could not play the clip: {e})");
        }
    }
}

impl Interviewer for Terminal {
    fn identify(&mut self, voice: &Voice<'_>) -> Answer {
        // An already-named voice is a different question -- "is this right", not "who is
        // this" -- and asking the second one with a name already on the screen invites the
        // user to type that name straight back in. The basis clause says which question it is.
        let (label, basis) = match voice.attribution {
            Attribution::Identified { name, similarity } => (
                name.as_str(),
                format!(", identified at {similarity:.2} confidence"),
            ),
            // No confidence to print, and saying so matters: this name is here because
            // somebody typed it, and it is recorded against this session rather than as a
            // reference, so it will not follow the person into the next meeting.
            Attribution::Assigned { name } => {
                (name.as_str(), ", named for this session".to_string())
            }
            // A guess is an open question, not an assertion: `is_named()` below is false for
            // it, so this asks "who is this" and Enter keeps the guess standing -- the same
            // epistemic status the transcript carries in the label's question mark.
            Attribution::Tentative { name, similarity } => (
                name.as_str(),
                format!(", tentatively {name} at {similarity:.2}"),
            ),
            Attribution::Unknown(label) => (label.as_str(), String::new()),
        };
        // The position sits right after the session id, at a fixed column: what it is for is
        // being findable by eye on every header, which a suffix after a variable-length speech
        // time would not be.
        println!(
            "\n{}  {}  {label} -- {} of speech{basis}",
            voice.session,
            voice.position,
            speech(voice.speech_seconds)
        );
        if voice.snippets.is_empty() {
            println!("    (nothing was transcribed for this voice)");
        }
        // Cut to `SNIPPETS` here rather than across the seam, so a voice with fifty lines still
        // leaves the question visible at the bottom of the screen.
        for snippet in voice.snippets.iter().take(SNIPPETS) {
            println!("    \"{}\"", snippet.text);
        }
        self.play(voice.clip);

        // Enter is `Answer::Skip` either way, and `Skip` writes nothing -- which is exactly
        // what keeping an identification means, so no new answer variant is needed.
        if voice.attribution.is_named() {
            print!(
                "Who is this? (name to correct, Enter to keep {}, Ctrl-D to stop) ",
                voice.attribution.label()
            );
        } else {
            print!("Who is this? (name, Enter to skip, Ctrl-D to stop) ");
        }
        // Without this the question sits in the buffer behind the answer.
        if io::stdout().flush().is_err() {
            return Answer::Quit;
        }

        // End of input is somebody stopping, not a failure: every name accepted so far is
        // already on disk, and so is the transcript it changed. Ctrl-C, which kills the
        // process outright rather than arriving here, is safe for the same reason.
        let mut line = String::new();
        match io::stdin().read_line(&mut line) {
            Ok(0) | Err(_) => Answer::Quit,
            Ok(_) if line.trim().is_empty() => Answer::Skip,
            // Never insists. This prompt reports what an answer did after the fact and shows no
            // cost before it, so a user typing here has not been shown the third voice an
            // override would cost -- the frame is the interface that has, and it is the one
            // that can set `anyway`.
            Ok(_) => Answer::Named {
                name: line.trim().to_string(),
                anyway: false,
            },
        }
    }
}

/// Validates positional ids before any filesystem work, so a typo fails immediately with a
/// message about the typo rather than as a confusing "not found" much later.
fn parse_session_ids(raw: &[String]) -> Result<Vec<SessionId>> {
    let mut ids = Vec::with_capacity(raw.len());
    for value in raw {
        match SessionId::parse(value) {
            Ok(id) => ids.push(id),
            Err(e) => bail!(e),
        }
    }
    Ok(ids)
}

#[cfg(test)]
mod tests {

    /// A writer that fails every write the way a closed pipe does.
    struct ClosedPipe;

    impl Write for ClosedPipe {
        fn write(&mut self, _: &[u8]) -> io::Result<usize> {
            Err(io::ErrorKind::BrokenPipe.into())
        }
        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }

    #[test]
    fn the_license_notices_cover_the_native_code_and_the_crates() {
        let text = THIRD_PARTY_LICENSES;
        assert!(text.starts_with("# Third-party licenses"));
        // Native code that is statically linked into a release, none of it visible to cargo.
        for native in [
            "ONNX Runtime",
            "MLX",
            "transcribe.cpp",
            "ggml",
            "Zstandard",
            "VoiceIsolatorMLX",
            "metal-cpp",
        ] {
            assert!(text.contains(native), "no notice for {native}");
        }
        // The Rust side, and that a real license text came with it rather than a bare name.
        assert!(text.contains("# Third-party licenses: Rust crates"));
        assert!(text.contains("- serde "), "no crate list");
        assert!(text.contains("Permission is hereby granted, free of charge"));
        assert!(text.contains("Apache License"));
        // Our own crates are meethook itself, not a third party.
        assert!(!text.contains("- meethook-transcribe "));
    }

    #[test]
    fn licenses_prints_the_whole_text_and_a_closed_pipe_is_not_an_error() {
        let mut out = Vec::new();
        write_licenses(&mut out, "notice text\n").unwrap();
        assert_eq!(out, b"notice text\n");
        write_licenses(&mut ClosedPipe, "notice text\n").unwrap();
    }
    use meethook_enroll::Interviewer;

    use super::{
        Answerer, Clips, EnrollReport, THIRD_PARTY_LICENSES, Terminal, Tty, answerer,
        write_licenses,
    };
    use std::io::{self, Write};

    /// Builds a session directory holding exactly `files`, each written as a placeholder.
    ///
    /// A placeholder is honest here and only here: this report opens `session.json` and
    /// `transcript.json` to test their presence and nothing else -- which is exactly what
    /// `classify` does -- so no bytes behind those names are ever read.
    fn placeholder_session(
        paths: &meethook_session::Paths,
        id: &str,
        files: &[&str],
    ) -> meethook_session::SessionPaths {
        let session = paths.session(&meethook_session::SessionId::parse(id).unwrap());
        std::fs::create_dir_all(session.dir()).unwrap();
        for file in files {
            std::fs::write(session.dir().join(file), b"placeholder").unwrap();
        }
        session
    }

    /// A real finalized WAV of `seconds` of silence, written through the public API.
    ///
    /// `write_clip` rather than `wav::create` because the latter takes a `hound::WavSpec` and
    /// `hound` is not a dependency of this crate: one fixture is not worth adding one. Mono 16 kHz
    /// float32 is 64 000 bytes of `data` a second, which is the arithmetic every caller below
    /// truncates and appends by.
    fn clip(path: &std::path::Path, seconds: f64) {
        let samples = vec![0.0f32; (seconds * 16_000.0) as usize];
        meethook_enroll::write_clip(path, &samples).unwrap();
    }

    /// The census, an orphan's whole block, and the two loss figures -- asserted rather than
    /// incidental.
    ///
    /// The numbers come out of the fixtures' own bytes, not out of a constant: a 1.0 s clip is
    /// 64 000 `data` bytes, so cutting 12 800 leaves the header declaring 0.2 s more than the file
    /// holds, and adding 6 400 leaves 0.1 s past what it declares. Both are read back out of the
    /// file's own `fmt ` chunk, which is the only place those seconds live.
    #[test]
    fn the_report_lists_every_session_and_says_what_each_one_became() {
        let root = tempfile::tempdir().unwrap();
        let paths = meethook_session::Paths::new(root.path());
        std::fs::create_dir_all(paths.sessions_dir()).unwrap();

        // Truncated after finalize, which is how a header comes to declare more than the file
        // holds, and appended to after finalize, which is the deterministic stand-in for what a
        // kill actually leaves: audio past the last checkpoint the header knows about.
        let truncated = placeholder_session(&paths, "20260809-052500", &[]);
        clip(&truncated.mic_wav(), 1.0);
        let mic = truncated.mic_wav();
        let mic_len = std::fs::metadata(&mic).unwrap().len();
        std::fs::OpenOptions::new()
            .write(true)
            .open(&mic)
            .unwrap()
            .set_len(mic_len - 12_800)
            .unwrap();
        clip(&truncated.speaker_wav(), 1.0);
        {
            use std::io::Write;
            let mut speaker = std::fs::OpenOptions::new()
                .append(true)
                .open(truncated.speaker_wav())
                .unwrap();
            speaker.write_all(&[0u8; 6_400]).unwrap();
        }
        // And the other shape of orphan: a directory where nothing reached disk at all.
        placeholder_session(&paths, "20260809-052600", &[]);
        placeholder_session(
            &paths,
            "20260809-052700",
            &["session.json", "transcript.json"],
        );
        placeholder_session(&paths, "20260809-052800", &["session.json"]);

        let mut out = Vec::new();
        super::sessions_report(&mut out, &paths).unwrap();
        let text = String::from_utf8(out).unwrap();

        assert_eq!(
            text,
            format!(
                concat!(
                    "4 session(s) in {dir}: 1 transcribed, 1 valid, 2 orphaned\n",
                    "\n",
                    "20260809-052500  orphaned\n",
                    "    no session.json: no transcript is possible.\n",
                    "    That file held the single clock both tracks share, so neither can be \
                     placed on a common timeline however much of either one plays.\n",
                    "    The mic track declares 0.2 s more audio than the file holds, and that \
                     part is not on disk.\n",
                    "    The speaker track holds 0.1 s past the end its header declares; a player \
                     that trusts that number stops there, so that part does not play.\n",
                    "    Nothing about this needs fixing: the audio that reached disk is kept as \
                     recorded.\n",
                    "20260809-052600  orphaned\n",
                    "    no session.json: no transcript is possible.\n",
                    "    That file held the single clock both tracks share, so neither can be \
                     placed on a common timeline however much of either one plays.\n",
                    "    The mic track never reached disk, so there is nothing to place on the \
                     timeline.\n",
                    "    The speaker track never reached disk, so there is nothing to place on the \
                     timeline.\n",
                    "    Nothing about this needs fixing: the audio that reached disk is kept as \
                     recorded.\n",
                    "20260809-052700  transcribed\n",
                    "20260809-052800  valid\n",
                ),
                dir = paths.sessions_dir().display(),
            )
        );
    }

    /// An absent `sessions/` and an empty one are the same answer, because that is how they reach
    /// the command. Exit 0 either way is the integration tests' claim; this one pins the line.
    #[test]
    fn a_root_with_no_sessions_names_the_directory_it_found_nothing_in() {
        for have_sessions_dir in [false, true] {
            let root = tempfile::tempdir().unwrap();
            let paths = meethook_session::Paths::new(root.path());
            if have_sessions_dir {
                std::fs::create_dir_all(paths.sessions_dir()).unwrap();
            }

            let mut out = Vec::new();
            super::sessions_report(&mut out, &paths).unwrap();
            assert_eq!(
                String::from_utf8(out).unwrap(),
                format!(
                    "no sessions under {} -- meethook record writes one\n",
                    paths.sessions_dir().display()
                ),
                "sessions dir created: {have_sessions_dir}"
            );
        }
    }

    /// A live recorder changes the wording and nothing else: the hedge once, every id still
    /// listed, and none of the claims an unfinished directory cannot support while it is being
    /// written. Then the guard is dropped and the blocks come back, so the test cannot pass by
    /// never having held the lock at all.
    #[test]
    fn a_live_recorder_is_said_once_and_no_directory_is_called_interrupted() {
        let root = tempfile::tempdir().unwrap();
        let paths = meethook_session::Paths::new(root.path());
        placeholder_session(&paths, "20260809-052500", &[]);
        placeholder_session(&paths, "20260809-052600", &[]);

        let guard = match meethook_session::RecordLock::acquire(&paths).unwrap() {
            meethook_session::Acquisition::Held(guard) => guard,
            meethook_session::Acquisition::Taken(holder) => {
                panic!("expected to hold the lock: {holder:?}")
            }
        };

        let mut out = Vec::new();
        super::sessions_report(&mut out, &paths).unwrap();
        let text = String::from_utf8(out).unwrap();
        assert_eq!(
            text.matches(meethook_session::recording_in_progress().as_str())
                .count(),
            1,
            "the hedge is said once, above the rows:\n{text}"
        );
        assert!(text.contains("20260809-052500  orphaned"), "{text}");
        assert!(text.contains("20260809-052600  orphaned"), "{text}");
        assert!(!text.contains("no transcript is possible"), "{text}");
        assert!(!text.contains("The mic track"), "{text}");
        assert!(!text.contains("The speaker track"), "{text}");

        drop(guard);
        let mut out = Vec::new();
        super::sessions_report(&mut out, &paths).unwrap();
        let text = String::from_utf8(out).unwrap();
        assert!(
            !text.contains(meethook_session::recording_in_progress().as_str()),
            "{text}"
        );
        assert_eq!(
            text.matches("no session.json: no transcript is possible.")
                .count(),
            2,
            "{text}"
        );
    }

    /// The note answers a question about the report's own content: with nothing here that could be
    /// a call in progress, saying it anyway would spend the reader's attention on a sentence that
    /// applies to nothing below it.
    #[test]
    fn a_live_recorder_says_nothing_when_no_directory_could_be_the_call() {
        let root = tempfile::tempdir().unwrap();
        let paths = meethook_session::Paths::new(root.path());
        placeholder_session(
            &paths,
            "20260809-052700",
            &["session.json", "transcript.json"],
        );
        placeholder_session(&paths, "20260809-052800", &["session.json"]);

        let guard = match meethook_session::RecordLock::acquire(&paths).unwrap() {
            meethook_session::Acquisition::Held(guard) => guard,
            meethook_session::Acquisition::Taken(holder) => {
                panic!("expected to hold the lock: {holder:?}")
            }
        };

        let mut out = Vec::new();
        super::sessions_report(&mut out, &paths).unwrap();
        let text = String::from_utf8(out).unwrap();
        assert_eq!(
            text,
            format!(
                "2 session(s) in {}: 1 transcribed, 1 valid, 0 orphaned\n\n\
                 20260809-052700  transcribed\n20260809-052800  valid\n",
                paths.sessions_dir().display()
            )
        );
        // Held across the whole run above: an early drop would make this pass by never having
        // been live at all.
        drop(guard);
    }

    /// The other half of why grouping is a full-screen feature: the line prompt never asks to be
    /// offered bundles, so the plain and headless prompts keep asking one question per voice and
    /// their composed output cannot move by a byte. The frame opts in for its own
    /// [`crate::screen`] test.
    #[test]
    fn a_run_without_a_composite_row_asks_one_voice_at_a_time() {
        let prompt = Terminal {
            clips: Clips::default(),
        };
        assert!(
            !prompt.accepts_fragment_groups(),
            "the line prompt has no row to stand in for a bundle"
        );
    }

    /// Every shape the two streams can be in, so a rule is asserted over all of them rather
    /// than at the one point a spot check happened to pick.
    const STREAMS: [Tty; 4] = [
        Tty {
            stdin: true,
            stdout: true,
        },
        Tty {
            stdin: true,
            stdout: false,
        },
        Tty {
            stdin: false,
            stdout: true,
        },
        Tty {
            stdin: false,
            stdout: false,
        },
    ];

    /// A terminal at both ends: the only shape a full-screen interface may be opened onto.
    const ATTACHED: Tty = Tty {
        stdin: true,
        stdout: true,
    };

    /// The whole of `--name`'s guarantee: it is answered up front on *every* combination of
    /// the other two inputs, so no stream shape and no flag can route it into an interface.
    #[test]
    fn a_name_given_up_front_is_never_asked_for_again() {
        for tty in STREAMS {
            for plain in [false, true] {
                assert_eq!(
                    answerer(true, plain, tty),
                    Answerer::Given,
                    "--name lost to plain={plain} {tty:?}"
                );
            }
        }
    }

    /// A pipe on either end is a run being driven rather than used: escape sequences would go
    /// into somebody's captured buffer, and a keypress the driver cannot send would be waited
    /// for. Both ends are checked because guarding only one is the usual way this goes wrong.
    #[test]
    fn a_pipe_on_either_end_is_the_line_prompt() {
        for tty in STREAMS {
            if tty == ATTACHED {
                continue;
            }
            assert_eq!(
                answerer(false, false, tty),
                Answerer::Prompt,
                "a full-screen interface was chosen for {tty:?}"
            );
        }
    }

    /// The override, which is the only reason the flag exists: a person at a real terminal
    /// asking for the plain prompt gets it.
    #[test]
    fn plain_forces_the_line_prompt_on_a_terminal() {
        assert_eq!(answerer(false, true, ATTACHED), Answerer::Prompt);
    }

    /// The arm that has nothing behind it yet, and the one assertion that would go quiet if
    /// somebody deleted it: without this, dropping the interactive decision entirely would
    /// still pass every other test in this file.
    #[test]
    fn a_terminal_with_no_flags_is_the_interactive_arm() {
        assert_eq!(answerer(false, false, ATTACHED), Answerer::Screen);
    }

    /// Every clause of the run summary is conditional on its own count, and each wording is
    /// what a user copies into an issue report -- including the denied-guess line, whose only
    /// producer is the full-screen reject answer no scripted answerer can give.
    #[test]
    fn the_summary_says_what_a_run_denied_and_stays_quiet_when_it_denied_nothing() {
        let mut out = Vec::new();
        super::run_summary(
            &mut out,
            &EnrollReport {
                named: 1,
                skipped: 2,
                refused: 1,
                denied: 3,
                ..Default::default()
            },
        )
        .unwrap();
        let text = String::from_utf8(out).unwrap();
        assert!(
            text.contains("\n1 named, 2 skipped, 0 session(s) passed over"),
            "{text}"
        );
        assert!(text.contains("1 answer(s) refused"), "{text}");
        assert!(text.contains("3 guess(es) denied"), "{text}");

        let mut quiet = Vec::new();
        super::run_summary(&mut quiet, &EnrollReport::default()).unwrap();
        let quiet = String::from_utf8(quiet).unwrap();
        assert!(!quiet.contains("denied"), "{quiet}");
        assert!(!quiet.contains("refused"), "{quiet}");
    }

    /// The off-macOS calendar seam, pinned at its source: whatever instant is asked about, the
    /// offer is empty and total -- which is why `meeting <id>` on Linux lists nothing and points
    /// at `--clear` instead of failing or guessing. Only this side makes the promise: the macOS
    /// implementation may legitimately find meetings, so the test holds here alone.
    #[cfg(not(target_os = "macos"))]
    #[test]
    fn off_macos_the_calendar_offers_nothing_for_any_instant() {
        // Local rather than at the module top: the test is gated out on macOS, where the
        // import would be unused.
        use meethook_enroll::MeetingSource;

        for at in [
            "2026-08-09T05:26:00Z",
            "2026-08-09T00:00:00Z",
            "2030-01-01T12:00:00Z",
        ] {
            let offered = super::Calendar.around(at.parse().unwrap());
            assert!(offered.is_empty(), "{at}");
        }
    }
}
