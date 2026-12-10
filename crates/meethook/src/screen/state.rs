//! The enrolment frame's state machine, with no terminal anywhere in it.
//!
//! Everything the full-screen interface *decides* is here: which voice the cursor is on, which
//! voice the user is steering toward, what has been typed into the filter, which candidate is
//! highlighted, which transcript line is selected, and what this run has already done to each
//! voice. It takes typed [`Event`]s and returns either "still going" or an
//! [`Answer`].
//!
//! There is deliberately no `ratatui` path in this file, no [`std::io::Write`], no clock, no
//! [`Preview`](meethook_enroll::Preview) and no I/O. That is not tidiness: the sibling module
//! `render` and the shell in `super` both need a person in front of them, and this is the part
//! that does not, so this is where the tests are. The absence of a `ratatui` import is what keeps
//! that honest.
//!
//! The cross-session [`Scan`](meethook_enroll::Scan) is the one thing here that came off a disk,
//! and it arrives as data that has already been gathered -- so the no-I/O claim stays literally
//! true: deriving who the highlighted candidate already is is arithmetic over a value somebody
//! else read, and it lives in the sibling module [`who`](super::who).
//!
//! # The invariant the whole design rests on
//!
//! [`Answer::Later`] is only ever returned in order to *reach* another voice. A deferral is safe
//! when the target is ahead of the current voice in this pass, because the answer that follows
//! keeps the pass alive. A deferral toward a target *behind* the current voice cannot be served
//! this pass and needs [`Screen::still_working`] to be true, or the session ends on the fixed
//! point in `enroll_session`'s pass loop.
//!
//! A target may also be a voice answered earlier in the run: [`Screen::steering_toward`] hands
//! it to the run, which puts that question back so the user decides it again with everything in
//! front of them. Still no store-a-decision path: the new name is an ordinary answer, and it
//! replaces the old one inside the run.
//!
//! There is deliberately **no** store-a-decision-for-another-voice path. It would be unusable:
//! the frame has no candidate list, no snippets and no consequence for a voice it was not asked
//! about, so there would be nothing for the user to decide *with*. Steering is the whole
//! mechanism, and saying so is what stops a later reader from adding the map.
//!
//! [`Answer::Leave`] is the one answer outside all of that: it ends the session outright rather
//! than deferring, so it neither sets a target nor depends on [`Screen::still_working`], and the
//! fixed point that bounds a steer does not bound it.

use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet};

use meethook_enroll::{
    Answer, Assertion, FragmentGroup, GroupConsequence, MeetingLabel, Position, Queued, Refusal,
    Resolution, Snippet, resolve,
};
use meethook_session::SessionId;
use meethook_transcribe::{Attribution, Resemblance};

use super::who::who;
pub(crate) use super::who::{Context, Who};

/// One voice as the frame needs it, projected off
/// [`Voice`](meethook_enroll::Voice) by the shell.
///
/// It exists so that the tests below can build a question without a session on disk: `Voice`
/// carries a [`Preview`](meethook_enroll::Preview) whose constructor is crate-private to
/// `meethook-enroll`, and a `Vec` of snippets and resemblances this module has no use for owning.
/// Borrowing throughout, so building one costs nothing per redraw.
pub struct VoiceView<'a> {
    pub session: &'a SessionId,
    /// The meeting this session was recorded during, as far as a terminal may see it -- or
    /// `None`, and then the frame reserves nothing for it. Crosses from
    /// [`Voice`](meethook_enroll::Voice) by projection rather than being re-read from
    /// `session.json` behind the seam's back.
    pub meeting: Option<&'a MeetingLabel>,
    pub position: Position,
    /// The "Unknown N" this voice was transcribed with -- the one handle that does not move when
    /// the voice is named, and so the only thing this module's state may be keyed on.
    pub number: &'a str,
    pub speech_seconds: f64,
    pub attribution: &'a Attribution,
    pub queue: &'a [Queued<'a>],
    pub snippets: &'a [Snippet<'a>],
    pub resembles: &'a [Resemblance],
    pub enrolled: &'a [&'a str],
    /// The bundles this session's quiet tail was built into -- or none, which is the common
    /// case rather than the exception: most sessions have no below-floor fragments close
    /// enough to fold together.
    ///
    /// Static membership, fresh resemblance: the handles are fixed when the queue is built so
    /// the pane's picture does not change shape while the questions move through them, and
    /// [`FragmentGroup::best`] is re-ranked against the database as it stands when the
    /// question is offered. What makes one of these render as a composite row at all is a
    /// liveness decision made against the queue's current attributions, not against this list.
    pub fragment_groups: &'a [FragmentGroup],
    /// The live members' handles of the bundle the question is about, in queue order -- or
    /// `None` when the question is about one voice.
    ///
    /// Read across the seam rather than re-derived from [`Self::fragment_groups`]: the run has
    /// already dropped whatever settled before the question formed, and the frame answering
    /// with a member set of its own would be a second source of truth about what the answer
    /// commits.
    pub bundle_members: Option<&'a [String]>,
    /// Whether there is audio to play. The clip itself is the shell's business, and a state
    /// machine holding a quarter of a megabyte of samples per redraw would be paying for nothing.
    ///
    /// The samples a [`Snippet`] carries are not the same trade: they are borrowed with the
    /// snippet's text rather than copied, so a slice of them costs the same pointers per
    /// redraw whether or not anything reads the audio.
    pub clip_is_empty: bool,
}

/// Whether printable keys are commands or text.
///
/// The enroll frame used to type every printable key into the filter, which is why every action
/// lived on a Ctrl chord. Typing is now a mode you enter on purpose, so the plain keys are free to
/// be the actions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Mode {
    #[default]
    Normal,
    Filter,
    /// Typing the name of somebody new. Like [`Mode::Filter`] printable keys are text, but Enter
    /// accepts the text as a new person instead of choosing the highlighted candidate.
    Name,
}

/// Which list the movement keys act on.
///
/// Defaults to the candidates: a question has just been put, and answering it is what the next
/// keys are for. The voice list is one `h` away, and the cursor already starts on the voice being
/// asked about.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Focus {
    Voices,
    #[default]
    Candidates,
}

/// How many rows a page key moves. A fixed step because the state machine knows nothing of the
/// terminal's height; half a page is half of it.
const PAGE: isize = 10;

/// What one key did: nothing the caller has to act on, or the answer to this voice.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Step {
    Waiting,
    Answered(Answer),
}

/// Every key this frame binds, as the thing it means rather than as the key that produced it.
///
/// Mapped from a `KeyEvent` in `super`, which is where the one part of that mapping no test can
/// decide -- the terminal -- lives. The mapping itself is unit-tested there, because a
/// `KeyEvent` is constructible without a terminal.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Event {
    /// Move the queue cursor, whichever pane has the focus.
    Up,
    Down,
    /// Work on the voice the queue cursor is on. A no-op when that is the voice being asked
    /// about, and otherwise the only thing that returns [`Answer::Later`].
    Select,
    /// Toggle whether the voice under the queue cursor counts as one person together with the
    /// other marked rows.
    ///
    /// A grouping rather than a decision: the mark stays inert until a member is asked about,
    /// at which point the whole group commits in one confirmation -- each member through the
    /// fixed-order path it would have taken alone. Rows decided this run cannot join, and the
    /// set is pruned on every arrival, so within any question every marked row is undecided.
    Mark,
    /// A character typed into the candidate filter.
    Filter(char),
    Backspace,
    ClearFilter,
    /// Move the candidate highlight, which is a separate pair of keys because typing goes to the
    /// filter.
    CandidateUp,
    CandidateDown,
    /// Answer with the highlighted candidate.
    Choose,
    /// Answer with the highlighted candidate even though it takes a name off another voice.
    ///
    /// Live only where that candidate's refusal is [`Refusal::Taken`], which is the only refusal
    /// an answer can override -- [`Answer::Named::anyway`] says why, and why a
    /// [`Refusal::Vetoed`] stays refused however the key is pressed.
    ///
    /// Its own key rather than [`Event::Choose`] doing double duty on a refused row. The two
    /// mean different things -- "that one" and "that one, and I know what it costs" -- and a
    /// single key would make the more consequential of them the one nobody chose, reachable by
    /// the same reflex as the harmless one. It is what makes the cost pane load-bearing: the
    /// frame prints which voice pays and what it loses before this key exists to be pressed.
    Anyway,
    /// Confirm the tentative guess the current voice carries: move the highlight onto the
    /// suggested name and answer with it through exactly the path Enter takes -- the same
    /// refusal gate, the same preview panes, the same insistence behind [`Event::Anyway`].
    ///
    /// Live only while the question is about a guessed fragment **and** the guess is still
    /// among the candidates the filter resolves. The second half is the seam this ticket keeps:
    /// a confirm that could not be reached by Tabbing to the guess and pressing Enter would be
    /// a second path into the same answer, and confirming must never drift from typing it. Its
    /// own key rather than Enter because Enter answers whichever candidate happens to be
    /// highlighted, and confirming a guess must mean "that one" regardless of where the
    /// highlight sits.
    Confirm,
    /// Refuse the tentative guess the current voice carries: the row goes back to the honest
    /// "Unknown N" its turns were written with, and the denial is written where a naming would
    /// have been, so every later run stops guessing the same name for the same voice.
    ///
    /// Live only while the question is about a guessed fragment. Deliberately independent of
    /// the filter, where [`Event::Confirm`] is not: refusing the guess the screen is showing is
    /// unambiguous even while the user is typing, whereas confirming is not -- which is why
    /// this key does not need the guess to be among the resolved candidates.
    Deny,
    /// Assert that the session's speaker track is one person, named with the highlighted
    /// candidate, and answer every voice in it with that name.
    ///
    /// Its own key because it is a different *scope* from every other answer here: `Choose` and
    /// `Anyway` decide one voice, `Skip` passes one over, and this one decides the whole session
    /// at once, outranking the queue and its gates alike -- a heard-at-once veto included, which
    /// is the refusal no answer overrides. The frame previews both numbers that decision carries
    /// -- how many voices it names, how many vetoes it overrides -- in the consequence pane
    /// before the key exists to be pressed, and the run it reaches is the same loop the headless
    /// flag reaches: one commit loop, two doors into it.
    Assert,
    /// Answer with the typed text as somebody new. Its own key, never the fallback for
    /// unrecognised text.
    NewPerson,
    /// Start typing a new person's name: printable keys go to [`Event::Filter`] and Enter sends
    /// [`Event::NewPerson`]. Keeps any text already typed into the filter.
    EnterName,
    /// Abandon the name being typed: clears the text and returns to normal mode.
    CancelName,
    /// Move the selected transcript line, which is also the row the pane scrolls to: one index,
    /// not a cursor and an offset.
    SnippetUp,
    SnippetDown,
    /// Play the clip. Handled by the shell, which is the only thing holding the samples; here for
    /// the sake of one total `match`.
    Play,
    /// Play the selected transcript line -- the footer's "line", and the row `SnippetUp` and
    /// `SnippetDown` move to. Handled by the shell for the same reason [`Event::Play`] is: the
    /// samples are the shell's, and this is here so the `match` over events stays total.
    PlaySnippet,
    Skip,
    /// Leave the rest of this session's voices and open the next meeting.
    ///
    /// The middle of the three scopes -- [`Skip`](Self::Skip) is one voice, this is the session,
    /// [`Quit`](Self::Quit) is the run -- and the one event that ends a session without
    /// deferring anything: [`Answer::Leave`] returns out of the pass loop rather than putting
    /// the voice back, so nothing here waits to be asked again.
    Leave,
    Quit,
    /// Start typing into the candidate filter: from here printable keys go to
    /// [`Event::Filter`] rather than meaning anything of their own. Also puts the focus on the
    /// candidates, which is the thing being narrowed.
    EnterFilter,
    /// Stop typing. The text stays, so the narrowed list stays; [`Event::ClearFilter`] is what
    /// takes it away.
    LeaveFilter,
    /// Move the focus between the voice list and the candidate pane. There are two, so next and
    /// previous land on the same pane; they are separate events only so the keys read naturally.
    FocusNext,
    FocusPrev,
    FocusVoices,
    FocusCandidates,
    /// One row up or down in whichever list has the focus.
    MoveUp,
    MoveDown,
    /// First and last row, a page and half a page, in whichever list has the focus.
    Top,
    Bottom,
    PageUp,
    PageDown,
    HalfUp,
    HalfDown,
    /// Open the key help. Handled by the shell, which owns the overlay; here for the sake of one
    /// total `match`.
    Help,
}

/// What answering one candidate would cost, as much of it as this module is allowed to see.
///
/// The seam that keeps [`Preview`](meethook_enroll::Preview) out of the state machine.
pub struct Cost {
    /// Why this candidate cannot be chosen, if it cannot. `Some` makes the row unavailable and
    /// unchoosable, and the reason is rendered beside it.
    pub refusal: Option<Refusal>,
    /// What choosing it would write, as the lines to show under the candidate list.
    pub summary: Vec<String>,
    /// What asserting one remote speaker with this name would do to the session -- the two
    /// numbers the commit reports -- or `None` where there is nothing to preview. The frame's
    /// door into the same run the headless flag has: [`Event::Assert`] answers with
    /// [`Answer::OneSpeaker`], and this is what the pane shows before the key is pressed.
    pub assertion: Option<Assertion>,
}

/// What answering with a name would do -- asked, never written.
///
/// A trait rather than a `Preview` because `Consequence`'s two state fields are crate-visible to
/// `meethook-enroll`: a `Consequence` cannot be constructed from this crate at all, so anything
/// taking one would be untestable here. `Refusal` and `Assertion` are fully public, which is
/// what makes [`Cost`] constructible in a test.
pub trait Costs {
    fn of(&self, name: &str) -> Cost;
    /// What naming a chosen group of voices -- the stable "Unknown N" handles the queue pane
    /// shows -- with one name would do, as the aggregate the commit reports.
    ///
    /// `None` where the name is not one or a member handle does not resolve to this session,
    /// on the blank-name precedent the library reaches with a different input. Required rather
    /// than defaulted so every implementation declares its stance: a fake that pretended the
    /// frame had no group door would make the group tests vacuous without saying so.
    fn group_of(&self, name: &str, members: &[&str]) -> Option<GroupConsequence>;
    /// What answering a library-formed bundle -- the below-floor fragments the run bundled
    /// into one question -- with one name would do, as the aggregate the commit reports.
    ///
    /// `None` where the name is blank or a member handle does not resolve to this session,
    /// on [`Self::group_of`]'s precedent. Required rather than defaulted for the reason
    /// `group_of` gives: a fake that pretended the frame had no bundle door would make the
    /// bundle tests vacuous without saying so.
    ///
    /// The difference from `group_of` is authority: a bundle carries none, so a member the
    /// run vetoes reads as refused here rather than overridden, and the preview the pane shows
    /// is the write the fan-out performs.
    fn fragment_group_of(&self, name: &str, members: &[&str]) -> Option<GroupConsequence>;
}

/// What this run did to a voice, which the session's own labels cannot say.
///
/// A voice named a moment ago already arrives with its new name on it, so this is not "what is
/// this voice called" -- it is "did the user deal with this row", which is the thing a queue pane
/// has to mark and nothing on the far side of the seam records.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mark {
    Answered,
    Skipped,
    /// Put back to reach another voice. Not a decision, and cleared the moment the voice comes
    /// round again.
    Deferred,
}

/// One queue row as a pane lists it.
pub struct Row {
    pub number: String,
    /// What it reads as now. Equal to `number` for a voice nothing has named.
    pub label: String,
    pub speech_seconds: f64,
    /// The similarity behind the label, for a voice the database identified. `None` for a voice
    /// nobody has named and for one named by hand, which has no similarity to report rather than
    /// a low one.
    pub similarity: Option<f32>,
    /// Whether the prompt floor would have held this voice back. Rendered under a separator
    /// rather than summarised as a count, because a user looking for their two-second fragment
    /// needs to see that it exists.
    pub below_floor: bool,
    pub mark: Option<Mark>,
    /// Whether the label is a marked guess rather than a naming: rendered as a `[guess]` tag
    /// beside the similarity, so a row the database claimed reads differently from one it named
    /// and from one nothing has said about.
    pub guess: bool,
    /// Whether the row counts as one person together with the other marked rows: the staged
    /// group, rendered beside the decision marks rather than instead of them.
    pub in_group: bool,
    /// Whether this is the voice the question is about.
    pub current: bool,
    /// How many fragments this row stands for, when it does: the bundle collapsed into its
    /// composite row, counted against the queue's current attributions so the number says what
    /// answering would commit. `None` for an ordinary voice.
    pub fragments: Option<usize>,
}

/// One enrolled person the user could answer with.
pub struct Candidate {
    /// The name **as `speakers.json` spells it**, which is what makes answering with it land on
    /// the person already there rather than beside them.
    pub name: String,
    /// How much this voice sounds like them, and how many recordings they hold. `None` for
    /// somebody reachable by typing but absent from the ranking -- a person all of whose stored
    /// recordings are a stale embedding dimension is exactly that, and is still real.
    pub similarity: Option<f32>,
    pub references: Option<usize>,
    /// Why this one cannot be chosen, if it cannot.
    pub refusal: Option<Refusal>,
}

/// Everything the frame draws, derived rather than stored.
pub struct View<'a> {
    pub session: &'a SessionId,
    /// Which meeting this session was recorded during, or that it carries none: the banner row
    /// above the panes is present exactly when this is `Some`, so an absent meeting costs the
    /// frame nothing at all.
    pub meeting: Option<&'a MeetingLabel>,
    pub position: Position,
    pub number: &'a str,
    /// The voice's label as it reads now -- a guess owns its allocated "Name?" rather than
    /// borrowing one, which is what makes this `Cow`.
    pub label: Cow<'a, str>,
    /// The tentative guess the current voice carries, without its mark -- `Some` exactly when
    /// the question is about a guessed fragment. The footer gates its two keys off this rather
    /// than re-reading the attribution, so advertisement and actuation cannot drift apart.
    pub guess: Option<&'a str>,
    pub speech_seconds: f64,
    pub rows: Vec<Row>,
    /// Index into [`View::rows`] of the queue cursor.
    pub cursor: usize,
    pub filter: &'a str,
    /// What the filter turned the typed text into, so a pane can say "nobody enrolled matches"
    /// rather than leaving an empty list unexplained.
    pub resolution: Resolution,
    pub candidates: Vec<Candidate>,
    /// Index into [`View::candidates`] of the highlight, or `None` when there are none.
    pub candidate: Option<usize>,
    /// What choosing the highlighted candidate would do.
    pub consequence: Vec<String>,
    /// What asserting one remote speaker with the highlighted name would do to the session, or
    /// `None` when there is no highlighted candidate: the pane's assertion line reads these two
    /// numbers off the same [`Assertion`] the commit reports from.
    pub assertion: Option<Assertion>,
    /// Who the highlighted candidate already is, across the sessions the scan could read. Owned
    /// like [`View::rows`] and [`View::candidates`] are, so the pane borrows nothing from the
    /// snapshot the shell is free to replace between frames.
    pub who: Who,
    /// What committing the staged group with the highlighted name would do -- or `None` when
    /// nothing is marked or nothing is highlighted: the pane's group lines read these numbers
    /// off the same [`GroupConsequence`] the commit reports from. Borrowed from the memo the
    /// way [`View::status`] borrows from the screen, which is safe for the reason `status`
    /// already relies on: the memo is cleared only between questions, never mid-frame.
    ///
    /// Suppressed while a bundle question is open: the bundle preview is the operation the
    /// user is about to perform, and one preview owns the pane rather than two sharing it.
    pub group: Option<&'a GroupConsequence>,
    /// What answering the bundle question with the highlighted name would do -- or `None`
    /// when the question is not a bundle or nothing is highlighted. The pane's bundle lines
    /// read these numbers off the same [`GroupConsequence`] the fan-out reports from, borrowed
    /// from the same memo [`View::group`] is.
    pub bundle: Option<&'a GroupConsequence>,
    /// Every snippet, with the pane scrolled to [`View::snippet`].
    pub snippets: &'a [Snippet<'a>],
    /// Index into [`View::snippets`] of the selected line -- the row the pane marks, the row at
    /// the top of it, and the line [`Event::PlaySnippet`] would play. Always the same index
    /// [`Screen::selected`] returns, because both come off `selected_index`.
    pub snippet: usize,
    pub clip_is_empty: bool,
    pub mode: Mode,
    pub focus: Focus,
    /// One line about what just happened -- a clip that would not play, a voice that turned out
    /// not to be reachable. Cleared by the next key.
    pub status: Option<&'a str>,
}

impl View<'_> {
    /// The candidate under the highlight, or `None` where there are none.
    ///
    /// [`View::candidate`] is an index into [`View::candidates`] and every pane that cares about
    /// the highlighted row -- its consequence, who it already is, whether the footer can offer
    /// the override -- wants the candidate rather than the index. One lookup so those panes
    /// cannot come to disagree about which row is highlighted.
    pub fn highlighted(&self) -> Option<&Candidate> {
        self.candidates.get(self.candidate?)
    }
}

/// The frame's whole state, keyed on "Unknown N" throughout.
///
/// Keyed on the number and never on the label, because a label moves the moment its voice is
/// named, and never on the cluster id, which is deliberately unreachable from this side of the
/// seam.
#[derive(Default)]
pub struct Screen {
    /// Which session the state below is about. Load-bearing: a multi-session run reuses one
    /// `Screen` across sessions, and a cursor left on session A's row 7 must not select session
    /// B's row 7.
    session: Option<SessionId>,
    cursor: usize,
    /// The "Unknown N" the user is steering toward, if any. `Some` is exactly the condition
    /// under which a pass producing no answer is not a finished session.
    target: Option<String>,
    /// Which voices have been offered since `target` was set. What bounds the steering: a target
    /// that is not in this pass at all -- a voice `--voice` narrowed away, or one an earlier
    /// answer in this run has already named -- would otherwise be waited for forever.
    awaited: BTreeSet<String>,
    filter: String,
    candidate: usize,
    /// Which transcript line is selected: the row the pane marks and the line the play-the-line
    /// key hands over. Unclamped here and clamped on the way out by
    /// [`Screen::selected_index`], which is the only place that knows how many lines this voice
    /// actually has.
    snippet: usize,
    decided: BTreeMap<String, Mark>,
    /// The voices whose answer was a plain single naming -- the only answer the run can take
    /// back, see [`Screen::steering_toward`]. A voice answered in a group, a bundle, as the one
    /// remote speaker, or by refusing a guess is `Answered` in `decided` and absent here, which
    /// is how Enter on its row says why it cannot be reopened. A bundle with one member left
    /// still counts as a bundle: the engine says so through `bundle_members`.
    named_solo: BTreeSet<String>,
    /// Whether the question on screen is a voice answered earlier and reopened. Set on arrival
    /// and read by Skip, which keeps the earlier answer rather than recording a skip.
    reopened: bool,
    /// The one-line reminder that this question is a reopened voice: what it is called now and
    /// what the keys do. Shown wherever `status` would be, and outranked by it.
    reopen_hint: Option<String>,
    /// The voices the user has staged as one person, keyed by the stable "Unknown N" handle --
    /// the same keying and lifetime as `decided`: it persists across questions within the
    /// session and is wiped by the session-change reset.
    ///
    /// A grouping, not a decision: each member commits individually through the existing
    /// fixed-order path when a member is asked about, so nothing here defers a write. Pruned on
    /// every arrival so that within any question every marked row is undecided this run, and
    /// consumed entirely when a group answer is built -- the frame never sees commit outcomes,
    /// so retaining the marks would re-offer an already-committed group on the next question.
    group: BTreeSet<String>,
    /// Memo for [`Costs::of`], keyed by name and **cleared on every arrival**. One `Costs::of` is
    /// a database clone and two full labellings of the session, and the database moves after every
    /// accepted answer, so a memo outliving one question would be stale as well as expensive.
    /// That clearing is the whole reason this is keyed by name rather than by (voice, name).
    costs: BTreeMap<String, Cost>,
    /// Memo for [`Costs::group_of`] and [`Costs::fragment_group_of`], keyed by candidate name
    /// and **cleared on every arrival**, for the reason the cost memo gives: the database moves
    /// after every accepted answer, so a preview taken against the old database would be stale
    /// as well as expensive -- and one `group_of` is N clone pairs and 2N labellings,
    /// acceptable once per distinct candidate name and never per keystroke. The name alone keys
    /// the memo only while the member set is fixed, so a mark toggle clears it too: marks are
    /// placed while the question is open, and a preview computed against a smaller group would
    /// understate what the commit would do.
    ///
    /// Sharing one memo between the two doors is safe because within any question at most one
    /// of them is consulted: a bundle question refuses marking and routes every answering key
    /// to the bundle path first, and a solo question never reaches the bundle path at all.
    groups: BTreeMap<String, Option<GroupConsequence>>,
    /// The live members of the bundle the question is about, in queue order -- or `None` when
    /// the question is about one voice.
    ///
    /// Set from [`VoiceView::bundle_members`] on every arrival, which is what clears it: an
    /// answer consumes the question it was formed for, and the next arrival says whether the
    /// next question is a bundle too. Owned rather than borrowed because the answer outlives
    /// the view it came from: the event loop hands back an [`Answer`] the shell feeds to the
    /// run after this frame has gone, and the bundle's members ride in it.
    bundle: Option<Vec<String>>,
    status: Option<String>,
    /// Whether printable keys type into the filter. Only the key map reads it to choose a context;
    /// the state machine itself acts on whatever event it is handed.
    mode: Mode,
    focus: Focus,
}

/// One row the queue pane renders: one voice, or a still-open bundle collapsed into its
/// composite row at the position of its first member.
struct DisplayRow<'a> {
    /// Index into [`VoiceView::queue`] of the voice this row stands for -- the bundle's first
    /// member for a composite.
    queue: usize,
    /// The bundle this row collapses, or `None` for an ordinary voice.
    bundle: Option<&'a FragmentGroup>,
}

/// The queue as the pane renders it, with each still-open bundle folded into its composite
/// row.
///
/// A bundle folds while at least two of its members still read as unnamed: the moment a
/// member settles through any door -- this question's own answer included -- the rows come
/// back as themselves, labelled, which is the feedback that the naming landed. The fold is
/// decided against the attributions the queue carries now rather than the bundles' static
/// membership, because those are the live set the question actually covers: a member named
/// earlier in the run left the bundle when it was answered, and the composite must not keep
/// counting it. A denial reads back as unnamed from this side and would count one too high;
/// the run's fan-out skips settled members anyway, so the write stays correct where the row's
/// number does not.
///
/// Every caller agrees on the layout because they all come through here: the cursor is an
/// index into the result rather than into the queue, and a cursor indexing the queue would
/// point past the fold the moment a bundle closed up above it.
fn display_rows<'a>(view: &'a VoiceView<'a>) -> Vec<DisplayRow<'a>> {
    let by_handle: BTreeMap<&str, &Queued<'_>> =
        view.queue.iter().map(|row| (row.number, row)).collect();
    // Which bundles still stand, keyed by the member their composite sits on: the first,
    // whose handle the row keeps. Two or more members reading as unnamed is the whole test --
    // the same unsettledness the run decides the live set by, as far as this side can see it.
    let mut standing: BTreeMap<&str, &FragmentGroup> = BTreeMap::new();
    for group in view.fragment_groups {
        let live = group
            .members
            .iter()
            .filter(|handle| {
                by_handle
                    .get(handle.as_str())
                    .is_some_and(|row| matches!(row.attribution, Attribution::Unknown(_)))
            })
            .count();
        if live >= 2 {
            standing.insert(
                group
                    .members
                    .first()
                    .expect("two or more by construction")
                    .as_str(),
                group,
            );
        }
    }
    // Queue order is the order the bundles' members were collected in, so folding on the
    // first member hides exactly the rows after it; components are disjoint, so a member
    // never belongs to two folds.
    let mut hidden = BTreeSet::new();
    let mut rows = Vec::with_capacity(view.queue.len());
    for (index, row) in view.queue.iter().enumerate() {
        if hidden.contains(row.number) {
            continue;
        }
        match standing.get(row.number) {
            Some(group) => {
                for rest in &group.members[1..] {
                    hidden.insert(rest.as_str());
                }
                rows.push(DisplayRow {
                    queue: index,
                    bundle: Some(group),
                });
            }
            None => rows.push(DisplayRow {
                queue: index,
                bundle: None,
            }),
        }
    }
    rows
}

impl Screen {
    /// What to do about a voice the run has just offered, before any event loop runs.
    ///
    /// `Some` is the interface deferring the question on its own: the user is steering toward
    /// another voice, so this one goes back in the queue untouched. `None` means the caller
    /// should draw and take keys, with the cursor snapped to this voice's row.
    ///
    /// Resets everything when the session changes, and clears both cost memos every time, for
    /// the reasons those fields give.
    pub fn arrive(&mut self, view: &VoiceView<'_>) -> Option<Answer> {
        if self.session.as_ref() != Some(view.session) {
            let session = view.session.clone();
            *self = Screen {
                session: Some(session),
                ..Screen::default()
            };
        }
        self.costs.clear();
        self.groups.clear();
        self.reopened = false;
        self.reopen_hint = None;
        // Reassigned rather than cleared-and-maybe-set: a session with no bundles arrives
        // with `None`, and the previous question's members must not outlive its question.
        self.bundle = view.bundle_members.map(|members| members.to_vec());

        match self.target.as_deref() {
            // Reached. Whatever the user was steering toward is now the question, so the steering
            // is over and a pass that produces no answer from here really is a finished session.
            Some(number) if number == view.number => {
                self.target = None;
                self.awaited.clear();
                // The run offers a settled voice again only because the user pointed at it, and
                // the row it was pointed from was marked answered: both are true on arrival
                // here and on no other path.
                self.reopened = self.decided.get(view.number) == Some(&Mark::Answered)
                    && self.named_solo.contains(view.number);
            }
            // Not reached, and the queue has come round to a voice already offered since the
            // target was set -- so the target is not in this pass at all and no number of further
            // passes will produce it. Abandon the steering rather than defer forever; the loop's
            // fixed point is only bounded by `still_working` going false.
            Some(_) if self.awaited.contains(view.number) => {
                let lost = self.target.take().unwrap_or_default();
                self.awaited.clear();
                self.status = Some(format!(
                    "{lost} is not among this session's questions, so the cursor stayed here"
                ));
            }
            Some(_) => {
                self.awaited.insert(view.number.to_string());
                self.decided.insert(view.number.to_string(), Mark::Deferred);
                return Some(Answer::Later);
            }
            None => {}
        }

        // A filter, a candidate highlight and a line selection are all about the voice that was on
        // the screen, so none of them survives the question changing.
        self.filter.clear();
        self.mode = Mode::Normal;
        self.focus = Focus::default();
        self.candidate = 0;
        self.snippet = 0;
        if self.reopened {
            self.reopen_hint = Some(format!(
                "answered as {} - choose another name to change it, Skip keeps it",
                view.attribution.label()
            ));
        }
        self.decided.remove(view.number);
        // A row answered or skipped this run can no longer join the group, and the invariant the
        // group answer relies on -- every marked row undecided within this question -- holds only
        // while this runs after the mark is removed above.
        self.group
            .retain(|handle| !self.decided.contains_key(handle));
        // Onto the row the question renders as: its own row for a solo question, and the
        // composite for a bundle question whose anchor is anywhere inside the fold -- the
        // containment half is what covers the rare arrival where the built-time first member
        // settled elsewhere and the anchor sits behind it.
        self.cursor = display_rows(view)
            .iter()
            .position(|row| {
                row.bundle
                    .is_some_and(|group| group.members.iter().any(|member| member == view.number))
                    || view
                        .queue
                        .get(row.queue)
                        .is_some_and(|queued| queued.number == view.number)
            })
            .unwrap_or(0);
        None
    }

    /// Whether the user is mid-steer, and so whether a pass that produced no answer is a finished
    /// session.
    ///
    /// This is [`Interviewer::still_working`](meethook_enroll::Interviewer::still_working) from
    /// this side. It goes false the moment the target is reached or abandoned, which is what
    /// bounds the loop.
    pub fn still_working(&self) -> bool {
        self.target.is_some()
    }

    /// The voice the user is steering toward, for the run to put back in the queue if it was
    /// answered earlier. See
    /// [`Interviewer::steering_toward`](meethook_enroll::Interviewer::steering_toward).
    pub fn steering_toward(&self) -> Option<String> {
        self.target.clone()
    }

    /// Something the frame has to say about what just happened, shown until the next key.
    pub fn say(&mut self, message: String) {
        self.status = Some(message);
    }

    /// Takes back whatever was last [`said`](Screen::say), for a key that has now succeeded where
    /// it previously failed.
    ///
    /// The counterpart to `say` because the status line is otherwise cleared only by
    /// [`answer`](Screen::answer), and the keys handled outside the state machine -- playback --
    /// never reach one. Without this, a failed play leaves its sentence on the footer underneath a
    /// subsequent successful one.
    pub fn hush(&mut self) {
        self.status = None;
    }

    /// Acts on one key, and says whether that answered the question.
    pub fn answer(&mut self, view: &VoiceView<'_>, event: Event, costs: &dyn Costs) -> Step {
        self.status = None;
        match event {
            Event::Up => {
                self.cursor = self.cursor.saturating_sub(1);
            }
            Event::Down => {
                // The rows the pane renders, not the queue: a fold above the cursor would
                // otherwise let it wander onto a row that is not drawn.
                let last = display_rows(view).len().saturating_sub(1);
                self.cursor = (self.cursor + 1).min(last);
            }
            Event::Select => {
                // The cursor indexes the rendered rows, so through them to the voice: a
                // composite steers to its first member's handle, which is the anchor the run
                // offers for the bundle.
                let rows = display_rows(view);
                let Some(display) = rows.get(self.cursor) else {
                    return Step::Waiting;
                };
                let Some(row) = view.queue.get(display.queue) else {
                    return Step::Waiting;
                };
                if self.decided.get(row.number) == Some(&Mark::Answered)
                    && !self.named_solo.contains(row.number)
                {
                    // Answered together with other voices, or by refusing a guess. Taking that
                    // answer back for one voice would leave the rest of it standing.
                    self.status = Some(format!(
                        "{} was answered as part of a group or an assertion, so it cannot be reopened",
                        row.number
                    ));
                    return Step::Waiting;
                }
                if row.number == view.number {
                    // Already the question. Nothing to defer, and returning `Later` here would
                    // put the voice back only to be asked about it again.
                    return Step::Waiting;
                }
                self.target = Some(row.number.to_string());
                self.awaited.clear();
                self.awaited.insert(view.number.to_string());
                self.decided.insert(view.number.to_string(), Mark::Deferred);
                return Step::Answered(Answer::Later);
            }
            Event::Mark => {
                let rows = display_rows(view);
                let Some(display) = rows.get(self.cursor) else {
                    return Step::Waiting;
                };
                let Some(row) = view.queue.get(display.queue) else {
                    return Step::Waiting;
                };
                if self.bundle.is_some() {
                    // The question is about the whole bundle, and staging one of its members
                    // apart from the rest would answer a question the run does not ask. The
                    // bundle commits as one name either way; the mark has nothing to add.
                    self.status = Some(
                        "these fragments are one question, so they cannot be marked".to_string(),
                    );
                    return Step::Waiting;
                }
                if display.bundle.is_some() {
                    // A composite row standing in for a solo question folds two or more live
                    // members, and marking it would stage only the anchor -- a one-member
                    // group, which is a plain naming wearing a group's key. The individual
                    // rows come back once the bundle settles; until then there is nothing
                    // separable to mark.
                    self.status = Some(format!(
                        "{number} stands for several fragments asked about together, so it cannot be marked",
                        number = row.number
                    ));
                    return Step::Waiting;
                }
                if self.group.contains(row.number) {
                    // Toggling off is silent: the suffix leaving the row is the feedback.
                    // Every cached preview was computed against a bigger group.
                    self.group.remove(row.number);
                    self.groups.clear();
                    return Step::Waiting;
                }
                match self.decided.get(row.number) {
                    // A row already dealt with this run cannot join: the mark stays inert until
                    // a member is asked about, and a decided row is never asked about again.
                    Some(Mark::Answered) => {
                        self.status = Some(format!(
                            "{number} was answered in this run, so it cannot be marked",
                            number = row.number
                        ));
                        return Step::Waiting;
                    }
                    Some(Mark::Skipped) => {
                        self.status = Some(format!(
                            "{number} was skipped in this run, so it cannot be marked",
                            number = row.number
                        ));
                        return Step::Waiting;
                    }
                    // Deferred is documented as "not a decision", and a deferred row comes
                    // round again, so it may join like any undecided one.
                    Some(Mark::Deferred) | None => {}
                }
                // Toggle on inserts silently: the suffix appearing on the row is the feedback.
                self.group.insert(row.number.to_string());
                // Every cached preview was computed against a smaller group.
                self.groups.clear();
            }
            Event::Filter(c) => {
                self.filter.push(c);
                self.candidate = 0;
            }
            Event::Backspace => {
                self.filter.pop();
                self.candidate = 0;
            }
            Event::ClearFilter => {
                self.filter.clear();
                self.candidate = 0;
            }
            Event::CandidateUp => {
                self.candidate = self.candidate.saturating_sub(1);
            }
            Event::CandidateDown => {
                let last = self.candidates(view).len().saturating_sub(1);
                self.candidate = (self.candidate + 1).min(last);
            }
            Event::Choose => {
                // Enter means "this row" in whichever list has the focus: on the voice list,
                // away from the voice being asked about, it goes back to work on that voice.
                if self.mode == Mode::Normal && self.focus == Focus::Voices {
                    let rows = display_rows(view);
                    let elsewhere = rows
                        .get(self.cursor)
                        .and_then(|display| view.queue.get(display.queue))
                        .is_some_and(|row| row.number != view.number);
                    if elsewhere {
                        return self.answer(view, Event::Select, costs);
                    }
                }
                let Some((name, refusal)) = self.chosen(view, costs) else {
                    // Unrecognised text, or nothing enrolled at all. Deliberately nothing: the
                    // only way to create somebody is the key that says so.
                    return Step::Waiting;
                };
                return self.answer_named(view, name, refusal, costs);
            }
            Event::Anyway => {
                let Some((name, refusal)) = self.chosen(view, costs) else {
                    return Step::Waiting;
                };
                // The bundle answer carries no insist flag and no veto authority either: a
                // refusal that keeps a member out of the bundle stays out however insistent
                // the key is, and a candidate nothing refuses is answered by Enter. Nothing
                // on a bundle question, in either direction -- the mirror of the library,
                // which honours every per-member refusal on the fan-out.
                if self.bundle.is_some() {
                    return Step::Waiting;
                }
                // The group answer carries no insist flag and a `Taken` refusal is never
                // overridable, so on a marked anchor insisting adds nothing: the same commit,
                // through the same gate.
                if self.group.contains(view.number) {
                    return self.commit_group(view, name, costs);
                }
                // Nothing on a row this key cannot help with, in either direction: a candidate
                // nothing refuses is answered by Enter and not by insisting, and the
                // heard-at-once veto is refused however insistent the answer is -- the library
                // enforces that second half too, and this mirror is what keeps the frame from
                // offering a key the library would then refuse.
                if !matches!(refusal, Some(Refusal::Taken { .. })) {
                    return Step::Waiting;
                }
                self.decided.insert(view.number.to_string(), Mark::Answered);
                self.named_solo.insert(view.number.to_string());
                return Step::Answered(Answer::Named { name, anyway: true });
            }
            Event::Confirm => {
                // A guess to confirm lives on the voice the question is about; nothing
                // guessed means nothing to confirm, and the footer does not advertise the
                // key there either.
                let Attribution::Tentative { name, .. } = view.attribution else {
                    return Step::Waiting;
                };
                // The guess must still be among the candidates the filter resolves: a confirm
                // that could not be reached by Tabbing to the guess and pressing Enter would
                // be a second path into the same answer, and that is the drift the ticket
                // forbids.
                let Some(index) = self
                    .candidates(view)
                    .iter()
                    .position(|candidate| candidate.as_str() == *name)
                else {
                    return Step::Waiting;
                };
                // Onto the guess, so the cost and consequence panes preview what the confirm
                // commits, and a subsequent `o` insists on the guess rather than whatever
                // happened to be highlighted.
                self.candidate = index;
                // From here it is Enter verbatim: the same lookup, the same tail.
                let Some((answer, refusal)) = self.chosen(view, costs) else {
                    return Step::Waiting;
                };
                return self.answer_named(view, answer, refusal, costs);
            }
            Event::Deny => {
                // Nothing guessed to refuse on this voice; the footer does not advertise the
                // key there either.
                let Attribution::Tentative { name, .. } = view.attribution else {
                    return Step::Waiting;
                };
                // A decision, not a deferral: the row settles like every settling answer, and
                // the queue's pass-over gate counts it as answered from here on.
                if self.group.contains(view.number) {
                    // Settling takes the row out of the staging: the group answer enumerates
                    // its members by number alone, so a denied row left standing would be
                    // named again by a commit from another anchor -- the one-member case of
                    // the staleness Assert already clears for the whole group.
                    self.group.remove(view.number);
                    // Every cached preview was computed against a bigger group.
                    self.groups.clear();
                }
                self.decided.insert(view.number.to_string(), Mark::Answered);
                return Step::Answered(Answer::Deny { name: name.clone() });
            }
            Event::Assert => {
                let Some((name, _)) = self.chosen(view, costs) else {
                    // No highlighted candidate is nothing to assert with: the run would
                    // normalise the same text away, so there is no answer to give it.
                    return Step::Waiting;
                };
                // Refusal-blind on purpose, and the one key that says so in its own right:
                // the assertion outranks the queue and its gates alike, a heard-at-once veto
                // included, which is exactly what the cost pane's assertion line previews --
                // how many voices it names and how many vetoes it overrides. Choosing the
                // voice *this question* is about is refused beside this; naming the whole
                // track is not, because it never asks about any of them.
                // The assertion claims the whole track, which supersedes any staging: whatever
                // the user had marked goes unanswered, so the marks go with it.
                self.group.clear();
                self.decided.insert(view.number.to_string(), Mark::Answered);
                return Step::Answered(Answer::OneSpeaker(name));
            }
            Event::NewPerson => {
                let typed = self.filter.trim();
                if typed.is_empty() {
                    return Step::Waiting;
                }
                let name = typed.to_string();
                if let Some(members) = self.bundle.clone() {
                    // A typed name is a person nothing holds yet, so no refusal gate stands in
                    // the way -- the reasoning the staged-group arm gives -- and the bundle
                    // commits as a whole through the fan-out.
                    self.decided.insert(view.number.to_string(), Mark::Answered);
                    self.bundle = None;
                    return Step::Answered(Answer::FragmentGroup { name, members });
                }
                if self.group.contains(view.number) {
                    // A typed name is a person nothing holds yet, so no refusal gate stands in
                    // the way -- none today, none added -- and the group commits as a whole.
                    let members = self.group_handles(view);
                    self.decided.insert(view.number.to_string(), Mark::Answered);
                    self.group.clear();
                    return Step::Answered(Answer::Group { name, members });
                }
                self.decided.insert(view.number.to_string(), Mark::Answered);
                self.named_solo.insert(view.number.to_string());
                return Step::Answered(Answer::Named {
                    name,
                    anyway: false,
                });
            }
            Event::SnippetUp => {
                self.snippet = self.snippet.saturating_sub(1);
            }
            Event::SnippetDown => {
                // Clamped so that the last snippet can be selected and no further. Clamping is
                // how the out-of-range case is defined out of existence rather than
                // bounds-checked at every use.
                let last = view.snippets.len().saturating_sub(1);
                self.snippet = (self.snippet + 1).min(last);
            }
            // The shell holds the samples, so it intercepts both of these before the state
            // machine sees them. Here so that the `match` is total and adding a key cannot
            // silently do nothing.
            Event::Play | Event::PlaySnippet => {}
            Event::Skip => {
                if self.group.contains(view.number) {
                    // Skipping settles the row too, so it leaves the staging for the reason
                    // the denial gives: a skipped row left standing would ride along in a
                    // later group commit.
                    self.group.remove(view.number);
                    // Every cached preview was computed against a bigger group.
                    self.groups.clear();
                }
                // A reopened voice keeps the answer it had: skipping it is declining to change
                // it, not recording that it went unanswered.
                let mark = if self.reopened {
                    Mark::Answered
                } else {
                    Mark::Skipped
                };
                self.decided.insert(view.number.to_string(), mark);
                return Step::Answered(Answer::Skip);
            }
            // No mark and no touching `target` or `awaited`: this session is never drawn again,
            // and `arrive` resets the whole `Screen` when the session changes. A [`Mark`]
            // nothing can render would be state that exists to be believed and never read.
            //
            // `still_working` is already false here rather than being cleared: whenever a steer
            // is outstanding, `arrive` defers without drawing, so a key is only ever read with
            // no target set.
            Event::Leave => return Step::Answered(Answer::Leave),
            Event::Quit => return Step::Answered(Answer::Quit),
            Event::EnterFilter => {
                self.mode = Mode::Filter;
                self.focus = Focus::Candidates;
            }
            Event::LeaveFilter => self.mode = Mode::Normal,
            Event::EnterName => {
                self.mode = Mode::Name;
                self.focus = Focus::Candidates;
            }
            Event::CancelName => {
                self.mode = Mode::Normal;
                self.filter.clear();
                self.candidate = 0;
            }
            Event::FocusNext | Event::FocusPrev => {
                self.focus = match self.focus {
                    Focus::Voices => Focus::Candidates,
                    Focus::Candidates => Focus::Voices,
                };
            }
            Event::FocusVoices => self.focus = Focus::Voices,
            Event::FocusCandidates => self.focus = Focus::Candidates,
            // The two single-row events, aimed by the focus. `Up`/`Down` stay as the queue cursor
            // and `CandidateUp`/`CandidateDown` as the highlight, for the keys that mean one of
            // them whichever pane is focused (filter mode moves the highlight, always).
            Event::MoveUp | Event::MoveDown => {
                let down = event == Event::MoveDown;
                let aimed = match (self.focus, down) {
                    (Focus::Voices, false) => Event::Up,
                    (Focus::Voices, true) => Event::Down,
                    (Focus::Candidates, false) => Event::CandidateUp,
                    (Focus::Candidates, true) => Event::CandidateDown,
                };
                return self.answer(view, aimed, costs);
            }
            Event::Top => self.shift(view, isize::MIN),
            Event::Bottom => self.shift(view, isize::MAX),
            Event::PageUp => self.shift(view, -PAGE),
            Event::PageDown => self.shift(view, PAGE),
            Event::HalfUp => self.shift(view, -PAGE / 2),
            Event::HalfDown => self.shift(view, PAGE / 2),
            // The shell owns the overlay.
            Event::Help => {}
        }
        Step::Waiting
    }

    /// Moves the cursor of the focused list by `by` rows, clamped to the list. The extremes
    /// (`isize::MIN`, `isize::MAX`) are how the first and last row are reached.
    fn shift(&mut self, view: &VoiceView<'_>, by: isize) {
        let len = match self.focus {
            Focus::Voices => display_rows(view).len(),
            Focus::Candidates => self.candidates(view).len(),
        };
        let last = len.saturating_sub(1);
        let slot = match self.focus {
            Focus::Voices => &mut self.cursor,
            Focus::Candidates => &mut self.candidate,
        };
        let moved = (*slot).min(last) as isize;
        *slot = moved.saturating_add(by).clamp(0, last as isize) as usize;
    }

    /// What answering with a resolved name does -- or whether it may not.
    ///
    /// Shared by [`Event::Choose`] and [`Event::Confirm`]: confirming a guess is Enter after
    /// Tabbing to it, so the two must provably never disagree about what the same row commits
    /// -- the group routing, the refusal gate, the mark and the answer itself. The one thing
    /// this tail does not share is how the name got there: Enter resolves whichever candidate
    /// is highlighted, and confirm has just moved the highlight onto the guess.
    fn answer_named(
        &mut self,
        view: &VoiceView<'_>,
        name: String,
        refusal: Option<Refusal>,
        costs: &dyn Costs,
    ) -> Step {
        if let Some(members) = self.bundle.clone() {
            return self.commit_bundle(view, name, members, costs);
        }
        if self.group.contains(view.number) {
            return self.commit_group(view, name, costs);
        }
        // Unchanged by the override: *every* refusal refuses this key, the overridable
        // one included. Insisting is the other key's job.
        if refusal.is_some() {
            return Step::Waiting;
        }
        self.decided.insert(view.number.to_string(), Mark::Answered);
        self.named_solo.insert(view.number.to_string());
        Step::Answered(Answer::Named {
            name,
            anyway: false,
        })
    }

    /// Which line the pane has selected: the state's index, clamped to the lines this voice has.
    ///
    /// One rule rather than two, because [`Screen::selected`] and [`View::snippet`] must not be
    /// able to disagree about which row is the selected one -- a mark on one row and audio from
    /// another is the failure this ticket exists to prevent.
    fn selected_index(&self, view: &VoiceView<'_>) -> usize {
        self.snippet.min(view.snippets.len().saturating_sub(1))
    }

    /// The line [`Event::PlaySnippet`] would play, and where it sits in the pane.
    ///
    /// `None` only for a voice with nothing transcribed. The index comes back with the snippet
    /// because playback has to be *marked* on the row it started from, and the user may page the
    /// pane while it sounds -- so the mark is the index at the spawn, not wherever the selection
    /// has since moved to.
    ///
    /// A [`Snippet`] by value: it is `Copy`, four words of borrowed text and borrowed samples, so
    /// this hands over no audio and copies none. That is the same trade
    /// [`VoiceView::clip_is_empty`] documents from the other side.
    pub fn selected<'a>(&self, view: &VoiceView<'a>) -> Option<(usize, Snippet<'a>)> {
        let index = self.selected_index(view);
        Some((index, *view.snippets.get(index)?))
    }

    /// Everything the panes draw, derived from the state, this voice and whatever the scan has
    /// found so far.
    ///
    /// `&mut self` because of the cost memo: the highlighted candidate's consequence is computed
    /// here, once per distinct name, and not once per keystroke.
    pub fn view<'a>(
        &'a mut self,
        view: &'a VoiceView<'a>,
        costs: &dyn Costs,
        context: Context<'_>,
    ) -> View<'a> {
        // The pane renders the folded rows, not the queue: a still-open bundle stands as one
        // composite at its first member's position, and the members behind it are hidden -- the
        // layout [`display_rows`] owns for every caller, cursor clamping included.
        let display = display_rows(view);
        let rows = display
            .iter()
            .map(|display| {
                let row = &view.queue[display.queue];
                let mut row = Row {
                    number: row.number.to_string(),
                    label: row.attribution.label().to_string(),
                    speech_seconds: row.speech_seconds,
                    similarity: match row.attribution {
                        // A guess carries its machine similarity like an identification: the pane
                        // shows the number, and the `[guess]` tag beside it says the cut was the
                        // wider one rather than a lower number pretending to be a tighter one.
                        Attribution::Identified { similarity, .. }
                        | Attribution::Tentative { similarity, .. } => Some(*similarity),
                        Attribution::Unknown(_) | Attribution::Assigned { .. } => None,
                    },
                    below_floor: row.below_floor,
                    mark: self.decided.get(row.number).copied(),
                    guess: matches!(row.attribution, Attribution::Tentative { .. }),
                    in_group: self.group.contains(row.number),
                    current: row.number == view.number,
                    fragments: None,
                };
                if let Some(group) = display.bundle {
                    // Counted against the attributions the queue carries now rather than the
                    // bundle's static membership, so the number says what answering would
                    // commit: the members still reading as unnamed, and their talk time with
                    // them. A denial reads back as unnamed from this side and counts one too
                    // high; the run's fan-out skips settled members, so the write stays right.
                    let live: Vec<_> = group
                        .members
                        .iter()
                        .filter_map(|handle| {
                            view.queue
                                .iter()
                                .find(|queued| queued.number == handle.as_str())
                        })
                        .filter(|queued| matches!(queued.attribution, Attribution::Unknown(_)))
                        .collect();
                    row.fragments = Some(live.len());
                    row.speech_seconds = live.iter().map(|queued| queued.speech_seconds).sum();
                    // "most like Ivan" rides the label/similarity pair the ordinary rows use,
                    // so the composite borrows their styling rather than inventing its own.
                    match &group.best {
                        Some(best) => {
                            row.label = format!("most like {}", best.name);
                            row.similarity = Some(best.similarity);
                        }
                        None => {
                            row.label.clear();
                            row.similarity = None;
                        }
                    }
                }
                row
            })
            .collect();

        let names = self.candidates(view);
        let similar: BTreeMap<&str, (f32, usize)> = view
            .resembles
            .iter()
            .map(|r| (r.name.as_str(), (r.similarity, r.references)))
            .collect();
        let highlighted = names.get(self.candidate).cloned();
        // One `Costs::of`, and only for the row under the highlight -- which is what AC #9 is
        // about and why the refusals below are read out of the memo rather than asked for per row.
        let (consequence, assertion) = match &highlighted {
            Some(name) => {
                let cost = self.cost(name, costs);
                (cost.summary.clone(), cost.assertion)
            }
            None => (Vec::new(), None),
        };
        // The staged group's aggregate preview, for the highlighted candidate only: one
        // `group_of` per distinct name per question, the same memo discipline the consequence
        // above keeps. Absent while nothing is marked, so an unmarked frame borrows nothing
        // from the memo at all.
        //
        // Inlined rather than routed through [`Screen::group_cost`], because the memo insert
        // takes `&mut self` and this borrow has to survive to the `View` below beside the
        // shared borrows `filter` and `status` take -- a `&mut self` method cannot share its
        // receiver with them, but the field can.
        // One preview owns the pane: a bundle question previews the fan-out, a staged group
        // previews the group commit, and the two never stand together -- staging is refused
        // while a bundle is open, and each door routes its keys to its own preview first.
        let mut group: Option<&GroupConsequence> = None;
        let mut bundle: Option<&GroupConsequence> = None;
        if let Some(name) = highlighted.as_deref() {
            if let Some(members) = self.bundle.as_ref() {
                if !self.groups.contains_key(name) {
                    let handles: Vec<&str> = members.iter().map(String::as_str).collect();
                    self.groups
                        .insert(name.to_string(), costs.fragment_group_of(name, &handles));
                }
                bundle = self.groups[name].as_ref();
            } else if !self.group.is_empty() {
                let members = self.group_handles(view);
                if !self.groups.contains_key(name) {
                    let handles: Vec<&str> = members.iter().map(String::as_str).collect();
                    self.groups
                        .insert(name.to_string(), costs.group_of(name, &handles));
                }
                group = self.groups[name].as_ref();
            }
        }
        let candidates = names
            .iter()
            .map(|name| Candidate {
                name: name.clone(),
                similarity: similar.get(name.as_str()).map(|(s, _)| *s),
                references: similar.get(name.as_str()).map(|(_, r)| *r),
                refusal: self.costs.get(name).and_then(|cost| cost.refusal.clone()),
            })
            .collect::<Vec<_>>();

        View {
            session: view.session,
            meeting: view.meeting,
            position: view.position,
            number: view.number,
            label: view.attribution.label(),
            guess: match view.attribution {
                Attribution::Tentative { name, .. } => Some(name),
                _ => None,
            },
            speech_seconds: view.speech_seconds,
            rows,
            cursor: self.cursor.min(view.queue.len().saturating_sub(1)),
            filter: &self.filter,
            resolution: resolve(&self.filter, view.enrolled),
            candidate: (!candidates.is_empty()).then_some(self.candidate),
            candidates,
            consequence,
            assertion,
            who: who(context, highlighted.as_deref()),
            group,
            bundle,
            snippets: view.snippets,
            snippet: self.selected_index(view),
            clip_is_empty: view.clip_is_empty,
            mode: self.mode,
            focus: self.focus,
            status: self.status.as_deref().or(self.reopen_hint.as_deref()),
        }
    }

    /// The candidate names, in order, for the filter as it stands.
    ///
    /// Blank filter is `resembles` in its own order -- descending similarity, ties by name. A
    /// filter is [`resolve`] against **every enrolled name** and not against `resembles`, for the
    /// reason `resolve` documents: ranking a voice against the database drops a person whose every
    /// stored recording is a stale embedding dimension, and a typo must not duplicate them.
    fn candidates(&self, view: &VoiceView<'_>) -> Vec<String> {
        if self.filter.trim().is_empty() {
            return view.resembles.iter().map(|r| r.name.clone()).collect();
        }
        match resolve(&self.filter, view.enrolled) {
            // Whitespace only, which the guard above has already handled; and nobody enrolled is
            // plausible, which is the new-person row's case and no candidate's.
            Resolution::Blank | Resolution::New(_) => Vec::new(),
            Resolution::Enrolled(name) => vec![name],
            Resolution::Candidates { matches, .. } => matches.into_iter().map(|m| m.name).collect(),
        }
    }

    /// The candidate under the highlight and why it cannot be chosen, or `None` where there is
    /// no candidate at all -- unrecognised text, or nobody enrolled.
    ///
    /// One implementation because two keys answer with this row and they must never disagree
    /// about which row it is: [`Event::Choose`] refuses every refusal and [`Event::Anyway`]
    /// proceeds on one of them, and a second lookup is how those two come to act on different
    /// candidates. The refusal is cloned rather than borrowed so the caller can go on to touch
    /// the rest of the state -- the memo behind [`Screen::cost`] holds it by `&mut self`.
    fn chosen(
        &mut self,
        view: &VoiceView<'_>,
        costs: &dyn Costs,
    ) -> Option<(String, Option<Refusal>)> {
        let name = self.candidates(view).get(self.candidate).cloned()?;
        let refusal = self.cost(&name, costs).refusal.clone();
        Some((name, refusal))
    }

    /// What one candidate costs, computed at most once per name per question.
    fn cost(&mut self, name: &str, costs: &dyn Costs) -> &Cost {
        if !self.costs.contains_key(name) {
            let cost = costs.of(name);
            self.costs.insert(name.to_string(), cost);
        }
        &self.costs[name]
    }

    /// The staged group's member handles, in queue order -- the "taken from View.rows" the
    /// group answer carries. Queue order is also the order the library walks, so the frame
    /// cannot hand it a sequence the commit would re-sort.
    fn group_handles(&self, view: &VoiceView<'_>) -> Vec<String> {
        view.queue
            .iter()
            .filter(|row| self.group.contains(row.number))
            .map(|row| row.number.to_string())
            .collect()
    }

    /// What committing the staged group with one name would do, computed at most once per name
    /// per question.
    ///
    /// `members` is collected owned before this call, for the reason the field doc gives: the
    /// memo insert takes `&mut self`, and a slice borrowed out of it would not survive it.
    fn group_cost(
        &mut self,
        name: &str,
        members: &[String],
        costs: &dyn Costs,
    ) -> &Option<GroupConsequence> {
        if !self.groups.contains_key(name) {
            let handles: Vec<&str> = members.iter().map(String::as_str).collect();
            let group = costs.group_of(name, &handles);
            self.groups.insert(name.to_string(), group);
        }
        &self.groups[name]
    }

    /// What answering the staged group with one name does -- or whether it may not.
    ///
    /// Shared by [`Event::Choose`] and [`Event::Anyway`]: on a marked anchor the two keys mean
    /// the same thing, because the group answer has no insist flag and a `Taken` refusal is
    /// never overridable, so insisting would add nothing to the same commit.
    fn commit_group(&mut self, view: &VoiceView<'_>, name: String, costs: &dyn Costs) -> Step {
        let members = self.group_handles(view);
        // The deciding fact is the group preview rather than the single-voice refusal: a
        // two-or-more-member group overrides heard-at-once vetoes the lone anchor could not,
        // so a veto-refused candidate is choosable for such a group. A `Taken` refusal keeps
        // the anchor out of `applied`, and there is no insist channel that reaches it.
        let proceeds = self
            .group_cost(&name, &members, costs)
            .as_ref()
            .is_some_and(|group| group.applied.iter().any(|handle| handle == view.number));
        if !proceeds {
            return Step::Waiting;
        }
        self.decided.insert(view.number.to_string(), Mark::Answered);
        // One confirmation is one group commit: consume the staging rather than leave a stale
        // mark that would re-offer the committed group on the next question. Members the
        // library later refuses keep no mark -- the frame cannot see outcomes -- so retrying
        // means marking them again.
        self.group.clear();
        Step::Answered(Answer::Group { name, members })
    }

    /// What committing the bundle with one name would do, computed at most once per name per
    /// question.
    ///
    /// Shares the memo [`Self::group_cost`] keeps for the reason the field doc gives: within
    /// any question at most one of the two doors is consulted, and the memo clears on every
    /// arrival, so a name keyed by one door never answers the other's question.
    fn bundle_cost(
        &mut self,
        name: &str,
        members: &[String],
        costs: &dyn Costs,
    ) -> &Option<GroupConsequence> {
        if !self.groups.contains_key(name) {
            let handles: Vec<&str> = members.iter().map(String::as_str).collect();
            let bundle = costs.fragment_group_of(name, &handles);
            self.groups.insert(name.to_string(), bundle);
        }
        &self.groups[name]
    }

    /// What answering the bundle with one name does -- or whether it may not.
    ///
    /// The mirror of [`Self::commit_group`] through the bundle door: the deciding fact is the
    /// bundle preview's applied list rather than the single-voice refusal, because a candidate
    /// the run vetoes for the anchor keeps the anchor out of `applied`, and there is no insist
    /// channel that reaches it -- [`Event::Anyway`] refuses the bundle outright, honouring every
    /// per-member refusal the way the library's fan-out does.
    fn commit_bundle(
        &mut self,
        view: &VoiceView<'_>,
        name: String,
        members: Vec<String>,
        costs: &dyn Costs,
    ) -> Step {
        let proceeds = self
            .bundle_cost(&name, &members, costs)
            .as_ref()
            .is_some_and(|bundle| bundle.applied.iter().any(|handle| handle == view.number));
        if !proceeds {
            return Step::Waiting;
        }
        self.decided.insert(view.number.to_string(), Mark::Answered);
        // One confirmation is one fan-out: consume the bundle rather than leave it standing on
        // the next question, where its members may have settled behind it.
        self.bundle = None;
        Step::Answered(Answer::FragmentGroup { name, members })
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use std::cell::Cell;

    use meethook_enroll::{Answer, Assertion, FragmentGroup, Position, Queued, Snippet};
    use meethook_session::SessionId;
    use meethook_transcribe::{Attribution, Resemblance};

    use super::{Context, Cost, Costs, Event, Focus, Mark, Mode, Screen, Step, VoiceView};
    use meethook_enroll::GroupConsequence;

    /// Nothing costs anything, which is what every test that is not about the memo wants.
    pub(crate) struct Free;

    impl Costs for Free {
        fn of(&self, _name: &str) -> Cost {
            Cost {
                refusal: None,
                summary: Vec::new(),
                assertion: None,
            }
        }

        fn group_of(&self, _name: &str, _members: &[&str]) -> Option<GroupConsequence> {
            None
        }

        fn fragment_group_of(&self, _name: &str, _members: &[&str]) -> Option<GroupConsequence> {
            None
        }
    }

    /// One named candidate is refused, everything else is free.
    struct Vetoes(&'static str);

    impl Costs for Vetoes {
        fn of(&self, name: &str) -> Cost {
            Cost {
                refusal: (name == self.0).then(|| meethook_enroll::Refusal::Vetoed {
                    holder: Some("Unknown 2".to_string()),
                }),
                summary: vec![format!("would name this voice {name}")],
                assertion: None,
            }
        }

        fn group_of(&self, _name: &str, _members: &[&str]) -> Option<GroupConsequence> {
            None
        }

        fn fragment_group_of(&self, _name: &str, _members: &[&str]) -> Option<GroupConsequence> {
            None
        }
    }

    /// [`Vetoes`]'s counterpart where the same row also previews an assertion: the refusal is
    /// about naming *this* voice, and the assertion is about the whole track, so both facts must
    /// be able to sit in one view at once.
    struct VetoesAsserting(&'static str);

    impl Costs for VetoesAsserting {
        fn of(&self, name: &str) -> Cost {
            Cost {
                refusal: (name == self.0).then(|| meethook_enroll::Refusal::Vetoed {
                    holder: Some("Unknown 2".to_string()),
                }),
                summary: vec![format!("would name this voice {name}")],
                assertion: Some(Assertion {
                    voices: 3,
                    vetoes_overridden: 1,
                }),
            }
        }

        fn group_of(&self, _name: &str, _members: &[&str]) -> Option<GroupConsequence> {
            None
        }

        fn fragment_group_of(&self, _name: &str, _members: &[&str]) -> Option<GroupConsequence> {
            None
        }
    }

    /// One named candidate is refused for taking a name off another voice, which is the only
    /// refusal an answer can override. [`Vetoes`]'s counterpart, so the two keys can be pressed
    /// against both refusals and told apart.
    struct Takes(&'static str);

    impl Costs for Takes {
        fn of(&self, name: &str) -> Cost {
            Cost {
                refusal: (name == self.0).then(|| meethook_enroll::Refusal::Taken {
                    voice: "Unknown 2".to_string(),
                    losing: "Bob".to_string(),
                }),
                summary: vec![format!("would name this voice {name}")],
                assertion: None,
            }
        }

        fn group_of(&self, _name: &str, _members: &[&str]) -> Option<GroupConsequence> {
            None
        }

        fn fragment_group_of(&self, _name: &str, _members: &[&str]) -> Option<GroupConsequence> {
            None
        }
    }

    /// Counts calls, which is the only way AC #9 is assertable: "once per highlighted candidate"
    /// is a claim about how many times the expensive thing ran. The second cell counts the group
    /// door separately, so the two memos cannot hide behind one another.
    struct Counted(Cell<usize>, Cell<usize>);

    impl Costs for Counted {
        fn of(&self, name: &str) -> Cost {
            self.0.set(self.0.get() + 1);
            Cost {
                refusal: None,
                summary: vec![format!("would name this voice {name}")],
                assertion: None,
            }
        }

        fn group_of(&self, _name: &str, _members: &[&str]) -> Option<GroupConsequence> {
            self.1.set(self.1.get() + 1);
            None
        }

        fn fragment_group_of(&self, _name: &str, _members: &[&str]) -> Option<GroupConsequence> {
            None
        }
    }

    /// The group door reports a hand-built aggregate per candidate name: `applied` echoes back
    /// exactly the member set the preview was computed for -- which is what the stale-memo
    /// regression hangs on -- holding the anchor exactly for the one name this fake names
    /// choosable. Its single-voice cost vetoes that same name, which is the point: the gate
    /// under test is the group preview, not the refusal the lone anchor would meet.
    struct Groups(&'static str);

    impl Costs for Groups {
        fn of(&self, name: &str) -> Cost {
            Cost {
                refusal: (name == self.0).then(|| meethook_enroll::Refusal::Vetoed {
                    holder: Some("Unknown 2".to_string()),
                }),
                summary: vec![format!("would name this voice {name}")],
                assertion: None,
            }
        }

        fn group_of(&self, name: &str, members: &[&str]) -> Option<GroupConsequence> {
            let applied = if name == self.0 {
                members.iter().map(|member| (*member).to_string()).collect()
            } else {
                Vec::new()
            };
            Some(GroupConsequence {
                name: name.to_string(),
                applied,
                refused: Vec::new(),
                vetoes_overridden: usize::from(name == self.0),
                references_after: 2,
                displaced: Vec::new(),
                stale: Vec::new(),
            })
        }

        fn fragment_group_of(&self, _name: &str, _members: &[&str]) -> Option<GroupConsequence> {
            None
        }
    }

    /// [`Groups`]'s counterpart where the group's dry run refuses every member: the anchor is
    /// out of `applied`, so the gate must hold whichever key is pressed.
    struct RefusesGroup;

    impl Costs for RefusesGroup {
        fn of(&self, name: &str) -> Cost {
            Cost {
                refusal: None,
                summary: vec![format!("would name this voice {name}")],
                assertion: None,
            }
        }

        fn group_of(&self, name: &str, _members: &[&str]) -> Option<GroupConsequence> {
            Some(GroupConsequence {
                name: name.to_string(),
                applied: Vec::new(),
                refused: vec![(
                    "Unknown 1".to_string(),
                    meethook_enroll::Refusal::Taken {
                        voice: "Unknown 2".to_string(),
                        losing: "Bob".to_string(),
                    },
                )],
                vetoes_overridden: 0,
                references_after: 0,
                displaced: Vec::new(),
                stale: Vec::new(),
            })
        }

        fn fragment_group_of(&self, _name: &str, _members: &[&str]) -> Option<GroupConsequence> {
            None
        }
    }

    /// [`Groups`] through the bundle door: the highlighted candidate previews the fan-out, and
    /// every member lands in `applied`, so a name nothing refuses commits the whole bundle on
    /// Enter rather than naming one fragment of it.
    struct Bundles;

    impl Costs for Bundles {
        fn of(&self, name: &str) -> Cost {
            Cost {
                refusal: None,
                summary: vec![format!("would enrol {name} from this voice")],
                assertion: None,
            }
        }

        fn group_of(&self, _name: &str, _members: &[&str]) -> Option<GroupConsequence> {
            None
        }

        fn fragment_group_of(&self, name: &str, members: &[&str]) -> Option<GroupConsequence> {
            Some(GroupConsequence {
                name: name.to_string(),
                applied: members.iter().map(|member| (*member).to_string()).collect(),
                refused: Vec::new(),
                vetoes_overridden: 0,
                references_after: 1,
                displaced: Vec::new(),
                stale: Vec::new(),
            })
        }
    }

    /// [`Bundles`] where the dry run vetoes the anchor: the anchor stays out of `applied`, so
    /// the gate must hold whichever key is pressed -- the mirror of [`RefusesGroup`] across the
    /// seam the bundle answer uses, and what keeps the frame from offering a commit the library
    /// would then refuse.
    struct VetoesBundle;

    impl Costs for VetoesBundle {
        fn of(&self, name: &str) -> Cost {
            Cost {
                refusal: None,
                summary: vec![format!("would enrol {name} from this voice")],
                assertion: None,
            }
        }

        fn group_of(&self, _name: &str, _members: &[&str]) -> Option<GroupConsequence> {
            None
        }

        fn fragment_group_of(&self, name: &str, members: &[&str]) -> Option<GroupConsequence> {
            Some(GroupConsequence {
                name: name.to_string(),
                // The vetoed anchor is out of `applied`; the rest of the bundle would still
                // commit if some other member were the question.
                applied: members
                    .iter()
                    .filter(|member| **member != "Unknown 3")
                    .map(|member| (*member).to_string())
                    .collect(),
                refused: vec![(
                    "Unknown 3".to_string(),
                    meethook_enroll::Refusal::Vetoed {
                        holder: Some("Unknown 4".to_string()),
                    },
                )],
                vetoes_overridden: 0,
                references_after: 0,
                displaced: Vec::new(),
                stale: Vec::new(),
            })
        }
    }

    pub(crate) fn session() -> SessionId {
        SessionId::parse("20260819-100000").expect("a well-formed session id")
    }

    fn other_session() -> SessionId {
        SessionId::parse("20260819-110000").expect("a well-formed session id")
    }

    /// The queue rows, as `(number, speech seconds, below the floor)`.
    pub(crate) fn rows(spec: &[(&str, f64, bool)]) -> Vec<(String, Attribution, f64, bool)> {
        spec.iter()
            .map(|(number, seconds, below)| {
                (
                    (*number).to_string(),
                    Attribution::Unknown((*number).to_string()),
                    *seconds,
                    *below,
                )
            })
            .collect()
    }

    pub(crate) fn queue(owned: &[(String, Attribution, f64, bool)]) -> Vec<Queued<'_>> {
        owned
            .iter()
            .map(|(number, attribution, seconds, below)| Queued {
                number,
                attribution,
                speech_seconds: *seconds,
                below_floor: *below,
            })
            .collect()
    }

    pub(crate) fn resembles(spec: &[(&str, f32, usize)]) -> Vec<Resemblance> {
        spec.iter()
            .map(|(name, similarity, references)| Resemblance {
                name: (*name).to_string(),
                similarity: *similarity,
                references: *references,
            })
            .collect()
    }

    /// A snippet of a fixture line. The times and the audio are a real prompt's business, not
    /// this module's -- nothing in the state machine reads either -- so they are zeroed and
    /// only the text carries.
    pub(crate) fn snippet(text: &str) -> Snippet<'_> {
        Snippet {
            text,
            start: 0.0,
            duration: 0.0,
            audio: &[],
        }
    }

    /// A snippet as a real voice carries one: said at a moment, with samples of its own. What
    /// [`snippet`] leaves out, for the tests that are about which line would be played.
    pub(crate) fn heard<'a>(text: &'a str, start: f64, audio: &'a [f32]) -> Snippet<'a> {
        Snippet {
            text,
            start,
            duration: 1.0,
            audio,
        }
    }

    /// A question about `number`, with everything else defaulted by the caller's slices --
    /// bundles included: a run that does not group fragments carries none across the seam, and
    /// the bundle tests build their own through [`bundled_view`].
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn view<'a>(
        session: &'a SessionId,
        number: &'a str,
        nth: usize,
        queue: &'a [Queued<'a>],
        snippets: &'a [Snippet<'a>],
        resembles: &'a [Resemblance],
        enrolled: &'a [&'a str],
        attribution: &'a Attribution,
    ) -> VoiceView<'a> {
        bundled_view(
            session,
            number,
            nth,
            queue,
            snippets,
            resembles,
            enrolled,
            attribution,
            &[],
            None,
        )
    }

    /// The same question carrying the bundles the run built for it: every multi-member bundle
    /// the quiet tail folded, and -- when the question is one of them -- its live members.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn bundled_view<'a>(
        session: &'a SessionId,
        number: &'a str,
        nth: usize,
        queue: &'a [Queued<'a>],
        snippets: &'a [Snippet<'a>],
        resembles: &'a [Resemblance],
        enrolled: &'a [&'a str],
        attribution: &'a Attribution,
        fragment_groups: &'a [FragmentGroup],
        bundle_members: Option<&'a [String]>,
    ) -> VoiceView<'a> {
        VoiceView {
            session,
            meeting: None,
            position: Position {
                nth,
                of: queue.len(),
            },
            number,
            speech_seconds: 42.0,
            attribution,
            queue,
            snippets,
            resembles,
            enrolled,
            fragment_groups,
            bundle_members,
            clip_is_empty: false,
        }
    }

    /// AC #1 and AC #2: every voice the session has is a row, with its talk time, what it reads
    /// as, and whether the floor would have held it back -- so a below-floor voice and an
    /// already-named one are both visible rather than merely reachable.
    #[test]
    fn the_queue_lists_every_voice_with_its_talk_time_and_label() {
        let session = session();
        let owned = vec![
            (
                "Unknown 1".to_string(),
                Attribution::Identified {
                    name: "Milo".to_string(),
                    similarity: 0.81,
                },
                240.0,
                false,
            ),
            (
                "Unknown 2".to_string(),
                Attribution::Unknown("Unknown 2".to_string()),
                90.0,
                false,
            ),
            (
                "Unknown 3".to_string(),
                Attribution::Unknown("Unknown 3".to_string()),
                1.5,
                true,
            ),
        ];
        let queue = queue(&owned);
        let attribution = &owned[1].1;
        let voice = view(&session, "Unknown 2", 2, &queue, &[], &[], &[], attribution);
        let mut screen = Screen::default();
        assert_eq!(screen.arrive(&voice), None);
        screen.answer(&voice, Event::Skip, &Free);

        let derived = screen.view(&voice, &Free, Context::Reading);
        assert_eq!(derived.rows.len(), 3);
        assert_eq!(derived.rows[0].label, "Milo");
        assert_eq!(derived.rows[0].similarity, Some(0.81));
        assert_eq!(derived.rows[0].speech_seconds, 240.0);
        assert!(!derived.rows[0].below_floor);
        assert_eq!(derived.rows[1].label, "Unknown 2");
        assert_eq!(derived.rows[1].similarity, None);
        assert_eq!(derived.rows[1].mark, Some(Mark::Skipped));
        assert!(derived.rows[1].current);
        assert!(derived.rows[2].below_floor);
        assert_eq!(derived.cursor, 1);
    }

    /// AC #3, forwards: selecting a row ahead defers, the voices in between defer without the
    /// event loop running at all, and the target arrives with the cursor on it.
    #[test]
    fn selecting_a_voice_ahead_steers_the_queue_to_it() {
        let session = session();
        let owned = rows(&[
            ("Unknown 1", 60.0, false),
            ("Unknown 2", 60.0, false),
            ("Unknown 3", 60.0, false),
        ]);
        let queue = queue(&owned);
        let mut screen = Screen::default();

        let first = view(&session, "Unknown 1", 1, &queue, &[], &[], &[], &owned[0].1);
        assert_eq!(screen.arrive(&first), None);
        screen.answer(&first, Event::Down, &Free);
        screen.answer(&first, Event::Down, &Free);
        assert_eq!(
            screen.answer(&first, Event::Select, &Free),
            Step::Answered(Answer::Later)
        );
        assert!(screen.still_working());

        let second = view(&session, "Unknown 2", 2, &queue, &[], &[], &[], &owned[1].1);
        assert_eq!(screen.arrive(&second), Some(Answer::Later));

        let third = view(&session, "Unknown 3", 3, &queue, &[], &[], &[], &owned[2].1);
        assert_eq!(screen.arrive(&third), None);
        assert!(!screen.still_working());
        assert_eq!(screen.view(&third, &Free, Context::Reading).cursor, 2);
    }

    /// Enter on the voice list goes back to a voice: off the asked row it works on that voice,
    /// on the asked row (or in the candidate pane) it still chooses.
    #[test]
    fn enter_on_another_voice_works_on_it() {
        let session = session();
        let owned = rows(&[("Unknown 1", 60.0, false), ("Unknown 2", 60.0, false)]);
        let queue = queue(&owned);
        let mut screen = Screen::default();
        let second = view(&session, "Unknown 2", 2, &queue, &[], &[], &[], &owned[1].1);
        assert_eq!(screen.arrive(&second), None);

        screen.answer(&second, Event::FocusCandidates, &Free);
        screen.answer(&second, Event::Up, &Free);
        assert_eq!(
            screen.answer(&second, Event::Choose, &Free),
            Step::Waiting,
            "the candidate pane keeps Enter for choosing"
        );

        screen.answer(&second, Event::FocusVoices, &Free);
        assert_eq!(
            screen.answer(&second, Event::Choose, &Free),
            Step::Answered(Answer::Later)
        );
        assert!(screen.still_working());
    }

    /// AC #3, backwards -- the case the sub-ticket exists for, asserted from this side. The pass
    /// that produced no answer must not end the session while the user is still steering.
    #[test]
    fn selecting_a_voice_behind_keeps_the_session_open_until_it_arrives() {
        let session = session();
        let owned = rows(&[("Unknown 1", 60.0, false), ("Unknown 2", 60.0, false)]);
        let queue = queue(&owned);
        let mut screen = Screen::default();

        let second = view(&session, "Unknown 2", 2, &queue, &[], &[], &[], &owned[1].1);
        assert_eq!(screen.arrive(&second), None);
        screen.answer(&second, Event::Up, &Free);
        assert_eq!(
            screen.answer(&second, Event::Select, &Free),
            Step::Answered(Answer::Later)
        );
        assert!(screen.still_working());

        // The next pass re-offers both, in order. The first one is the target.
        let first = view(&session, "Unknown 1", 1, &queue, &[], &[], &[], &owned[0].1);
        assert_eq!(screen.arrive(&first), None);
        assert!(!screen.still_working());
    }

    /// A voice named on its own can be gone back to: Enter on its row steers to it, the run hands
    /// the question back, and it arrives saying what it is called and that Skip keeps that.
    #[test]
    fn a_solo_answered_voice_can_be_reopened_and_skip_keeps_it() {
        let session = session();
        let owned = rows(&[("Unknown 1", 60.0, false), ("Unknown 2", 60.0, false)]);
        let queue = queue(&owned);
        let mut screen = Screen::default();

        let first = view(&session, "Unknown 1", 1, &queue, &[], &[], &[], &owned[0].1);
        assert_eq!(screen.arrive(&first), None);
        for c in "Maya".chars() {
            screen.answer(&first, Event::Filter(c), &Free);
        }
        assert!(matches!(
            screen.answer(&first, Event::NewPerson, &Free),
            Step::Answered(Answer::Named { .. })
        ));
        assert_eq!(screen.steering_toward(), None);

        let second = view(&session, "Unknown 2", 2, &queue, &[], &[], &[], &owned[1].1);
        assert_eq!(screen.arrive(&second), None);
        screen.answer(&second, Event::Up, &Free);
        assert_eq!(
            screen.answer(&second, Event::Select, &Free),
            Step::Answered(Answer::Later)
        );
        assert_eq!(screen.steering_toward().as_deref(), Some("Unknown 1"));

        // The run hands the settled voice back, now reading as the name it was given.
        let maya = Attribution::Assigned {
            name: "Maya".to_string(),
        };
        let again = view(&session, "Unknown 1", 1, &queue, &[], &[], &[], &maya);
        assert_eq!(screen.arrive(&again), None);
        assert_eq!(screen.steering_toward(), None);
        let status = screen.view(&again, &Free, Context::Reading).status;
        assert!(
            status.is_some_and(|s| s.contains("answered as Maya")),
            "{status:?}"
        );

        assert_eq!(
            screen.answer(&again, Event::Skip, &Free),
            Step::Answered(Answer::Skip)
        );
        assert_eq!(
            screen.view(&again, &Free, Context::Reading).rows[0].mark,
            Some(Mark::Answered),
            "skipping a reopened voice keeps its answer"
        );
    }

    /// A voice answered as part of a group cannot be taken back alone: Enter on its row says so
    /// and steers nowhere.
    #[test]
    fn a_group_answered_voice_is_not_reopened() {
        let session = session();
        let owned = rows(&[
            ("Unknown 1", 60.0, false),
            ("Unknown 2", 60.0, false),
            ("Unknown 3", 60.0, false),
        ]);
        let queue = queue(&owned);
        let mut screen = Screen::default();

        let first = view(&session, "Unknown 1", 1, &queue, &[], &[], &[], &owned[0].1);
        screen.arrive(&first);
        screen.answer(&first, Event::Mark, &Free);
        screen.answer(&first, Event::Down, &Free);
        screen.answer(&first, Event::Down, &Free);
        screen.answer(&first, Event::Mark, &Free);
        for c in "Maya".chars() {
            screen.answer(&first, Event::Filter(c), &Free);
        }
        assert!(matches!(
            screen.answer(&first, Event::NewPerson, &Free),
            Step::Answered(Answer::Group { .. })
        ));

        let second = view(&session, "Unknown 2", 2, &queue, &[], &[], &[], &owned[1].1);
        assert_eq!(screen.arrive(&second), None);
        screen.answer(&second, Event::Up, &Free);
        assert_eq!(screen.answer(&second, Event::Select, &Free), Step::Waiting);
        assert_eq!(screen.steering_toward(), None);
        assert!(
            screen
                .view(&second, &Free, Context::Reading)
                .status
                .is_some_and(|s| s.contains("cannot be reopened"))
        );
    }

    /// A bundle with one member left is still a bundle: the engine commits its answer as a
    /// group and never offers it back, so Enter on its row says why rather than steering.
    #[test]
    fn a_voice_answered_through_a_one_member_bundle_is_not_reopened() {
        let session = session();
        let owned = rows(&[("Unknown 1", 1.5, true), ("Unknown 2", 60.0, false)]);
        let queue = queue(&owned);
        let members = vec!["Unknown 1".to_string()];
        let mut screen = Screen::default();

        let first = bundled_view(
            &session,
            "Unknown 1",
            1,
            &queue,
            &[],
            &[],
            &[],
            &owned[0].1,
            &[],
            Some(&members),
        );
        assert_eq!(screen.arrive(&first), None);
        for c in "Maya".chars() {
            screen.answer(&first, Event::Filter(c), &Free);
        }
        assert!(matches!(
            screen.answer(&first, Event::NewPerson, &Free),
            Step::Answered(Answer::FragmentGroup { .. })
        ));

        let second = view(&session, "Unknown 2", 2, &queue, &[], &[], &[], &owned[1].1);
        assert_eq!(screen.arrive(&second), None);
        screen.answer(&second, Event::Up, &Free);
        assert_eq!(screen.answer(&second, Event::Select, &Free), Step::Waiting);
        assert_eq!(screen.steering_toward(), None);
        assert!(
            screen
                .view(&second, &Free, Context::Reading)
                .status
                .is_some_and(|s| s.contains("cannot be reopened"))
        );
    }

    /// The bound on the steering. A target that is not in the pass at all -- narrowed away by
    /// `--voice`, or already named by an earlier answer in this run -- is abandoned after exactly
    /// one lap rather than deferred forever, and `still_working` goes false so the loop can end.
    #[test]
    fn a_target_the_queue_never_offers_is_abandoned_after_one_lap() {
        let session = session();
        let owned = rows(&[("Unknown 1", 60.0, false), ("Unknown 2", 60.0, false)]);
        let queue = queue(&owned);
        let mut screen = Screen::default();

        let first = view(&session, "Unknown 1", 1, &queue, &[], &[], &[], &owned[0].1);
        assert_eq!(screen.arrive(&first), None);
        screen.answer(&first, Event::Down, &Free);
        assert_eq!(
            screen.answer(&first, Event::Select, &Free),
            Step::Answered(Answer::Later)
        );

        // Voice 2 is never offered again -- an earlier answer named it. Voice 1 comes round.
        assert_eq!(screen.arrive(&first), None);
        assert!(!screen.still_working());
        assert!(
            screen
                .view(&first, &Free, Context::Reading)
                .status
                .is_some()
        );
    }

    /// The target is cleared both ways: by arriving at it, and by the user naming a different one
    /// once it has arrived.
    #[test]
    fn picking_a_different_target_replaces_the_first() {
        let session = session();
        let owned = rows(&[
            ("Unknown 1", 60.0, false),
            ("Unknown 2", 60.0, false),
            ("Unknown 3", 60.0, false),
        ]);
        let queue = queue(&owned);
        let mut screen = Screen::default();

        // Asked about voice 1, steer to voice 3. Voice 2 defers on the way.
        let first = view(&session, "Unknown 1", 1, &queue, &[], &[], &[], &owned[0].1);
        assert_eq!(screen.arrive(&first), None);
        screen.answer(&first, Event::Down, &Free);
        screen.answer(&first, Event::Down, &Free);
        screen.answer(&first, Event::Select, &Free);
        let second = view(&session, "Unknown 2", 2, &queue, &[], &[], &[], &owned[1].1);
        assert_eq!(screen.arrive(&second), Some(Answer::Later));

        // Voice 3 arrives, which clears the target; from there the user steers back to voice 2.
        let third = view(&session, "Unknown 3", 3, &queue, &[], &[], &[], &owned[2].1);
        assert_eq!(screen.arrive(&third), None);
        assert!(!screen.still_working());
        screen.answer(&third, Event::Up, &Free);
        assert_eq!(
            screen.answer(&third, Event::Select, &Free),
            Step::Answered(Answer::Later)
        );
        assert!(screen.still_working());

        // The next pass re-offers 1 and 2. Voice 1 is not the target, so it defers; voice 2 is.
        assert_eq!(screen.arrive(&first), Some(Answer::Later));
        assert_eq!(screen.arrive(&second), None);
        assert!(!screen.still_working());
    }

    /// AC #4: a blank filter offers `resembles` in its own order, each row carrying the
    /// similarity and the reference count the ranking gave it.
    #[test]
    fn a_blank_filter_offers_the_ranking_with_its_numbers() {
        let session = session();
        let owned = rows(&[("Unknown 1", 60.0, false)]);
        let queue = queue(&owned);
        let similar = resembles(&[("Milo", 0.71, 3), ("Ivan", 0.38, 1)]);
        let voice = view(
            &session,
            "Unknown 1",
            1,
            &queue,
            &[],
            &similar,
            &["Milo", "Ivan"],
            &owned[0].1,
        );
        let mut screen = Screen::default();
        screen.arrive(&voice);

        let derived = screen.view(&voice, &Free, Context::Reading);
        let names: Vec<&str> = derived.candidates.iter().map(|c| c.name.as_str()).collect();
        assert_eq!(names, ["Milo", "Ivan"]);
        assert_eq!(derived.candidates[0].similarity, Some(0.71));
        assert_eq!(derived.candidates[0].references, Some(3));
        assert_eq!(derived.candidate, Some(0));
    }

    /// AC #5: the filter resolves against every enrolled name, so a person the ranking dropped --
    /// every stored recording of them a stale embedding dimension -- is still reachable by typing.
    /// A name in neither list is not.
    #[test]
    fn typing_reaches_a_name_the_ranking_does_not_have() {
        let session = session();
        let owned = rows(&[("Unknown 1", 60.0, false)]);
        let queue = queue(&owned);
        let similar = resembles(&[("Milo", 0.71, 3)]);
        let enrolled = ["Milo", "Maya"];
        let voice = view(
            &session,
            "Unknown 1",
            1,
            &queue,
            &[],
            &similar,
            &enrolled,
            &owned[0].1,
        );
        let mut screen = Screen::default();
        screen.arrive(&voice);

        for c in "Maya".chars() {
            screen.answer(&voice, Event::Filter(c), &Free);
        }
        let derived = screen.view(&voice, &Free, Context::Reading);
        let names: Vec<&str> = derived.candidates.iter().map(|c| c.name.as_str()).collect();
        assert_eq!(names, ["Maya"]);
        // Reachable, and honest about having no similarity to report rather than inventing one.
        assert_eq!(derived.candidates[0].similarity, None);

        screen.answer(&voice, Event::ClearFilter, &Free);
        for c in "Quentin".chars() {
            screen.answer(&voice, Event::Filter(c), &Free);
        }
        assert!(
            screen
                .view(&voice, &Free, Context::Reading)
                .candidates
                .is_empty()
        );
    }

    /// AC #6: the answer carries the candidate's own spelling, which is what makes it write the
    /// same files the line prompt would have written for the same person.
    #[test]
    fn choosing_answers_with_the_enrolled_spelling_not_the_typed_text() {
        let session = session();
        let owned = rows(&[("Unknown 1", 60.0, false)]);
        let queue = queue(&owned);
        let similar = resembles(&[("Marco", 0.6, 2)]);
        let enrolled = ["Marco"];
        let voice = view(
            &session,
            "Unknown 1",
            1,
            &queue,
            &[],
            &similar,
            &enrolled,
            &owned[0].1,
        );
        let mut screen = Screen::default();
        screen.arrive(&voice);

        // A typo the near-miss tier reaches, in the user's own case: what lands on disk must be
        // the enrolled spelling and not this.
        for c in "marclo".chars() {
            screen.answer(&voice, Event::Filter(c), &Free);
        }
        assert_eq!(
            screen.answer(&voice, Event::Choose, &Free),
            Step::Answered(Answer::Named {
                name: "Marco".to_string(),
                anyway: false,
            })
        );
    }

    /// AC #7: a candidate the veto would refuse is unavailable, and choosing it does nothing.
    #[test]
    fn a_refused_candidate_cannot_be_chosen() {
        let session = session();
        let owned = rows(&[("Unknown 1", 60.0, false)]);
        let queue = queue(&owned);
        let similar = resembles(&[("Milo", 0.71, 3)]);
        let enrolled = ["Milo"];
        let voice = view(
            &session,
            "Unknown 1",
            1,
            &queue,
            &[],
            &similar,
            &enrolled,
            &owned[0].1,
        );
        let mut screen = Screen::default();
        screen.arrive(&voice);
        let vetoes = Vetoes("Milo");

        assert_eq!(screen.answer(&voice, Event::Choose, &vetoes), Step::Waiting);
        let derived = screen.view(&voice, &vetoes, Context::Reading);
        assert_eq!(
            derived.candidates[0].refusal,
            Some(meethook_enroll::Refusal::Vetoed {
                holder: Some("Unknown 2".to_string())
            })
        );
    }

    /// TASK-050.01 acceptance criterion #3: the key answers with the highlighted candidate and
    /// marks the voice answered -- which is what keeps the pass loop from asking it again once
    /// the run has moved on to committing the rest of the track.
    #[test]
    fn asserting_answers_with_the_highlighted_candidate_and_marks_the_voice_answered() {
        let session = session();
        let owned = rows(&[("Unknown 1", 60.0, false)]);
        let queue = queue(&owned);
        let similar = resembles(&[("Grace", 0.91, 1)]);
        let enrolled = ["Grace"];
        let voice = view(
            &session,
            "Unknown 1",
            1,
            &queue,
            &[],
            &similar,
            &enrolled,
            &owned[0].1,
        );
        let mut screen = Screen::default();
        screen.arrive(&voice);

        assert_eq!(
            screen.answer(&voice, Event::Assert, &Free),
            Step::Answered(Answer::OneSpeaker("Grace".to_string()))
        );
        let derived = screen.view(&voice, &Free, Context::Reading);
        assert_eq!(derived.rows[0].mark, Some(Mark::Answered));
    }

    /// A filter that resolves to nobody is not an assertion either: there is no highlighted
    /// candidate left to assert with, so the key gives nothing back -- the same rule Enter lives
    /// under, and the one that keeps a stray-keystroke press from answering with text the run
    /// would refuse.
    #[test]
    fn an_assertion_with_no_candidate_left_is_not_an_answer() {
        let session = session();
        let owned = rows(&[("Unknown 1", 60.0, false)]);
        let queue = queue(&owned);
        let similar = resembles(&[("Grace", 0.91, 1)]);
        let enrolled = ["Grace"];
        let voice = view(
            &session,
            "Unknown 1",
            1,
            &queue,
            &[],
            &similar,
            &enrolled,
            &owned[0].1,
        );
        let mut screen = Screen::default();
        screen.arrive(&voice);
        for c in "zzz".chars() {
            screen.answer(&voice, Event::Filter(c), &Free);
        }

        assert_eq!(screen.answer(&voice, Event::Assert, &Free), Step::Waiting);
        let derived = screen.view(&voice, &Free, Context::Reading);
        assert_eq!(derived.assertion, None);
    }

    /// TASK-050.01 acceptance criterion #5, the frame half: on a row the veto refuses, Enter
    /// still does nothing -- but the assertion goes through, because it never asks about this
    /// voice at all. Both facts sit in the same view: the refusal beside the row, and the
    /// preview of what the assertion will do.
    #[test]
    fn a_vetoed_candidate_still_answers_the_whole_track_by_its_own_key() {
        let session = session();
        let owned = rows(&[("Unknown 1", 60.0, false)]);
        let queue = queue(&owned);
        let similar = resembles(&[("Milo", 0.71, 3)]);
        let enrolled = ["Milo"];
        let voice = view(
            &session,
            "Unknown 1",
            1,
            &queue,
            &[],
            &similar,
            &enrolled,
            &owned[0].1,
        );
        let mut screen = Screen::default();
        screen.arrive(&voice);
        let vetoes = VetoesAsserting("Milo");

        assert_eq!(screen.answer(&voice, Event::Choose, &vetoes), Step::Waiting);
        assert_eq!(
            screen.answer(&voice, Event::Assert, &vetoes),
            Step::Answered(Answer::OneSpeaker("Milo".to_string()))
        );
        let derived = screen.view(&voice, &vetoes, Context::Reading);
        assert_eq!(
            derived.candidates[0].refusal,
            Some(meethook_enroll::Refusal::Vetoed {
                holder: Some("Unknown 2".to_string())
            })
        );
        assert_eq!(
            derived.assertion,
            Some(Assertion {
                voices: 3,
                vetoes_overridden: 1
            })
        );
    }

    /// With no candidates at all there is nothing to assert with: the key leaves the frame
    /// waiting, and the view carries no assertion line for a pane to print.
    #[test]
    fn an_unhighlighted_frame_leaves_nothing_to_assert() {
        let session = session();
        let owned = rows(&[("Unknown 1", 60.0, false)]);
        let queue = queue(&owned);
        let voice = view(&session, "Unknown 1", 1, &queue, &[], &[], &[], &owned[0].1);
        let mut screen = Screen::default();
        screen.arrive(&voice);

        assert_eq!(screen.answer(&voice, Event::Assert, &Free), Step::Waiting);
        let derived = screen.view(&voice, &Free, Context::Reading);
        assert_eq!(derived.assertion, None);
    }

    /// A candidate refused for taking a name off another voice can still be answered with -- by
    /// its own key, never by the one that chooses an unrefused candidate. The frame has already
    /// printed which voice pays and what it loses in the pane beside this row, which is what the
    /// second key means and Enter does not.
    #[test]
    fn a_taken_candidate_can_be_chosen_anyway_by_its_own_key() {
        let session = session();
        let owned = rows(&[("Unknown 1", 60.0, false)]);
        let queue = queue(&owned);
        let similar = resembles(&[("Milo", 0.71, 3)]);
        let enrolled = ["Milo"];
        let voice = view(
            &session,
            "Unknown 1",
            1,
            &queue,
            &[],
            &similar,
            &enrolled,
            &owned[0].1,
        );
        let mut screen = Screen::default();
        screen.arrive(&voice);
        let takes = Takes("Milo");

        assert_eq!(
            screen.answer(&voice, Event::Choose, &takes),
            Step::Waiting,
            "the ordinary key must go on refusing, or the two keys mean the same thing"
        );
        assert_eq!(
            screen.answer(&voice, Event::Anyway, &takes),
            Step::Answered(Answer::Named {
                name: "Milo".to_string(),
                anyway: true,
            })
        );
        assert_eq!(
            screen.view(&voice, &takes, Context::Reading).rows[0].mark,
            Some(Mark::Answered),
            "an answered voice is marked answered however it was answered"
        );
    }

    /// The heard-at-once veto is a different claim -- segmentation proved two voices are
    /// different people -- and this key is not the way to assert otherwise. Refused here as well
    /// as in the library, so the frame never offers a key the library would then refuse.
    #[test]
    fn the_heard_at_once_veto_is_refused_by_the_override_key_too() {
        let session = session();
        let owned = rows(&[("Unknown 1", 60.0, false)]);
        let queue = queue(&owned);
        let similar = resembles(&[("Milo", 0.71, 3)]);
        let enrolled = ["Milo"];
        let voice = view(
            &session,
            "Unknown 1",
            1,
            &queue,
            &[],
            &similar,
            &enrolled,
            &owned[0].1,
        );
        let mut screen = Screen::default();
        screen.arrive(&voice);
        let vetoes = Vetoes("Milo");

        for key in [Event::Choose, Event::Anyway] {
            assert_eq!(
                screen.answer(&voice, key, &vetoes),
                Step::Waiting,
                "{key:?} must not defeat the heard-at-once veto"
            );
        }
    }

    /// And nothing on a row nothing refuses: the two keys are not interchangeable in either
    /// direction, which is what makes the override a decision rather than a second Enter.
    #[test]
    fn the_override_key_does_nothing_where_nothing_is_refused() {
        let session = session();
        let owned = rows(&[("Unknown 1", 60.0, false)]);
        let queue = queue(&owned);
        let similar = resembles(&[("Milo", 0.71, 3)]);
        let enrolled = ["Milo"];
        let voice = view(
            &session,
            "Unknown 1",
            1,
            &queue,
            &[],
            &similar,
            &enrolled,
            &owned[0].1,
        );
        let mut screen = Screen::default();
        screen.arrive(&voice);

        assert_eq!(screen.answer(&voice, Event::Anyway, &Free), Step::Waiting);
        assert_eq!(
            screen.view(&voice, &Free, Context::Reading).rows[0].mark,
            None,
            "a key that did nothing may not mark the voice as answered"
        );
    }

    /// The queue rows as owned tuples, the shape [`queue`] projects into `Queued`. Named rather
    /// than spelled out at every signature, which would trip `clippy::type_complexity`.
    type OwnedRows = Vec<(String, Attribution, f64, bool)>;

    /// The question about a guessed fragment, with the guess reachable in the ranking: the
    /// fixture every test below this one asks about. The queue is built by the caller because
    /// it borrows from `owned`.
    fn guessed_voice() -> (
        SessionId,
        OwnedRows,
        Vec<Resemblance>,
        &'static [&'static str],
    ) {
        let session = session();
        let owned = vec![
            (
                "Unknown 1".to_string(),
                Attribution::Identified {
                    name: "Milo".to_string(),
                    similarity: 0.81,
                },
                240.0,
                false,
            ),
            (
                "Unknown 2".to_string(),
                Attribution::Tentative {
                    name: "Ivan".to_string(),
                    similarity: 0.38,
                },
                95.0,
                false,
            ),
            (
                "Unknown 3".to_string(),
                Attribution::Unknown("Unknown 3".to_string()),
                60.0,
                false,
            ),
        ];
        let similar = resembles(&[("Milo", 0.71, 3), ("Ivan", 0.38, 1)]);
        let enrolled: &[&str] = &["Milo", "Ivan"];
        (session, owned, similar, enrolled)
    }

    /// AC #2, the frame half: confirming sends exactly the answer typing the suggested name
    /// would -- `Named` with `anyway: false`, through the same tail Enter takes -- and the row
    /// settles like any other answer.
    #[test]
    fn confirming_a_guess_answers_named_with_the_suggested_name() {
        let (session, owned, similar, enrolled) = guessed_voice();
        let queue = queue(&owned);
        let voice = view(
            &session,
            "Unknown 2",
            2,
            &queue,
            &[],
            &similar,
            enrolled,
            &owned[1].1,
        );
        let mut screen = Screen::default();
        screen.arrive(&voice);

        assert_eq!(
            screen.answer(&voice, Event::Confirm, &Free),
            Step::Answered(Answer::Named {
                name: "Ivan".to_string(),
                anyway: false,
            })
        );
        let derived = screen.view(&voice, &Free, Context::Reading);
        assert_eq!(derived.rows[1].mark, Some(Mark::Answered));
        // The queue advances as after any answer: the next voice arrives without deferring.
        let third = view(
            &session,
            "Unknown 3",
            3,
            &queue,
            &[],
            &similar,
            enrolled,
            &owned[2].1,
        );
        assert_eq!(screen.arrive(&third), None);
        assert!(!screen.still_working());
    }

    /// Confirming is Enter after Tabbing to the guess: the highlight moves onto the suggested
    /// name, so the consequence pane previews what the confirm commits -- and a subsequent
    /// `o` would insist on the guess rather than whatever was highlighted.
    #[test]
    fn a_confirmed_guess_moves_the_highlight_onto_itself() {
        let (session, owned, similar, enrolled) = guessed_voice();
        let queue = queue(&owned);
        let voice = view(
            &session,
            "Unknown 2",
            2,
            &queue,
            &[],
            &similar,
            enrolled,
            &owned[1].1,
        );
        let mut screen = Screen::default();
        screen.arrive(&voice);
        // `Counted` rather than `Free`: its summary names the candidate, which is what makes
        // "the consequence follows the guess" assertable.
        let counted = Counted(Cell::new(0), Cell::new(0));

        assert_eq!(
            screen.answer(&voice, Event::Confirm, &counted),
            Step::Answered(Answer::Named {
                name: "Ivan".to_string(),
                anyway: false,
            })
        );
        // Ivan is the second of the ranked candidates; the highlight sits on it, and the
        // consequence follows the guess.
        assert_eq!(screen.candidate, 1);
        let derived = screen.view(&voice, &counted, Context::Reading);
        assert_eq!(derived.candidate, Some(1));
        assert_eq!(derived.consequence, vec!["would name this voice Ivan"]);
        // The footer's gate reads off the same data the arm does.
        assert_eq!(derived.guess, Some("Ivan"));
    }

    /// AC #2, the refusal half: a guess the gate refuses cannot be confirmed at all -- the no-op
    /// leaves nothing marked, and the override stays carried on the answer itself, aimed at the
    /// guess because the highlight moved onto it.
    #[test]
    fn a_refused_guess_cannot_be_confirmed_and_anyway_overrides_the_guess() {
        let (session, owned, similar, enrolled) = guessed_voice();
        let queue = queue(&owned);
        let voice = view(
            &session,
            "Unknown 2",
            2,
            &queue,
            &[],
            &similar,
            enrolled,
            &owned[1].1,
        );
        let mut screen = Screen::default();
        screen.arrive(&voice);
        let takes = Takes("Ivan");

        assert_eq!(
            screen.answer(&voice, Event::Confirm, &takes),
            Step::Waiting,
            "confirming goes through the identical refusal gate as typing"
        );
        assert_eq!(
            screen.view(&voice, &takes, Context::Reading).rows[1].mark,
            None,
            "a refused confirm marks nothing"
        );
        // The highlight now sits on the refused guess, which is exactly where insisting works.
        assert_eq!(
            screen.answer(&voice, Event::Anyway, &takes),
            Step::Answered(Answer::Named {
                name: "Ivan".to_string(),
                anyway: true,
            })
        );
    }

    /// Neither guess key exists on a voice nothing guessed about: the keys are not advertised
    /// there either, and pressing them changes nothing.
    #[test]
    fn confirm_and_deny_do_nothing_on_a_voice_without_a_guess() {
        let session = session();
        let identified = [(
            "Unknown 1".to_string(),
            Attribution::Identified {
                name: "Milo".to_string(),
                similarity: 0.81,
            },
            240.0,
            false,
        )];
        let unknown = rows(&[("Unknown 1", 60.0, false)]);
        for (what, owned) in [
            ("an identified voice", &identified[..]),
            ("a plain unknown voice", &unknown[..]),
        ] {
            let queue = queue(owned);
            let voice = view(&session, "Unknown 1", 1, &queue, &[], &[], &[], &owned[0].1);
            let mut screen = Screen::default();
            screen.arrive(&voice);

            assert_eq!(
                screen.answer(&voice, Event::Confirm, &Free),
                Step::Waiting,
                "{what}"
            );
            assert_eq!(
                screen.answer(&voice, Event::Deny, &Free),
                Step::Waiting,
                "{what}"
            );
            let derived = screen.view(&voice, &Free, Context::Reading);
            assert_eq!(
                derived.rows[0].mark, None,
                "neither key marks anything on {what}"
            );
            assert_eq!(derived.guess, None, "{what}");
        }
    }

    /// A divergent filter takes the guess out of the resolved candidates, and a confirm that
    /// could not be reached by Enter+Tab is a second path into the same answer -- which the
    /// ticket forbids, so the key gives nothing back.
    #[test]
    fn confirm_does_nothing_while_the_filter_resolves_elsewhere() {
        let (session, owned, similar, enrolled) = guessed_voice();
        let queue = queue(&owned);
        let voice = view(
            &session,
            "Unknown 2",
            2,
            &queue,
            &[],
            &similar,
            enrolled,
            &owned[1].1,
        );
        let mut screen = Screen::default();
        screen.arrive(&voice);
        // Nobody enrolled matches: the candidate list is empty and the guess is not in it.
        for c in "zzz".chars() {
            screen.answer(&voice, Event::Filter(c), &Free);
        }

        assert_eq!(screen.answer(&voice, Event::Confirm, &Free), Step::Waiting);
        assert_eq!(
            screen.view(&voice, &Free, Context::Reading).rows[1].mark,
            None,
            "a confirm that could not be typed marks nothing"
        );
    }

    /// AC #3, the frame half: refusing sends the denial answer with the guess as its name --
    /// the label minus its mark -- and the row settles like any other answer.
    #[test]
    fn denying_a_guess_commits_the_deny_answer_and_marks_the_row() {
        let (session, owned, similar, enrolled) = guessed_voice();
        let queue = queue(&owned);
        let voice = view(
            &session,
            "Unknown 2",
            2,
            &queue,
            &[],
            &similar,
            enrolled,
            &owned[1].1,
        );
        let mut screen = Screen::default();
        screen.arrive(&voice);

        assert_eq!(
            screen.answer(&voice, Event::Deny, &Free),
            Step::Answered(Answer::Deny {
                name: "Ivan".to_string(),
            })
        );
        let derived = screen.view(&voice, &Free, Context::Reading);
        assert_eq!(derived.rows[1].mark, Some(Mark::Answered));
    }

    /// Refusing is independent of the filter: the guess on screen is unambiguous even while
    /// the user is typing, so the key answers rather than waiting.
    #[test]
    fn denying_a_guess_works_while_typing() {
        let (session, owned, similar, enrolled) = guessed_voice();
        let queue = queue(&owned);
        let voice = view(
            &session,
            "Unknown 2",
            2,
            &queue,
            &[],
            &similar,
            enrolled,
            &owned[1].1,
        );
        let mut screen = Screen::default();
        screen.arrive(&voice);
        for c in "mi".chars() {
            screen.answer(&voice, Event::Filter(c), &Free);
        }

        assert_eq!(
            screen.answer(&voice, Event::Deny, &Free),
            Step::Answered(Answer::Deny {
                name: "Ivan".to_string(),
            })
        );
    }

    /// A denial settles its row, so the row leaves any staging it holds: the group answer
    /// enumerates members by number alone, and a denied row left standing would be named again
    /// by a commit from another anchor -- the one-member case of the staleness Assert already
    /// clears for the whole group. Only the denied row leaves; the rest of the staging stands.
    #[test]
    fn denying_a_marked_row_takes_just_that_row_out_of_the_staged_group() {
        let session = session();
        let owned: OwnedRows = vec![
            (
                "Unknown 1".to_string(),
                Attribution::Tentative {
                    name: "Ivan".to_string(),
                    similarity: 0.38,
                },
                95.0,
                false,
            ),
            (
                "Unknown 2".to_string(),
                Attribution::Tentative {
                    name: "Ivan".to_string(),
                    similarity: 0.41,
                },
                80.0,
                false,
            ),
            (
                "Unknown 3".to_string(),
                Attribution::Tentative {
                    name: "Ivan".to_string(),
                    similarity: 0.36,
                },
                70.0,
                false,
            ),
        ];
        let queue = queue(&owned);
        let similar = resembles(&[("Ivan", 0.38, 1)]);
        let enrolled: &[&str] = &["Ivan"];
        let voice = view(
            &session,
            "Unknown 1",
            1,
            &queue,
            &[],
            &similar,
            enrolled,
            &owned[0].1,
        );
        let mut screen = Screen::default();
        screen.arrive(&voice);
        // Stage all three rows together with the anchor.
        screen.answer(&voice, Event::Mark, &Free);
        screen.answer(&voice, Event::Down, &Free);
        screen.answer(&voice, Event::Mark, &Free);
        screen.answer(&voice, Event::Down, &Free);
        screen.answer(&voice, Event::Mark, &Free);
        let groups = Groups("Ivan");

        assert_eq!(
            screen.answer(&voice, Event::Deny, &Free),
            Step::Answered(Answer::Deny {
                name: "Ivan".to_string(),
            })
        );
        assert!(
            !screen.group.contains("Unknown 1"),
            "the denial takes its row out of the staging"
        );
        assert!(
            screen.group.contains("Unknown 2") && screen.group.contains("Unknown 3"),
            "only the denied row leaves: the rest of the staging stands"
        );
        // The denied row can no longer ride along in a group commit either: out of the
        // staging, the same key meets the lone-row gate instead, where the vetoed candidate
        // waits rather than naming a voice the denial just refused.
        assert_eq!(screen.answer(&voice, Event::Choose, &groups), Step::Waiting);
        // The remaining staged rows still commit together as a group from their own anchor.
        let second = view(
            &session,
            "Unknown 2",
            2,
            &queue,
            &[],
            &similar,
            enrolled,
            &owned[1].1,
        );
        assert_eq!(screen.arrive(&second), None);

        assert_eq!(
            screen.answer(&second, Event::Choose, &groups),
            Step::Answered(Answer::Group {
                name: "Ivan".to_string(),
                members: vec!["Unknown 2".to_string(), "Unknown 3".to_string()],
            })
        );
    }

    /// Skipping settles the row too, so it leaves the staging for the reason the denial gives:
    /// consistency between the two keys that settle a row without naming it.
    #[test]
    fn skipping_a_marked_row_takes_just_that_row_out_of_the_staged_group() {
        let session = session();
        let owned = rows(&[("Unknown 1", 60.0, false), ("Unknown 2", 60.0, false)]);
        let queue = queue(&owned);
        let voice = view(&session, "Unknown 1", 1, &queue, &[], &[], &[], &owned[0].1);
        let mut screen = Screen::default();
        screen.arrive(&voice);
        screen.answer(&voice, Event::Mark, &Free);
        screen.answer(&voice, Event::Down, &Free);
        screen.answer(&voice, Event::Mark, &Free);

        assert_eq!(
            screen.answer(&voice, Event::Skip, &Free),
            Step::Answered(Answer::Skip)
        );
        assert!(
            !screen.group.contains("Unknown 1"),
            "the skip takes its row out of the staging"
        );
        assert!(
            screen.group.contains("Unknown 2"),
            "only the skipped row leaves: the rest of the staging stands"
        );
    }

    /// AC #5: steering to a guess row, deferring it, and coming back round behaves as today's
    /// Mark/Position machinery specifies -- the deferral lands, the target clears on arrival,
    /// and the confirm there uses the steered voice's own suggestion.
    #[test]
    fn deferring_a_guess_row_steers_and_confirm_uses_the_steered_guess() {
        let (session, owned, similar, enrolled) = guessed_voice();
        let queue = queue(&owned);
        let mut screen = Screen::default();

        // Asked about the guessed fragment; steer away from it.
        let second = view(
            &session,
            "Unknown 2",
            2,
            &queue,
            &[],
            &similar,
            enrolled,
            &owned[1].1,
        );
        screen.arrive(&second);
        screen.answer(&second, Event::Up, &Free);
        assert_eq!(
            screen.answer(&second, Event::Select, &Free),
            Step::Answered(Answer::Later)
        );
        assert!(screen.still_working());

        // The pass re-offers: Unknown 1 is the target, then the user steers back to the guess.
        let first = view(
            &session,
            "Unknown 1",
            1,
            &queue,
            &[],
            &similar,
            enrolled,
            &owned[0].1,
        );
        assert_eq!(screen.arrive(&first), None);
        assert!(!screen.still_working());
        screen.answer(&first, Event::Down, &Free);
        assert_eq!(
            screen.answer(&first, Event::Select, &Free),
            Step::Answered(Answer::Later)
        );
        assert!(screen.still_working());

        // The guess comes round again as the target; confirming there names its suggestion.
        assert_eq!(screen.arrive(&second), None);
        assert!(!screen.still_working());
        assert_eq!(
            screen.answer(&second, Event::Confirm, &Free),
            Step::Answered(Answer::Named {
                name: "Ivan".to_string(),
                anyway: false,
            })
        );
    }

    /// Group interaction inherited wholesale: a confirm on a marked anchor routes through the
    /// group commit exactly as Choose does, members in queue order and the staging consumed.
    #[test]
    fn confirming_a_guess_on_a_marked_anchor_returns_the_group_answer() {
        let session = session();
        let owned = vec![
            (
                "Unknown 1".to_string(),
                Attribution::Unknown("Unknown 1".to_string()),
                60.0,
                false,
            ),
            (
                "Unknown 2".to_string(),
                Attribution::Tentative {
                    name: "Grace".to_string(),
                    similarity: 0.40,
                },
                60.0,
                false,
            ),
            (
                "Unknown 3".to_string(),
                Attribution::Unknown("Unknown 3".to_string()),
                60.0,
                false,
            ),
        ];
        let queue = queue(&owned);
        let similar = resembles(&[("Grace", 0.40, 1)]);
        let enrolled = ["Grace"];
        let voice = view(
            &session,
            "Unknown 2",
            2,
            &queue,
            &[],
            &similar,
            &enrolled,
            &owned[1].1,
        );
        let mut screen = Screen::default();
        screen.arrive(&voice);
        // Stage the anchor and the third row together.
        screen.answer(&voice, Event::Mark, &Free);
        screen.answer(&voice, Event::Down, &Free);
        screen.answer(&voice, Event::Mark, &Free);
        let groups = Groups("Grace");

        assert_eq!(
            screen.answer(&voice, Event::Confirm, &groups),
            Step::Answered(Answer::Group {
                name: "Grace".to_string(),
                members: vec!["Unknown 2".to_string(), "Unknown 3".to_string()],
            })
        );
        assert!(
            screen.group.is_empty(),
            "one confirmation is one group commit: the staging is consumed"
        );
        let derived = screen.view(&voice, &groups, Context::Reading);
        assert_eq!(derived.rows[1].mark, Some(Mark::Answered));
    }

    /// AC #8: unrecognised text with Choose pressed does nothing at all, and creating somebody is
    /// its own key. Trimmed on the way out, matching how a name given up front is normalised.
    #[test]
    fn creating_a_person_is_its_own_key_and_never_a_fallback() {
        let session = session();
        let owned = rows(&[("Unknown 1", 60.0, false)]);
        let queue = queue(&owned);
        let enrolled = ["Milo"];
        let voice = view(
            &session,
            "Unknown 1",
            1,
            &queue,
            &[],
            &[],
            &enrolled,
            &owned[0].1,
        );
        let mut screen = Screen::default();
        screen.arrive(&voice);

        for c in " Maya ".chars() {
            screen.answer(&voice, Event::Filter(c), &Free);
        }
        assert_eq!(screen.answer(&voice, Event::Choose, &Free), Step::Waiting);
        assert_eq!(
            screen.answer(&voice, Event::NewPerson, &Free),
            Step::Answered(Answer::Named {
                name: "Maya".to_string(),
                anyway: false,
            })
        );

        // And a name of nothing but spaces is not a person either.
        let mut screen = Screen::default();
        screen.arrive(&voice);
        screen.answer(&voice, Event::Filter(' '), &Free);
        assert_eq!(
            screen.answer(&voice, Event::NewPerson, &Free),
            Step::Waiting
        );
    }

    /// AC #9: the consequence is computed once per *highlighted candidate*, not once per
    /// keystroke -- and the memo does not survive the question, because the database moves under
    /// it after every accepted answer.
    #[test]
    fn the_consequence_costs_one_call_per_highlighted_candidate() {
        let session = session();
        let owned = rows(&[("Unknown 1", 60.0, false)]);
        let queue = queue(&owned);
        let similar = resembles(&[("Marco", 0.6, 2)]);
        let enrolled = ["Marco"];
        let voice = view(
            &session,
            "Unknown 1",
            1,
            &queue,
            &[],
            &similar,
            &enrolled,
            &owned[0].1,
        );
        let mut screen = Screen::default();
        screen.arrive(&voice);
        let counted = Counted(Cell::new(0), Cell::new(0));

        // Six keystrokes, each followed by the redraw a real loop would do, all of them
        // highlighting the one candidate the filter can mean -- the first four by prefix and the
        // last two by near miss, so the highlight never moves off Marco.
        for c in "Marclo".chars() {
            screen.answer(&voice, Event::Filter(c), &counted);
            let derived = screen.view(&voice, &counted, Context::Reading);
            assert_eq!(derived.consequence, ["would name this voice Marco"]);
        }
        assert_eq!(counted.0.get(), 1, "one distinct highlight, one call");

        // The next question starts from nothing: a preview taken against the old database would
        // be stale as well as expensive.
        screen.arrive(&voice);
        screen.view(&voice, &counted, Context::Reading);
        assert_eq!(counted.0.get(), 2);
    }

    /// AC #10: both exits are available, and each is the answer `enroll_session` already honours.
    #[test]
    fn skipping_and_quitting_are_both_available() {
        let session = session();
        let owned = rows(&[("Unknown 1", 60.0, false)]);
        let queue = queue(&owned);
        let voice = view(&session, "Unknown 1", 1, &queue, &[], &[], &[], &owned[0].1);
        let mut screen = Screen::default();
        screen.arrive(&voice);
        assert_eq!(
            screen.answer(&voice, Event::Skip, &Free),
            Step::Answered(Answer::Skip)
        );
        assert_eq!(
            screen.answer(&voice, Event::Quit, &Free),
            Step::Answered(Answer::Quit)
        );
    }

    /// TASK-049 acceptance criterion #5, from the frame's side: leaving a session is an answer
    /// given while a voice is on the screen, so no steer is outstanding when the key is read and
    /// none is left behind by it -- the frame cannot make the exit look like a stalled pass.
    #[test]
    fn leaving_a_session_is_an_answer_and_not_a_steer() {
        let session = session();
        let owned = rows(&[("Unknown 1", 60.0, false), ("Unknown 2", 30.0, false)]);
        let queue = queue(&owned);
        let voice = view(&session, "Unknown 1", 1, &queue, &[], &[], &[], &owned[0].1);
        let mut screen = Screen::default();
        screen.arrive(&voice);

        assert!(
            !screen.still_working(),
            "a key is only ever read with no target set"
        );
        assert_eq!(
            screen.answer(&voice, Event::Leave, &Free),
            Step::Answered(Answer::Leave)
        );
        assert!(
            !screen.still_working(),
            "leaving sets no target, so the loop is not told to keep the session open"
        );
    }

    /// AC #11: the snippets scroll past the three a line prompt prints, and clamp at both ends.
    #[test]
    fn snippets_scroll_past_three_and_clamp() {
        let session = session();
        let owned = rows(&[("Unknown 1", 60.0, false)]);
        let queue = queue(&owned);
        let snippets = ["one", "two", "three", "four", "five"].map(snippet);
        let voice = view(
            &session,
            "Unknown 1",
            1,
            &queue,
            &snippets,
            &[],
            &[],
            &owned[0].1,
        );
        let mut screen = Screen::default();
        screen.arrive(&voice);

        assert_eq!(screen.view(&voice, &Free, Context::Reading).snippet, 0);
        screen.answer(&voice, Event::SnippetUp, &Free);
        assert_eq!(
            screen.view(&voice, &Free, Context::Reading).snippet,
            0,
            "clamped at the top"
        );
        for _ in 0..10 {
            screen.answer(&voice, Event::SnippetDown, &Free);
        }
        assert_eq!(
            screen.view(&voice, &Free, Context::Reading).snippet,
            4,
            "clamped with the last snippet at the top"
        );
        // The one-rule claim `selected_index` exists for: the marked row and the row that would
        // play are the same row at both clamps.
        let derived = screen.view(&voice, &Free, Context::Reading).snippet;
        assert_eq!(screen.selected(&voice).map(|(i, _)| i), Some(derived));
        for _ in 0..10 {
            screen.answer(&voice, Event::SnippetUp, &Free);
        }
        let derived = screen.view(&voice, &Free, Context::Reading).snippet;
        assert_eq!(derived, 0);
        assert_eq!(screen.selected(&voice).map(|(i, _)| i), Some(derived));
    }

    /// The selection is the unit of listening: whichever line is selected is the line whose
    /// samples the shell would be handed, so every turn the voice took is reachable rather than
    /// only the longest representative one.
    #[test]
    fn the_selected_line_is_the_one_that_would_play() {
        let session = session();
        let owned = rows(&[("Unknown 1", 60.0, false)]);
        let queue = queue(&owned);
        let audio: [[f32; 1]; 5] = [[0.1], [0.2], [0.3], [0.4], [0.5]];
        let snippets = [
            heard("one", 0.0, &audio[0]),
            heard("two", 12.0, &audio[1]),
            heard("three", 47.5, &audio[2]),
            heard("four", 61.0, &audio[3]),
            heard("five", 90.0, &audio[4]),
        ];
        let voice = view(
            &session,
            "Unknown 1",
            1,
            &queue,
            &snippets,
            &[],
            &[],
            &owned[0].1,
        );
        let mut screen = Screen::default();
        screen.arrive(&voice);

        assert_eq!(
            screen.selected(&voice).map(|(i, s)| (i, s.text)),
            Some((0, "one"))
        );
        screen.answer(&voice, Event::SnippetDown, &Free);
        screen.answer(&voice, Event::SnippetDown, &Free);
        let (index, snippet) = screen.selected(&voice).expect("five lines to choose from");
        assert_eq!(index, 2);
        assert_eq!(snippet.text, "three");
        assert_eq!(snippet.start, 47.5);
        assert_eq!(
            snippet.audio, &audio[2],
            "the third line's samples, not the first's"
        );
    }

    /// A voice with nothing transcribed has no line to play, which is what lets the shell say so
    /// rather than spawn a player over no samples at all.
    #[test]
    fn a_voice_with_no_transcript_has_no_line_to_play() {
        let session = session();
        let owned = rows(&[("Unknown 1", 60.0, false)]);
        let queue = queue(&owned);
        let voice = view(&session, "Unknown 1", 1, &queue, &[], &[], &[], &owned[0].1);
        let mut screen = Screen::default();
        screen.arrive(&voice);

        assert!(screen.selected(&voice).is_none());
        // And moving the selection over nothing stays nothing rather than becoming an index.
        screen.answer(&voice, Event::SnippetDown, &Free);
        assert!(screen.selected(&voice).is_none());
    }

    /// A selected line whose samples are missing -- a truncated or absent `speaker.wav` -- is
    /// still a selected line. The emptiness is what the shell reports on rather than something
    /// that hides the row.
    #[test]
    fn a_selected_line_with_no_samples_is_still_the_selected_line() {
        let session = session();
        let owned = rows(&[("Unknown 1", 60.0, false)]);
        let queue = queue(&owned);
        let snippets = [heard("one", 0.0, &[]), heard("two", 3.0, &[])];
        let voice = view(
            &session,
            "Unknown 1",
            1,
            &queue,
            &snippets,
            &[],
            &[],
            &owned[0].1,
        );
        let mut screen = Screen::default();
        screen.arrive(&voice);

        let (index, snippet) = screen.selected(&voice).expect("two lines to choose from");
        assert_eq!(index, 0);
        assert!(snippet.audio.is_empty());
    }

    /// The session changing resets everything the state holds, so a cursor left on session A's
    /// row 7 cannot select session B's row 7.
    #[test]
    fn a_new_session_resets_the_cursor_the_filter_and_the_memo() {
        let a = session();
        let b = other_session();
        let owned = rows(&[("Unknown 1", 60.0, false), ("Unknown 2", 60.0, false)]);
        let queue = queue(&owned);
        let similar = resembles(&[("Milo", 0.71, 3)]);
        let enrolled = ["Milo"];
        let mut screen = Screen::default();
        let counted = Counted(Cell::new(0), Cell::new(0));

        let second = view(
            &a,
            "Unknown 2",
            2,
            &queue,
            &[],
            &similar,
            &enrolled,
            &owned[1].1,
        );
        screen.arrive(&second);
        // A filter that leaves a candidate highlighted, so the cost memo has something in it to
        // survive or not.
        screen.answer(&second, Event::Filter('M'), &counted);
        screen.answer(&second, Event::Up, &counted);
        screen.answer(&second, Event::Select, &counted);
        screen.view(&second, &counted, Context::Reading);
        assert!(screen.still_working());
        assert_eq!(counted.0.get(), 1);

        let elsewhere = view(
            &b,
            "Unknown 2",
            2,
            &queue,
            &[],
            &similar,
            &enrolled,
            &owned[1].1,
        );
        assert_eq!(screen.arrive(&elsewhere), None);
        assert!(!screen.still_working());
        let derived = screen.view(&elsewhere, &counted, Context::Reading);
        assert_eq!(derived.filter, "");
        assert_eq!(derived.cursor, 1, "snapped to this session's own row");
        assert!(derived.rows.iter().all(|row| row.mark.is_none()));
        assert_eq!(counted.0.get(), 2, "the memo did not survive the session");
    }

    /// AC #1, the toggle half: the mark lands on the cursor row and leaves again, and neither
    /// press answers the question.
    #[test]
    fn toggling_a_mark_adds_and_removes_the_cursor_row() {
        let session = session();
        let owned = rows(&[("Unknown 1", 60.0, false), ("Unknown 2", 60.0, false)]);
        let queue = queue(&owned);
        let voice = view(&session, "Unknown 1", 1, &queue, &[], &[], &[], &owned[0].1);
        let mut screen = Screen::default();
        screen.arrive(&voice);

        // The cursor starts on the asked-about row; move it to the other before marking.
        screen.answer(&voice, Event::Down, &Free);
        assert_eq!(screen.answer(&voice, Event::Mark, &Free), Step::Waiting);
        let derived = screen.view(&voice, &Free, Context::Reading);
        assert!(derived.rows[1].in_group, "the cursor row carries the mark");
        assert!(!derived.rows[0].in_group);

        assert_eq!(screen.answer(&voice, Event::Mark, &Free), Step::Waiting);
        let derived = screen.view(&voice, &Free, Context::Reading);
        assert!(
            !derived.rows[1].in_group,
            "the second press takes it off again"
        );
    }

    /// AC #1, the lifetime half: marks persist across questions within the session and are
    /// wiped by a session change, the same two rules `decided` lives under.
    #[test]
    fn marks_survive_subsequent_questions_and_a_session_change_wipes_them() {
        let a = session();
        let b = other_session();
        let owned = rows(&[
            ("Unknown 1", 60.0, false),
            ("Unknown 2", 60.0, false),
            ("Unknown 3", 60.0, false),
        ]);
        let queue = queue(&owned);
        let mut screen = Screen::default();

        let first = view(&a, "Unknown 1", 1, &queue, &[], &[], &[], &owned[0].1);
        screen.arrive(&first);
        screen.answer(&first, Event::Down, &Free);
        screen.answer(&first, Event::Mark, &Free);
        screen.answer(&first, Event::Down, &Free);
        screen.answer(&first, Event::Mark, &Free);

        let second = view(&a, "Unknown 2", 2, &queue, &[], &[], &[], &owned[1].1);
        screen.arrive(&second);
        let derived = screen.view(&second, &Free, Context::Reading);
        assert!(
            derived.rows[1].in_group && derived.rows[2].in_group,
            "the staging survived the question changing"
        );

        let elsewhere = view(&b, "Unknown 2", 2, &queue, &[], &[], &[], &owned[1].1);
        screen.arrive(&elsewhere);
        let derived = screen.view(&elsewhere, &Free, Context::Reading);
        assert!(
            derived.rows.iter().all(|row| !row.in_group),
            "a different session resets the whole screen, staging included"
        );
    }

    /// The ticket's edge case, both variants: a row already dealt with this run cannot join the
    /// group, and the frame says why rather than silently dropping the press.
    #[test]
    fn marking_a_decided_row_is_refused_with_a_status_line() {
        let session = session();
        let owned = rows(&[("Unknown 1", 60.0, false), ("Unknown 2", 60.0, false)]);
        let queue = queue(&owned);
        let similar = resembles(&[("Milo", 0.71, 3)]);
        let enrolled = ["Milo"];

        // Skipped variant.
        let mut screen = Screen::default();
        let first = view(
            &session,
            "Unknown 1",
            1,
            &queue,
            &[],
            &similar,
            &enrolled,
            &owned[0].1,
        );
        screen.arrive(&first);
        screen.answer(&first, Event::Skip, &Free);
        let second = view(
            &session,
            "Unknown 2",
            2,
            &queue,
            &[],
            &similar,
            &enrolled,
            &owned[1].1,
        );
        screen.arrive(&second);
        screen.answer(&second, Event::Up, &Free);
        assert_eq!(screen.answer(&second, Event::Mark, &Free), Step::Waiting);
        assert!(screen.group.is_empty());
        let derived = screen.view(&second, &Free, Context::Reading);
        assert_eq!(
            derived.status,
            Some("Unknown 1 was skipped in this run, so it cannot be marked")
        );

        // Answered variant.
        let mut screen = Screen::default();
        screen.arrive(&first);
        assert_eq!(
            screen.answer(&first, Event::Choose, &Free),
            Step::Answered(Answer::Named {
                name: "Milo".to_string(),
                anyway: false,
            })
        );
        screen.arrive(&second);
        screen.answer(&second, Event::Up, &Free);
        assert_eq!(screen.answer(&second, Event::Mark, &Free), Step::Waiting);
        assert!(screen.group.is_empty());
        let derived = screen.view(&second, &Free, Context::Reading);
        assert_eq!(
            derived.status,
            Some("Unknown 1 was answered in this run, so it cannot be marked")
        );
    }

    /// AC #3: choosing a name while a marked row is being asked commits the whole group in one
    /// answer, members in queue order, and consumes the staging.
    #[test]
    fn choosing_a_name_for_a_marked_anchor_returns_the_group_answer() {
        let session = session();
        let owned = rows(&[
            ("Unknown 1", 60.0, false),
            ("Unknown 2", 60.0, false),
            ("Unknown 3", 60.0, false),
        ]);
        let queue = queue(&owned);
        let similar = resembles(&[("Grace", 0.9, 1)]);
        let enrolled = ["Grace"];
        let voice = view(
            &session,
            "Unknown 1",
            1,
            &queue,
            &[],
            &similar,
            &enrolled,
            &owned[0].1,
        );
        let mut screen = Screen::default();
        screen.arrive(&voice);
        // Stage all three rows together with the anchor.
        screen.answer(&voice, Event::Mark, &Free);
        screen.answer(&voice, Event::Down, &Free);
        screen.answer(&voice, Event::Mark, &Free);
        screen.answer(&voice, Event::Down, &Free);
        screen.answer(&voice, Event::Mark, &Free);
        let groups = Groups("Grace");

        assert_eq!(
            screen.answer(&voice, Event::Choose, &groups),
            Step::Answered(Answer::Group {
                name: "Grace".to_string(),
                members: vec![
                    "Unknown 1".to_string(),
                    "Unknown 2".to_string(),
                    "Unknown 3".to_string(),
                ],
            })
        );
        assert!(
            screen.group.is_empty(),
            "one confirmation is one group commit: the staging is consumed"
        );
        let derived = screen.view(&voice, &groups, Context::Reading);
        assert_eq!(derived.rows[0].mark, Some(Mark::Answered));
    }

    /// Choosing an unmarked anchor behaves exactly as today even with other rows staged: marks
    /// stay inert until a member is asked about, and the staging survives the plain answer.
    #[test]
    fn choosing_an_unmarked_anchor_behaves_as_today_even_with_other_rows_marked() {
        let session = session();
        let owned = rows(&[
            ("Unknown 1", 60.0, false),
            ("Unknown 2", 60.0, false),
            ("Unknown 3", 60.0, false),
        ]);
        let queue = queue(&owned);
        let similar = resembles(&[("Grace", 0.9, 1)]);
        let enrolled = ["Grace"];
        let voice = view(
            &session,
            "Unknown 1",
            1,
            &queue,
            &[],
            &similar,
            &enrolled,
            &owned[0].1,
        );
        let mut screen = Screen::default();
        screen.arrive(&voice);
        // Stage only the third row; the anchor stays unmarked.
        screen.answer(&voice, Event::Down, &Free);
        screen.answer(&voice, Event::Down, &Free);
        screen.answer(&voice, Event::Mark, &Free);

        assert_eq!(
            screen.answer(&voice, Event::Choose, &Free),
            Step::Answered(Answer::Named {
                name: "Grace".to_string(),
                anyway: false,
            })
        );
        assert!(
            screen.group.contains("Unknown 3"),
            "the plain answer touches no staging"
        );
    }

    /// A typed name on a marked anchor commits the group under the typed spelling: the create-
    /// somebody key has no refusal gate, so nothing stands between the staging and the commit.
    #[test]
    fn a_new_person_name_on_a_marked_anchor_returns_the_group() {
        let session = session();
        let owned = rows(&[
            ("Unknown 1", 60.0, false),
            ("Unknown 2", 60.0, false),
            ("Unknown 3", 60.0, false),
        ]);
        let queue = queue(&owned);
        let voice = view(&session, "Unknown 1", 1, &queue, &[], &[], &[], &owned[0].1);
        let mut screen = Screen::default();
        screen.arrive(&voice);
        screen.answer(&voice, Event::Mark, &Free);
        screen.answer(&voice, Event::Down, &Free);
        screen.answer(&voice, Event::Down, &Free);
        screen.answer(&voice, Event::Mark, &Free);
        for c in "Maya".chars() {
            screen.answer(&voice, Event::Filter(c), &Free);
        }

        assert_eq!(
            screen.answer(&voice, Event::NewPerson, &Free),
            Step::Answered(Answer::Group {
                name: "Maya".to_string(),
                members: vec!["Unknown 1".to_string(), "Unknown 3".to_string()],
            })
        );
        assert!(screen.group.is_empty());
    }

    /// A lone mark commits as a one-member group: the library pins that a one-member group is
    /// byte-identical to plain naming, so the frame needs no size-1 special case and the
    /// preview and the commit cannot diverge.
    #[test]
    fn a_lone_mark_commits_as_a_one_member_group() {
        let session = session();
        let owned = rows(&[("Unknown 1", 60.0, false), ("Unknown 2", 60.0, false)]);
        let queue = queue(&owned);
        let similar = resembles(&[("Grace", 0.9, 1)]);
        let enrolled = ["Grace"];
        let voice = view(
            &session,
            "Unknown 1",
            1,
            &queue,
            &[],
            &similar,
            &enrolled,
            &owned[0].1,
        );
        let mut screen = Screen::default();
        screen.arrive(&voice);
        screen.answer(&voice, Event::Mark, &Free);
        let groups = Groups("Grace");

        assert_eq!(
            screen.answer(&voice, Event::Choose, &groups),
            Step::Answered(Answer::Group {
                name: "Grace".to_string(),
                members: vec!["Unknown 1".to_string()],
            })
        );
    }

    /// The prune the group invariant rests on: a member answered or skipped this run drops out
    /// of the staging on arrival, so the next group answer carries only what is still open.
    #[test]
    fn decided_rows_are_pruned_from_the_group_on_arrival() {
        let session = session();
        let owned = rows(&[
            ("Unknown 1", 60.0, false),
            ("Unknown 2", 60.0, false),
            ("Unknown 3", 60.0, false),
        ]);
        let queue = queue(&owned);
        let similar = resembles(&[("Grace", 0.9, 1)]);
        let enrolled = ["Grace"];
        let mut screen = Screen::default();

        let first = view(
            &session,
            "Unknown 1",
            1,
            &queue,
            &[],
            &similar,
            &enrolled,
            &owned[0].1,
        );
        screen.arrive(&first);
        screen.answer(&first, Event::Mark, &Free);
        screen.answer(&first, Event::Down, &Free);
        screen.answer(&first, Event::Down, &Free);
        screen.answer(&first, Event::Mark, &Free);

        // Unknown 3 arrives, gets skipped, and comes back around to Unknown 1.
        let third = view(
            &session,
            "Unknown 3",
            3,
            &queue,
            &[],
            &similar,
            &enrolled,
            &owned[2].1,
        );
        screen.arrive(&third);
        screen.answer(&third, Event::Skip, &Free);
        screen.arrive(&first);
        assert_eq!(screen.group.len(), 1, "the skipped member dropped out");

        let groups = Groups("Grace");
        assert_eq!(
            screen.answer(&first, Event::Choose, &groups),
            Step::Answered(Answer::Group {
                name: "Grace".to_string(),
                members: vec!["Unknown 1".to_string()],
            })
        );
    }

    /// The memo discipline pinned for the group door the way AC #9 pins it for the single voice:
    /// one `group_of` per distinct highlighted candidate per question, and none surviving the
    /// question.
    #[test]
    fn the_group_preview_costs_one_call_per_highlighted_candidate() {
        let session = session();
        let owned = rows(&[
            ("Unknown 1", 60.0, false),
            ("Unknown 2", 60.0, false),
            ("Unknown 3", 60.0, false),
        ]);
        let queue = queue(&owned);
        let similar = resembles(&[("Marco", 0.6, 2), ("Ivan", 0.38, 1)]);
        let enrolled = ["Marco", "Ivan"];
        let voice = view(
            &session,
            "Unknown 1",
            1,
            &queue,
            &[],
            &similar,
            &enrolled,
            &owned[0].1,
        );
        let mut screen = Screen::default();
        screen.arrive(&voice);
        screen.answer(&voice, Event::Mark, &Free);
        screen.answer(&voice, Event::Down, &Free);
        screen.answer(&voice, Event::Down, &Free);
        screen.answer(&voice, Event::Mark, &Free);
        let counted = Counted(Cell::new(0), Cell::new(0));

        // Three redraws over two distinct highlights: Marco, Ivan, back to Marco.
        screen.view(&voice, &counted, Context::Reading);
        screen.answer(&voice, Event::CandidateDown, &counted);
        screen.view(&voice, &counted, Context::Reading);
        screen.answer(&voice, Event::CandidateUp, &counted);
        screen.view(&voice, &counted, Context::Reading);
        assert_eq!(counted.1.get(), 2, "two distinct highlights, two calls");

        // The next question starts from nothing, beside the single-voice memo.
        screen.arrive(&voice);
        screen.view(&voice, &counted, Context::Reading);
        assert_eq!(
            counted.1.get(),
            3,
            "the group memo did not survive the question"
        );
    }

    /// [`Groups`] with a call counter on the group door, for the stale-memo regression.
    struct CountingGroups(Groups, Cell<u32>);

    impl Costs for CountingGroups {
        fn of(&self, name: &str) -> Cost {
            self.0.of(name)
        }

        fn group_of(&self, name: &str, members: &[&str]) -> Option<GroupConsequence> {
            self.1.set(self.1.get() + 1);
            self.0.group_of(name, members)
        }

        fn fragment_group_of(&self, name: &str, members: &[&str]) -> Option<GroupConsequence> {
            self.0.fragment_group_of(name, members)
        }
    }

    /// Marks are placed while the question is open, so the member set is not constant within
    /// one: a toggle must invalidate whatever preview was computed against the old set, or the
    /// pane understates what the commit would do -- the live pass that caught this marked the
    /// second row after the first preview had already been taken.
    #[test]
    fn marking_a_row_after_the_preview_was_computed_invalidates_the_memo() {
        let session = session();
        let owned = rows(&[
            ("Unknown 1", 60.0, false),
            ("Unknown 2", 60.0, false),
            ("Unknown 3", 60.0, false),
        ]);
        let queue = queue(&owned);
        let similar = resembles(&[("Grace", 0.9, 1)]);
        let enrolled = ["Grace"];
        let voice = view(
            &session,
            "Unknown 1",
            1,
            &queue,
            &[],
            &similar,
            &enrolled,
            &owned[0].1,
        );
        let mut screen = Screen::default();
        screen.arrive(&voice);
        screen.answer(&voice, Event::Mark, &Free);
        let counted = CountingGroups(Groups("Grace"), Cell::new(0));

        // The first preview is computed against the one-member group and memoised.
        let derived = screen.view(&voice, &counted, Context::Reading);
        let applied: Vec<String> = derived
            .group
            .expect("a mark and a highlight")
            .applied
            .clone();
        assert_eq!(applied, vec!["Unknown 1".to_string()]);
        assert_eq!(counted.1.get(), 1);

        // A second row joins: the cached preview is the wrong one now, and the pane must say
        // so before any key applies the group.
        screen.answer(&voice, Event::Down, &Free);
        screen.answer(&voice, Event::Down, &Free);
        screen.answer(&voice, Event::Mark, &Free);
        let derived = screen.view(&voice, &counted, Context::Reading);
        let applied: Vec<String> = derived.group.expect("marks still active").applied.clone();
        assert_eq!(
            applied,
            vec!["Unknown 1".to_string(), "Unknown 3".to_string()],
            "the preview was recomputed against the new member set"
        );
        assert_eq!(counted.1.get(), 2, "the toggle cleared the memo");
        // And toggling the row back off invalidates again: the three-member preview would
        // overstate the two-member commit.
        screen.answer(&voice, Event::Mark, &Free);
        let derived = screen.view(&voice, &counted, Context::Reading);
        let applied: Vec<String> = derived.group.expect("one mark remains").applied.clone();
        assert_eq!(applied, vec!["Unknown 1".to_string()]);
        assert_eq!(counted.1.get(), 3);
    }

    /// The view carries the aggregate preview while marks are active and a candidate is
    /// highlighted, and nothing otherwise: the pane reads its numbers off this field alone.
    #[test]
    fn the_view_carries_the_group_preview_while_marks_are_active() {
        let session = session();
        let owned = rows(&[
            ("Unknown 1", 60.0, false),
            ("Unknown 2", 60.0, false),
            ("Unknown 3", 60.0, false),
        ]);
        let queue = queue(&owned);
        let similar = resembles(&[("Grace", 0.9, 1)]);
        let enrolled = ["Grace"];
        let voice = view(
            &session,
            "Unknown 1",
            1,
            &queue,
            &[],
            &similar,
            &enrolled,
            &owned[0].1,
        );
        let mut screen = Screen::default();
        screen.arrive(&voice);
        let groups = Groups("Grace");

        // No marks: the preview is absent whatever is highlighted.
        assert!(
            screen
                .view(&voice, &groups, Context::Reading)
                .group
                .is_none()
        );

        // A mark and a highlight: the preview rides along, off the same aggregate the commit
        // would report.
        screen.answer(&voice, Event::Mark, &Free);
        let derived = screen.view(&voice, &groups, Context::Reading);
        let group = derived
            .group
            .expect("marks active and a candidate highlighted");
        assert_eq!(group.name, "Grace");
        assert_eq!(group.references_after, 2);
        assert_eq!(group.vetoes_overridden, 1);

        // Marks but no highlighted candidate: there is nothing to preview with.
        for c in "zzz".chars() {
            screen.answer(&voice, Event::Filter(c), &Free);
        }
        assert!(
            screen
                .view(&voice, &groups, Context::Reading)
                .group
                .is_none()
        );
    }

    /// The moved gate, both directions: a veto-refused candidate is choosable for a two-member
    /// group whose preview applies the anchor, and a group whose preview refuses the anchor does
    /// not commit however the key is pressed.
    #[test]
    fn a_vetoed_candidate_is_choosable_for_a_two_member_group_but_not_for_a_lone_mark() {
        let session = session();
        let owned = rows(&[
            ("Unknown 1", 60.0, false),
            ("Unknown 2", 60.0, false),
            ("Unknown 3", 60.0, false),
        ]);
        let queue = queue(&owned);
        let similar = resembles(&[("Grace", 0.9, 1)]);
        let enrolled = ["Grace"];
        let voice = view(
            &session,
            "Unknown 1",
            1,
            &queue,
            &[],
            &similar,
            &enrolled,
            &owned[0].1,
        );

        // Two members, the preview applies the anchor: the lone-voice veto no longer gates.
        let mut screen = Screen::default();
        screen.arrive(&voice);
        screen.answer(&voice, Event::Mark, &Free);
        screen.answer(&voice, Event::Down, &Free);
        screen.answer(&voice, Event::Down, &Free);
        screen.answer(&voice, Event::Mark, &Free);
        let groups = Groups("Grace");
        assert_eq!(
            screen.answer(&voice, Event::Choose, &groups),
            Step::Answered(Answer::Group {
                name: "Grace".to_string(),
                members: vec!["Unknown 1".to_string(), "Unknown 3".to_string()],
            }),
            "a two-member group overrides the heard-at-once veto the lone anchor could not"
        );

        // A lone mark whose preview refuses the anchor: nothing commits, on either key.
        let mut screen = Screen::default();
        screen.arrive(&voice);
        screen.answer(&voice, Event::Mark, &Free);
        let refuses = RefusesGroup;
        for key in [Event::Choose, Event::Anyway] {
            assert_eq!(
                screen.answer(&voice, key, &refuses),
                Step::Waiting,
                "{key:?} must not commit a group whose preview refuses the anchor"
            );
        }
    }

    /// The assertion claims the whole track, which supersedes any staging: the marks go with the
    /// answer they were staged against.
    #[test]
    fn asserting_clears_the_staged_group() {
        let session = session();
        let owned = rows(&[
            ("Unknown 1", 60.0, false),
            ("Unknown 2", 60.0, false),
            ("Unknown 3", 60.0, false),
        ]);
        let queue = queue(&owned);
        let similar = resembles(&[("Grace", 0.9, 1)]);
        let enrolled = ["Grace"];
        let voice = view(
            &session,
            "Unknown 1",
            1,
            &queue,
            &[],
            &similar,
            &enrolled,
            &owned[0].1,
        );
        let mut screen = Screen::default();
        screen.arrive(&voice);
        screen.answer(&voice, Event::Mark, &Free);
        screen.answer(&voice, Event::Down, &Free);
        screen.answer(&voice, Event::Down, &Free);
        screen.answer(&voice, Event::Mark, &Free);

        assert_eq!(
            screen.answer(&voice, Event::Assert, &Free),
            Step::Answered(Answer::OneSpeaker("Grace".to_string()))
        );
        assert!(
            screen.group.is_empty(),
            "the assertion supersedes the staging"
        );
        let derived = screen.view(&voice, &Free, Context::Reading);
        assert_eq!(derived.rows[0].mark, Some(Mark::Answered));
    }

    /// AC from the drawing side: an open bundle stands as one composite row at its first
    /// member's position, reporting what answering would commit -- the count, the total talk
    /// time and the resemblance -- rather than any single fragment's numbers, and the members
    /// behind it are hidden rather than rendered as their own rows.
    #[test]
    fn an_open_bundle_folds_into_one_composite_row() {
        let session = session();
        let owned = rows(&[
            ("Unknown 1", 240.0, false),
            ("Unknown 2", 95.0, false),
            ("Unknown 3", 1.5, true),
            ("Unknown 4", 0.9, true),
            ("Unknown 5", 2.0, true),
        ]);
        let queue = queue(&owned);
        let similar = resembles(&[("Ivan", 0.71, 1)]);
        let enrolled = ["Ivan"];
        let members = vec![
            "Unknown 3".to_string(),
            "Unknown 4".to_string(),
            "Unknown 5".to_string(),
        ];
        let groups = [FragmentGroup {
            members: members.clone(),
            speech_seconds: 4.4,
            best: Some(Resemblance {
                name: "Ivan".to_string(),
                similarity: 0.71,
                references: 1,
            }),
        }];
        let voice = bundled_view(
            &session,
            "Unknown 3",
            3,
            &queue,
            &[],
            &similar,
            &enrolled,
            &owned[2].1,
            &groups,
            Some(&members),
        );
        let mut screen = Screen::default();
        screen.arrive(&voice);
        let derived = screen.view(&voice, &Free, Context::Reading);

        // Five voices render as three rows: the two above-floor ones, and the bundle collapsed
        // into its first member.
        assert_eq!(
            derived.rows.len(),
            3,
            "the fold hides the members behind their composite"
        );
        let composite = &derived.rows[2];
        assert_eq!(composite.number, "Unknown 3");
        assert_eq!(composite.fragments, Some(3));
        assert!((composite.speech_seconds - 4.4).abs() < f64::EPSILON);
        assert_eq!(composite.label, "most like Ivan");
        assert_eq!(composite.similarity, Some(0.71));
        // The hidden members do not stand as rows of their own.
        assert!(derived.rows.iter().all(|row| row.number != "Unknown 4"));
        assert!(derived.rows.iter().all(|row| row.number != "Unknown 5"));
    }

    /// A bundle carries no veto authority and no subset door either: while the question covers
    /// several fragments, marking one of them apart from the rest would answer a question the
    /// run does not ask, so the mark is refused rather than staged.
    #[test]
    fn marking_is_refused_while_a_bundle_question_is_open() {
        let session = session();
        let owned = rows(&[
            ("Unknown 1", 240.0, false),
            ("Unknown 2", 95.0, false),
            ("Unknown 3", 1.5, true),
            ("Unknown 4", 0.9, true),
            ("Unknown 5", 2.0, true),
        ]);
        let queue = queue(&owned);
        let members = vec![
            "Unknown 3".to_string(),
            "Unknown 4".to_string(),
            "Unknown 5".to_string(),
        ];
        let groups = [FragmentGroup {
            members: members.clone(),
            speech_seconds: 4.4,
            best: None,
        }];
        let voice = bundled_view(
            &session,
            "Unknown 3",
            3,
            &queue,
            &[],
            &[],
            &[],
            &owned[2].1,
            &groups,
            Some(&members),
        );
        let mut screen = Screen::default();
        screen.arrive(&voice);

        assert_eq!(screen.answer(&voice, Event::Mark, &Free), Step::Waiting);
        assert!(
            screen.group.is_empty(),
            "no subset of an open bundle may be staged"
        );
        let derived = screen.view(&voice, &Free, Context::Reading);
        assert!(
            derived.status.unwrap_or_default().contains("one question"),
            "the refusal is on the frame: {:?}",
            derived.status
        );
    }

    /// Choosing a name on an open bundle commits the whole fan-out, not the anchor alone: the
    /// answer the state machine hands back names every member the preview applied, which is what
    /// keeps the frame and the library's walk from disagreeing about who got named.
    #[test]
    fn choosing_a_name_on_an_open_bundle_commits_the_whole_fan_out() {
        let session = session();
        let owned = rows(&[
            ("Unknown 1", 240.0, false),
            ("Unknown 2", 95.0, false),
            ("Unknown 3", 1.5, true),
            ("Unknown 4", 0.9, true),
            ("Unknown 5", 2.0, true),
        ]);
        let queue = queue(&owned);
        let similar = resembles(&[("Ivan", 0.71, 1)]);
        let enrolled = ["Ivan"];
        let members = vec![
            "Unknown 3".to_string(),
            "Unknown 4".to_string(),
            "Unknown 5".to_string(),
        ];
        let groups = [FragmentGroup {
            members: members.clone(),
            speech_seconds: 4.4,
            best: Some(Resemblance {
                name: "Ivan".to_string(),
                similarity: 0.71,
                references: 1,
            }),
        }];
        let voice = bundled_view(
            &session,
            "Unknown 3",
            3,
            &queue,
            &[],
            &similar,
            &enrolled,
            &owned[2].1,
            &groups,
            Some(&members),
        );
        let mut screen = Screen::default();
        screen.arrive(&voice);
        let bundles = Bundles;

        assert_eq!(
            screen.answer(&voice, Event::Choose, &bundles),
            Step::Answered(Answer::FragmentGroup {
                name: "Ivan".to_string(),
                members: vec![
                    "Unknown 3".to_string(),
                    "Unknown 4".to_string(),
                    "Unknown 5".to_string(),
                ],
            })
        );
        assert!(
            screen.bundle.is_none(),
            "one confirmation is one fan-out: the bundle is consumed"
        );
        let derived = screen.view(&voice, &bundles, Context::Reading);
        assert_eq!(derived.rows[2].mark, Some(Mark::Answered));
    }

    /// The mirror of [`RefusesGroup`] across the bundle seam: a dry run that vetoes the anchor
    /// leaves it out of `applied`, and there is no insist channel that reaches a bundle, so the
    /// gate holds whichever key is pressed and nothing is marked or committed.
    #[test]
    fn a_vetoed_anchor_holds_the_bundle_gate() {
        let session = session();
        let owned = rows(&[
            ("Unknown 1", 240.0, false),
            ("Unknown 2", 95.0, false),
            ("Unknown 3", 1.5, true),
            ("Unknown 4", 0.9, true),
            ("Unknown 5", 2.0, true),
        ]);
        let queue = queue(&owned);
        let similar = resembles(&[("Ivan", 0.71, 1)]);
        let enrolled = ["Ivan"];
        let members = vec![
            "Unknown 3".to_string(),
            "Unknown 4".to_string(),
            "Unknown 5".to_string(),
        ];
        let groups = [FragmentGroup {
            members: members.clone(),
            speech_seconds: 4.4,
            best: Some(Resemblance {
                name: "Ivan".to_string(),
                similarity: 0.71,
                references: 1,
            }),
        }];
        let voice = bundled_view(
            &session,
            "Unknown 3",
            3,
            &queue,
            &[],
            &similar,
            &enrolled,
            &owned[2].1,
            &groups,
            Some(&members),
        );
        let mut screen = Screen::default();
        screen.arrive(&voice);
        let vetoes = VetoesBundle;

        for key in [Event::Choose, Event::Anyway] {
            assert_eq!(screen.answer(&voice, key, &vetoes), Step::Waiting);
        }
        assert!(
            screen.bundle.is_some(),
            "the vetoed bundle stays open to be asked again"
        );
        assert!(
            !screen.decided.contains_key("Unknown 3"),
            "nothing was marked answered"
        );
    }

    type Owned = Vec<(String, Attribution, f64, bool)>;

    /// Fifteen voices and three candidates: enough rows for the page keys to have somewhere to
    /// go, and a candidate list to tell the two panes apart by.
    fn long_queue() -> (Owned, Vec<Resemblance>) {
        let numbers: Vec<String> = (1..=15).map(|n| format!("Unknown {n}")).collect();
        let spec: Vec<(&str, f64, bool)> =
            numbers.iter().map(|n| (n.as_str(), 60.0, false)).collect();
        (
            rows(&spec),
            resembles(&[("Milo", 0.7, 1), ("Ivan", 0.5, 1), ("Maya", 0.4, 1)]),
        )
    }

    /// Typing is a mode you enter on purpose, which takes the focus to the candidates, and Esc
    /// leaves keeping the text; a new question starts over in normal mode on the candidates.
    #[test]
    fn filter_mode_is_entered_and_left_and_reset_by_a_new_session() {
        let session = session();
        let (owned, similar) = long_queue();
        let queue = queue(&owned);
        let enrolled = ["Milo", "Ivan", "Maya"];
        let voice = view(
            &session,
            "Unknown 1",
            1,
            &queue,
            &[],
            &similar,
            &enrolled,
            &owned[0].1,
        );
        let mut screen = Screen::default();
        screen.arrive(&voice);
        let derived = screen.view(&voice, &Free, Context::Reading);
        assert_eq!(
            (derived.mode, derived.focus),
            (Mode::Normal, Focus::Candidates)
        );

        screen.answer(&voice, Event::FocusVoices, &Free);
        screen.answer(&voice, Event::EnterFilter, &Free);
        screen.answer(&voice, Event::Filter('m'), &Free);
        screen.answer(&voice, Event::LeaveFilter, &Free);
        let derived = screen.view(&voice, &Free, Context::Reading);
        assert_eq!(
            (derived.mode, derived.focus),
            (Mode::Normal, Focus::Candidates)
        );
        assert_eq!(
            derived.filter, "m",
            "leaving keeps the text, and so the narrowed list"
        );

        screen.answer(&voice, Event::EnterFilter, &Free);
        screen.answer(&voice, Event::FocusVoices, &Free);
        let other = other_session();
        let elsewhere = view(
            &other,
            "Unknown 1",
            1,
            &queue,
            &[],
            &similar,
            &enrolled,
            &owned[0].1,
        );
        screen.arrive(&elsewhere);
        let derived = screen.view(&elsewhere, &Free, Context::Reading);
        assert_eq!(
            (derived.mode, derived.focus),
            (Mode::Normal, Focus::Candidates)
        );
        assert_eq!(derived.filter, "");
    }

    /// Tab and Shift-Tab, h and l: with two panes, next and previous land on the same one.
    #[test]
    fn the_focus_moves_between_the_two_panes() {
        let session = session();
        let (owned, similar) = long_queue();
        let queue = queue(&owned);
        let voice = view(
            &session,
            "Unknown 1",
            1,
            &queue,
            &[],
            &similar,
            &[],
            &owned[0].1,
        );
        let mut screen = Screen::default();
        screen.arrive(&voice);
        let focus = |screen: &mut Screen| screen.view(&voice, &Free, Context::Reading).focus;
        screen.answer(&voice, Event::FocusNext, &Free);
        assert_eq!(focus(&mut screen), Focus::Voices);
        screen.answer(&voice, Event::FocusPrev, &Free);
        assert_eq!(focus(&mut screen), Focus::Candidates);
        screen.answer(&voice, Event::FocusVoices, &Free);
        screen.answer(&voice, Event::FocusVoices, &Free);
        assert_eq!(focus(&mut screen), Focus::Voices);
        screen.answer(&voice, Event::FocusCandidates, &Free);
        assert_eq!(focus(&mut screen), Focus::Candidates);
    }

    /// The movement keys act on the focused list only: j/k on the candidates leave the queue
    /// cursor alone, and on the voices leave the candidate highlight alone.
    #[test]
    fn single_row_movement_follows_the_focus() {
        let session = session();
        let (owned, similar) = long_queue();
        let queue = queue(&owned);
        let voice = view(
            &session,
            "Unknown 1",
            1,
            &queue,
            &[],
            &similar,
            &[],
            &owned[0].1,
        );
        let mut screen = Screen::default();
        screen.arrive(&voice);
        let at = |screen: &mut Screen| {
            let v = screen.view(&voice, &Free, Context::Reading);
            (v.cursor, v.candidate)
        };
        screen.answer(&voice, Event::MoveDown, &Free);
        assert_eq!(at(&mut screen), (0, Some(1)), "candidates have the focus");
        screen.answer(&voice, Event::FocusVoices, &Free);
        screen.answer(&voice, Event::MoveDown, &Free);
        screen.answer(&voice, Event::MoveDown, &Free);
        assert_eq!(at(&mut screen), (2, Some(1)), "now the voices do");
        screen.answer(&voice, Event::MoveUp, &Free);
        assert_eq!(at(&mut screen), (1, Some(1)));
    }

    /// Top, bottom, page and half page on the voice list, clamped at both ends rather than
    /// wandering off a row that is not drawn.
    #[test]
    fn jump_and_page_keys_move_the_focused_list_and_clamp() {
        let session = session();
        let (owned, similar) = long_queue();
        let queue = queue(&owned);
        let voice = view(
            &session,
            "Unknown 1",
            1,
            &queue,
            &[],
            &similar,
            &[],
            &owned[0].1,
        );
        let mut screen = Screen::default();
        screen.arrive(&voice);
        screen.answer(&voice, Event::FocusVoices, &Free);
        let cursor = |screen: &mut Screen| screen.view(&voice, &Free, Context::Reading).cursor;

        screen.answer(&voice, Event::PageDown, &Free);
        assert_eq!(cursor(&mut screen), 10);
        screen.answer(&voice, Event::HalfDown, &Free);
        assert_eq!(
            cursor(&mut screen),
            14,
            "clamped to the last of fifteen rows"
        );
        screen.answer(&voice, Event::Bottom, &Free);
        assert_eq!(cursor(&mut screen), 14);
        screen.answer(&voice, Event::HalfUp, &Free);
        assert_eq!(cursor(&mut screen), 9);
        screen.answer(&voice, Event::PageUp, &Free);
        screen.answer(&voice, Event::PageUp, &Free);
        assert_eq!(cursor(&mut screen), 0, "clamped to the first row");
        screen.answer(&voice, Event::Bottom, &Free);
        screen.answer(&voice, Event::Top, &Free);
        assert_eq!(cursor(&mut screen), 0);

        // The same keys on the candidates: three of them, so the extremes are 0 and 2.
        screen.answer(&voice, Event::FocusCandidates, &Free);
        screen.answer(&voice, Event::PageDown, &Free);
        assert_eq!(
            screen.view(&voice, &Free, Context::Reading).candidate,
            Some(2)
        );
        screen.answer(&voice, Event::Top, &Free);
        assert_eq!(
            screen.view(&voice, &Free, Context::Reading).candidate,
            Some(0)
        );
    }
}
