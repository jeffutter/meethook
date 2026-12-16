//! The record frame, given a [`State`]. Every widget in this interface is built here and nowhere
//! else.
//!
//! Nothing in this module decides anything: it takes the state the notes produced and places
//! it. That is what lets it be exercised through [`ratatui::backend::TestBackend`] without a
//! terminal, and what keeps the part that *is* decidable in `state`. Wording follows the same
//! rule as there: every sentence comes off the composers in `crate::record` -- the meeting line
//! and each selector row included -- verbatim. The only lines invented here are chrome about
//! the frame itself rather than facts about the run: the phase word, the key hint, the guess
//! marker on the offer list and the "by hand" marker on a settled pick.

use std::time::Duration;

use ratatui::Frame;
use ratatui::layout::{Constraint, Direction, Layout};
use ratatui::style::Stylize;
use ratatui::text::{Line, Span};
use ratatui::widgets::{Paragraph, Wrap};

use super::keys::Keys;
use super::state::{EditingField, State};
use crate::record::{
    MEETING_CLEARED_CLAUSE, NO_ROSTER, meeting_clause_line, meeting_cleared_line, mic_line,
    session_id_line, speaker_line,
};
use crate::record_status::{Phase, format_elapsed};
use crate::tui_kit::{HelpOverlay, Theme, bordered_pane, footer_height, render_footer};
use meethook_session::AttendeeStatus;

/// Places the record frame for one draw.
///
/// `elapsed` is a parameter rather than a [`State`] field, for the same reason enroll's draw
/// takes its playback progress: it is derived from a clock, and the state machine is documented
/// as having none in it. `None` outside recording. `overrun` is the composed past-the-end block
/// for the same reason: the shell owns the clock, `render` only lays out the string it is handed. `keys` is the table the footer and the help
/// overlay read, and `help` the overlay itself when it is open.
pub fn draw(
    frame: &mut Frame,
    state: &State,
    keys: &Keys,
    help: Option<&mut HelpOverlay>,
    elapsed: Option<Duration>,
    overrun: Option<&str>,
) {
    let whole = frame.area();
    // Too small to mean anything; drawing into it would only produce a wall of borders.
    if whole.height < 5 || whole.width < 20 {
        return;
    }

    // The trouble pane reserves room only when there is trouble: a clean run never pays for a
    // pane it will not fill, capped so a run with repeated failures still leaves room for the
    // rest of the frame.
    let trouble_height = if state.status.trouble.is_empty() {
        0
    } else {
        state
            .status
            .trouble
            .len()
            .saturating_add(2)
            .min(6)
            .min(whole.height.saturating_sub(4) as usize) as u16
    };

    // The key footer's height is decided first, from the hints at this width, so a narrow
    // terminal gets a taller footer and the body gives the rows back instead of the hints being
    // clipped. It never takes the rows the header, three body rows and the sessions line need.
    let theme = &keys.theme;
    let dot = theme.dot();
    let hints = keys.hints(state);
    let key_rows = footer_height(&hints, whole.width, theme).min(whole.height.saturating_sub(5));
    let [header, body, key_area, footer] = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Length(1),
            Constraint::Min(3),
            Constraint::Length(key_rows),
            Constraint::Length(1),
        ])
        .areas(whole);

    frame.render_widget(
        Line::from(vec![
            Span::raw("meethook record").bold(),
            Span::raw("  ").dim(),
            Span::raw(format!(
                "{dot} {} {dot} {}",
                state.status.phase.word(),
                Keys::context_name(state)
            ))
            .dim(),
        ]),
        header,
    );

    let mut body_lines: Vec<Line> = vec![status_line(state, elapsed, theme)];

    // Directly under the status line and above the session id, so it reads as being about
    // that session. One composed block, one styled row per line.
    if let Some(block) = overrun {
        body_lines.extend(
            block
                .lines()
                .map(|l| Line::from(Span::styled(l.to_owned(), theme.warn()))),
        );
    }

    if let Some(session) = &state.status.session {
        body_lines.push(Line::from(Span::raw(session_id_line(&session.id))).bold());
        body_lines.push(Line::from(Span::raw(format!("  {}", session.dir)).dim()));
        body_lines.push(Line::from(Span::raw(mic_line(
            session.mic_rate,
            session.mic_channels,
        ))));
        body_lines.push(Line::from(Span::raw(speaker_line(session.speaker_rate))));
        // The meeting the session is stated to be, placed where the finish summary puts its
        // clause: the settled pick first -- its fit is Confirmed by construction, so the
        // clause reads plainly and the marker says how it got there -- else the automatic
        // guess through the composer, so a weak fit shows its caveat verbatim.
        if state.status.cleared {
            body_lines.push(Line::from(Span::raw(meeting_cleared_line())));
        } else if let Some(settled) = &state.status.settled {
            body_lines.push(Line::from(Span::raw(format!(
                "  meeting   {}  (by hand)",
                settled.clause()
            ))));
        } else if let Some(guess) = &state.status.guess {
            body_lines.push(Line::from(Span::raw(meeting_clause_line(guess))));
        }
    }

    if let Some(last) = &state.status.last {
        let mut spans = vec![Span::raw(format!("recorded {}", last.id)).dim()];
        if let Some(meeting) = &last.meeting {
            spans.push(Span::raw(format!("  {dot} {}", meeting.clause())).dim());
        } else if last.cleared {
            spans.push(Span::raw(format!("  {dot} meeting {MEETING_CLEARED_CLAUSE}")).dim());
        }
        body_lines.push(Line::from(spans));
    }

    // The selector takes the notice region rather than growing the frame: at the 80x24 floor
    // the body has exactly this much room to spare. Each row is the projection's own line; the
    // cursor row is highlighted, and the guess is marked the way the correction command marks
    // the attached one -- adapted, since what the rules would attach is not yet attached.
    // The roster pane takes the notice region exactly as the selector does; the two are
    // mutually exclusive in the state machine, so the branches never compete. Each row shows
    // what the pane is for -- who is on the attached meeting's invite, and nothing the
    // invite carries beyond the attendees: the note that filled this pane has no field for
    // notes, location or url, so their absence from every frame is a property of the type.
    if state.roster_open {
        body_lines.push(Line::from(Span::raw(" ")));
        let cursor = theme.text_cursor();
        let roster = state.roster.clone().unwrap_or_default();
        if roster.is_empty() {
            // The degraded view, in the pane's own words: a meeting was found, but its
            // invite lists nobody.
            body_lines.push(Line::from(Span::raw(NO_ROSTER).dim()));
        } else {
            for (nth, attendee) in roster.iter().enumerate() {
                let mut spans = vec![Span::raw(format!(
                    "{}{:>2}  ",
                    cursor_mark(nth == state.roster_cursor),
                    nth + 1
                ))];
                // While a correction is in progress, the row under the cursor paints what has
                // been typed so far -- not the committed value -- with a cursor at the
                // end, so a typo is visible before Enter writes it into the session. The
                // cursor keeps an empty buffer distinguishable from not-editing at all.
                let editing_name =
                    nth == state.roster_cursor && state.editing == Some(EditingField::Name);
                let editing_email =
                    nth == state.roster_cursor && state.editing == Some(EditingField::Email);
                if editing_name {
                    spans.push(Span::raw(format!("{}{cursor}", state.edit_buffer)).underlined());
                } else {
                    match &attendee.name {
                        Some(name) => spans.push(Span::raw(name.clone())),
                        None => spans.push(Span::raw("(unnamed)").dim()),
                    }
                }
                // `else if`: while the email is the field under correction, painting the
                // committed one alongside the buffer would show two values for one column.
                if editing_email {
                    spans.push(Span::raw(format!("  {}{cursor}", state.edit_buffer)).underlined());
                } else if let Some(email) = &attendee.email {
                    spans.push(Span::raw(format!("  {email}")));
                }
                if attendee.is_you {
                    spans.push(Span::raw("  (you)"));
                }
                let line = Line::from(spans);
                body_lines.push(if nth == state.roster_cursor {
                    // The cursor row wins the style, like the selector's: bold even when the
                    // row would otherwise be dimmed.
                    line.style(theme.selected()).bold()
                } else if matches!(attendee.status, AttendeeStatus::Declined) {
                    line.dim()
                } else {
                    line
                });
            }
        }
    } else if state.selector_open {
        body_lines.push(Line::from(Span::raw(" ")));
        if state.status.offered.is_empty() {
            // The degraded view, in the correction command's own words: no grant, empty
            // calendar or unreadable store all land here, and none of them is an error.
            body_lines.push(Line::from(Span::raw(
                "No meeting is on the calendar around this session, or the calendar could not be read",
            )
            .dim()));
        } else {
            for (nth, offer) in state.status.offered.iter().enumerate() {
                let marker = if state
                    .status
                    .guess
                    .as_ref()
                    .is_some_and(|guess| guess.event_id == offer.event_id)
                {
                    "  <- the guess"
                } else {
                    ""
                };
                let at_cursor = nth == state.cursor;
                let line = Line::from(format!(
                    "{}{:>2}  {}{marker}",
                    cursor_mark(at_cursor),
                    nth + 1,
                    offer.line()
                ));
                body_lines.push(if at_cursor {
                    line.style(theme.selected()).bold()
                } else {
                    line
                });
            }
        }
    } else if let Some(notice) = &state.status.notice {
        body_lines.push(Line::from(Span::raw(" ")));
        body_lines.push(Line::from(Span::raw(notice.clone())));
    }

    // Wrapped untrimmed: the rows' leading spaces are what keep them aligned with the one that
    // carries the cursor mark.
    if trouble_height > 0 {
        let [main, trouble] = Layout::default()
            .direction(Direction::Vertical)
            .constraints([Constraint::Min(3), Constraint::Length(trouble_height)])
            .areas(body);
        frame.render_widget(Paragraph::new(body_lines).wrap(Wrap { trim: false }), main);

        // Each stashed note arrives composed, trailing newline included; the pane supplies its
        // own line breaks.
        let lines: Vec<Line> = state
            .status
            .trouble
            .iter()
            .map(|t| Line::from(t.trim_end().to_string()))
            .collect();
        frame.render_widget(
            Paragraph::new(lines)
                .block(bordered_pane(" trouble ", false, theme))
                .wrap(Wrap { trim: true }),
            trouble,
        );
    } else {
        frame.render_widget(Paragraph::new(body_lines).wrap(Wrap { trim: false }), body);
    }

    // Transcription takes the sessions line: it has the one row to spare at any size.
    let bottom = match &state.transcription {
        Some(line) => Span::raw(format!("transcription  {line}")),
        None => Span::raw(format!(
            "sessions  {}",
            state.paths.sessions_dir().display()
        ))
        .dim(),
    };
    frame.render_widget(Line::from(bottom), footer);

    render_footer(frame.buffer_mut(), key_area, &hints, theme);

    if let Some(help) = help {
        let rows = keys.help_rows(state);
        help.render(frame.buffer_mut(), whole, " keys ", &rows, theme);
    }
}

/// What leads a row of a list: the mark the enroll frame's lists use for the row under the cursor.
fn cursor_mark(at_cursor: bool) -> &'static str {
    if at_cursor { "> " } else { "  " }
}

/// The first line of the body: what the run is doing right now, and since when if it is
/// recording.
fn status_line(state: &State, elapsed: Option<Duration>, theme: &Theme) -> Line<'static> {
    match state.status.phase {
        Phase::Idle => Line::from(Span::raw("watching for the next call").dim()),
        Phase::Beginning => Line::from(Span::raw("opening a session").dim()),
        Phase::Recording => {
            let mut spans = vec![Span::styled(
                format!("{} recording", theme.bullet()),
                theme.ok(),
            )];
            if let Some(elapsed) = elapsed {
                spans.push(Span::raw(format!("  {}", format_elapsed(elapsed))).dim());
            }
            if let Some(session) = &state.status.session {
                spans.push(Span::raw(format!("  {}  {}", theme.dot(), session.id)).dim());
            }
            Line::from(spans)
        }
        Phase::Finalizing => Line::from(Span::styled("finalizing the session", theme.warn())),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::record::{Note, STOPPING, WATCHING};
    use crate::tui_kit::testing::{ASCII, check_themes, rows};
    use meethook_enroll::{MeetingLabel, MeetingOffer};
    use meethook_session::{Attendee, AttendeeStatus, Meeting, MeetingFit, SessionId};
    use ratatui::Terminal;
    use ratatui::backend::TestBackend;
    use ratatui::style::Modifier;

    /// Draws one frame into a buffer and hands back its rows, trimmed: the same read-out the
    /// assertions below need, spelled once.
    fn painted(width: u16, height: u16, state: &State, elapsed: Option<Duration>) -> Vec<String> {
        let mut terminal = Terminal::new(TestBackend::new(width, height)).expect("a test backend");
        terminal
            .draw(|frame| {
                draw(
                    frame,
                    state,
                    &Keys::new(Theme::default()),
                    None,
                    elapsed,
                    None,
                )
            })
            .expect("drawing into a buffer cannot fail");
        let buffer = terminal.backend().buffer().clone();
        (0..buffer.area.height)
            .map(|y| {
                (0..buffer.area.width)
                    .map(|x| buffer[(x, y)].symbol())
                    .collect::<String>()
                    .trim_end()
                    .to_string()
            })
            .collect()
    }

    #[test]
    fn the_frame_shows_the_overrun_above_the_session_it_belongs_to() {
        let mut state = State::default();
        state.apply(&started(1));
        state.apply(&Note::MeetingOffered {
            offered: vec![],
            guess: Some(MeetingLabel::from(&meeting_of(
                "A",
                "Standup",
                MeetingFit::Started,
            ))),
        });
        let block = crate::record::overrun_lines(
            "Standup",
            Duration::from_secs(720),
            &[crate::record::MicHolderText {
                identity: "pid=9 exe=/bin/hold".to_owned(),
                not_counted_because: None,
            }],
            None,
        );
        // The 80x24 floor: the notice must not push the session id, the meeting clause or the
        // key hints out; and a narrow terminal must keep the session id too.
        for (w, h) in [(80, 24), (40, 24)] {
            let mut terminal = Terminal::new(TestBackend::new(w, h)).unwrap();
            terminal
                .draw(|f| {
                    draw(
                        f,
                        &state,
                        &Keys::new(Theme::default()),
                        None,
                        Some(Duration::from_secs(5)),
                        Some(&block),
                    )
                })
                .unwrap();
            let buf = terminal.backend().buffer().clone();
            let rows: Vec<String> = (0..buf.area.height)
                .map(|y| {
                    (0..buf.area.width)
                        .map(|x| buf[(x, y)].symbol())
                        .collect::<String>()
                        .trim_end()
                        .to_string()
                })
                .collect();
            let at = |needle: &str| rows.iter().position(|r| r.contains(needle));
            let over = at("Recording has run 12m").unwrap_or_else(|| panic!("{w}: {rows:#?}"));
            let session = at("Session 20260809").unwrap_or_else(|| panic!("{w}: {rows:#?}"));
            assert!(over < session, "{w}: the notice sits above the session id");
            assert!(
                at("stop").is_some() || at("quit").is_some(),
                "{w}: the footer keys survive: {rows:#?}"
            );
        }
        let rows = painted(80, 24, &state, Some(Duration::from_secs(5)));
        assert!(!rows.iter().any(|r| r.contains("past the end")));
        assert!(rows.iter().any(|r| r.contains("Standup")));
    }

    fn started(n: u8) -> Note {
        Note::SessionStarted {
            id: SessionId::parse(format!("20260809-05{n:02}00").as_str()).unwrap(),
            dir: std::path::PathBuf::from(format!("/tmp/meethook/sessions/20260809-05{n:02}00")),
            mic_rate: 48_000,
            mic_channels: 1,
            speaker_rate: 44_100,
        }
    }

    /// A candidate meeting with a chosen fit, the way the loop would hand one over.
    fn meeting_of(event_id: &str, title: &str, fit: MeetingFit) -> Meeting {
        Meeting::new(
            event_id.to_owned(),
            title.to_owned(),
            "Work".to_owned(),
            "2026-08-15T10:00:00Z".parse().unwrap(),
            "2026-08-15T11:00:00Z".parse().unwrap(),
        )
        .with_fit(fit)
    }

    /// Draws one frame and hands back each row with whether any of its cells are bold: the
    /// highlight assertions below need the style, which the plain read-out trims away.
    fn rows_highlighted(
        width: u16,
        height: u16,
        state: &State,
        elapsed: Option<Duration>,
    ) -> Vec<(String, bool)> {
        let mut terminal = Terminal::new(TestBackend::new(width, height)).expect("a test backend");
        terminal
            .draw(|frame| {
                draw(
                    frame,
                    state,
                    &Keys::new(Theme::default()),
                    None,
                    elapsed,
                    None,
                )
            })
            .expect("drawing into a buffer cannot fail");
        let buffer = terminal.backend().buffer().clone();
        (0..buffer.area.height)
            .map(|y| {
                let mut any_bold = false;
                let text: String = (0..buffer.area.width)
                    .map(|x| {
                        if buffer[(x, y)].modifier.contains(Modifier::BOLD) {
                            any_bold = true;
                        }
                        buffer[(x, y)].symbol().to_string()
                    })
                    .collect();
                (text.trim_end().to_string(), any_bold)
            })
            .collect()
    }

    /// A meeting carrying every field that must never reach a terminal beyond the roster
    /// pane's carve-out: the people, and the invite content behind them.
    fn secret_meeting() -> Meeting {
        Meeting::new(
            "EVENT-ABC".to_owned(),
            "Incident review".to_owned(),
            "Work".to_owned(),
            "2026-08-15T10:00:00Z".parse().unwrap(),
            "2026-08-15T11:00:00Z".parse().unwrap(),
        )
        .with_people(
            Some(Attendee {
                name: Some("Alan Turing".to_owned()),
                email: Some("alan@example.com".to_owned()),
                status: AttendeeStatus::Accepted,
                is_you: false,
            }),
            vec![Attendee {
                name: Some("Grace Hopper".to_owned()),
                email: Some("grace@example.com".to_owned()),
                status: AttendeeStatus::Declined,
                is_you: true,
            }],
        )
        .with_invite(
            Some("https://example.com/j/12345".to_owned()),
            Some("Babbage Room".to_owned()),
            Some("Dial-in 555-0100, passcode 481516".to_owned()),
        )
    }

    /// Its roster, the way the loop sends it when the attachment settles: the disclosure
    /// unit per attendee, addressed by the event id.
    fn secret_roster() -> Note {
        Note::RosterAttached {
            event_id: "EVENT-ABC".to_owned(),
            attendees: vec![
                Attendee {
                    name: Some("Alan Turing".to_owned()),
                    email: Some("alan@example.com".to_owned()),
                    status: AttendeeStatus::Accepted,
                    is_you: false,
                },
                Attendee {
                    name: Some("Grace Hopper".to_owned()),
                    email: Some("grace@example.com".to_owned()),
                    status: AttendeeStatus::Declined,
                    is_you: true,
                },
            ],
        }
    }

    /// An idle frame says what it is waiting for, where sessions will land, and how to leave.
    #[test]
    fn the_idle_frame_says_what_it_is_waiting_for() {
        let mut state = State::default();
        state.apply(&Note::Watching);
        let painted = painted(80, 24, &state, None).join("\n");
        assert!(painted.contains("meethook record"), "{painted}");
        assert!(painted.contains("watching"), "{painted}");
        assert!(painted.contains(WATCHING), "{painted}");
        assert!(painted.contains("[^C] stop and exit"), "{painted}");
        assert!(painted.contains("· watching · overview"), "{painted}");
        assert!(painted.contains("sessions"), "{painted}");
        // No session is recording, so the meeting keys are not advertised: a key that cannot
        // work in the current context is not offered. The hand stop goes the same way -- there is
        // no live session for it to end.
        assert!(!painted.contains("[Enter] meeting list"), "{painted}");
        assert!(!painted.contains("end this session"), "{painted}");
    }

    /// A recording frame shows the live session the way the plain run announced it: id,
    /// directory, both measured rates -- plus the clock the plain run has no business printing.
    #[test]
    fn the_recording_frame_shows_the_live_session_and_its_clock() {
        let mut state = State::default();
        state.apply(&Note::AlreadyActive);
        state.apply(&started(7));
        let painted = painted(80, 24, &state, Some(Duration::from_secs(125))).join("\n");
        assert!(painted.contains("recording"), "{painted}");
        assert!(painted.contains("02:05"), "{painted}");
        assert!(painted.contains("20260809-050700"), "{painted}");
        assert!(
            painted.contains("/tmp/meethook/sessions/20260809-050700"),
            "{painted}"
        );
        assert!(
            painted.contains("48000 Hz, 1 channel(s) reported by the input device"),
            "{painted}"
        );
        assert!(painted.contains("44100 Hz"), "{painted}");
    }

    /// A finalizing frame keeps the notice the run gave, in the composer's words.
    #[test]
    fn the_finalizing_frame_keeps_the_notice() {
        let mut state = State::default();
        state.apply(&started(8));
        state.apply(&Note::Stopping);
        let painted = painted(80, 24, &state, None).join("\n");
        assert!(painted.contains("finalizing"), "{painted}");
        assert!(painted.contains(STOPPING), "{painted}");
    }

    /// The hand stop is advertised exactly where it works: in every recording context whose
    /// printable letters are free -- the base, the open selector and the open roster pane --
    /// and nowhere else. A press against a field under correction has to type a letter, not end
    /// a call, so the key withdraws there; and with no session live there is nothing to end.
    ///
    /// The footer's `[s] end this session` is also what the live pty proof greps for by its
    /// ` end this session` tail, so the label must stay verbatim.
    #[test]
    fn the_stop_key_is_advertised_only_where_it_works() {
        let standup = meeting_of("EVENT-A", "Standup", MeetingFit::Started);
        let offered = || Note::MeetingOffered {
            offered: vec![MeetingOffer::from(&standup)],
            guess: Some(MeetingLabel::from(&standup)),
        };

        let advertised_in = [
            ("a recording frame", {
                let mut s = State::default();
                s.apply(&started(30));
                s.apply(&offered());
                s.apply(&secret_roster());
                s
            }),
            ("the open selector", {
                let mut s = State::default();
                s.apply(&started(30));
                s.apply(&offered());
                s.open_selector();
                s
            }),
            ("the open roster pane", roster_state()),
        ];
        for (name, state) in advertised_in {
            let painted = painted(80, 24, &state, None).join("\n");
            assert!(
                painted.contains("[s] end this session"),
                "`s` is not advertised in {name}: {painted}"
            );
        }

        let withdrawn_in = [
            ("a field under correction", {
                let mut s = roster_state();
                s.begin_edit(EditingField::Name);
                s
            }),
            ("a finalizing session", {
                let mut s = State::default();
                s.apply(&started(31));
                s.apply(&Note::Stopping);
                s
            }),
            ("an idle run", {
                let mut s = State::default();
                s.apply(&Note::Watching);
                s
            }),
        ];
        for (name, state) in withdrawn_in {
            let painted = painted(80, 24, &state, None).join("\n");
            assert!(
                !painted.contains("end this session"),
                "`s` is advertised in {name}, where it cannot work: {painted}"
            );
        }
    }

    /// The footer is the keymap's hints and nothing else, in every context, so what is painted
    /// cannot drift from what dispatch accepts; the header names the context it is for.
    #[test]
    fn the_footer_is_the_keymap_and_the_header_names_the_context() {
        let standup = meeting_of("EVENT-A", "Standup", MeetingFit::Started);
        let mut base = State::default();
        base.apply(&started(60));
        base.apply(&Note::MeetingOffered {
            offered: vec![MeetingOffer::from(&standup)],
            guess: Some(MeetingLabel::from(&standup)),
        });
        base.apply(&secret_roster());
        let mut selector = State::default();
        selector.apply(&started(61));
        selector.apply(&Note::MeetingOffered {
            offered: vec![MeetingOffer::from(&standup)],
            guess: Some(MeetingLabel::from(&standup)),
        });
        selector.open_selector();
        let mut editing = roster_state();
        editing.begin_edit(EditingField::Email);
        let mut idle = State::default();
        idle.apply(&Note::Watching);

        let keys = Keys::new(Theme::default());
        for (context, state) in [
            ("overview", &base),
            ("meeting list", &selector),
            ("roster", &roster_state()),
            ("editing email", &editing),
            ("overview", &idle),
        ] {
            let rows = painted(80, 24, state, None);
            assert!(
                rows[0].contains(&format!("· {context}")),
                "the header names {context}: {rows:?}"
            );
            let footer = crate::tui_kit::hint_lines(&keys.hints(state), 80, &keys.theme)
                .iter()
                .map(|line| {
                    line.spans
                        .iter()
                        .map(|s| s.content.as_ref())
                        .collect::<String>()
                })
                .collect::<Vec<_>>();
            for line in footer {
                assert!(
                    rows.iter().any(|row| row.trim_end() == line.trim_end()),
                    "the footer row {line:?} is not painted in {context}: {rows:?}"
                );
            }
        }
    }

    /// The `?` overlay paints the context's rows over the frame, and a narrow terminal wraps
    /// the footer rather than clipping a hint.
    #[test]
    fn the_help_overlay_and_a_narrow_footer() {
        let state = roster_state();
        let keys = Keys::new(Theme::default());
        let mut terminal = Terminal::new(TestBackend::new(80, 24)).unwrap();
        let mut help = HelpOverlay::default();
        terminal
            .draw(|f| draw(f, &state, &keys, Some(&mut help), None, None))
            .unwrap();
        let buffer = terminal.backend().buffer().clone();
        let text: String = (0..24)
            .map(|y| (0..80).map(|x| buffer[(x, y)].symbol()).collect::<String>())
            .collect::<Vec<_>>()
            .join("\n");
        assert!(text.contains("keys"), "{text}");
        assert!(
            text.contains("Remove the attendee under the cursor"),
            "{text}"
        );

        let rows = painted(40, 24, &state, None).join("\n");
        for hint in keys.hints(&state) {
            assert!(
                rows.contains(&format!("[{}] {}", hint.key, hint.label)),
                "{} was clipped at 40 columns: {rows}",
                hint.label
            );
        }
    }

    /// Trouble gets its pane only when there is some, and then it says what was stashed.
    #[test]
    fn trouble_gets_a_pane_only_when_there_is_some() {
        let mut state = State::default();
        state.apply(&Note::Watching);
        let clean = painted(80, 24, &state, None).join("\n");
        assert!(!clean.contains("trouble"), "{clean}");

        state.apply(&Note::BeginFailed("could not open the input".to_string()));
        let troubled = painted(80, 24, &state, None).join("\n");
        assert!(troubled.contains("trouble"), "{troubled}");
        assert!(troubled.contains("could not open the input"), "{troubled}");
    }

    /// A finished session stays on screen after the run goes back to watching, with its
    /// meeting clause if it had one.
    #[test]
    fn the_last_finish_stays_on_screen_with_its_clause() {
        let mut state = State::default();
        state.apply(&started(9));
        state.apply(&Note::Recorded {
            id: SessionId::parse("20260809-050900").unwrap(),
            mic_secs: 7.5,
            speaker_secs: 7.5,
            dir: std::path::PathBuf::from("/tmp/meethook/sessions/20260809-050900"),
            meeting: None,
            cleared: false,
        });
        state.apply(&Note::Watching);
        let painted = painted(80, 24, &state, None).join("\n");
        assert!(painted.contains("recorded 20260809-050900"), "{painted}");
        assert!(painted.contains("watching"), "{painted}");
    }

    /// The scoped invariant on the finished-session surface: the roster pane is dead here
    /// (`clear_meeting_pane` runs on `Recorded`), so attendee names are absent -- and the
    /// invite content is absent from every frame, always, because the note crosses as a
    /// title-and-fit label with no room for it. The negative list is asserted against the
    /// *pixels* rather than the state, so a projection widened by accident fails here
    /// instead of at a user's screen.
    #[test]
    fn after_a_finish_the_frame_paints_no_attendee_and_never_the_invite() {
        use meethook_enroll::MeetingLabel;
        use meethook_session::{Attendee, AttendeeStatus, Meeting};

        let meeting = Meeting::new(
            "EVENT-ABC".to_owned(),
            "Incident review".to_owned(),
            "Work".to_owned(),
            "2026-08-15T10:00:00Z".parse().unwrap(),
            "2026-08-15T11:00:00Z".parse().unwrap(),
        )
        .with_people(
            Some(Attendee {
                name: Some("Alan Turing".to_owned()),
                email: Some("alan@example.com".to_owned()),
                status: AttendeeStatus::Accepted,
                is_you: false,
            }),
            vec![Attendee {
                name: Some("Grace Hopper".to_owned()),
                email: Some("grace@example.com".to_owned()),
                status: AttendeeStatus::Accepted,
                is_you: true,
            }],
        )
        .with_invite(
            None,
            Some("Babbage Room".to_owned()),
            Some("Dial-in 555-0100, passcode 481516".to_owned()),
        );

        let mut state = State::default();
        state.apply(&started(11));
        state.apply(&Note::Recorded {
            id: SessionId::parse("20260809-051100").unwrap(),
            mic_secs: 7.5,
            speaker_secs: 7.5,
            dir: "/tmp/meethook/sessions/20260809-051100".into(),
            meeting: Some(MeetingLabel::from(&meeting)),
            cleared: false,
        });

        let painted = painted(80, 24, &state, None).join("\n");
        assert!(painted.contains("recorded"), "{painted}");
        assert!(painted.contains("Incident review"), "{painted}");
        for secret in [
            "Turing",
            "Hopper",
            "@example.com",
            "@",
            "Babbage",
            "Dial-in",
            "481516",
        ] {
            assert!(
                !painted.contains(secret),
                "the frame leaks {secret:?}: {painted}"
            );
        }
    }

    /// While a session is live, the frame states the meeting the automatic rule would attach,
    /// through the composer -- so a weak fit carries its caveat verbatim -- and advertises the
    /// key that opens the list.
    #[test]
    fn the_live_meeting_line_carries_the_guess_and_its_caveat() {
        let guess = meeting_of("EVENT-A", "Standup", MeetingFit::JoinedLate);
        let mut state = State::default();
        state.apply(&started(13));
        state.apply(&Note::MeetingOffered {
            offered: vec![MeetingOffer::from(&guess)],
            guess: Some(MeetingLabel::from(&guess)),
        });

        let painted = painted(80, 24, &state, Some(Duration::from_secs(60))).join("\n");
        assert!(painted.contains("recording"), "{painted}");
        assert!(painted.contains("Standup"), "{painted}");
        // The caveat is longer than the 80-column floor once composed onto the line, so it
        // wraps -- assert the halves rather than the whole sentence.
        assert!(
            painted.contains("uncertain:"),
            "the weak fit's caveat is missing: {painted}"
        );
        assert!(
            painted.contains("began after this meeting had"),
            "the weak fit's caveat is missing: {painted}"
        );
        assert!(painted.contains("[Enter] meeting list"), "{painted}");
    }

    /// A settled pick supersedes the guess wherever the frame states the meeting: the clause
    /// reads plainly -- Confirmed carries no caveat -- with a marker saying how it got there.
    #[test]
    fn a_settled_pick_replaces_the_guess_on_the_frame() {
        let guess = meeting_of("EVENT-A", "Standup", MeetingFit::JoinedLate);
        let picked = meeting_of("EVENT-B", "Incident review", MeetingFit::Confirmed);
        let mut state = State::default();
        state.apply(&started(14));
        state.apply(&Note::MeetingOffered {
            offered: vec![MeetingOffer::from(&guess), MeetingOffer::from(&picked)],
            guess: Some(MeetingLabel::from(&guess)),
        });
        state.apply(&Note::MeetingSettled {
            label: MeetingLabel::from(&picked),
        });

        let painted = painted(80, 24, &state, None).join("\n");
        assert!(painted.contains("Incident review"), "{painted}");
        assert!(painted.contains("(by hand)"), "{painted}");
        assert!(
            !painted.contains("uncertain:"),
            "the guess's caveat survived the pick: {painted}"
        );
    }

    /// The open selector lists every offer through the projection's own line, marks the guess
    /// the way the correction command marks the attached one, and highlights only the row under
    /// the cursor -- here the second, after one move down.
    #[test]
    fn an_open_selector_lists_marks_and_highlights() {
        let guess = meeting_of("EVENT-A", "Standup", MeetingFit::Started);
        let other = meeting_of("EVENT-B", "Planning", MeetingFit::Unknown);
        let mut state = State::default();
        state.apply(&started(15));
        state.apply(&Note::MeetingOffered {
            offered: vec![MeetingOffer::from(&guess), MeetingOffer::from(&other)],
            guess: Some(MeetingLabel::from(&guess)),
        });
        state.open_selector();
        state.next();

        let rows = rows_highlighted(80, 24, &state, None);
        // The quoted titles discriminate the selector's rows from the session block's
        // meeting line, which states the same guess unquoted.
        let standup = rows
            .iter()
            .find(|(text, _)| text.contains("\"Standup\""))
            .expect("the guess offer is listed: {rows:?}");
        let planning = rows
            .iter()
            .find(|(text, _)| text.contains("\"Planning\""))
            .expect("the second offer is listed: {rows:?}");
        assert!(
            standup.0.contains("<- the guess"),
            "the guess is not marked: {rows:?}"
        );
        assert!(
            !planning.0.contains("<- the guess"),
            "the marker follows the guess, not the cursor: {rows:?}"
        );
        assert!(planning.1, "the cursor row is highlighted: {rows:?}");
        assert!(!standup.1, "only the cursor row is highlighted: {rows:?}");
        assert!(
            rows.iter().any(|(text, _)| text.contains("[j] down")),
            "the open selector advertises its keys: {rows:?}"
        );
        assert!(
            rows.iter().any(|(text, _)| text.contains("[Esc] back")),
            "the open selector advertises its escape: {rows:?}"
        );
    }

    /// The degraded view: no grant, empty calendar or unreadable store all open the selector
    /// to the correction command's own sentence rather than a blank area or an error.
    #[test]
    fn an_empty_offer_list_says_nothing_is_offered() {
        let mut state = State::default();
        state.apply(&started(16));
        state.apply(&Note::MeetingOffered {
            offered: vec![],
            guess: None,
        });
        state.open_selector();

        let painted = painted(80, 24, &state, None).join("\n");
        // The sentence is longer than the 80-column floor, so it wraps -- assert the halves
        // rather than the whole line.
        assert!(
            painted.contains("No meeting is on the calendar around this session"),
            "{painted}"
        );
        assert!(painted.contains("could not be"), "{painted}");
    }

    /// The scoped invariant on the open selector: mutual exclusion keeps the roster pane
    /// closed while the selector is up, so the painted pixels carry the title and count --
    /// and nothing from the secret list, names included. The same promise as the finish
    /// surface's negative test, asserted against the selector's rows instead of the summary.
    #[test]
    fn the_selector_paints_no_attendee_and_never_the_invite() {
        let meeting = Meeting::new(
            "EVENT-ABC".to_owned(),
            "Incident review".to_owned(),
            "Work".to_owned(),
            "2026-08-15T10:00:00Z".parse().unwrap(),
            "2026-08-15T11:00:00Z".parse().unwrap(),
        )
        .with_people(
            Some(Attendee {
                name: Some("Alan Turing".to_owned()),
                email: Some("alan@example.com".to_owned()),
                status: AttendeeStatus::Accepted,
                is_you: false,
            }),
            vec![Attendee {
                name: Some("Grace Hopper".to_owned()),
                email: Some("grace@example.com".to_owned()),
                status: AttendeeStatus::Accepted,
                is_you: true,
            }],
        )
        .with_invite(
            Some("https://example.com/j/12345".to_owned()),
            Some("Babbage Room".to_owned()),
            Some("Dial-in 555-0100, passcode 481516".to_owned()),
        );

        let mut state = State::default();
        state.apply(&started(17));
        state.apply(&Note::MeetingOffered {
            offered: vec![MeetingOffer::from(&meeting)],
            guess: Some(MeetingLabel::from(&meeting)),
        });
        state.open_selector();

        let painted = painted(80, 24, &state, None).join("\n");
        assert!(painted.contains("Incident review"), "{painted}");
        assert!(painted.contains("attendee(s)"), "{painted}");
        for secret in [
            "Turing",
            "Hopper",
            "@example.com",
            "@",
            "Babbage",
            "Dial-in",
            "481516",
            "example.com",
        ] {
            assert!(
                !painted.contains(secret),
                "the selector leaks {secret:?}: {painted}"
            );
        }
    }

    /// The deliberate relaxation, bounded exactly like the fit gate: while the roster pane
    /// shows the attached meeting's people, their names and emails are painted -- with the
    /// cursor row highlighted like the selector's -- and nothing the invite carries beyond
    /// them.
    #[test]
    fn an_open_roster_paints_the_people_but_never_the_invite() {
        let meeting = secret_meeting();
        let mut state = State::default();
        state.apply(&started(18));
        state.apply(&Note::MeetingOffered {
            offered: vec![MeetingOffer::from(&meeting)],
            guess: Some(MeetingLabel::from(&meeting)),
        });
        state.apply(&secret_roster());
        state.open_roster();

        let painted = painted(80, 24, &state, None).join("\n");
        assert!(painted.contains("Incident review"), "{painted}");
        assert!(
            painted.contains("Turing"),
            "the roster pane shows the names: {painted}"
        );
        assert!(
            painted.contains("Hopper"),
            "the roster pane shows the names: {painted}"
        );
        assert!(painted.contains("alan@example.com"), "{painted}");
        assert!(painted.contains("grace@example.com"), "{painted}");
        assert!(
            painted.contains("(you)"),
            "the calendar's is-you marker is shown: {painted}"
        );
        // The invite content stays out even where the names may appear: the note that filled
        // the pane has no field for it.
        for secret in ["Babbage", "Dial-in", "481516", "passcode", "example.com/j"] {
            assert!(
                !painted.contains(secret),
                "the roster pane leaks {secret:?}: {painted}"
            );
        }

        // The cursor row is highlighted, mirroring the selector's row grammar -- here the
        // first row, then the second after one move down, and only the cursor row.
        let rows = rows_highlighted(80, 24, &state, None);
        let turing = rows
            .iter()
            .find(|(text, _)| text.contains("Turing"))
            .expect("the first attendee is listed: {rows:?}");
        let hopper = rows
            .iter()
            .find(|(text, _)| text.contains("Hopper"))
            .expect("the second attendee is listed: {rows:?}");
        assert!(turing.1, "the cursor row is highlighted: {rows:?}");
        assert!(!hopper.1, "only the cursor row is highlighted: {rows:?}");
        state.roster_next();
        let rows = rows_highlighted(80, 24, &state, None);
        let hopper = rows
            .iter()
            .find(|(text, _)| text.contains("Hopper"))
            .expect("the second attendee is listed: {rows:?}");
        assert!(hopper.1, "the highlight follows the cursor: {rows:?}");
    }

    /// A run with the roster pane open on the fixture invite: the setup every live-editing
    /// frame below needs, spelled once.
    fn roster_state() -> State {
        let meeting = secret_meeting();
        let mut state = State::default();
        state.apply(&started(18));
        state.apply(&Note::MeetingOffered {
            offered: vec![MeetingOffer::from(&meeting)],
            guess: Some(MeetingLabel::from(&meeting)),
        });
        state.apply(&secret_roster());
        state.open_roster();
        state
    }

    /// The row under the cursor in a highlighted read-out: the attendee number pins it, since
    /// the header and session lines are bold too.
    fn cursor_row(rows: &[(String, bool)]) -> &(String, bool) {
        rows.iter()
            .find(|(text, _)| text.starts_with(">  1  "))
            .unwrap_or_else(|| panic!("the first attendee is listed: {rows:?}"))
    }

    /// While a name correction is being typed, the row paints what has been fed so far --
    /// not the committed value -- before Enter commits anything.
    #[test]
    fn an_in_progress_correction_paints_what_has_been_typed_so_far() {
        let mut state = roster_state();
        state.begin_edit(EditingField::Name);
        state.feed_edit('X');
        state.feed_edit('y');

        let rows = rows_highlighted(80, 24, &state, None);
        let row = cursor_row(&rows);
        assert!(row.1, "the cursor row is highlighted: {rows:?}");
        assert!(
            row.0.contains("Xy_"),
            "the typed characters appear on screen as they are fed: {rows:?}"
        );
        assert!(
            !row.0.contains("Turing"),
            "the committed name is off screen while the field is open: {rows:?}"
        );
    }

    /// Correcting one field leaves the other column untouched: the email still shows its
    /// committed value while the name is under the buffer.
    #[test]
    fn correcting_a_name_leaves_the_email_column_alone() {
        let mut state = roster_state();
        state.begin_edit(EditingField::Name);
        state.feed_edit('x');

        let rows = rows_highlighted(80, 24, &state, None);
        let row = cursor_row(&rows);
        assert!(
            row.0.contains("alan@example.com"),
            "the field not under correction keeps its committed value: {rows:?}"
        );
    }

    /// An empty buffer is not invisible: the cursor marks the field as open even
    /// before the first character is fed.
    #[test]
    fn an_empty_edit_buffer_still_shows_a_cursor() {
        let mut state = roster_state();
        state.begin_edit(EditingField::Name);

        let rows = rows_highlighted(80, 24, &state, None);
        let row = cursor_row(&rows);
        assert!(
            row.0.contains('_'),
            "an empty buffer still paints a visible marker: {rows:?}"
        );
        assert!(
            !row.0.contains("Turing"),
            "the committed name is replaced by the open field: {rows:?}"
        );
    }

    /// Correcting the email replaces the committed one on screen: the stale value never
    /// paints alongside the buffer.
    #[test]
    fn correcting_an_email_replaces_the_committed_email() {
        let mut state = roster_state();
        state.begin_edit(EditingField::Email);
        state.feed_edit('x');

        let rows = rows_highlighted(80, 24, &state, None);
        let row = cursor_row(&rows);
        assert!(
            row.0.contains("x_"),
            "the typed email appears with the cursor: {rows:?}"
        );
        assert!(
            !row.0.contains("alan@example.com"),
            "the committed email does not paint beside the buffer: {rows:?}"
        );
    }

    /// The other side of the boundary: with the roster pane closed -- base context and
    /// selector alike -- the frame paints neither the people nor the invite, whatever the
    /// run has shown it. The day-one invariant survives everywhere outside the pane.
    #[test]
    fn a_closed_roster_paints_noone_and_never_the_invite() {
        let meeting = secret_meeting();
        let mut state = State::default();
        state.apply(&started(19));
        state.apply(&Note::MeetingOffered {
            offered: vec![MeetingOffer::from(&meeting)],
            guess: Some(MeetingLabel::from(&meeting)),
        });
        state.apply(&secret_roster());

        // Base context: the roster was shown to the frame but the pane is closed.
        let base = painted(80, 24, &state, None).join("\n");
        for secret in [
            "Turing",
            "Hopper",
            "@example.com",
            "@",
            "Babbage",
            "Dial-in",
            "481516",
            "example.com",
        ] {
            assert!(
                !base.contains(secret),
                "the base frame leaks {secret:?}: {base}"
            );
        }

        // Selector context: mutual exclusion keeps the roster's rows off screen too.
        state.open_selector();
        let selector = painted(80, 24, &state, None).join("\n");
        for secret in [
            "Turing",
            "Hopper",
            "@example.com",
            "@",
            "Babbage",
            "Dial-in",
            "481516",
            "example.com",
        ] {
            assert!(
                !selector.contains(secret),
                "the selector leaks {secret:?}: {selector}"
            );
        }
    }

    /// The roster pane's degraded view: an attached meeting whose invite lists nobody opens
    /// to the pane's own sentence rather than a blank area or an error.
    #[test]
    fn an_empty_roster_says_there_is_no_one_to_correct() {
        let mut state = State::default();
        state.apply(&started(20));
        state.apply(&Note::RosterAttached {
            event_id: "EVENT-A".to_owned(),
            attendees: vec![],
        });
        state.open_roster();

        let painted = painted(80, 24, &state, None).join("\n");
        assert!(
            painted.contains("This meeting lists no attendees"),
            "{painted}"
        );
        assert!(painted.contains("no roster to correct"), "{painted}");
    }

    /// A terminal too small to mean anything draws nothing rather than a wall of borders: the
    /// guard is total, so every pane survives any size the terminal might report.
    #[test]
    fn every_pane_survives_a_terminal_too_small_to_mean_anything() {
        let mut state = State::default();
        state.apply(&started(12));
        state.apply(&Note::BeginFailed("could not open the input".to_string()));

        // Below the floor: nothing is drawn, and drawing into it cannot fail.
        let blank = painted(19, 4, &state, Some(Duration::from_secs(5)));
        assert!(blank.iter().all(|row| row.is_empty()), "{blank:?}");

        // At the floor: something is drawn, and it still does not panic with a clock running
        // and trouble stashed -- the two things that make a frame the busiest it gets.
        let squeezed = painted(20, 5, &state, Some(Duration::from_secs(3661)));
        assert!(squeezed.iter().any(|row| !row.is_empty()), "{squeezed:?}");
    }

    /// `c clear meeting` is advertised in the base and the selector while recording, holds the
    /// 80-column floor on its own row, and withdraws once the meeting is removed, in the roster
    /// pane's editing context and when no session is live.
    #[test]
    fn the_clear_key_is_advertised_only_where_it_works() {
        let standup = meeting_of("EVENT-A", "Standup", MeetingFit::Started);
        let mut base = State::default();
        base.apply(&started(50));
        base.apply(&Note::MeetingOffered {
            offered: vec![MeetingOffer::from(&standup)],
            guess: Some(MeetingLabel::from(&standup)),
        });
        base.apply(&secret_roster());
        let mut selector = State::default();
        selector.apply(&started(51));
        // The degraded view: nothing offered, no guess, and the key is still there.
        selector.apply(&Note::MeetingOffered {
            offered: vec![],
            guess: None,
        });
        selector.open_selector();

        for (name, state) in [("the base", &base), ("an empty selector", &selector)] {
            let rows = painted(80, 24, state, None);
            let hint = rows
                .iter()
                .find(|row| row.contains("[c] clear meeting"))
                .unwrap_or_else(|| panic!("`c` is not advertised in {name}: {rows:?}"));
            assert!(hint.chars().count() <= 80, "{hint:?}");
        }

        base.apply(&Note::MeetingCleared);
        let rows = painted(80, 24, &base, None).join("\n");
        assert!(!rows.contains("clear meeting"), "{rows}");
        assert!(
            !rows.contains("[r] roster"),
            "no roster key after removal: {rows}"
        );
        assert!(rows.contains("meeting   none (cleared by hand)"), "{rows}");
        assert!(!rows.contains("Standup"), "{rows}");
        assert!(rows.contains("[Enter] meeting list"), "{rows}");

        let mut idle = State::default();
        idle.apply(&Note::Watching);
        let rows = painted(80, 24, &idle, None).join("\n");
        assert!(!rows.contains("clear meeting"), "{rows}");
        let mut editing = roster_state();
        editing.begin_edit(EditingField::Name);
        let rows = painted(80, 24, &editing, None).join("\n");
        assert!(!rows.contains("clear meeting"), "{rows}");
    }

    /// One frame under a chosen theme, with everything `draw` takes.
    fn themed(
        theme: Theme,
        state: &State,
        help: bool,
        elapsed: Option<Duration>,
        overrun: Option<&str>,
    ) -> ratatui::buffer::Buffer {
        let mut help = help.then(HelpOverlay::default);
        let mut terminal = Terminal::new(TestBackend::new(80, 24)).expect("a test backend");
        terminal
            .draw(|frame| {
                draw(
                    frame,
                    state,
                    &Keys::new(theme),
                    help.as_mut(),
                    elapsed,
                    overrun,
                )
            })
            .expect("drawing into a buffer cannot fail");
        terminal.backend().buffer().clone()
    }

    /// A recording session with two offers, one of them the guess.
    fn offered_state() -> State {
        let guess = meeting_of("EVENT-A", "Standup", MeetingFit::Started);
        let other = meeting_of("EVENT-B", "Planning", MeetingFit::Unknown);
        let mut state = State::default();
        state.apply(&started(40));
        state.apply(&Note::MeetingOffered {
            offered: vec![MeetingOffer::from(&guess), MeetingOffer::from(&other)],
            guess: Some(MeetingLabel::from(&guess)),
        });
        state
    }

    /// The overrun notice, as the shell composes it.
    fn overrun_block() -> String {
        crate::record::overrun_lines(
            "Standup",
            Duration::from_secs(720),
            &[crate::record::MicHolderText {
                identity: "pid=9 exe=/bin/hold".to_owned(),
                not_counted_because: None,
            }],
            None,
        )
    }

    /// Every state the frame can be in, under every theme: no renderer names a colour or a
    /// glyph of its own.
    #[test]
    fn every_state_obeys_no_color_and_a_non_utf8_locale() {
        let mut idle = State::default();
        idle.apply(&Note::Watching);
        let mut last = State::default();
        last.apply(&started(41));
        last.apply(&Note::Recorded {
            id: SessionId::parse("20260809-054100").unwrap(),
            mic_secs: 7.5,
            speaker_secs: 7.5,
            dir: "/tmp/meethook/sessions/20260809-054100".into(),
            meeting: Some(MeetingLabel::from(&secret_meeting())),
            cleared: false,
        });
        let mut selector = offered_state();
        selector.open_selector();
        let mut editing = roster_state();
        editing.begin_edit(EditingField::Name);
        editing.feed_edit('X');
        let mut trouble = offered_state();
        trouble.apply(&Note::BeginFailed("could not open the input".to_string()));
        let mut finalizing = offered_state();
        finalizing.apply(&Note::Stopping);

        let clock = Some(Duration::from_secs(125));
        let block = overrun_block();
        for (name, state, help, elapsed, overrun) in [
            ("idle", &idle, false, None, None),
            (
                "recording",
                &offered_state(),
                false,
                clock,
                Some(block.as_str()),
            ),
            ("last recorded", &last, false, None, None),
            ("selector", &selector, false, clock, None),
            ("roster", &roster_state(), false, clock, None),
            ("editing", &editing, false, clock, None),
            ("trouble", &trouble, false, clock, None),
            ("finalizing", &finalizing, false, None, None),
            ("help", &offered_state(), true, clock, None),
        ] {
            check_themes(name, |theme| themed(theme, state, help, elapsed, overrun));
        }
    }

    /// The whole frame, exactly, where colour and Unicode are both off: the two halves that
    /// carry glyphs of their own, the overrun notice and a list with a trouble pane.
    #[test]
    fn the_ascii_frame_is_exactly_this() {
        let clock = Some(Duration::from_secs(125));
        let block = overrun_block();
        let buffer = themed(ASCII, &offered_state(), false, clock, Some(&block));
        assert_eq!(
            rows(&buffer),
            [
                "meethook record  - recording - overview",
                "* recording  02:05  -  20260809-054000",
                "Recording has run 12m past the end of \"Standup\" and will not stop on its own.",
                "  holding   pid=9 exe=/bin/hold",
                "Session 20260809-054000",
                "  /tmp/meethook/sessions/20260809-054000",
                "  mic       48000 Hz, 1 channel(s) reported by the input device",
                "  speaker   44100 Hz",
                "  meeting   Standup",
                "",
                "",
                "",
                "",
                "",
                "",
                "",
                "",
                "",
                "",
                "",
                "",
                "[^C] stop and exit | [Enter] meeting list | [c] clear meeting",
                "[s] end this session | [?] help",
                "sessions  /tmp/meethook-test/sessions",
            ]
        );

        // The roster rather than the selector: an offer's row states its time in local time.
        let mut state = roster_state();
        state.apply(&Note::BeginFailed("could not open the input".to_string()));
        assert_eq!(
            rows(&themed(ASCII, &state, false, clock, None)),
            [
                "meethook record  - recording - roster",
                "* recording  02:05  -  20260809-051800",
                "Session 20260809-051800",
                "  /tmp/meethook/sessions/20260809-051800",
                "  mic       48000 Hz, 1 channel(s) reported by the input device",
                "  speaker   44100 Hz",
                "  meeting   Incident review  (unverified: this session was recorded before",
                "meethook scored the match)",
                "",
                ">  1  Alan Turing  alan@example.com",
                "   2  Grace Hopper  grace@example.com  (you)",
                "",
                "",
                "",
                "",
                "",
                "",
                "",
                "+ trouble ---------------------------------------------------------------------+",
                "|could not open the input                                                      |",
                "+------------------------------------------------------------------------------+",
                "[^C] stop and exit | [j] down | [k] up | [x] remove | [n] name | [e] email",
                "[Esc] back | [s] end this session | [?] help",
                "sessions  /tmp/meethook-test/sessions",
            ]
        );
    }
}
