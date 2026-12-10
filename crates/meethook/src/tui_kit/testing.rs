//! What both frames' theme tests check, in one place so the two are held to the same rule.

use ratatui::buffer::Buffer;
use ratatui::style::Color;

use super::theme::Theme;

pub const COLOR: Theme = Theme {
    color: true,
    unicode: true,
};
pub const NO_COLOR: Theme = Theme {
    color: false,
    unicode: true,
};
pub const ASCII: Theme = Theme {
    color: false,
    unicode: false,
};

/// The buffer as text, one string per row, right-trimmed.
pub fn rows(buffer: &Buffer) -> Vec<String> {
    let area = buffer.area;
    (area.top()..area.bottom())
        .map(|y| {
            (area.left()..area.right())
                .map(|x| buffer[(x, y)].symbol())
                .collect::<String>()
                .trim_end()
                .to_string()
        })
        .collect()
}

/// Draws one frame under the three themes and checks that each reaches every cell: no colour
/// with colour off, nothing but ASCII with Unicode off, and both present with them on, so the
/// first two cannot pass because the frame drew nothing. The fixture's own text must be ASCII.
pub fn check_themes(what: &str, draw: impl Fn(Theme) -> Buffer) {
    let coloured = |b: &Buffer| {
        b.content()
            .iter()
            .filter(|c| c.fg != Color::Reset || c.bg != Color::Reset)
            .count()
    };
    let non_ascii = |b: &Buffer| {
        b.content()
            .iter()
            .filter(|c| !c.symbol().is_ascii())
            .count()
    };

    let full = draw(COLOR);
    assert!(
        coloured(&full) > 0,
        "{what}: no colour at all: {:#?}",
        rows(&full)
    );
    assert!(
        non_ascii(&full) > 0,
        "{what}: no glyphs at all: {:#?}",
        rows(&full)
    );
    let mono = draw(NO_COLOR);
    assert_eq!(
        coloured(&mono),
        0,
        "{what}: colour under NO_COLOR: {mono:#?}"
    );
    assert!(non_ascii(&mono) > 0, "{what}: NO_COLOR took the glyphs too");
    let ascii = draw(ASCII);
    assert_eq!(
        coloured(&ascii),
        0,
        "{what}: colour under NO_COLOR: {ascii:#?}"
    );
    assert_eq!(
        non_ascii(&ascii),
        0,
        "{what}: not ASCII: {:#?}",
        rows(&ascii)
    );
}
