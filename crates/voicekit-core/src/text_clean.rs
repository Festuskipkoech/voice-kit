//! LLM output normalisation for TTS - strips markdown and emoji, and turns
//! typographic characters into plain ones the speech engine can read.

use markdown_strip::strip_markdown;

/// Clean a raw LLM sentence for speech.
///
/// 1. Typographic characters become plain ones: curly apostrophes and quotes,
///    the ellipsis character, dashes, and unusual spaces. Zero-width characters
///    are removed.
/// 2. Emoji are removed. This happens before markdown stripping because
///    markdown_strip corrupts multi-byte emoji sequences.
/// 3. Markdown is stripped. markdown_strip turns every non-ASCII character
///    into garbage (it treats the UTF-8 bytes as Latin-1), so non-ASCII
///    characters are hidden from it and put back afterwards.
/// 4. Runs of spaces collapse to one, so a removed emoji leaves no gap.
pub fn clean(text: &str) -> String {
    let plain = plain_characters(text);
    let no_emoji: String = plain.chars().filter(|&c| !is_emoji(c)).collect();
    collapse_spaces(&strip_markdown_keeping_unicode(&no_emoji))
}

/// Remove emoji from a finished reply, leaving everything else as it was.
///
/// Used on the text that is stored as conversation history. The speech path
/// already drops emoji (see `clean`), but a reply kept with its emoji is read
/// back by the model on every later turn, and it then writes more of them.
/// Unlike `clean`, this keeps markdown, typographic characters and newlines.
/// Zero-width characters are removed too, since they only glue emoji together.
pub fn strip_emoji(text: &str) -> String {
    let kept: String = text
        .chars()
        .filter(|&c| !is_emoji(c) && !is_zero_width(c))
        .collect();
    collapse_spaces(&kept).trim().to_string()
}

fn is_zero_width(c: char) -> bool {
    matches!(
        c,
        '\u{200B}' | '\u{200C}' | '\u{200D}' | '\u{2060}' | '\u{FEFF}'
    )
}

/// Replace typographic characters with their plain equivalents.
///
/// The speech engine may drop characters it does not know. A curly apostrophe
/// would turn "I'm" into "Im", and a dash with no spaces around it would join
/// the two words next to it.
fn plain_characters(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut chars = text.chars().peekable();

    while let Some(c) = chars.next() {
        match c {
            // apostrophes
            '\u{2018}' | '\u{2019}' | '\u{201B}' | '\u{02BC}' => out.push('\''),
            // double quotes
            '\u{201C}' | '\u{201D}' | '\u{201E}' | '\u{201F}' => out.push('"'),
            // ellipsis
            '\u{2026}' => out.push_str("..."),
            // en dash between digits is a range: "5-10" is read "5 to 10"
            '\u{2013}'
                if out.chars().last().is_some_and(|p| p.is_ascii_digit())
                    && chars.peek().is_some_and(|n| n.is_ascii_digit()) =>
            {
                out.push_str(" to ");
            }
            // other dashes are a pause
            '\u{2013}' | '\u{2014}' | '\u{2015}' => push_pause(&mut out),
            // unusual spaces
            '\u{00A0}' | '\u{2002}'..='\u{200A}' | '\u{202F}' | '\u{205F}' | '\u{3000}' => {
                out.push(' ')
            }
            // zero-width characters, including the joiner inside emoji sequences
            '\u{200B}' | '\u{200C}' | '\u{200D}' | '\u{2060}' | '\u{FEFF}' => {}
            c => out.push(c),
        }
    }
    out
}

/// Write a pause in place of a dash: a comma, unless the text already ends in
/// punctuation or has not started yet.
fn push_pause(out: &mut String) {
    while out.ends_with(' ') {
        out.pop();
    }
    if out.is_empty() || out.ends_with([',', '.', '!', '?', ';', ':']) {
        out.push(' ');
    } else {
        out.push_str(", ");
    }
}

/// `strip_markdown`, without letting it see any non-ASCII character.
///
/// Each distinct non-ASCII character is replaced by an ASCII placeholder made
/// of a marker, a number and a closing letter, for example `uniq0z`. Markdown
/// stripping leaves such words alone, and afterwards each placeholder is
/// replaced by its character. The marker is lengthened until it does not occur
/// in the text, so the placeholders cannot be confused with real words.
fn strip_markdown_keeping_unicode(text: &str) -> String {
    if text.is_ascii() {
        return strip_markdown(text);
    }

    let mut marker = String::from("uniq");
    while text.contains(&marker) {
        marker.push('q');
    }

    let mut table: Vec<char> = Vec::new();
    let mut hidden = String::with_capacity(text.len() * 3);
    for c in text.chars() {
        if c.is_ascii() {
            hidden.push(c);
            continue;
        }
        let id = match table.iter().position(|&known| known == c) {
            Some(id) => id,
            None => {
                table.push(c);
                table.len() - 1
            }
        };
        hidden.push_str(&marker);
        hidden.push_str(&id.to_string());
        hidden.push('z');
    }

    let stripped = strip_markdown(&hidden);

    let mut out = String::with_capacity(stripped.len());
    let mut rest = stripped.as_str();
    while let Some(at) = rest.find(&marker) {
        out.push_str(&rest[..at]);
        let after = &rest[at + marker.len()..];
        let digits = after.bytes().take_while(u8::is_ascii_digit).count();
        let restored = after[digits..]
            .strip_prefix('z')
            .and_then(|_| after[..digits].parse::<usize>().ok())
            .and_then(|id| table.get(id).copied());
        match restored {
            Some(c) => {
                out.push(c);
                rest = &after[digits + 1..];
            }
            None => {
                // Not one of ours (markdown stripping cannot normally cause
                // this): keep the text as it is and move on.
                out.push_str(&marker);
                rest = after;
            }
        }
    }
    out.push_str(rest);
    out
}

/// Collapse each run of spaces into a single space. Newlines are kept.
fn collapse_spaces(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut previous_was_space = false;
    for c in text.chars() {
        if c == ' ' {
            if !previous_was_space {
                out.push(c);
            }
            previous_was_space = true;
        } else {
            out.push(c);
            previous_was_space = false;
        }
    }
    out
}

/// Returns true for characters in the emoji Unicode ranges.
fn is_emoji(c: char) -> bool {
    matches!(c as u32,
        0x1F000..=0x1F2FF |  // mahjong, dominoes, playing cards, enclosed alphanumerics, flags
        0x1F300..=0x1F9FF |  // misc symbols, pictographs, emoticons, transport
        0x1FA00..=0x1FAFF |  // chess, symbols extended-A
        0x2300..=0x23FF  |  // misc technical (watch, hourglass, media controls)
        0x2600..=0x27BF  |  // misc symbols, dingbats
        0x2B00..=0x2BFF  |  // arrows, stars, squares
        0xFE00..=0xFE0F  |  // variation selectors
        0x20E3           |  // combining keycap
        0x203C | 0x2049  |  // double exclamation, exclamation question
        0x24C2           |  // circled M
        0x3030 | 0x303D  |  // wavy dash, part alternation mark
        0x3297 | 0x3299  |  // circled ideographs
        0xE0020..=0xE007F   // tag characters (subdivision flags)
    )
}
