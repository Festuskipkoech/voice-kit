//! Tests for text_clean::clean - markdown stripping, emoji removal, and plain
//! characters for the speech engine.

use voicekit_core::text_clean::{clean, strip_emoji};

// markdown

#[test]
fn strips_bold_and_italic() {
    assert_eq!(clean("**bold** and *italic*"), "bold and italic");
}

#[test]
fn strips_atx_header() {
    assert_eq!(clean("## Hello World"), "Hello World");
}

#[test]
fn strips_bullet_list_prefix() {
    assert_eq!(
        clean("* Machine Learning: a key idea"),
        "Machine Learning: a key idea"
    );
}

#[test]
fn keeps_link_text_drops_url() {
    assert_eq!(clean("[Rust](https://rust-lang.org)"), "Rust");
}

#[test]
fn strips_inline_code() {
    assert_eq!(clean("call `foo()` to start"), "call foo() to start");
}

// emoji

#[test]
fn removes_emoji() {
    assert_eq!(clean("Great work! \u{1F389}"), "Great work! ");
}

#[test]
fn removes_emoji_and_markdown_together() {
    assert_eq!(
        clean("**Machine Learning:** A key part of AI. \u{1F642}"),
        "Machine Learning: A key part of AI. "
    );
}

#[test]
fn removes_emoji_from_the_extra_ranges() {
    // star (2B50), watch (231A), mahjong tile (1F004), check mark button (2705)
    for emoji in ["\u{2B50}", "\u{231A}", "\u{1F004}", "\u{2705}"] {
        let text = format!("Done {emoji} now");
        assert_eq!(clean(&text), "Done now", "{emoji:?} was not removed");
    }
}

#[test]
fn removes_a_joined_emoji_sequence_completely() {
    // family emoji: three people joined by zero-width joiners
    let family = "\u{1F468}\u{200D}\u{1F469}\u{200D}\u{1F467}";
    assert_eq!(clean(&format!("Hi {family} there")), "Hi there");
}

#[test]
fn keycap_emoji_leaves_only_the_digit() {
    assert_eq!(clean("Press 1\u{FE0F}\u{20E3} first"), "Press 1 first");
}

#[test]
fn removing_an_emoji_between_spaces_leaves_one_space() {
    assert_eq!(clean("Hello \u{1F60A} there"), "Hello there");
}

// apostrophes and quotes

#[test]
fn curly_apostrophe_becomes_plain() {
    assert_eq!(
        clean("I\u{2019}m sure it\u{2019}s fine"),
        "I'm sure it's fine"
    );
}

#[test]
fn left_single_quote_becomes_plain() {
    assert_eq!(clean("\u{2018}tis the season"), "'tis the season");
}

#[test]
fn modifier_letter_apostrophe_becomes_plain() {
    assert_eq!(clean("don\u{02BC}t"), "don't");
}

#[test]
fn curly_double_quotes_become_plain() {
    assert_eq!(
        clean("She said \u{201C}hello\u{201D}"),
        "She said \"hello\""
    );
}

#[test]
fn plain_apostrophe_is_untouched() {
    assert_eq!(clean("I'm here"), "I'm here");
}

// ellipsis

#[test]
fn ellipsis_character_becomes_three_dots() {
    assert_eq!(clean("Well\u{2026} maybe"), "Well... maybe");
}

// dashes

#[test]
fn spaced_em_dash_becomes_a_comma() {
    assert_eq!(clean("Well \u{2014} maybe"), "Well, maybe");
}

#[test]
fn unspaced_em_dash_keeps_the_words_apart() {
    assert_eq!(clean("word\u{2014}word"), "word, word");
}

#[test]
fn dash_after_punctuation_adds_no_comma() {
    assert_eq!(clean("Hello! \u{2014} Wait"), "Hello! Wait");
}

#[test]
fn leading_dash_adds_no_comma() {
    assert_eq!(clean("\u{2014} Hello").trim(), "Hello");
}

#[test]
fn en_dash_between_digits_is_a_range() {
    assert_eq!(clean("pages 5\u{2013}10"), "pages 5 to 10");
}

#[test]
fn en_dash_between_words_is_a_pause() {
    assert_eq!(clean("this \u{2013} that"), "this, that");
}

// spaces

#[test]
fn non_breaking_space_becomes_a_space() {
    assert_eq!(clean("hello\u{00A0}world"), "hello world");
}

#[test]
fn narrow_non_breaking_space_becomes_a_space() {
    assert_eq!(clean("10\u{202F}km"), "10 km");
}

#[test]
fn zero_width_characters_are_removed() {
    assert_eq!(clean("hel\u{200B}lo wor\u{FEFF}ld"), "hello world");
}

// things that must not change

#[test]
fn plain_text_passes_through_unchanged() {
    assert_eq!(
        clean("Hello, how can I help you today?"),
        "Hello, how can I help you today?"
    );
}

#[test]
fn thousands_separator_is_untouched() {
    assert_eq!(
        clean("It costs 1,000 shillings."),
        "It costs 1,000 shillings."
    );
}

#[test]
fn ascii_hyphen_is_untouched() {
    assert_eq!(clean("a well-known fact"), "a well-known fact");
}

#[test]
fn accented_letters_are_untouched() {
    assert_eq!(
        clean("a caf\u{00E9} in Z\u{00FC}rich"),
        "a caf\u{00E9} in Z\u{00FC}rich"
    );
}

#[test]
fn empty_input_returns_empty() {
    assert_eq!(clean(""), "");
}

#[test]
fn purely_formatting_input_has_no_alphabetic_content() {
    // markdown_strip may leave a bare "*" - nothing alphabetic remains
    let result = clean("* ");
    assert!(
        !result.chars().any(|c| c.is_alphabetic()),
        "expected no letters, got: {result:?}"
    );
}

// non-ASCII text must get through markdown stripping intact

#[test]
fn accented_letters_survive_inside_formatting() {
    assert_eq!(
        clean("**caf\u{00E9}** and *Z\u{00FC}rich*"),
        "caf\u{00E9} and Z\u{00FC}rich"
    );
}

#[test]
fn accented_letters_survive_in_a_list_item() {
    assert_eq!(clean("* caf\u{00E9} au lait"), "caf\u{00E9} au lait");
}

#[test]
fn currency_symbols_are_untouched() {
    assert_eq!(clean("\u{20AC}5 and \u{00A3}3"), "\u{20AC}5 and \u{00A3}3");
}

#[test]
fn the_same_character_many_times_is_restored_each_time() {
    assert_eq!(
        clean("\u{00E9}\u{00E9}\u{00E9} \u{00FC}\u{00FC} \u{00E9}"),
        "\u{00E9}\u{00E9}\u{00E9} \u{00FC}\u{00FC} \u{00E9}"
    );
}

#[test]
fn text_that_looks_like_the_internal_marker_is_left_alone() {
    assert_eq!(clean("uniq0z caf\u{00E9}"), "uniq0z caf\u{00E9}");
    assert_eq!(
        clean("uniqq0z and uniq caf\u{00E9}"),
        "uniqq0z and uniq caf\u{00E9}"
    );
}

#[test]
fn non_ascii_text_next_to_digits_is_restored_correctly() {
    assert_eq!(
        clean("caf\u{00E9}5 and 5caf\u{00E9}"),
        "caf\u{00E9}5 and 5caf\u{00E9}"
    );
}

#[test]
fn accented_text_after_emoji_removal_is_restored() {
    assert_eq!(
        clean("Caf\u{00E9} \u{1F60A} Z\u{00FC}rich"),
        "Caf\u{00E9} Z\u{00FC}rich"
    );
}

// everything together, as a real model reply might look

#[test]
fn a_typical_reply_is_cleaned_in_one_pass() {
    let raw = "**Okay,** here\u{2019}s the thing \u{2014} it\u{2019}s simple\u{2026} \u{1F60A}";
    assert_eq!(clean(raw), "Okay, here's the thing, it's simple... ");
}

// ---- strip_emoji: for the conversation history ----------------------------

#[test]
fn strip_emoji_removes_a_trailing_emoji_and_its_space() {
    assert_eq!(
        strip_emoji("That\u{2019}s a really good question. \u{1F60A}"),
        "That\u{2019}s a really good question."
    );
}

#[test]
fn strip_emoji_removes_a_leading_emoji() {
    assert_eq!(strip_emoji("\u{1F600} Hello there"), "Hello there");
}

#[test]
fn strip_emoji_removes_an_emoji_in_the_middle_without_leaving_a_gap() {
    assert_eq!(strip_emoji("Great \u{1F44D} job"), "Great job");
}

#[test]
fn strip_emoji_removes_a_whole_joined_sequence() {
    // person + zero-width joiner + person, with a variation selector
    let family = "\u{1F468}\u{200D}\u{1F469}\u{200D}\u{1F467}\u{FE0F}";
    assert_eq!(strip_emoji(&format!("Hi {family} all")), "Hi all");
}

#[test]
fn strip_emoji_removes_flags_and_keycaps() {
    assert_eq!(strip_emoji("Go \u{1F1F0}\u{1F1EA} now"), "Go now");
    assert_eq!(strip_emoji("Press 1\u{FE0F}\u{20E3} now"), "Press 1 now");
}

#[test]
fn strip_emoji_leaves_ordinary_text_alone() {
    let text = "Plain words, with punctuation: 3.5 apples! Is it ok?";
    assert_eq!(strip_emoji(text), text);
}

#[test]
fn strip_emoji_keeps_accents_and_curly_quotes() {
    let text = "caf\u{00E9} and \u{201C}quotes\u{201D} and I\u{2019}m";
    assert_eq!(strip_emoji(text), text);
}

#[test]
fn strip_emoji_keeps_markdown_and_newlines() {
    let text = "**Bold** line\n- item one\n- item two";
    assert_eq!(strip_emoji(text), text);
}

#[test]
fn strip_emoji_of_only_emoji_is_empty() {
    assert_eq!(strip_emoji("\u{1F600}\u{1F601} \u{1F602}"), "");
}

#[test]
fn strip_emoji_of_empty_text_is_empty() {
    assert_eq!(strip_emoji(""), "");
}

#[test]
fn strip_emoji_trims_the_ends() {
    assert_eq!(strip_emoji("  hello  "), "hello");
}

#[test]
fn strip_emoji_is_idempotent() {
    let once = strip_emoji("Nice \u{1F60A} work \u{1F44D}");
    assert_eq!(strip_emoji(&once), once);
}
