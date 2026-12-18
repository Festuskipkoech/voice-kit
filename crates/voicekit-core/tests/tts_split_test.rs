// Paradee phoneme handling: vocabulary, dropped characters and splitting.
//
// No model files needed. The vocabulary is a copy of the real config.json, so
// the tests run against the same symbols the model knows.

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::OnceLock;

use voicekit_core::engines::tts::paradee::{
    MAX_PHONEMES, dropped_chars, load_vocab, split_phonemes, text_to_ids,
};

/// The real config.json, written with unicode escapes.
const CONFIG_JSON: &str = r#"{"model_type": "paradee", "version": "1.2", "sample_rate": 24000, "n_token": 178, "voices": ["af_heart", "bf_isabella", "am_puck", "bm_fable"], "vocab": {";": 1, ":": 2, ",": 3, ".": 4, "!": 5, "?": 6, "\u2014": 9, "\u2026": 10, "\"": 11, "(": 12, ")": 13, "\u201c": 14, "\u201d": 15, " ": 16, "\u0303": 17, "\u02a3": 18, "\u02a5": 19, "\u02a6": 20, "\u02a8": 21, "\u1d5d": 22, "\uab67": 23, "A": 24, "I": 25, "O": 31, "Q": 33, "S": 35, "T": 36, "W": 39, "Y": 41, "\u1d4a": 42, "a": 43, "b": 44, "c": 45, "d": 46, "e": 47, "f": 48, "h": 50, "i": 51, "j": 52, "k": 53, "l": 54, "m": 55, "n": 56, "o": 57, "p": 58, "q": 59, "r": 60, "s": 61, "t": 62, "u": 63, "v": 64, "w": 65, "x": 66, "y": 67, "z": 68, "\u0251": 69, "\u0250": 70, "\u0252": 71, "\u00e6": 72, "\u03b2": 75, "\u0254": 76, "\u0255": 77, "\u00e7": 78, "\u0256": 80, "\u00f0": 81, "\u02a4": 82, "\u0259": 83, "\u025a": 85, "\u025b": 86, "\u025c": 87, "\u025f": 90, "\u0261": 92, "\u0265": 99, "\u0268": 101, "\u026a": 102, "\u029d": 103, "\u026f": 110, "\u0270": 111, "\u014b": 112, "\u0273": 113, "\u0272": 114, "\u0274": 115, "\u00f8": 116, "\u0278": 118, "\u03b8": 119, "\u0153": 120, "\u0279": 123, "\u027e": 125, "\u027b": 126, "\u0281": 128, "\u027d": 129, "\u0282": 130, "\u0283": 131, "\u0288": 132, "\u02a7": 133, "\u028a": 135, "\u028b": 136, "\u028c": 138, "\u0263": 139, "\u0264": 140, "\u03c7": 142, "\u028e": 143, "\u0292": 147, "\u0294": 148, "\u02c8": 156, "\u02cc": 157, "\u02d0": 158, "\u02b0": 162, "\u02b2": 164, "\u2193": 169, "\u2192": 171, "\u2197": 172, "\u2198": 173, "\u1d7b": 177}, "teacher": "hexgrad/Kokoro-82M"}"#;

/// The vocabulary, loaded once through the real `load_vocab`.
fn vocab() -> &'static HashMap<char, i64> {
    static VOCAB: OnceLock<HashMap<char, i64>> = OnceLock::new();
    VOCAB.get_or_init(|| {
        let path = temp_config("shared");
        let vocab = load_vocab(&path).expect("load vocab");
        let _ = std::fs::remove_file(path);
        vocab
    })
}

fn temp_config(tag: &str) -> PathBuf {
    let path = std::env::temp_dir().join(format!(
        "voicekit_paradee_{}_{}.json",
        std::process::id(),
        tag
    ));
    std::fs::write(&path, CONFIG_JSON).expect("write temp config");
    path
}

/// Number of characters the model would receive for `text`.
fn known(text: &str) -> usize {
    text.chars().filter(|c| vocab().contains_key(c)).count()
}

/// `n` copies of a short word and a space: only known characters.
fn words(n: usize) -> String {
    "abc ".repeat(n)
}

/// Non-space characters the model knows, in order.
fn spoken(text: &str) -> String {
    text.chars()
        .filter(|c| !c.is_whitespace() && vocab().contains_key(c))
        .collect()
}

// load_vocab

#[test]
fn the_real_vocabulary_loads_with_its_ids() {
    let v = vocab();
    assert_eq!(v.get(&' '), Some(&16));
    assert_eq!(v.get(&'A'), Some(&24));
    assert_eq!(v.get(&'\u{02C8}'), Some(&156), "primary stress mark");
    assert_eq!(v.get(&'\u{1D7B}'), Some(&177), "last symbol");
}

#[test]
fn the_vocabulary_uses_the_ipa_g_not_the_ascii_one() {
    // A phonemiser must emit U+0261. An ASCII 'g' would be skipped silently.
    let v = vocab();
    assert!(v.contains_key(&'\u{0261}'));
    assert!(!v.contains_key(&'g'));
}

#[test]
fn a_config_without_a_vocab_is_an_error() {
    let path = std::env::temp_dir().join(format!(
        "voicekit_paradee_{}_novocab.json",
        std::process::id()
    ));
    std::fs::write(&path, r#"{"model_type": "paradee"}"#).unwrap();
    let err = load_vocab(&path).unwrap_err().to_string();
    let _ = std::fs::remove_file(&path);
    assert!(err.contains("vocab"), "{err}");
}

#[test]
fn a_missing_config_is_an_error() {
    let path = std::env::temp_dir().join("voicekit_paradee_does_not_exist.json");
    assert!(load_vocab(&path).is_err());
}

// dropped_chars

#[test]
fn nothing_is_reported_when_every_character_is_known() {
    let text = "h\u{0259}l\u{02C8}O, h\u{02CC}W \u{0251}\u{0279} ju?";
    assert!(dropped_chars(text, vocab()).is_empty());
}

#[test]
fn the_unknown_marker_is_reported() {
    // The marker a phonemiser writes for a word it cannot say.
    let out = dropped_chars("s\u{02C8}A \u{2753} n\u{02C8}W.", vocab());
    assert_eq!(out, vec!['\u{2753}']);
}

#[test]
fn each_dropped_character_is_reported_once_in_order() {
    let out = dropped_chars("a\u{2753}b#c\u{2753}#g", vocab());
    assert_eq!(out, vec!['\u{2753}', '#', 'g']);
}

#[test]
fn a_space_is_not_reported() {
    assert!(dropped_chars("a b c", vocab()).is_empty());
}

#[test]
fn an_empty_string_has_nothing_dropped() {
    assert!(dropped_chars("", vocab()).is_empty());
}

// split_phonemes: text that fits

#[test]
fn text_that_fits_is_returned_unchanged() {
    let text = "abc abc ";
    assert_eq!(
        split_phonemes(text, vocab(), MAX_PHONEMES),
        vec![text.to_string()]
    );
}

#[test]
fn empty_and_blank_text_give_no_pieces() {
    assert!(split_phonemes("", vocab(), MAX_PHONEMES).is_empty());
    assert!(split_phonemes("   ", vocab(), MAX_PHONEMES).is_empty());
}

#[test]
fn exactly_the_limit_is_one_piece() {
    let text = "a".repeat(MAX_PHONEMES);
    assert_eq!(split_phonemes(&text, vocab(), MAX_PHONEMES), vec![text]);
}

#[test]
fn one_over_the_limit_is_two_pieces() {
    let text = "a".repeat(MAX_PHONEMES + 1);
    let pieces = split_phonemes(&text, vocab(), MAX_PHONEMES);
    assert_eq!(pieces.len(), 2);
}

#[test]
fn unknown_characters_do_not_count_toward_the_limit() {
    // 400 known characters among 400 unknown ones: still one piece.
    let text = "a\u{2753}".repeat(400);
    let pieces = split_phonemes(&text, vocab(), MAX_PHONEMES);
    assert_eq!(pieces, vec![text]);
}

// split_phonemes: where it cuts

#[test]
fn long_text_is_cut_between_words() {
    let pieces = split_phonemes(&words(400), vocab(), MAX_PHONEMES);
    assert!(pieces.len() > 1);
    for p in &pieces {
        assert!(p.ends_with("abc"), "cut inside a word: {p:?}");
        assert!(p.starts_with("abc"), "cut inside a word: {p:?}");
    }
}

#[test]
fn a_comma_in_the_second_half_is_preferred() {
    let text = format!("{}abc, {}", words(70), words(120));
    let pieces = split_phonemes(&text, vocab(), MAX_PHONEMES);
    assert!(
        pieces[0].ends_with("abc,"),
        "ends with {:?}",
        &pieces[0][pieces[0].len() - 10..]
    );
    assert!(pieces[1].starts_with("abc"));
}

#[test]
fn a_comma_in_the_first_half_is_not_used() {
    let text = format!("{}abc, {}", words(10), words(200));
    let pieces = split_phonemes(&text, vocab(), MAX_PHONEMES);
    assert!(
        pieces[0].len() > MAX_PHONEMES * 3 / 4,
        "cut too early, at the comma: {} characters",
        pieces[0].len()
    );
}

#[test]
fn text_without_spaces_is_cut_at_the_limit() {
    let text = "a".repeat(1200);
    let pieces = split_phonemes(&text, vocab(), MAX_PHONEMES);
    let lengths: Vec<usize> = pieces.iter().map(|p| p.chars().count()).collect();
    assert_eq!(lengths, vec![510, 510, 180]);
    assert_eq!(pieces.concat(), text);
}

#[test]
fn multibyte_symbols_are_cut_safely() {
    let text = "\u{0279}".repeat(1200);
    let pieces = split_phonemes(&text, vocab(), MAX_PHONEMES);
    let lengths: Vec<usize> = pieces.iter().map(|p| p.chars().count()).collect();
    assert_eq!(lengths, vec![510, 510, 180]);
}

#[test]
fn the_space_at_a_cut_is_not_kept() {
    let tiny: HashMap<char, i64> = [('a', 1), ('b', 2), (' ', 3)].into_iter().collect();
    assert_eq!(split_phonemes("ab ab ab", &tiny, 2), vec!["ab", "ab", "ab"]);
}

#[test]
fn a_limit_of_zero_still_makes_progress() {
    let tiny: HashMap<char, i64> = [('a', 1), ('b', 2), ('c', 3)].into_iter().collect();
    assert_eq!(split_phonemes("abc", &tiny, 0), vec!["a", "b", "c"]);
}

// split_phonemes: guarantees

#[test]
fn every_piece_fits_the_model_without_truncation() {
    for n in [1, 50, 127, 128, 129, 300, 1000] {
        let text = words(n);
        for piece in split_phonemes(&text, vocab(), MAX_PHONEMES) {
            assert!(known(&piece) <= MAX_PHONEMES, "piece too long for n={n}");
            let ids = text_to_ids(&piece, vocab());
            assert_eq!(
                ids.len(),
                known(&piece) + 2,
                "text_to_ids truncated a piece for n={n}"
            );
            assert!(ids.len() <= 512);
        }
    }
}

#[test]
fn nothing_is_lost_when_text_is_split() {
    let text = format!("{}abc, {}abc. {}", words(90), words(130), words(160));
    let pieces = split_phonemes(&text, vocab(), MAX_PHONEMES);
    assert!(pieces.len() > 1);
    assert_eq!(spoken(&pieces.concat()), spoken(&text));
}

#[test]
fn pieces_are_trimmed_and_never_empty() {
    for piece in split_phonemes(&words(500), vocab(), MAX_PHONEMES) {
        assert!(!piece.is_empty());
        assert_eq!(piece, piece.trim());
    }
}

#[test]
fn a_mixed_sweep_keeps_every_guarantee() {
    // Deterministic pseudo-random text: letters, spaces, marks, unknown symbols.
    let alphabet: Vec<char> = "abcdefg hijk lmn, op. qrstu ! vwxyz \u{0279}\u{02C8}\u{2753}#"
        .chars()
        .collect();
    let mut state: u64 = 0x2545_F491_4F6C_DD1D;
    for len in [10usize, 400, 509, 510, 511, 700, 1500, 4000] {
        let mut text = String::new();
        for _ in 0..len {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            text.push(alphabet[((state >> 33) as usize) % alphabet.len()]);
        }
        let pieces = split_phonemes(&text, vocab(), MAX_PHONEMES);
        for p in &pieces {
            assert!(!p.is_empty(), "empty piece, len {len}");
            assert!(known(p) <= MAX_PHONEMES, "piece too long, len {len}");
            assert_eq!(p.as_str(), p.trim(), "untrimmed piece, len {len}");
        }
        assert_eq!(
            spoken(&pieces.concat()),
            spoken(&text),
            "text changed, len {len}"
        );
    }
}

#[test]
fn a_space_exactly_at_the_limit_is_where_the_cut_falls() {
    // 510 characters of whole words, then a space: the cut is at that space,
    // not one word earlier.
    let mut text = String::new();
    while text.len() + 4 <= MAX_PHONEMES {
        text.push_str("abc ");
    }
    // Pad with single letters so the piece is exactly full, ending on a word.
    let body = text.trim_end().to_string();
    let filler = "a".repeat(MAX_PHONEMES - body.len());
    let full = format!("{body}{filler}");
    assert_eq!(full.len(), MAX_PHONEMES);
    let input = format!("{full} next words follow here");

    let pieces = split_phonemes(&input, vocab(), MAX_PHONEMES);
    assert_eq!(pieces[0], full);
    assert_eq!(pieces[1], "next words follow here");
}

#[test]
fn unknown_characters_inside_long_text_do_not_use_up_the_limit() {
    // 600 known characters, each followed by an unknown one: 1200 characters
    // in all, but the model only counts the known ones.
    let text = "a\u{2753}".repeat(600);
    let pieces = split_phonemes(&text, vocab(), MAX_PHONEMES);
    let counts: Vec<usize> = pieces.iter().map(|p| known(p)).collect();
    assert_eq!(counts, vec![510, 90]);
}
