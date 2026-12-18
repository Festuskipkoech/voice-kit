//! Tokenizer decoding against the conventions of the real Moonshine
//! tokenizer.json (SentencePiece-style BPE): U+2581 marks a word-initial space,
//! <0xNN> are byte-fallback tokens, <s> </s> <unk> are special.

use voicekit_core::engines::stt::moonshine::Tokenizer;

const SP: &str = "\u{2581}";

fn make_tokenizer(pairs: &[(&str, i64)], added: serde_json::Value) -> Tokenizer {
    let vocab: serde_json::Map<String, serde_json::Value> = pairs
        .iter()
        .map(|(tok, id)| (tok.to_string(), serde_json::json!(id)))
        .collect();

    let json = serde_json::json!({
        "added_tokens": added,
        "model": { "type": "BPE", "vocab": vocab }
    });

    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir.path().join("tokenizer.json");
    std::fs::write(&path, json.to_string()).unwrap();
    Tokenizer::from_file(&path).expect("tokenizer from_file")
}

fn plain(pairs: &[(&str, i64)]) -> Tokenizer {
    make_tokenizer(pairs, serde_json::json!([]))
}

#[test]
fn decode_known_tokens() {
    let tok = plain(&[(&format!("{SP}hello"), 10), (&format!("{SP}world"), 11)]);
    assert_eq!(tok.decode(&[10, 11]), "hello world");
}

#[test]
fn decode_joins_word_pieces_without_a_space() {
    let tok = plain(&[(&format!("{SP}Nai"), 1), ("robi", 2)]);
    assert_eq!(tok.decode(&[1, 2]), "Nairobi");
}

#[test]
fn decode_skips_unknown_ids() {
    let tok = plain(&[(&format!("{SP}hi"), 5)]);
    assert_eq!(tok.decode(&[999, 5, 999]), "hi");
}

#[test]
fn decode_empty_gives_empty_string() {
    let tok = plain(&[(&format!("{SP}word"), 1)]);
    assert_eq!(tok.decode(&[]), "");
}

#[test]
fn decode_trims_whitespace() {
    let tok = plain(&[(&format!("{SP}word"), 1)]);
    assert_eq!(tok.decode(&[1]), "word");
}

#[test]
fn byte_fallback_newline() {
    let tok = plain(&[("<0x0A>", 3), (&format!("{SP}line"), 4)]);
    assert_eq!(tok.decode(&[4, 3, 4]), "line\n line");
}

#[test]
fn byte_fallback_sequence_forms_one_character() {
    // U+00E9 is the two bytes C3 A9.
    let tok = plain(&[(&format!("{SP}caf"), 1), ("<0xC3>", 2), ("<0xA9>", 3)]);
    assert_eq!(tok.decode(&[1, 2, 3]), "caf\u{e9}");
}

#[test]
fn byte_fallback_four_byte_character() {
    // U+1F600 is F0 9F 98 80.
    let tok = plain(&[("<0xF0>", 1), ("<0x9F>", 2), ("<0x98>", 3), ("<0x80>", 4)]);
    assert_eq!(tok.decode(&[1, 2, 3, 4]), "\u{1F600}");
}

#[test]
fn broken_byte_sequence_does_not_panic() {
    let tok = plain(&[("<0xC3>", 1), (&format!("{SP}ok"), 2)]);
    let out = tok.decode(&[1, 2]);
    assert!(out.contains("ok"), "{out:?}");
}

#[test]
fn special_tokens_are_never_spoken() {
    let added = serde_json::json!([
        { "id": 0, "content": "<unk>", "special": true },
        { "id": 1, "content": "<s>",   "special": true },
        { "id": 2, "content": "</s>",  "special": true },
        { "id": 32000, "content": "<<ST_0>>", "special": true }
    ]);
    let tok = make_tokenizer(
        &[
            ("<unk>", 0),
            ("<s>", 1),
            ("</s>", 2),
            (&format!("{SP}hi"), 5),
        ],
        added,
    );
    assert_eq!(tok.decode(&[1, 5, 0, 32000, 2]), "hi");
}

#[test]
fn non_special_added_tokens_are_decoded() {
    let added = serde_json::json!([{ "id": 40, "content": "extra", "special": false }]);
    let tok = make_tokenizer(&[(&format!("{SP}a"), 1)], added);
    assert_eq!(tok.decode(&[1, 40]), "aextra");
}

#[test]
fn missing_added_tokens_section_is_fine() {
    let json = serde_json::json!({ "model": { "type": "BPE", "vocab": { "a": 1 } } });
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("tokenizer.json");
    std::fs::write(&path, json.to_string()).unwrap();
    assert!(Tokenizer::from_file(&path).is_ok());
}

#[test]
fn non_integer_id_is_a_load_error() {
    let json = serde_json::json!({ "model": { "type": "BPE", "vocab": { "a": "x" } } });
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("tokenizer.json");
    std::fs::write(&path, json.to_string()).unwrap();
    assert!(Tokenizer::from_file(&path).is_err());
}
