use voicekit_core::sentence::SentenceBuffer;

fn feed(buf: &mut SentenceBuffer, text: &str) -> Vec<String> {
    let mut out = Vec::new();
    for ch in text.chars() {
        out.extend(buf.push(&ch.to_string()));
    }
    out
}

fn run_all(text: &str) -> Vec<String> {
    let mut buf = SentenceBuffer::new();
    let mut out = feed(&mut buf, text);
    out.extend(buf.flush());
    out
}

// original behaviour

#[test]
fn boundary_on_period() {
    let mut buf = SentenceBuffer::new();
    let out = buf.push("Hello there. How");
    assert_eq!(out, vec!["Hello there."]);
}

#[test]
fn boundary_on_question_mark() {
    let mut buf = SentenceBuffer::new();
    let out = buf.push("Is it ready? Yes");
    assert_eq!(out, vec!["Is it ready?"]);
}

#[test]
fn boundary_on_exclamation() {
    let mut buf = SentenceBuffer::new();
    let out = buf.push("Stop right there! Now");
    assert_eq!(out, vec!["Stop right there!"]);
}

#[test]
fn no_boundary_on_dr_period() {
    let mut buf = SentenceBuffer::new();
    let out = buf.push("Dr. Smith is here");
    assert!(out.is_empty(), "got {out:?}");
}

#[test]
fn hard_cap_at_200_chars() {
    let mut buf = SentenceBuffer::new();
    let out = buf.push(&"a".repeat(200));
    assert_eq!(out.len(), 1);
    assert_eq!(out[0].len(), 200);
}

#[test]
fn flush_returns_remainder() {
    let mut buf = SentenceBuffer::new();
    assert!(buf.push("Almost done").is_empty());
    assert_eq!(buf.flush().as_deref(), Some("Almost done"));
    assert_eq!(buf.flush(), None);
}

#[test]
fn multiple_sentences_in_one_push() {
    let mut buf = SentenceBuffer::new();
    let out = buf.push("One. Two. Three. Four");
    assert_eq!(out, vec!["One.", "Two.", "Three."]);
}

// new behaviour

#[test]
fn newline_ends_a_chunk() {
    let mut buf = SentenceBuffer::new();
    let out = buf.push("A heading without punctuation\nNext line");
    assert_eq!(out, vec!["A heading without punctuation"]);
    assert_eq!(buf.flush().as_deref(), Some("Next line"));
}

#[test]
fn list_items_stay_with_their_number() {
    let out = run_all("Here are fruits:\n1. Apples\n2. Pears\n3. Plums\n");
    assert_eq!(
        out,
        vec!["Here are fruits:", "1. Apples", "2. Pears", "3. Plums"]
    );
}

#[test]
fn bulleted_list_items_are_kept_whole() {
    let out = run_all("Pick one:\n- red wine. dry\n- white wine\n");
    assert_eq!(out, vec!["Pick one:", "- red wine. dry", "- white wine"]);
}

#[test]
fn lone_list_number_is_not_emitted() {
    let mut buf = SentenceBuffer::new();
    assert!(buf.push("Items:\n").len() == 1);
    assert!(buf.push("1.").is_empty());
    assert!(buf.push(" ").is_empty());
}

#[test]
fn cap_never_cuts_inside_a_word() {
    let text = "internationalization ".repeat(15);
    let out = run_all(&text);
    assert!(out.len() > 1);
    for chunk in &out {
        for word in chunk.split_whitespace() {
            assert_eq!(word, "internationalization", "split word in {chunk:?}");
        }
    }
}

#[test]
fn cap_prefers_a_clause_break() {
    let clause = "x".repeat(110);
    let text = format!("{clause}, then {}", "y ".repeat(60));
    let out = run_all(&text);
    assert!(out[0].ends_with(','), "first chunk was {:?}", out[0]);
    assert!(out[0].len() < 200);
}

#[test]
fn multibyte_text_is_safe() {
    let text = "Caf\u{e9} cr\u{e8}me br\u{fb}l\u{e9}e is lovely. ".repeat(12);
    let out = run_all(&text);
    assert!(!out.is_empty());
    for c in &out {
        assert!(c.len() <= 200, "chunk too long: {}", c.len());
    }
}

#[test]
fn blank_lines_produce_nothing() {
    let out = run_all("One.\n\n\nTwo.\n");
    assert_eq!(out, vec!["One.", "Two."]);
}

#[test]
fn decimals_do_not_split() {
    let out = run_all("Pi is about 3.14 and e is 2.72. Done.");
    assert_eq!(out, vec!["Pi is about 3.14 and e is 2.72.", "Done."]);
}

#[test]
fn streaming_char_by_char_matches_nothing_lost() {
    let text = "Hello there. I have 3.5 apples! Is Dr. Smith in?\nYes.\n1. First\n2. Second\nA long tail of words without any ending punctuation at all";
    let out = run_all(text);
    let joined: String = out.join(" ");
    let squash = |s: &str| s.split_whitespace().collect::<Vec<_>>().join(" ");
    assert_eq!(squash(&joined), squash(text));
}

// first clause of a reply

fn run_with_first_clause(min_chars: usize, text: &str) -> (Vec<String>, Option<String>) {
    let mut buf = SentenceBuffer::with_first_clause(min_chars);
    let chunks = feed(&mut buf, text);
    (chunks, buf.flush())
}

#[test]
fn clause_splitting_is_off_by_default() {
    let mut buf = SentenceBuffer::new();
    let chunks = feed(
        &mut buf,
        "This is a fairly long first clause, and then more text follows here",
    );
    assert!(chunks.is_empty(), "{chunks:?}");
}

#[test]
fn a_minimum_of_zero_is_the_same_as_off() {
    let (chunks, _) = run_with_first_clause(
        0,
        "This is a fairly long first clause, and then more text follows here",
    );
    assert!(chunks.is_empty(), "{chunks:?}");
}

#[test]
fn first_clause_is_released_at_the_comma() {
    let (chunks, rest) = run_with_first_clause(
        30,
        "AI is basically computers learning to do things, like solving problems and more.",
    );
    assert_eq!(
        chunks,
        vec!["AI is basically computers learning to do things,".to_string()]
    );
    assert_eq!(rest.as_deref(), Some("like solving problems and more."));
}

#[test]
fn the_clause_is_not_released_until_the_space_after_the_mark_arrives() {
    let mut buf = SentenceBuffer::with_first_clause(30);
    let early = feed(&mut buf, "AI is basically computers learning to do things,");
    assert!(
        early.is_empty(),
        "released before the clause was known to be finished: {early:?}"
    );
    let later = buf.push(" ");
    assert_eq!(
        later,
        vec!["AI is basically computers learning to do things,".to_string()]
    );
}

#[test]
fn a_short_first_clause_is_not_released() {
    let (chunks, rest) = run_with_first_clause(30, "Okay, here is a longer sentence that goes on");
    assert!(chunks.is_empty(), "{chunks:?}");
    assert_eq!(
        rest.as_deref(),
        Some("Okay, here is a longer sentence that goes on")
    );
}

#[test]
fn the_first_mark_that_is_far_enough_in_is_used() {
    // "Okay," is too short, the colon comes after 30 characters.
    let (chunks, rest) = run_with_first_clause(
        30,
        "Okay, here is a one-sentence description of a rainy afternoon: the rain falls softly",
    );
    assert_eq!(
        chunks,
        vec!["Okay, here is a one-sentence description of a rainy afternoon:".to_string()]
    );
    assert_eq!(rest.as_deref(), Some("the rain falls softly"));
}

#[test]
fn a_comma_inside_a_number_is_not_a_break() {
    let (chunks, rest) = run_with_first_clause(
        20,
        "The total amount you will pay today is 1,000 shillings in cash",
    );
    assert!(chunks.is_empty(), "{chunks:?}");
    assert!(rest.is_some());
}

#[test]
fn a_time_of_day_is_not_a_break() {
    let (chunks, _) = run_with_first_clause(
        20,
        "The meeting will start at exactly 10:30 tomorrow morning",
    );
    assert!(chunks.is_empty(), "{chunks:?}");
}

#[test]
fn only_the_first_chunk_is_split_early() {
    let (chunks, rest) = run_with_first_clause(
        20,
        "The first clause is long enough to cut, the second clause is also long enough, and then a third one follows.",
    );
    assert_eq!(
        chunks,
        vec!["The first clause is long enough to cut,".to_string()]
    );
    assert_eq!(
        rest.as_deref(),
        Some("the second clause is also long enough, and then a third one follows.")
    );
}

#[test]
fn a_finished_sentence_counts_as_the_first_chunk() {
    // The first chunk is "Hi there!", so the long clause in the second
    // sentence is not split off.
    let (chunks, rest) = run_with_first_clause(
        20,
        "Hi there! This second sentence has a long clause, and it carries on for a while.",
    );
    assert_eq!(chunks, vec!["Hi there!".to_string()]);
    assert_eq!(
        rest.as_deref(),
        Some("This second sentence has a long clause, and it carries on for a while.")
    );
}

#[test]
fn list_items_are_not_split_early() {
    let (chunks, rest) = run_with_first_clause(
        20,
        "1. This list item has a long clause, and then it carries on for a while",
    );
    assert!(chunks.is_empty(), "{chunks:?}");
    assert!(rest.is_some());
}

#[test]
fn a_dash_is_a_clause_mark() {
    let (chunks, rest) = run_with_first_clause(
        20,
        "This is a long enough first clause \u{2014} and then the rest follows",
    );
    assert_eq!(
        chunks,
        vec!["This is a long enough first clause \u{2014}".to_string()]
    );
    assert_eq!(rest.as_deref(), Some("and then the rest follows"));
}

#[test]
fn a_comma_after_a_semicolon_style_mark_also_works() {
    let (chunks, _) = run_with_first_clause(
        20,
        "This clause is long enough to be cut; and this one is not yet done",
    );
    assert_eq!(
        chunks,
        vec!["This clause is long enough to be cut;".to_string()]
    );
}

#[test]
fn counting_is_in_characters_not_bytes() {
    // 24 characters before the comma, but more than 24 bytes.
    let text = "caf\u{00E9} au lait \u{00E9}t\u{00E9} \u{00FC}ber, and more words follow here";
    let (chunks, _) = run_with_first_clause(25, text);
    assert!(chunks.is_empty(), "{chunks:?}");
    let (chunks, _) = run_with_first_clause(20, text);
    assert_eq!(chunks.len(), 1, "{chunks:?}");
    assert!(chunks[0].ends_with("ber,"), "{chunks:?}");
}

#[test]
fn the_buffer_can_be_reused_for_the_next_reply() {
    let mut buf = SentenceBuffer::with_first_clause(20);
    let first = feed(
        &mut buf,
        "The first clause is long enough to cut, and more.",
    );
    assert_eq!(first.len(), 1);
    assert_eq!(buf.flush().as_deref(), Some("and more."));

    let second = feed(
        &mut buf,
        "Another reply with a long first clause, and more.",
    );
    assert_eq!(
        second,
        vec!["Another reply with a long first clause,".to_string()]
    );
}

#[test]
fn nothing_is_lost_with_early_clauses_streaming_char_by_char() {
    let text = "Hello there, this is the first long clause, and here is another one. I have 3.5 apples! Is Dr. Smith in?\nYes.\n1. First\n2. Second\nA long tail of words without any ending punctuation at all";
    for min in [0, 5, 20, 40] {
        let (mut out, rest) = run_with_first_clause(min, text);
        out.extend(rest);
        let joined = out.join(" ");
        let squash = |s: &str| s.split_whitespace().collect::<Vec<_>>().join(" ");
        assert_eq!(squash(&joined), squash(text), "text changed with min {min}");
    }
}
