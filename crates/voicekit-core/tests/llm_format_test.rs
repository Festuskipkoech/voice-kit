//! Pure-function tests for prompt formatting and history fitting.
//! No model file needed.

use anyhow::Result;
use voicekit_core::chat::{Role, Turn};
use voicekit_core::engines::llm::llamacpp::{fit_history, format_gemma, normalize_turns};

#[test]
fn gemma_single_turn_with_system() {
    let out = format_gemma("Be brief.", &[Turn::user("Hi")]);
    assert_eq!(
        out,
        "<start_of_turn>user\nBe brief.\n\nHi<end_of_turn>\n<start_of_turn>model\n"
    );
}

#[test]
fn gemma_without_system() {
    let out = format_gemma("   ", &[Turn::user("Hi")]);
    assert_eq!(
        out,
        "<start_of_turn>user\nHi<end_of_turn>\n<start_of_turn>model\n"
    );
}

#[test]
fn gemma_system_only_in_first_user_turn() {
    let turns = [
        Turn::user("Hi"),
        Turn::assistant("Hello!"),
        Turn::user("Bye"),
    ];
    let out = format_gemma("Sys", &turns);
    assert_eq!(out.matches("Sys").count(), 1);
    assert!(out.contains("<start_of_turn>model\nHello!<end_of_turn>\n"));
    assert!(out.ends_with("<start_of_turn>user\nBye<end_of_turn>\n<start_of_turn>model\n"));
}

#[test]
fn gemma_never_emits_a_system_role_or_bos() {
    let out = format_gemma("Sys", &[Turn::user("Hi")]);
    assert!(!out.contains("<start_of_turn>system"));
    assert!(!out.contains("<bos>"));
    assert!(!out.contains("assistant"));
}

#[test]
fn gemma_content_is_trimmed() {
    let out = format_gemma("", &[Turn::user("  padded \n")]);
    assert!(out.contains("<start_of_turn>user\npadded<end_of_turn>"));
}

#[test]
fn normalize_drops_empty_and_leading_assistant() {
    let turns = [
        Turn::assistant("orphan"),
        Turn::user("  "),
        Turn::user("Hi"),
    ];
    let n = normalize_turns(&turns);
    assert_eq!(n.len(), 1);
    assert_eq!(n[0].role, Role::User);
    assert_eq!(n[0].content, "Hi");
}

#[test]
fn normalize_merges_consecutive_same_role() {
    let turns = [Turn::user("a"), Turn::user("b"), Turn::assistant("c")];
    let n = normalize_turns(&turns);
    assert_eq!(n.len(), 2);
    assert_eq!(n[0].content, "a\nb");
}

fn pairs(n: usize) -> Vec<Turn> {
    let mut v = Vec::new();
    for i in 0..n {
        v.push(Turn::user(format!("q{i}")));
        v.push(Turn::assistant(format!("a{i}")));
    }
    v.push(Turn::user("latest"));
    v
}

// Each turn costs 10 tokens in these tests.
fn cost(w: &[Turn]) -> Result<usize> {
    Ok(w.len() * 10)
}

#[test]
fn fit_keeps_everything_when_it_fits() {
    let h = pairs(2);
    let (w, dropped) = fit_history(&h, 1000, cost).unwrap();
    assert_eq!(dropped, 0);
    assert_eq!(w.len(), h.len());
}

#[test]
fn fit_drops_oldest_whole_pairs() {
    let h = pairs(5); // 11 turns = 110 tokens
    let (w, dropped) = fit_history(&h, 50, cost).unwrap();
    assert_eq!(dropped % 2, 0, "pairs are dropped whole");
    assert_eq!(w[0].role, Role::User);
    assert_eq!(w.last().unwrap().content, "latest");
    assert!(w.len() * 10 <= 50);
    assert_eq!(dropped + w.len(), h.len());
}

#[test]
fn fit_always_keeps_latest_user_turn() {
    let h = pairs(3);
    let (w, _) = fit_history(&h, 10, cost).unwrap();
    assert_eq!(w.len(), 1);
    assert_eq!(w[0].content, "latest");
}

#[test]
fn fit_errors_when_latest_alone_is_too_big() {
    let h = pairs(3);
    let err = fit_history(&h, 5, cost).unwrap_err().to_string();
    assert!(err.contains("does not fit"), "{err}");
}

#[test]
fn fit_propagates_counter_errors() {
    let h = pairs(1);
    let r = fit_history(&h, 100, |_| anyhow::bail!("tokenizer broke"));
    assert!(r.is_err());
}
