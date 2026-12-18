// prompt reuse and block trimming - unit tests, no model needed.
//
// The engine keeps the tokens it has already read and, on the next turn, reads
// only what comes after the part that still matches. These tests cover the two
// pure pieces of that: finding the matching start, and choosing which old turns
// to drop so that the start of the prompt stays the same from turn to turn.

use voicekit_core::chat::{Role, Turn};
use voicekit_core::engines::llm::llamacpp::{
    common_prefix_len, fit_history, fit_history_blocks, reusable_prefix,
};

// common start

#[test]
fn common_prefix_of_equal_lists_is_the_whole_list() {
    assert_eq!(common_prefix_len(&[1, 2, 3], &[1, 2, 3]), 3);
}

#[test]
fn common_prefix_stops_at_the_first_difference() {
    assert_eq!(common_prefix_len(&[1, 2, 9, 4], &[1, 2, 3, 4]), 2);
}

#[test]
fn common_prefix_is_bounded_by_the_shorter_list() {
    assert_eq!(common_prefix_len(&[1, 2], &[1, 2, 3, 4]), 2);
    assert_eq!(common_prefix_len(&[1, 2, 3, 4], &[1, 2]), 2);
}

#[test]
fn common_prefix_with_an_empty_list_is_zero() {
    assert_eq!(common_prefix_len::<i32>(&[], &[1, 2]), 0);
    assert_eq!(common_prefix_len::<i32>(&[1, 2], &[]), 0);
}

// how much of the cache can be kept

#[test]
fn empty_cache_keeps_nothing() {
    assert_eq!(reusable_prefix::<i32>(&[], &[1, 2, 3]), 0);
}

#[test]
fn a_prompt_that_extends_the_cache_keeps_all_of_the_cache() {
    let cached = [1, 2, 3, 4];
    let prompt = [1, 2, 3, 4, 5, 6, 7];
    assert_eq!(reusable_prefix(&cached, &prompt), 4);
}

#[test]
fn a_prompt_that_diverges_keeps_only_the_shared_start() {
    let cached = [1, 2, 3, 4, 5];
    let prompt = [1, 2, 3, 9, 9, 9];
    assert_eq!(reusable_prefix(&cached, &prompt), 3);
}

#[test]
fn a_different_first_token_keeps_nothing() {
    assert_eq!(reusable_prefix(&[1, 2, 3], &[9, 2, 3, 4]), 0);
}

#[test]
fn an_identical_prompt_still_leaves_one_token_to_read() {
    let tokens = [1, 2, 3, 4];
    assert_eq!(reusable_prefix(&tokens, &tokens), 3);
}

#[test]
fn a_prompt_shorter_than_the_cache_leaves_one_token_to_read() {
    let cached = [1, 2, 3, 4, 5, 6];
    let prompt = [1, 2, 3];
    assert_eq!(reusable_prefix(&cached, &prompt), 2);
}

#[test]
fn an_empty_prompt_keeps_nothing() {
    assert_eq!(reusable_prefix(&[1, 2, 3], &[]), 0);
}

#[test]
fn a_single_token_prompt_keeps_nothing() {
    assert_eq!(reusable_prefix(&[1, 2, 3], &[1]), 0);
}

// trimming old turns

/// `pairs` user/assistant pairs followed by the latest user turn.
fn history(pairs: usize) -> Vec<Turn> {
    let mut h = Vec::new();
    for i in 0..pairs {
        h.push(Turn::user(format!("question {i}")));
        h.push(Turn::assistant(format!("answer {i}")));
    }
    h.push(Turn::user("latest question"));
    h
}

/// Every turn costs 10 tokens, plus 5 for the system prompt.
fn cost(window: &[Turn]) -> anyhow::Result<usize> {
    Ok(5 + 10 * window.len())
}

#[test]
fn nothing_is_dropped_when_the_history_fits() {
    let h = history(3);
    let (w, dropped) = fit_history_blocks(&h, 1000, 4, cost).unwrap();
    assert_eq!(dropped, 0);
    assert_eq!(w.len(), h.len());
}

#[test]
fn a_block_drops_several_pairs_at_once() {
    // 20 pairs plus the latest turn is 41 turns, 415 tokens. A budget of 405
    // allows 40 turns, so one pair has to go, but a block drops four.
    let h = history(20);
    let (w, dropped) = fit_history_blocks(&h, 405, 4, cost).unwrap();
    assert_eq!(dropped, 8);
    assert_eq!(w.len(), h.len() - 8);
    assert_eq!(w[0].role, Role::User);
}

#[test]
fn a_block_of_one_drops_a_single_pair() {
    let h = history(20);
    let (_, dropped) = fit_history_blocks(&h, 405, 1, cost).unwrap();
    assert_eq!(dropped, 2);
}

#[test]
fn a_block_of_zero_counts_as_one() {
    let h = history(20);
    let (_, a) = fit_history_blocks(&h, 405, 0, cost).unwrap();
    let (_, b) = fit_history_blocks(&h, 405, 1, cost).unwrap();
    assert_eq!(a, b);
}

#[test]
fn fit_history_is_a_block_of_one() {
    let h = history(20);
    let (_, a) = fit_history(&h, 300, cost).unwrap();
    let (_, b) = fit_history_blocks(&h, 300, 1, cost).unwrap();
    assert_eq!(a, b);
}

#[test]
fn a_block_larger_than_what_remains_stops_at_the_latest_turn() {
    // Two pairs plus the latest turn, and a budget that only fits the latest turn.
    let h = history(2);
    let (w, dropped) = fit_history_blocks(&h, 20, 4, cost).unwrap();
    assert_eq!(w.len(), 1);
    assert_eq!(dropped, 4);
    assert_eq!(w[0].content, "latest question");
}

#[test]
fn the_latest_turn_alone_not_fitting_is_an_error() {
    let h = history(5);
    let err = fit_history_blocks(&h, 10, 4, cost).unwrap_err().to_string();
    assert!(err.contains("does not fit"), "{err}");
}

#[test]
fn a_failing_counter_is_passed_on() {
    let h = history(5);
    let err = fit_history_blocks(&h, 10, 4, |_| anyhow::bail!("tokenizer broke"))
        .unwrap_err()
        .to_string();
    assert!(err.contains("tokenizer broke"), "{err}");
}

// the point of blocks: the start of the prompt stays put between turns

fn starts_as_the_chat_grows(block_pairs: usize, budget: usize, max_pairs: usize) -> Vec<usize> {
    (1..=max_pairs)
        .map(|pairs| {
            let h = history(pairs);
            fit_history_blocks(&h, budget, block_pairs, cost).unwrap().1
        })
        .collect()
}

#[test]
fn with_blocks_the_start_only_moves_in_whole_blocks() {
    let starts = starts_as_the_chat_grows(4, 205, 40);
    assert!(
        starts.windows(2).all(|w| w[0] <= w[1]),
        "start went backwards: {starts:?}"
    );
    assert!(
        starts.iter().all(|s| s % 8 == 0),
        "not a whole block: {starts:?}"
    );
}

#[test]
fn with_blocks_the_start_moves_far_less_often_than_one_pair_at_a_time() {
    let moves = |starts: &[usize]| starts.windows(2).filter(|w| w[0] != w[1]).count();

    let blocks = starts_as_the_chat_grows(4, 205, 40);
    let single = starts_as_the_chat_grows(1, 205, 40);

    assert!(
        moves(&blocks) * 3 <= moves(&single),
        "blocks moved {} times, single pairs {} times",
        moves(&blocks),
        moves(&single)
    );
}

#[test]
fn every_window_chosen_fits_the_budget() {
    for pairs in 1..=40 {
        let h = history(pairs);
        let (w, _) = fit_history_blocks(&h, 205, 4, cost).unwrap();
        assert!(
            cost(w).unwrap() <= 205,
            "{pairs} pairs: window of {} turns",
            w.len()
        );
    }
}
