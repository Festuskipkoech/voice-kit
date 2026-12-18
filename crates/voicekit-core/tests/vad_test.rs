// vad unit tests
//
// These drive the real `Segmenter` (the state machine inside `Vad`) with
// scripted speech probabilities. No model files, no feature gate - CI-safe.

use voicekit_core::vad::{
    CHUNK_SAMPLES, CONTEXT_SAMPLES, MAX_UTTERANCE_CHUNKS, MIN_SPEECH_CHUNKS, PRE_ROLL_CHUNKS,
    Segmenter, TAIL_PAD_CHUNKS, assemble_input, silence_chunks_for,
};

// helpers

/// A chunk whose samples all equal `id`, so a test can tell which chunks ended
/// up in an utterance.
fn chunk(id: usize) -> Vec<f32> {
    vec![id as f32; CHUNK_SAMPLES]
}

fn repeat(p: f32, n: usize) -> Vec<f32> {
    vec![p; n]
}

fn concat(parts: &[Vec<f32>]) -> Vec<f32> {
    parts.iter().flatten().copied().collect()
}

/// Feed one scripted probability per chunk. Chunk i carries id i. Returns each
/// dispatched utterance as the list of chunk ids it contains, plus the index of
/// the chunk that triggered it.
fn run(seg: &mut Segmenter, probs: &[f32]) -> Vec<(usize, Vec<usize>)> {
    let mut out = Vec::new();
    for (i, &p) in probs.iter().enumerate() {
        if let Some(utt) = seg.push(&chunk(i), p) {
            out.push((i, ids(&utt)));
        }
    }
    out
}

fn ids(utt: &[f32]) -> Vec<usize> {
    assert_eq!(
        utt.len() % CHUNK_SAMPLES,
        0,
        "utterance is not whole chunks"
    );
    utt.chunks(CHUNK_SAMPLES).map(|c| c[0] as usize).collect()
}

// silence and dispatch timing

#[test]
fn silence_never_dispatches() {
    let mut seg = Segmenter::new(0.5, 800);
    assert!(run(&mut seg, &repeat(0.0, 50)).is_empty());
    assert!(seg.flush().is_none());
}

#[test]
fn silence_length_converts_to_whole_chunks() {
    assert_eq!(silence_chunks_for(800), 25);
    assert_eq!(silence_chunks_for(600), 19); // 18.75 rounds up
    assert_eq!(silence_chunks_for(32), 1);
    assert_eq!(silence_chunks_for(0), 1, "never zero");
}

#[test]
fn speech_then_silence_dispatches_once_on_the_last_silent_chunk() {
    let mut seg = Segmenter::new(0.5, 800);
    let probs = concat(&[repeat(0.9, 10), repeat(0.0, 25)]);
    let out = run(&mut seg, &probs);
    assert_eq!(out.len(), 1);
    assert_eq!(
        out[0].0, 34,
        "dispatch exactly when the 25th silent chunk arrives"
    );
}

#[test]
fn threshold_is_inclusive() {
    let mut seg = Segmenter::new(0.5, 800);
    let probs = concat(&[repeat(0.5, 10), repeat(0.0, 25)]);
    assert_eq!(run(&mut seg, &probs).len(), 1);
}

// utterance contents

#[test]
fn trailing_silence_is_cut_down_to_the_tail_pad() {
    let mut seg = Segmenter::new(0.5, 800);
    let probs = concat(&[repeat(0.9, 10), repeat(0.0, 25)]);
    let out = run(&mut seg, &probs);
    // 10 speech chunks (ids 0-9) plus TAIL_PAD_CHUNKS of the silence after them.
    let expected: Vec<usize> = (0..10 + TAIL_PAD_CHUNKS).collect();
    assert_eq!(out[0].1, expected);
}

#[test]
fn tail_pad_never_exceeds_the_silence_that_was_seen() {
    // 32 ms of silence ends an utterance after one quiet chunk.
    let mut seg = Segmenter::new(0.5, 32);
    let probs = concat(&[repeat(0.9, 10), repeat(0.0, 1)]);
    let out = run(&mut seg, &probs);
    assert_eq!(out[0].1, (0..11).collect::<Vec<_>>());
}

#[test]
fn pre_roll_captures_onset_samples() {
    // More quiet chunks than the ring holds: only the last PRE_ROLL_CHUNKS of
    // them stay, ahead of the chunk that triggered.
    let quiet = PRE_ROLL_CHUNKS + 5;
    let mut seg = Segmenter::new(0.5, 800);
    let probs = concat(&[repeat(0.0, quiet), repeat(0.9, 5), repeat(0.0, 25)]);
    let out = run(&mut seg, &probs);

    let first = quiet - PRE_ROLL_CHUNKS;
    let expected: Vec<usize> = (first..quiet + 5 + TAIL_PAD_CHUNKS).collect();
    assert_eq!(
        out[0].1, expected,
        "pre-roll onset missing from the utterance"
    );
}

#[test]
fn pre_roll_is_shorter_when_less_quiet_audio_came_before() {
    let mut seg = Segmenter::new(0.5, 800);
    let probs = concat(&[repeat(0.0, 2), repeat(0.9, 5), repeat(0.0, 25)]);
    let out = run(&mut seg, &probs);
    let expected: Vec<usize> = (0..7 + TAIL_PAD_CHUNKS).collect();
    assert_eq!(out[0].1, expected);
}

#[test]
fn a_word_that_starts_below_the_threshold_is_not_cut_off() {
    // The model is slow to notice a soft start: six chunks of the first word
    // score under the threshold before speech is detected. All six must still
    // be in the utterance. With the old 3-chunk ring the first three were lost.
    let soft_onset = 6;
    let mut seg = Segmenter::new(0.5, 800);
    let probs = concat(&[
        repeat(0.0, 20),
        repeat(0.3, soft_onset),
        repeat(0.9, 8),
        repeat(0.0, 25),
    ]);
    let out = run(&mut seg, &probs);

    let first_onset_id = 20;
    let got = &out[0].1;
    for id in first_onset_id..first_onset_id + soft_onset {
        assert!(
            got.contains(&id),
            "chunk {id} of the soft onset was lost: {got:?}"
        );
    }
}

#[test]
fn pre_roll_is_at_least_a_quarter_of_a_second() {
    let ring_samples = std::hint::black_box(PRE_ROLL_CHUNKS) * CHUNK_SAMPLES;
    assert!(
        ring_samples >= 16_000 / 4,
        "pre-roll is only {ring_samples} samples"
    );
}

#[test]
fn quiet_gap_inside_speech_is_kept() {
    let mut seg = Segmenter::new(0.5, 800);
    let probs = concat(&[
        repeat(0.9, 10),
        repeat(0.0, 10),
        repeat(0.9, 10),
        repeat(0.0, 25),
    ]);
    let out = run(&mut seg, &probs);
    assert_eq!(
        out.len(),
        1,
        "a pause shorter than silence_ms must not split the utterance"
    );
    assert_eq!(out[0].1, (0..30 + TAIL_PAD_CHUNKS).collect::<Vec<_>>());
}

#[test]
fn two_utterances_dispatch_twice() {
    let mut seg = Segmenter::new(0.5, 800);
    let probs = concat(&[
        repeat(0.9, 5),
        repeat(0.0, 25),
        repeat(0.9, 5),
        repeat(0.0, 25),
    ]);
    let out = run(&mut seg, &probs);
    assert_eq!(out.len(), 2);
    // The second utterance starts at its own first speech chunk (id 30); nothing
    // from the first one leaks into it.
    assert_eq!(out[1].1.first(), Some(&30));
}

// short bursts

#[test]
fn single_loud_chunk_is_dropped() {
    let mut seg = Segmenter::new(0.5, 800);
    let probs = concat(&[repeat(0.0, 5), repeat(0.9, 1), repeat(0.0, 30)]);
    assert!(run(&mut seg, &probs).is_empty());
}

#[test]
fn burst_one_chunk_short_of_the_minimum_is_dropped() {
    let mut seg = Segmenter::new(0.5, 800);
    let probs = concat(&[repeat(0.9, MIN_SPEECH_CHUNKS - 1), repeat(0.0, 30)]);
    assert!(run(&mut seg, &probs).is_empty());
}

#[test]
fn burst_at_the_minimum_is_dispatched() {
    let mut seg = Segmenter::new(0.5, 800);
    let probs = concat(&[repeat(0.9, MIN_SPEECH_CHUNKS), repeat(0.0, 30)]);
    assert_eq!(run(&mut seg, &probs).len(), 1);
}

#[test]
fn dropped_burst_does_not_leak_into_the_next_utterance() {
    let mut seg = Segmenter::new(0.5, 800);
    // blip at ids 0-1, then a real utterance starting at id 30.
    let probs = concat(&[
        repeat(0.9, 2),
        repeat(0.0, 28),
        repeat(0.9, 8),
        repeat(0.0, 25),
    ]);
    let out = run(&mut seg, &probs);
    assert_eq!(out.len(), 1);
    let utt = &out[0].1;
    assert!(
        utt.iter().all(|&id| id >= 27),
        "blip audio leaked in: {utt:?}"
    );
    assert!(utt.contains(&30));
}

#[test]
fn speech_chunks_are_counted_not_elapsed_time() {
    // 4 speech chunks spread over a long stretch with gaps still count.
    let mut seg = Segmenter::new(0.5, 800);
    let probs = concat(&[
        repeat(0.9, 2),
        repeat(0.0, 5),
        repeat(0.9, 2),
        repeat(0.0, 25),
    ]);
    assert_eq!(run(&mut seg, &probs).len(), 1);
}

// length cap

#[test]
fn endless_speech_is_cut_at_the_cap_and_collection_continues() {
    let mut seg = Segmenter::new(0.5, 800);
    let extra = 10;
    let probs = repeat(0.9, MAX_UTTERANCE_CHUNKS + extra);
    let out = run(&mut seg, &probs);

    assert_eq!(out.len(), 1);
    assert_eq!(out[0].1.len(), MAX_UTTERANCE_CHUNKS);

    let rest = seg
        .flush()
        .expect("the remaining speech must still be collected");
    assert_eq!(
        ids(&rest),
        (MAX_UTTERANCE_CHUNKS..MAX_UTTERANCE_CHUNKS + extra).collect::<Vec<_>>()
    );
}

// flush

#[test]
fn flush_on_empty_returns_none() {
    let mut seg = Segmenter::new(0.5, 800);
    assert!(seg.flush().is_none());
}

#[test]
fn flush_returns_trailing_speech() {
    let mut seg = Segmenter::new(0.5, 800);
    assert!(run(&mut seg, &repeat(0.9, 5)).is_empty());
    let utt = seg.flush().expect("flush must return buffered speech");
    assert_eq!(utt.len(), 5 * CHUNK_SAMPLES);
}

#[test]
fn flush_drops_a_burst_that_is_too_short() {
    let mut seg = Segmenter::new(0.5, 800);
    run(&mut seg, &repeat(0.9, MIN_SPEECH_CHUNKS - 1));
    assert!(seg.flush().is_none());
}

#[test]
fn flush_cuts_trailing_silence_to_the_tail_pad() {
    let mut seg = Segmenter::new(0.5, 800);
    run(&mut seg, &concat(&[repeat(0.9, 6), repeat(0.0, 10)]));
    let utt = seg.flush().expect("speech was buffered");
    assert_eq!(ids(&utt), (0..6 + TAIL_PAD_CHUNKS).collect::<Vec<_>>());
}

#[test]
fn segmenter_is_reusable_after_flush() {
    let mut seg = Segmenter::new(0.5, 800);
    run(&mut seg, &repeat(0.9, 6));
    assert!(seg.flush().is_some());
    let probs = concat(&[repeat(0.9, 6), repeat(0.0, 25)]);
    assert_eq!(run(&mut seg, &probs).len(), 1);
}

// model input

#[test]
fn model_input_is_context_then_chunk() {
    let context: Vec<f32> = (0..CONTEXT_SAMPLES).map(|i| i as f32).collect();
    let chunk: Vec<f32> = (0..CHUNK_SAMPLES).map(|i| 1000.0 + i as f32).collect();
    let input = assemble_input(&context, &chunk);
    assert_eq!(input.len(), CONTEXT_SAMPLES + CHUNK_SAMPLES);
    assert_eq!(input.len(), 576);
    assert_eq!(&input[..CONTEXT_SAMPLES], &context[..]);
    assert_eq!(&input[CONTEXT_SAMPLES..], &chunk[..]);
}
