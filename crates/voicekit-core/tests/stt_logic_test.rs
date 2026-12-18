//! The pure decision logic of the Moonshine engine: which variant a model is,
//! how many tokens a clip may produce, how the next token is chosen, and how
//! byte-fallback tokens are read. None of this needs a model file.

use voicekit_core::engines::stt::moonshine::{
    MAX_POSITION_EMBED, MIN_DECODE_STEPS, Signature, Variant, argmax, byte_token, classify,
    count_layers, max_decode_steps,
};

// argmax

#[test]
fn argmax_picks_the_largest() {
    assert_eq!(argmax(&[0.1, 0.9, 0.3]).unwrap(), 1);
}

#[test]
fn argmax_tie_returns_the_last_like_the_old_code() {
    assert_eq!(argmax(&[1.0, 1.0, 0.5]).unwrap(), 1);
}

#[test]
fn argmax_nan_is_an_error_not_a_panic() {
    let err = argmax(&[0.1, f32::NAN, 0.3]).unwrap_err().to_string();
    assert!(err.contains("NaN"), "{err}");
}

#[test]
fn argmax_empty_is_an_error() {
    assert!(argmax(&[]).is_err());
}

#[test]
fn argmax_handles_negative_and_infinite_values() {
    assert_eq!(argmax(&[-5.0, -1.0, -3.0]).unwrap(), 1);
    assert_eq!(argmax(&[0.0, f32::INFINITY]).unwrap(), 1);
}

// decode budget

#[test]
fn short_clips_get_the_minimum_budget() {
    assert_eq!(max_decode_steps(0), MIN_DECODE_STEPS);
    assert_eq!(max_decode_steps(4800), MIN_DECODE_STEPS); // 0.3 s
}

#[test]
fn budget_scales_with_audio_length() {
    assert_eq!(max_decode_steps(16000 * 5), 30);
}

#[test]
fn budget_is_capped_by_position_embeddings() {
    assert_eq!(max_decode_steps(16000 * 600), MAX_POSITION_EMBED);
}

// variant detection

fn sig(layers: usize, mask: bool, geo: Option<(usize, usize)>) -> Signature {
    Signature {
        encoder_has_attention_mask: mask,
        decoder_layers: layers,
        kv_geometry: geo,
    }
}

#[test]
fn detects_tiny() {
    assert_eq!(
        classify(&sig(6, false, Some((8, 36)))).unwrap(),
        Variant::Tiny
    );
    assert_eq!(classify(&sig(6, false, None)).unwrap(), Variant::Tiny);
}

#[test]
fn detects_small() {
    assert_eq!(
        classify(&sig(10, true, Some((8, 64)))).unwrap(),
        Variant::Small
    );
    assert_eq!(classify(&sig(10, true, None)).unwrap(), Variant::Small);
}

#[test]
fn rejects_base_instead_of_running_it_as_tiny() {
    let err = classify(&sig(8, false, Some((8, 52))))
        .unwrap_err()
        .to_string();
    assert!(err.contains("unsupported"), "{err}");
    assert!(err.contains("8 layers"), "{err}");
}

#[test]
fn rejects_contradictory_signatures() {
    assert!(classify(&sig(6, true, None)).is_err());
    assert!(classify(&sig(10, false, None)).is_err());
}

#[test]
fn rejects_wrong_kv_geometry() {
    assert!(classify(&sig(6, false, Some((8, 64)))).is_err());
    assert!(classify(&sig(10, true, Some((4, 64)))).is_err());
}

#[test]
fn counts_distinct_layers_from_input_names() {
    let names = [
        "input_ids",
        "encoder_hidden_states",
        "past_key_values.0.decoder.key",
        "past_key_values.0.decoder.value",
        "past_key_values.0.encoder.key",
        "past_key_values.1.decoder.key",
        "use_cache_branch",
    ];
    assert_eq!(count_layers(&names), 2);
    assert_eq!(count_layers(&["input_ids"]), 0);
}

#[test]
fn variant_constants_agree_with_published_configs() {
    // moonshine-tiny: hidden 288 / 8 heads = 36, 6 layers.
    assert_eq!(
        (Variant::Tiny.num_decoder_layers(), Variant::Tiny.dim_kv()),
        (6, 36)
    );
    // moonshine-streaming-small: 10 layers, head_dim 64, 5 ms frames = 80 samples.
    assert_eq!(
        (Variant::Small.num_decoder_layers(), Variant::Small.dim_kv()),
        (10, 64)
    );
    assert_eq!(Variant::Small.stft_frame(), 80);
}

// byte tokens

#[test]
fn byte_token_parsing() {
    assert_eq!(byte_token("<0x0A>"), Some(0x0A));
    assert_eq!(byte_token("<0xC3>"), Some(0xC3));
    assert_eq!(byte_token("<0xzz>"), None);
    assert_eq!(byte_token("<0x+f>"), None);
    assert_eq!(byte_token("<0x0A"), None);
    assert_eq!(byte_token("hello"), None);
    assert_eq!(byte_token("<0x\u{e9}>"), None);
}
