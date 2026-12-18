//! Session-flow tests with mock engines: what the engine receives, and the
//! failure paths (LLM error, TTS error, client leaving mid-response). No models needed.

use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use anyhow::Result;
use futures::{SinkExt, StreamExt};
use tokio::io::DuplexStream;
use tokio::sync::mpsc::Sender;
use tokio::task::JoinHandle;
use tokio_tungstenite::WebSocketStream;
use tokio_tungstenite::tungstenite::Message;
use tokio_tungstenite::tungstenite::protocol::Role as WsRole;

use voicekit_core::config::*;
use voicekit_core::engines::{LlmEngine, SttEngine, TtsEngine};
use voicekit_core::session::{Role, Turn, bytes_to_pcm, pcm_to_bytes, run_session};
use voicekit_core::vad::{CHUNK_SAMPLES, VadEngine};

// mocks

struct MockStt;
impl SttEngine for MockStt {
    fn transcribe(&self, _audio: &[f32]) -> Result<String> {
        Ok("hello there".to_string())
    }
}

struct MockTts {
    fail_on: Option<&'static str>,
}
impl TtsEngine for MockTts {
    fn synthesize(&self, text: &str, _voice: &str) -> Result<Vec<f32>> {
        if let Some(m) = self.fail_on
            && text.contains(m)
        {
            anyhow::bail!("synthetic TTS failure");
        }
        Ok(vec![0.25; 64])
    }
}

/// Remembers every text it was asked to speak.
struct RecordingTts {
    texts: Arc<Mutex<Vec<String>>>,
}
impl TtsEngine for RecordingTts {
    fn synthesize(&self, text: &str, _voice: &str) -> Result<Vec<f32>> {
        self.texts.lock().unwrap().push(text.to_string());
        Ok(vec![0.25; 64])
    }
}

/// Every chunk is a complete utterance.
struct EveryChunkVad;
impl VadEngine for EveryChunkVad {
    fn process_chunk(&mut self, chunk: &[f32]) -> Result<Option<Vec<f32>>> {
        Ok(Some(chunk.to_vec()))
    }
    fn flush(&mut self) -> Option<Vec<f32>> {
        None
    }
}

type Call = (String, Vec<Turn>);

/// Records what the engine was given, then replies with a fixed text.
struct RecordingLlm {
    calls: Mutex<Vec<Call>>,
    reply: &'static str,
}
impl LlmEngine for RecordingLlm {
    fn generate(&self, system: &str, history: &[Turn], tx: Sender<String>) -> Result<()> {
        self.calls
            .lock()
            .unwrap()
            .push((system.to_string(), history.to_vec()));
        let _ = tx.blocking_send(self.reply.to_string());
        Ok(())
    }
}

/// Fails the first call, then behaves like RecordingLlm.
struct FlakyLlm {
    calls: Mutex<Vec<Call>>,
}
impl LlmEngine for FlakyLlm {
    fn generate(&self, system: &str, history: &[Turn], tx: Sender<String>) -> Result<()> {
        let mut calls = self.calls.lock().unwrap();
        calls.push((system.to_string(), history.to_vec()));
        if calls.len() == 1 {
            anyhow::bail!("synthetic LLM failure");
        }
        let _ = tx.blocking_send("Recovered fine.".to_string());
        Ok(())
    }
}

/// Emits far more sentences than the channel can hold.
struct ChattyLlm;
impl LlmEngine for ChattyLlm {
    fn generate(&self, _system: &str, _history: &[Turn], tx: Sender<String>) -> Result<()> {
        for _ in 0..2000 {
            if tx.blocking_send("Another sentence. ".to_string()).is_err() {
                return Ok(());
            }
        }
        Ok(())
    }
}

struct ScriptedLlm(&'static str);
impl LlmEngine for ScriptedLlm {
    fn generate(&self, _s: &str, _h: &[Turn], tx: Sender<String>) -> Result<()> {
        for piece in self.0.split_inclusive(' ') {
            let _ = tx.blocking_send(piece.to_string());
        }
        Ok(())
    }
}

// ---- harness -------------------------------------------------------------

fn test_config() -> Arc<Config> {
    Arc::new(Config {
        server: ServerConfig {
            host: "127.0.0.1".into(),
            port: 0,
            max_connections: 4,
        },
        vad: VadConfig {
            model: "silero-vad".into(),
            threshold: 0.5,
            silence_ms: 800,
            chunk_samples: CHUNK_SAMPLES,
        },
        stt: SttConfig {
            provider: "moonshine".into(),
            model: "moonshine-small".into(),
        },
        llm: LlmConfig {
            system_prompt: "CONFIG PROMPT".into(),
            ..Default::default()
        },
        tts: TtsConfig {
            provider: "paradee".into(),
            model: "paradee-int8".into(),
            voice: "af_heart".into(),
            sample_rate: 24000,
        },
        session_policy: SessionPolicy {
            allow_system_prompt_override: true,
            allow_voice_override: true,
            allow_vad_override: true,
        },
    })
}

struct Harness {
    client: WebSocketStream<DuplexStream>,
    server: JoinHandle<Result<()>>,
}

async fn start(llm: Arc<dyn LlmEngine>, tts: MockTts, handshake: &str) -> Harness {
    start_with(llm, Arc::new(tts), handshake, test_config()).await
}

async fn start_with(
    llm: Arc<dyn LlmEngine>,
    tts: Arc<dyn TtsEngine>,
    handshake: &str,
    config: Arc<Config>,
) -> Harness {
    let (a, b) = tokio::io::duplex(1 << 20);
    let server_ws = WebSocketStream::from_raw_socket(a, WsRole::Server, None).await;
    let mut client = WebSocketStream::from_raw_socket(b, WsRole::Client, None).await;

    let server = tokio::spawn(run_session(
        server_ws,
        Arc::new(MockStt),
        llm,
        tts,
        Box::new(EveryChunkVad),
        Arc::new(PathBuf::from("unused")),
        config,
    ));

    client
        .send(Message::Text(handshake.to_string().into()))
        .await
        .unwrap();
    match client.next().await.unwrap().unwrap() {
        Message::Text(t) => assert!(t.contains("session.ready"), "got {t}"),
        other => panic!("unexpected {other:?}"),
    }
    Harness { client, server }
}

fn config_with_first_clause(min_chars: usize) -> Arc<Config> {
    let mut config = Arc::try_unwrap(test_config()).unwrap();
    config.llm.first_chunk_min_chars = min_chars;
    Arc::new(config)
}

const PLAIN: &str = r#"{"type":"session.config"}"#;

async fn send_utterance(c: &mut WebSocketStream<DuplexStream>) {
    let chunk = pcm_to_bytes(&vec![0.1f32; CHUNK_SAMPLES]);
    c.send(Message::Binary(chunk)).await.unwrap();
}

async fn next_audio(c: &mut WebSocketStream<DuplexStream>) -> Vec<f32> {
    loop {
        let msg = tokio::time::timeout(Duration::from_secs(5), c.next())
            .await
            .expect("timed out waiting for audio")
            .expect("socket closed")
            .expect("socket error");
        if let Message::Binary(b) = msg {
            return bytes_to_pcm(&b);
        }
    }
}

// ---- PCM helpers ---------------------------------------------------------

#[test]
fn pcm_round_trip() {
    let samples = vec![0.0, 0.5, -0.5, 1.0, -1.0];
    assert_eq!(bytes_to_pcm(&pcm_to_bytes(&samples)), samples);
}

#[test]
fn bytes_to_pcm_ignores_trailing_partial_sample() {
    assert_eq!(bytes_to_pcm(&[0, 0, 0, 0, 1, 2]).len(), 1);
}

// ---- engine input --------------------------------------------------------

#[tokio::test]
async fn engine_receives_system_prompt_and_growing_history() {
    let llm = Arc::new(RecordingLlm {
        calls: Mutex::new(Vec::new()),
        reply: "Sure thing.",
    });
    let mut h = start(llm.clone(), MockTts { fail_on: None }, PLAIN).await;

    send_utterance(&mut h.client).await;
    next_audio(&mut h.client).await;
    send_utterance(&mut h.client).await;
    next_audio(&mut h.client).await;

    let calls = llm.calls.lock().unwrap();
    assert_eq!(calls.len(), 2);

    assert_eq!(calls[0].0, "CONFIG PROMPT");
    assert_eq!(calls[0].1.len(), 1);
    assert_eq!(calls[0].1[0].role, Role::User);
    assert_eq!(calls[0].1[0].content, "hello there");

    // Second turn: user, assistant, user. The system prompt appears once,
    // as its own argument, never inside the turns.
    let roles: Vec<Role> = calls[1].1.iter().map(|t| t.role).collect();
    assert_eq!(roles, vec![Role::User, Role::Assistant, Role::User]);
    assert_eq!(calls[1].1[1].content, "Sure thing.");
    assert!(
        calls[1]
            .1
            .iter()
            .all(|t| !t.content.contains("CONFIG PROMPT"))
    );
}

#[tokio::test]
async fn session_system_prompt_override_reaches_the_engine() {
    let llm = Arc::new(RecordingLlm {
        calls: Mutex::new(Vec::new()),
        reply: "Okay.",
    });
    let hs = r#"{"type":"session.config","system_prompt":"CLIENT PROMPT"}"#;
    let mut h = start(llm.clone(), MockTts { fail_on: None }, hs).await;

    send_utterance(&mut h.client).await;
    next_audio(&mut h.client).await;

    let calls = llm.calls.lock().unwrap();
    assert_eq!(calls[0].0, "CLIENT PROMPT");
}

// ---- #9: failed LLM turn does not poison history -----------------------

#[tokio::test]
async fn failed_llm_turn_is_removed_from_history() {
    let llm = Arc::new(FlakyLlm {
        calls: Mutex::new(Vec::new()),
    });
    let mut h = start(llm.clone(), MockTts { fail_on: None }, PLAIN).await;

    send_utterance(&mut h.client).await; // fails inside the engine
    send_utterance(&mut h.client).await; // must succeed
    next_audio(&mut h.client).await;

    let calls = llm.calls.lock().unwrap();
    assert_eq!(calls.len(), 2);
    let second = &calls[1].1;
    assert_eq!(second.len(), 1, "stale user turn left behind: {second:?}");
    assert_eq!(second[0].role, Role::User);
}

// ---- #8: one bad sentence does not end the session ---------------------

#[tokio::test]
async fn tts_failure_skips_the_sentence_and_continues() {
    let llm = Arc::new(ScriptedLlm("First one. FAIL this one. Third one."));
    let mut h = start(
        llm,
        MockTts {
            fail_on: Some("FAIL"),
        },
        PLAIN,
    )
    .await;

    send_utterance(&mut h.client).await;
    let a = next_audio(&mut h.client).await;
    let b = next_audio(&mut h.client).await;
    assert_eq!(a.len(), 64);
    assert_eq!(b.len(), 64);

    // The session is still alive and answers a second utterance.
    send_utterance(&mut h.client).await;
    let c = next_audio(&mut h.client).await;
    assert_eq!(c.len(), 64);
    assert!(!h.server.is_finished());
}

// ---- #7: broken socket mid-response must not hang the server task ------

#[tokio::test]
async fn client_dropping_mid_response_does_not_hang_the_session() {
    let mut h = start(Arc::new(ChattyLlm), MockTts { fail_on: None }, PLAIN).await;

    send_utterance(&mut h.client).await;
    next_audio(&mut h.client).await;
    drop(h.client);

    let done = tokio::time::timeout(Duration::from_secs(5), h.server).await;
    assert!(done.is_ok(), "session task hung after the client left");
}

// ---- first clause is spoken early ----------------------------------------

const LONG_FIRST_CLAUSE: &str =
    "This is a fairly long first clause, and then the rest of the reply continues here.";

#[tokio::test]
async fn first_clause_reaches_tts_before_the_sentence_is_finished() {
    let texts = Arc::new(Mutex::new(Vec::new()));
    let tts = Arc::new(RecordingTts {
        texts: texts.clone(),
    });
    let mut h = start_with(
        Arc::new(ScriptedLlm(LONG_FIRST_CLAUSE)),
        tts,
        PLAIN,
        config_with_first_clause(20),
    )
    .await;

    send_utterance(&mut h.client).await;
    next_audio(&mut h.client).await;
    next_audio(&mut h.client).await;

    assert_eq!(
        *texts.lock().unwrap(),
        vec![
            "This is a fairly long first clause,".to_string(),
            "and then the rest of the reply continues here.".to_string(),
        ]
    );
}

#[tokio::test]
async fn with_the_setting_at_zero_the_sentence_is_spoken_in_one_piece() {
    let texts = Arc::new(Mutex::new(Vec::new()));
    let tts = Arc::new(RecordingTts {
        texts: texts.clone(),
    });
    let mut h = start_with(
        Arc::new(ScriptedLlm(LONG_FIRST_CLAUSE)),
        tts,
        PLAIN,
        config_with_first_clause(0),
    )
    .await;

    send_utterance(&mut h.client).await;
    next_audio(&mut h.client).await;
    let more = tokio::time::timeout(Duration::from_millis(300), h.client.next()).await;
    assert!(more.is_err(), "a second chunk was spoken");

    assert_eq!(*texts.lock().unwrap(), vec![LONG_FIRST_CLAUSE.to_string()]);
}

// ---- history -------------------------------------------------------------

#[tokio::test]
async fn emoji_in_a_reply_is_not_kept_in_the_history() {
    let llm = Arc::new(RecordingLlm {
        calls: Mutex::new(Vec::new()),
        reply: "Sure thing. \u{1F60A}",
    });
    let mut h = start(llm.clone(), MockTts { fail_on: None }, PLAIN).await;

    send_utterance(&mut h.client).await;
    next_audio(&mut h.client).await;
    send_utterance(&mut h.client).await;
    next_audio(&mut h.client).await;

    let calls = llm.calls.lock().unwrap();
    assert_eq!(calls.len(), 2);
    assert_eq!(calls[1].1[1].role, Role::Assistant);
    assert_eq!(calls[1].1[1].content, "Sure thing.");
}

#[tokio::test]
async fn a_reply_that_is_only_emoji_still_keeps_the_turns_alternating() {
    let llm = Arc::new(RecordingLlm {
        calls: Mutex::new(Vec::new()),
        reply: "\u{1F44D}",
    });
    let mut h = start(llm.clone(), MockTts { fail_on: None }, PLAIN).await;

    send_utterance(&mut h.client).await;
    // The reply is silent after cleaning, so there is no audio to wait for.
    tokio::time::sleep(Duration::from_millis(200)).await;
    send_utterance(&mut h.client).await;
    tokio::time::sleep(Duration::from_millis(200)).await;

    let calls = llm.calls.lock().unwrap();
    assert_eq!(calls.len(), 2);
    let roles: Vec<Role> = calls[1].1.iter().map(|t| t.role).collect();
    assert_eq!(roles, vec![Role::User, Role::Assistant, Role::User]);
}
