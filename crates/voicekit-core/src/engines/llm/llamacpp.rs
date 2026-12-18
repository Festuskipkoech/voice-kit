use std::num::NonZeroU32;
use std::path::Path;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

use anyhow::{Context, Result};
use llama_cpp_2::context::LlamaContext;
use llama_cpp_2::context::params::LlamaContextParams;
use llama_cpp_2::llama_backend::LlamaBackend;
use llama_cpp_2::llama_batch::LlamaBatch;
use llama_cpp_2::model::params::LlamaModelParams;
use llama_cpp_2::model::{LlamaChatMessage, LlamaChatTemplate, LlamaModel};
use llama_cpp_2::sampling::LlamaSampler;
use llama_cpp_2::token::LlamaToken;
use tokio::sync::mpsc::Sender;
use tracing::{debug, info, warn};

use crate::chat::{Role, Turn};
use crate::config::LlmConfig;
use crate::engines::LlmEngine;

/// Prefill is sent to llama.cpp in slices of at most this many tokens.
/// llama.cpp aborts the whole process (GGML_ASSERT) if a single decode call
/// carries more tokens than the context's `n_batch`.
const N_BATCH: u32 = 512;

/// When the prompt has to be shortened, whole blocks of this many user/assistant
/// pairs are dropped at once. The start of the prompt then stays the same for
/// the next several turns, which is what lets the cached prefix be reused.
/// Dropping one pair per turn would change the start every turn.
const TRIM_BLOCK_PAIRS: usize = 4;

#[derive(Debug, Clone, Copy)]
struct Sampling {
    temperature: f32,
    top_k: i32,
    top_p: f32,
    seed: u32,
}

/// The llama.cpp context together with the tokens whose state it currently
/// holds, at positions 0..cached.len().
struct Slot {
    ctx: LlamaContext<'static>,
    cached: Vec<LlamaToken>,
}

/// What the last `generate` call did with its prompt.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct TurnStats {
    /// Tokens in the prompt.
    pub prompt_tokens: usize,
    /// Of those, how many were already in the cache and were not read again.
    pub reused_tokens: usize,
}

pub struct LlamaCppEngine {
    // Field order is load-bearing. Rust drops fields in declaration order and
    // the context inside `slot` borrows `model` and `_backend` (its lifetime
    // is extended to 'static below), so `slot` must come first and `_backend`
    // last.
    //
    // The context is created once at startup and reused across turns, together
    // with the list of tokens it has already read. A Mutex is required because
    // LlamaContext is !Sync and generate() is called from spawn_blocking
    // threads (which are Send). There is one slot, so one conversation at a
    // time benefits from reuse; alternating conversations simply re-read.
    slot: Mutex<Slot>,
    model: LlamaModel,
    _backend: LlamaBackend,
    /// The chat template stored in the GGUF, when it exists and renders.
    template: Option<LlamaChatTemplate>,
    /// Text of the BOS token, to avoid adding a second one when a template
    /// already starts with it.
    bos_text: String,
    n_ctx: u32,
    n_batch: u32,
    sampling: Sampling,
    max_new_tokens: usize,
    max_history_tokens: Option<usize>,
    last_prompt_tokens: AtomicUsize,
    last_reused_tokens: AtomicUsize,
}

// SAFETY: LlamaBackend and LlamaModel hold raw pointers; the crate guarantees
// thread-safety for both. LlamaContext is wrapped in a Mutex so exclusive access
// is enforced at runtime.
unsafe impl Send for LlamaCppEngine {}
unsafe impl Sync for LlamaCppEngine {}

impl LlamaCppEngine {
    /// `model_path` is the absolute path to the GGUF file, resolved from the
    /// model registry before this constructor is called.
    pub fn new(model_path: &Path, cfg: &LlmConfig) -> Result<Self> {
        anyhow::ensure!(
            model_path.exists(),
            "GGUF not found: {}",
            model_path.display()
        );

        // Build and check the context settings first, so a bad config fails
        // before the model is loaded.
        let cparams = context_params(cfg)?;
        let n_ctx = cparams.n_ctx().map_or(512, |n| n.get());
        let n_batch = cparams.n_batch();

        let backend = LlamaBackend::init().context("llama backend init")?;
        let model = LlamaModel::load_from_file(&backend, model_path, &LlamaModelParams::default())
            .with_context(|| format!("loading {}", model_path.display()))?;

        // SAFETY: We extend the lifetime to 'static because _backend and model
        // are stored in the same struct and outlive the context: `ctx` is the
        // first field, so it is dropped before `model` and `_backend`.
        let ctx = model
            .new_context(&backend, cparams)
            .context("creating llama context")?;
        let ctx: LlamaContext<'static> = unsafe { std::mem::transmute(ctx) };

        let bos_text = {
            let vocab = model.vocab();
            String::from_utf8_lossy(&vocab.token_to_piece(vocab.bos(), true, None)).into_owned()
        };

        let template = select_template(&model);

        Ok(Self {
            slot: Mutex::new(Slot {
                ctx,
                cached: Vec::new(),
            }),
            model,
            _backend: backend,
            template,
            bos_text,
            n_ctx,
            n_batch,
            sampling: Sampling {
                temperature: cfg.temperature,
                top_k: cfg.top_k,
                top_p: cfg.top_p,
                seed: cfg.seed,
            },
            max_new_tokens: cfg.max_new_tokens.max(1),
            max_history_tokens: cfg.max_history_tokens,
            last_prompt_tokens: AtomicUsize::new(0),
            last_reused_tokens: AtomicUsize::new(0),
        })
    }

    /// How the most recent `generate` call used the cache.
    pub fn last_turn_stats(&self) -> TurnStats {
        TurnStats {
            prompt_tokens: self.last_prompt_tokens.load(Ordering::Relaxed),
            reused_tokens: self.last_reused_tokens.load(Ordering::Relaxed),
        }
    }

    /// Forget everything the context has read, so the next turn reads its whole
    /// prompt. Use it when a new conversation starts, and in tests.
    pub fn forget_cache(&self) -> Result<()> {
        let mut slot = self
            .slot
            .lock()
            .map_err(|_| anyhow::anyhow!("context mutex poisoned"))?;
        slot.ctx.clear_kv_cache();
        slot.cached.clear();
        Ok(())
    }

    /// Bring the cache to the longest prefix it shares with `prompt`, and
    /// return how many tokens were kept. Falls back to an empty cache if
    /// llama.cpp cannot roll back that far.
    fn rewind(&self, slot: &mut Slot, prompt: &[LlamaToken]) -> usize {
        let keep = reusable_prefix(&slot.cached, prompt);
        if keep == 0 {
            slot.ctx.clear_kv_cache();
            slot.cached.clear();
            return 0;
        }
        if keep == slot.cached.len() {
            return keep;
        }
        match slot
            .ctx
            .clear_kv_cache_seq(Some(0), Some(keep as u32), None)
        {
            Ok(true) => {
                slot.cached.truncate(keep);
                keep
            }
            other => {
                debug!(
                    ?other,
                    keep, "cache rollback refused, reading the whole prompt"
                );
                slot.ctx.clear_kv_cache();
                slot.cached.clear();
                0
            }
        }
    }

    /// Read `prompt[keep..]` into the cache in slices of at most n_batch
    /// tokens, with scores only for the last token. Returns the index of that
    /// token inside its slice. `keep` must be below the prompt length.
    fn prefill(&self, slot: &mut Slot, prompt: &[LlamaToken], keep: usize) -> Result<i32> {
        let n_batch = self.n_batch as usize;
        let mut batch = LlamaBatch::new(n_batch, 1);
        let last = prompt.len() - 1;
        let mut logits_idx = 0i32;
        for (chunk_no, chunk) in prompt[keep..].chunks(n_batch).enumerate() {
            batch.clear();
            for (j, &tok) in chunk.iter().enumerate() {
                let pos = keep + chunk_no * n_batch + j;
                batch
                    .add(tok, pos as i32, &[0], pos == last)
                    .context("batch add prefill")?;
            }
            slot.ctx.decode(&mut batch).context("prefill decode")?;
            slot.cached.extend_from_slice(chunk);
            logits_idx = (chunk.len() - 1) as i32;
        }
        Ok(logits_idx)
    }

    fn run_turn(&self, slot: &mut Slot, plan: &Plan, tx: &Sender<String>) -> Result<()> {
        let vocab = self.model.vocab();
        let prompt = &plan.tokens;

        // Keep what the cache already holds of this prompt and read only the rest.
        let keep = self.rewind(slot, prompt);
        self.last_prompt_tokens
            .store(prompt.len(), Ordering::Relaxed);
        self.last_reused_tokens.store(keep, Ordering::Relaxed);
        debug!(
            prompt_tokens = prompt.len(),
            reused_tokens = keep,
            dropped_turns = plan.dropped,
            "prompt ready"
        );

        let mut logits_idx = self.prefill(slot, prompt, keep)?;
        let mut batch = LlamaBatch::new(1, 1);

        let mut sampler = build_sampler(&self.sampling);

        let n_ctx = self.n_ctx as i32;
        // Pieces are raw bytes and a character can be split across tokens, so
        // decode statefully instead of converting each piece on its own.
        let mut utf8 = encoding_rs::UTF_8.new_decoder();
        let mut piece: Vec<u8> = Vec::with_capacity(16);

        for n_past in (prompt.len() as i32..).take(self.max_new_tokens) {
            if n_past >= n_ctx {
                break;
            }

            let mut cands = slot.ctx.token_data_array_ith(logits_idx);
            sampler.apply(&mut cands);
            let tok = cands
                .selected_token()
                .unwrap_or_else(|| sampler.sample(&slot.ctx, logits_idx));
            sampler.accept(tok);

            if vocab.is_eog(tok) {
                break;
            }

            piece.clear();
            // special=false: control tokens produce no text, so nothing like
            // "<end_of_turn>" can reach the speech synthesizer.
            vocab.token_to_piece_into(tok, &mut piece, false, None);
            let mut text = String::new();
            text.reserve(
                utf8.max_utf8_buffer_length(piece.len())
                    .unwrap_or(piece.len() * 3 + 4),
            );
            let _ = utf8.decode_to_string(&piece, &mut text, false);

            // Best-effort send - if the receiver dropped, stop generating.
            if !text.is_empty() && tx.blocking_send(text).is_err() {
                return Ok(());
            }

            batch.clear();
            batch
                .add(tok, n_past, &[0], true)
                .context("batch add decode")?;
            slot.ctx.decode(&mut batch).context("decode step")?;
            slot.cached.push(tok);
            logits_idx = 0;
        }

        // Emit anything the decoder was still holding back.
        let mut tail = String::new();
        let _ = utf8.decode_to_string(&[], &mut tail, true);
        if !tail.is_empty() {
            let _ = tx.blocking_send(tail);
        }

        Ok(())
    }

    /// Render the conversation to the text the model will read.
    fn render(&self, system: &str, turns: &[Turn]) -> Result<String> {
        if let Some(tmpl) = &self.template {
            match render_with_template(&self.model, tmpl, system, turns) {
                Ok(text) => return Ok(text),
                Err(e) => warn!(
                    "GGUF chat template failed ({e:#}), using Gemma formatting for this prompt"
                ),
            }
        }
        Ok(format_gemma(system, turns))
    }

    fn tokenize(&self, text: &str) -> Vec<LlamaToken> {
        let vocab = self.model.vocab();
        // add_special=true adds BOS. Skip it when the rendered text already
        // starts with the BOS token, otherwise the model would see two.
        let has_bos = !self.bos_text.is_empty() && text.starts_with(&self.bos_text);
        vocab.tokenize(text.as_bytes(), !has_bos, true)
    }

    /// Render and tokenize, dropping the oldest turns until the prompt fits.
    fn plan(&self, system: &str, history: &[Turn]) -> Result<Plan> {
        let n_ctx = self.n_ctx as usize;
        let max_new = self.max_new_tokens.min(n_ctx / 2);
        let hard_budget = n_ctx.saturating_sub(max_new);

        // A configured cap is tried first. If even the latest message does
        // not fit under it, fall back to the hard limit instead of failing.
        let mut budgets = Vec::with_capacity(2);
        if let Some(cap) = self.max_history_tokens
            && cap < hard_budget
        {
            budgets.push(cap);
        }
        budgets.push(hard_budget);

        let mut last_err = None;
        for budget in budgets {
            let mut text = String::new();
            let mut tokens: Vec<LlamaToken> = Vec::new();
            let fitted = fit_history_blocks(history, budget, TRIM_BLOCK_PAIRS, |window| {
                text = self.render(system, window)?;
                tokens = self.tokenize(&text);
                Ok(tokens.len())
            });
            match fitted {
                Ok((_, dropped)) => {
                    if dropped > 0 {
                        warn!(
                            dropped_turns = dropped,
                            prompt_tokens = tokens.len(),
                            budget,
                            "context window full, dropped the oldest turns from the prompt"
                        );
                    }
                    return Ok(Plan {
                        text,
                        tokens,
                        dropped,
                    });
                }
                Err(e) => last_err = Some(e),
            }
        }
        Err(last_err.expect("at least one budget was tried"))
    }
}

/// Settings for the llama.cpp context: window size, batch size and thread
/// counts, all taken from the config. Fails if a thread count is below 1.
pub fn context_params(cfg: &LlmConfig) -> Result<LlamaContextParams> {
    anyhow::ensure!(
        cfg.n_threads >= 1,
        "llm.n_threads must be at least 1, got {}",
        cfg.n_threads
    );
    anyhow::ensure!(
        cfg.n_threads_batch >= 1,
        "llm.n_threads_batch must be at least 1, got {}",
        cfg.n_threads_batch
    );

    let n_ctx = cfg.context_size.max(512);
    let n_batch = n_ctx.min(N_BATCH);
    Ok(LlamaContextParams::default()
        .with_n_ctx(Some(NonZeroU32::new(n_ctx).expect("n_ctx >= 512")))
        .with_n_batch(n_batch)
        .with_n_threads(cfg.n_threads)
        .with_n_threads_batch(cfg.n_threads_batch))
}

struct Plan {
    text: String,
    tokens: Vec<LlamaToken>,
    dropped: usize,
}

impl LlmEngine for LlamaCppEngine {
    fn generate(&self, system: &str, history: &[Turn], tx: Sender<String>) -> Result<()> {
        anyhow::ensure!(
            history.last().is_some_and(|t| t.role == Role::User),
            "history must end with a user turn"
        );

        let plan = self.plan(system, history)?;
        anyhow::ensure!(!plan.tokens.is_empty(), "tokenize returned empty");

        // Acquire the context for the duration of this turn.
        let mut slot = self
            .slot
            .lock()
            .map_err(|_| anyhow::anyhow!("context mutex poisoned"))?;

        let result = self.run_turn(&mut slot, &plan, &tx);
        if result.is_err() {
            // The state of the cache is unknown after a failure, so the next
            // turn starts from an empty one.
            slot.ctx.clear_kv_cache();
            slot.cached.clear();
        }
        result
    }

    fn prime(&self, system: &str) -> Result<()> {
        // The start of a first-turn prompt is the same every time: the turn
        // markers and the system prompt. Read it now, with a stand-in user
        // message, so the first real turn only has to read its own words.
        let plan = self.plan(system, &[Turn::user("Hello")])?;
        let mut slot = self
            .slot
            .lock()
            .map_err(|_| anyhow::anyhow!("context mutex poisoned"))?;

        let keep = self.rewind(&mut slot, &plan.tokens);
        let result = self.prefill(&mut slot, &plan.tokens, keep);
        if result.is_err() {
            slot.ctx.clear_kv_cache();
            slot.cached.clear();
        }
        result.map(|_| ())
    }

    fn render_prompt(&self, system: &str, history: &[Turn]) -> Result<String> {
        Ok(self.plan(system, history)?.text)
    }
}

fn build_sampler(s: &Sampling) -> LlamaSampler {
    if s.temperature <= 0.0 {
        return LlamaSampler::chain_simple([LlamaSampler::greedy()]);
    }
    LlamaSampler::chain_simple([
        LlamaSampler::top_k(s.top_k),
        LlamaSampler::top_p(s.top_p, 1),
        LlamaSampler::temp(s.temperature),
        LlamaSampler::dist(s.seed),
    ])
}

/// Use the template stored in the GGUF if it exists and renders a probe
/// conversation sensibly; otherwise `None`, which selects Gemma formatting.
fn select_template(model: &LlamaModel) -> Option<LlamaChatTemplate> {
    let tmpl = match model.chat_template(None) {
        Ok(t) => t,
        Err(e) => {
            warn!("model has no built-in chat template ({e}), using Gemma formatting");
            return None;
        }
    };

    let probe = [Turn::user("probe-user-message")];
    match render_with_template(model, &tmpl, "probe-system-message", &probe) {
        Ok(text)
            if text.contains("probe-user-message") && text.contains("probe-system-message") =>
        {
            info!("chat template: using the template stored in the GGUF");
            Some(tmpl)
        }
        Ok(text) => {
            warn!(rendered = %text, "GGUF chat template dropped part of the probe conversation, using Gemma formatting");
            None
        }
        Err(e) => {
            warn!("GGUF chat template failed to render ({e:#}), using Gemma formatting");
            None
        }
    }
}

fn render_with_template(
    model: &LlamaModel,
    tmpl: &LlamaChatTemplate,
    system: &str,
    turns: &[Turn],
) -> Result<String> {
    let turns = normalize_turns(turns);
    let mut msgs: Vec<LlamaChatMessage> = Vec::with_capacity(turns.len() + 1);

    let system = system.trim();
    if !system.is_empty() {
        msgs.push(LlamaChatMessage::new("system".into(), system.to_string())?);
    }
    for t in &turns {
        let role = match t.role {
            Role::User => "user",
            Role::Assistant => "assistant",
        };
        msgs.push(LlamaChatMessage::new(role.into(), t.content.clone())?);
    }
    Ok(model.apply_chat_template(tmpl, &msgs, true)?)
}

// ---------------------------------------------------------------------------
// Pure helpers. No model needed, unit-tested in tests/llm_format_test.rs.
// ---------------------------------------------------------------------------

/// Make a turn list safe for strict chat templates: drop empty turns, merge
/// consecutive turns by the same speaker, and never start with the assistant.
pub fn normalize_turns(turns: &[Turn]) -> Vec<Turn> {
    let mut out: Vec<Turn> = Vec::with_capacity(turns.len());
    for t in turns {
        let content = t.content.trim();
        if content.is_empty() {
            continue;
        }
        if let Some(last) = out.last_mut() {
            if last.role == t.role {
                last.content.push('\n');
                last.content.push_str(content);
                continue;
            }
        } else if t.role == Role::Assistant {
            continue;
        }
        out.push(Turn {
            role: t.role,
            content: content.to_string(),
        });
    }
    out
}

/// Gemma instruction-tuned prompt. Gemma has no system role: the system text
/// goes at the start of the first user turn, followed by a blank line. This is
/// the same text llama.cpp's built-in Gemma template produces, and is used
/// when the GGUF carries no usable template. No BOS is written; the tokenizer
/// adds it.
pub fn format_gemma(system: &str, turns: &[Turn]) -> String {
    let turns = normalize_turns(turns);
    let mut system_pending = system.trim();
    let mut out = String::new();

    for t in &turns {
        let role = match t.role {
            Role::User => "user",
            Role::Assistant => "model",
        };
        out.push_str("<start_of_turn>");
        out.push_str(role);
        out.push('\n');
        if t.role == Role::User && !system_pending.is_empty() {
            out.push_str(system_pending);
            out.push_str("\n\n");
            system_pending = "";
        }
        out.push_str(&t.content);
        out.push_str("<end_of_turn>\n");
    }

    if !system_pending.is_empty() {
        // No user turn at all: keep the instructions rather than lose them.
        out.push_str("<start_of_turn>user\n");
        out.push_str(system_pending);
        out.push_str("<end_of_turn>\n");
    }

    out.push_str("<start_of_turn>model\n");
    out
}

/// Length of the common start of `a` and `b`.
pub fn common_prefix_len<T: PartialEq>(a: &[T], b: &[T]) -> usize {
    a.iter().zip(b).take_while(|(x, y)| x == y).count()
}

/// How many cached tokens can be kept for `prompt`: the common start, but never
/// the whole prompt, because at least one token has to be read to get the
/// model's next-word scores.
pub fn reusable_prefix<T: PartialEq>(cached: &[T], prompt: &[T]) -> usize {
    common_prefix_len(cached, prompt).min(prompt.len().saturating_sub(1))
}

/// Drop whole oldest user/assistant pairs until `count` reports that the
/// remaining window fits in `budget` tokens. Returns the window and how many
/// turns were dropped. The latest user turn is never dropped; if it alone does
/// not fit, that is an error.
pub fn fit_history(
    history: &[Turn],
    budget: usize,
    count: impl FnMut(&[Turn]) -> Result<usize>,
) -> Result<(&[Turn], usize)> {
    fit_history_blocks(history, budget, 1, count)
}

/// Like `fit_history`, but each step drops `block_pairs` pairs at once (a block
/// of 0 counts as 1). Because the window start can only take a fixed series of
/// values, it stays put for several turns while the history grows, and the
/// start of the prompt stays identical from turn to turn.
pub fn fit_history_blocks(
    history: &[Turn],
    budget: usize,
    block_pairs: usize,
    mut count: impl FnMut(&[Turn]) -> Result<usize>,
) -> Result<(&[Turn], usize)> {
    let block = block_pairs.max(1);
    let mut start = 0usize;
    loop {
        let window = &history[start..];
        let n = count(window)?;
        if n <= budget {
            return Ok((window, start));
        }
        // The user turn `block` pairs after the current first one, or the last
        // user turn if fewer remain.
        let next = history[start + 1..]
            .iter()
            .enumerate()
            .filter(|(_, t)| t.role == Role::User)
            .map(|(i, _)| i + start + 1)
            .take(block)
            .last();
        match next {
            Some(i) => start = i,
            None => anyhow::bail!(
                "prompt does not fit: the system prompt and latest message need {n} tokens, \
                 the budget is {budget}"
            ),
        }
    }
}
