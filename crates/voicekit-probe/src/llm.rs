use std::io::{BufRead, Write};
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::{anyhow, Result};
use clap::Args as ClapArgs;

use voicekit_core::engines::LlmEngine;
use voicekit_core::session::{Role, Turn};

use crate::Ctx;

#[derive(ClapArgs)]
pub struct Args {
    /// Print the exact text the model receives, before every reply.
    #[arg(long)]
    show_prompt: bool,

    /// System prompt sent with every turn. Defaults to llm.system_prompt from
    /// the config.
    #[arg(long)]
    system: Option<String>,

    /// Speed test instead of a chat: try these generation thread counts, for
    /// example --bench-threads 1,2,3,4. Prints one row per setting.
    #[arg(long, value_delimiter = ',')]
    bench_threads: Vec<i32>,

    /// With --bench-threads: also try these prompt-reading thread counts, for
    /// example --bench-threads-batch 2,4. Defaults to llm.n_threads_batch from
    /// the config.
    #[arg(long, value_delimiter = ',')]
    bench_threads_batch: Vec<i32>,

    /// With --bench-threads: measured runs per setting (one extra warm-up run
    /// is made first and not counted).
    #[arg(long, default_value_t = 3)]
    bench_runs: usize,

    /// With --bench-threads: tokens generated per run.
    #[arg(long, default_value_t = 32)]
    bench_tokens: usize,
}

pub struct GenStats {
    pub text: String,
    pub tokens: usize,
    pub first_token: Option<Duration>,
    pub total: Duration,
}

/// Run `generate` on its own thread and feed each streamed token to `on_token`
/// on the calling thread. If `on_token` fails the receiver is dropped, which
/// makes the engine stop, and the error is returned.
pub fn generate_streaming(
    llm: &Arc<dyn LlmEngine>,
    system: String,
    turns: Vec<Turn>,
    mut on_token: impl FnMut(&str) -> Result<()>,
) -> Result<GenStats> {
    let (tx, mut rx) = tokio::sync::mpsc::channel::<String>(64);
    let engine = Arc::clone(llm);
    let handle = std::thread::spawn(move || engine.generate(&system, &turns, tx));

    let start = Instant::now();
    let mut first_token = None;
    let mut tokens = 0usize;
    let mut text = String::new();
    let mut callback_err = None;

    while let Some(tok) = rx.blocking_recv() {
        if first_token.is_none() {
            first_token = Some(start.elapsed());
        }
        tokens += 1;
        text.push_str(&tok);
        if let Err(e) = on_token(&tok) {
            callback_err = Some(e);
            break;
        }
    }
    drop(rx);

    let engine_result = handle.join().map_err(|_| anyhow!("LLM thread panicked"))?;
    if let Some(e) = callback_err {
        return Err(e);
    }
    engine_result?;

    Ok(GenStats {
        text,
        tokens,
        first_token,
        total: start.elapsed(),
    })
}

/// Print the exact text the model reads for this conversation, after the
/// engine has applied its chat template and trimmed old turns to fit.
pub fn print_engine_view(llm: &Arc<dyn LlmEngine>, system: &str, history: &[Turn]) {
    match llm.render_prompt(system, history) {
        Ok(text) => {
            eprintln!("   text the model actually receives ");
            eprintln!("{text}");
            eprintln!(
                "   {} chars, roughly {} tokens ",
                text.chars().count(),
                text.chars().count() / 4
            );
        }
        Err(e) => eprintln!("  (could not render the prompt: {e:#})"),
    }
}

pub fn run(ctx: &Ctx, args: Args) -> Result<()> {
    if !args.bench_threads.is_empty() {
        return bench(ctx, &args);
    }

    let llm: Arc<dyn LlmEngine> = Arc::from(ctx.llm()?);
    let system = args
        .system
        .clone()
        .unwrap_or_else(|| ctx.config.llm.system_prompt.clone());
    let mut history: Vec<Turn> = Vec::new();

    eprintln!();
    eprintln!("  commands: /reset clears history, /history lists it, /quit exits\n");

    let stdin = std::io::stdin();
    loop {
        eprint!("you> ");
        std::io::stderr().flush().ok();

        let mut line = String::new();
        if stdin.lock().read_line(&mut line)? == 0 {
            break;
        }
        let line = line.trim().to_string();

        match line.as_str() {
            "" => continue,
            "/quit" | "/exit" => break,
            "/reset" => {
                history.clear();
                eprintln!("  history cleared");
                continue;
            }
            "/history" => {
                for t in &history {
                    let who = if t.role == Role::User {
                        "user"
                    } else {
                        "assistant"
                    };
                    eprintln!("  {who}: {}", t.content);
                }
                continue;
            }
            _ => {}
        }

        history.push(Turn {
            role: Role::User,
            content: line.clone(),
        });

        if args.show_prompt {
            print_engine_view(&llm, &system, &history);
        }

        print!("bot> ");
        std::io::stdout().flush().ok();
        let stats = generate_streaming(&llm, system.clone(), history.clone(), |tok| {
            print!("{tok}");
            std::io::stdout().flush().ok();
            Ok(())
        });
        println!();

        match stats {
            Ok(s) => {
                let tps = s.tokens as f64 / s.total.as_secs_f64().max(1e-9);
                eprintln!(
                    "  [{} tokens | first token {} ms | total {} ms | {:.1} tok/s]\n",
                    s.tokens,
                    s.first_token.map_or(0, |d| d.as_millis()),
                    s.total.as_millis(),
                    tps
                );
                history.push(Turn {
                    role: Role::Assistant,
                    content: s.text,
                });
            }
            Err(e) => {
                eprintln!("  LLM error: {e:#}\n");
                history.pop();
            }
        }
    }
    Ok(())
}

// Thread speed test

/// A fixed conversation, long enough that reading the prompt takes a
/// measurable time, ending in a request that produces a long answer.
fn bench_history() -> Vec<Turn> {
    let pairs = [
        (
            "Tell me about the weather in a coastal city during the rainy season.",
            "Coastal cities in the rainy season are warm, humid and breezy, with \
             heavy showers that come in the afternoon and clear by the evening.",
        ),
        (
            "What do people usually do indoors when it rains for several days?",
            "People cook at home, read, watch films, play board games with family, \
             and visit covered markets and cafes between the showers.",
        ),
        (
            "Is it a good time of year to travel there?",
            "It can be, because the crowds are smaller and the prices are lower, \
             but you should pack a light raincoat and plan for flexible days.",
        ),
    ];

    let mut history = Vec::new();
    for (user, assistant) in pairs {
        history.push(Turn {
            role: Role::User,
            content: user.to_string(),
        });
        history.push(Turn {
            role: Role::Assistant,
            content: assistant.to_string(),
        });
    }
    history.push(Turn {
        role: Role::User,
        content: "Now count slowly from one to fifty, writing each number as a word, \
                  separated by commas."
            .to_string(),
    });
    history
}

fn median(values: &mut [f64]) -> Option<f64> {
    if values.is_empty() {
        return None;
    }
    values.sort_by(|a, b| a.total_cmp(b));
    let mid = values.len() / 2;
    Some(if values.len() % 2 == 1 {
        values[mid]
    } else {
        (values[mid - 1] + values[mid]) / 2.0
    })
}

fn bench(ctx: &Ctx, args: &Args) -> Result<()> {
    let batch_counts = if args.bench_threads_batch.is_empty() {
        vec![ctx.config.llm.n_threads_batch]
    } else {
        args.bench_threads_batch.clone()
    };
    let system = args
        .system
        .clone()
        .unwrap_or_else(|| ctx.config.llm.system_prompt.clone());
    let history = bench_history();

    eprintln!();
    eprintln!(
        "  speed test: {} measured run(s) of {} tokens per setting, plus one warm-up run",
        args.bench_runs, args.bench_tokens
    );
    eprintln!("  the same conversation is used for every setting, replies are greedy\n");
    println!(
        "{:>14} {:>16} {:>18} {:>16}",
        "gen threads", "prompt threads", "first token (ms)", "generate (tok/s)"
    );

    for &n_threads in &args.bench_threads {
        for &n_threads_batch in &batch_counts {
            let mut cfg = ctx.config.llm.clone();
            cfg.n_threads = n_threads;
            cfg.n_threads_batch = n_threads_batch;
            cfg.max_new_tokens = args.bench_tokens;
            cfg.temperature = 0.0;
            cfg.max_history_tokens = None;

            // The engine is dropped at the end of this block, which frees the
            // llama.cpp backend so the next setting can start it again.
            let llm: Arc<dyn LlmEngine> = Arc::from(ctx.llm_with(&cfg)?);

            // Warm-up: first touch of the model memory is slower than steady state.
            generate_streaming(&llm, system.clone(), history.clone(), |_| Ok(()))?;

            let mut first_ms: Vec<f64> = Vec::new();
            let mut rates: Vec<f64> = Vec::new();
            for _ in 0..args.bench_runs.max(1) {
                let s = generate_streaming(&llm, system.clone(), history.clone(), |_| Ok(()))?;
                let Some(first) = s.first_token else { continue };
                first_ms.push(first.as_secs_f64() * 1000.0);
                let after_first = s.total.saturating_sub(first).as_secs_f64();
                if s.tokens > 1 && after_first > 0.0 {
                    rates.push((s.tokens - 1) as f64 / after_first);
                }
            }

            let first = median(&mut first_ms).map_or("n/a".to_string(), |v| format!("{v:.0}"));
            let rate = median(&mut rates).map_or("n/a".to_string(), |v| format!("{v:.1}"));
            println!(
                "{:>14} {:>16} {:>18} {:>16}",
                n_threads, n_threads_batch, first, rate
            );
        }
    }

    eprintln!();
    eprintln!(
        "  first token: time to read the prompt and produce the first word (lower is better)"
    );
    eprintln!("  generate: speed of the remaining words (higher is better)");
    eprintln!("  put the best values in [llm] n_threads and n_threads_batch in your config");
    Ok(())
}
