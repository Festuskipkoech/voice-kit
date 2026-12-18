# Voicekit

A self-hosted voice-agent engine built in Rust. Wire it to a microphone and a speaker; it handles everything in between - silence detection, speech recognition, language model inference, and speech synthesis - over a single WebSocket connection.

**Flexibility** - every model is behind a trait. Swap STT, LLM, or TTS by changing a model name in `config.toml`, choosing among the models in the registry (`models.toml`). No recompile, no code change.

**Latency** - the LLM streams tokens directly into the TTS pipeline. The client hears the first audio chunk before the model finishes generating. Target: under 3 s end to end on CPU.

## Performance

Speed depends on the machine. The figures below come from one laptop CPU with no GPU; a faster server will do better and a slower one worse. Measure your own with `make probe-loop`.

Machine: Intel Core i5-6300U (2 cores, 4 threads), no GPU, Ubuntu 24.04, December 2026.
Settings: `n_threads = 2`, `n_threads_batch = 4`, `silence_ms = 600`, `first_chunk_min_chars = 30`.

Example from `make probe-loop` (two utterances, as printed by the probe):

| Utterance               | Speech | STT    | First LLM token | First audio | LLM total (tokens) |
| ----------------------- | ------ | ------ | --------------- | ----------- | ------------------ |
| "Hello, how are you?"   | 1.25 s | 147 ms | +241 ms         | 1312 ms     | 1368 ms (14)       |
| "I hope you're good."   | 0.99 s | 116 ms | +368 ms         | 1174 ms     | 1141 ms (8)        |

First audio = STT + first LLM chunk + TTS of that chunk. LLM and TTS overlap after the first chunk, which is why first audio arrives before the LLM has finished.

## I want to run Voicekit on my server

You only need Docker. No cloning required.

```bash
mkdir voicekit && cd voicekit
curl -O https://raw.githubusercontent.com/Festuskipkoech/voice-kit/main/docker-compose.yml

docker compose run --rm config-init   # writes ./voicekit-data/config.toml with defaults
nano ./voicekit-data/config.toml # review the settings (optional)
docker compose up
```

On first run:

1. `config-init` writes `./voicekit-data/config.toml` from the template. On later runs it checks your existing config instead (see Updating).
2. `model-init` downloads and verifies the model weights into `./models/` (about 1.1 GB).
3. `voicekit-server` starts once the models are ready.

If the editor says permission denied, the file was created by an older version and is owned by root. Run `sudo chmod 666 ./voicekit-data/config.toml` once.

The server is ready when you see:

```
voicekit-server-1  | INFO voicekit_core::server: all engines loaded
voicekit-server-1  | INFO voicekit_core::server: listening addr=0.0.0.0:8080
```

Subsequent runs skip downloading - models are verified by checksum and reused.

**The server has no authentication yet.** Do not expose port 8080 to the internet. Keep it behind a firewall or on a private network.

To talk to it, use the [Python SDK](#python-sdk) or follow the wire protocol in [Docs/PROTOCOL.md](Docs/PROTOCOL.md).

### Configuration

Edit `./voicekit-data/config.toml`, then restart:

```bash
nano ./voicekit-data/config.toml
docker compose restart voicekit-server
```

Every key is required. There are no hidden defaults: the values below are what the shipped template starts with.

#### `[server]`

| Field             | Template value | Description                  |
| ----------------- | -------------- | ---------------------------- |
| `host`            | `0.0.0.0`      | Bind address                 |
| `port`            | `8080`         | WebSocket port               |
| `max_connections` | `4`            | Maximum concurrent sessions  |

#### `[session_policy]`

Controls what clients may override per session. Everything is off by default; a client that asks for a locked override is rejected with a policy error.

| Field                          | Template value | Description                                 |
| ------------------------------ | -------------- | ------------------------------------------- |
| `allow_system_prompt_override` | `false`        | Clients may send a custom system prompt     |
| `allow_voice_override`         | `false`        | Clients may select a different TTS voice    |
| `allow_vad_override`           | `false`        | Clients may tune VAD sensitivity            |

#### `[vad]`

| Field           | Template value | Description                                                      |
| --------------- | -------------- | ---------------------------------------------------------------- |
| `model`         | `silero-vad`   | Model name from the registry                                     |
| `threshold`     | `0.5`          | Speech probability threshold (0.0 to 1.0)                        |
| `silence_ms`    | `600`          | Silence that ends an utterance                                   |
| `chunk_samples` | `512`          | Samples per VAD chunk; matches the 512-sample frames clients send |

#### `[stt]`

| Field      | Template value    | Description                                         |
| ---------- | ----------------- | --------------------------------------------------- |
| `provider` | `moonshine`       | Speech recognition engine                           |
| `model`    | `moonshine-small` | Model name from the registry (`moonshine-tiny` is the smaller option) |

#### `[llm]`

| Field                   | Template value | Description                                                          |
| ----------------------- | -------------- | -------------------------------------------------------------------- |
| `provider`              | `llamacpp`     | Language model engine                                                |
| `model`                 | `gemma3-1b-q4` | Model name from the registry                                         |
| `system_prompt`         | see template   | Assistant persona and instructions                                   |
| `context_size`          | `2048`         | Token context window                                                 |
| `max_history_tokens`    | `1200`         | Older turns are dropped when the conversation exceeds this           |
| `max_new_tokens`        | `256`          | Longest reply, in tokens                                             |
| `temperature`           | `0.8`          | Sampling temperature                                                 |
| `top_k`                 | `40`           | Sampling: top-k                                                      |
| `top_p`                 | `0.95`         | Sampling: top-p                                                      |
| `seed`                  | `42`           | Sampling seed                                                        |
| `n_threads`             | `2`            | CPU threads for generating tokens                                    |
| `n_threads_batch`       | `4`            | CPU threads for reading the prompt                                   |
| `first_chunk_min_chars` | `30`           | The first spoken chunk may end at a comma or dash once it has this many characters; `0` waits for a full sentence |

Set the two thread counts for your CPU. The template values suit a 2-core, 4-thread machine.

#### `[tts]`

| Field         | Template value | Description                                                       |
| ------------- | -------------- | ----------------------------------------------------------------- |
| `provider`    | `paradee`      | Speech synthesis engine                                           |
| `model`       | `paradee-int8` | Model name from the registry                                      |
| `voice`       | `af_heart`     | Default TTS voice                                                 |
| `sample_rate` | `24000`        | Output sample rate in Hz; the Python SDK plays at 24 kHz          |

#### Models

Model names refer to entries in `models.toml`, which is built into the image:

| Name              | Stage |
| ----------------- | ----- |
| `silero-vad`      | VAD   |
| `moonshine-tiny`  | STT   |
| `moonshine-small` | STT   |
| `gemma3-1b-q4`    | LLM   |
| `paradee-int8`    | TTS   |

After changing a model name, run `docker compose run --rm model-init` so the files are present. A name that is not in the registry is rejected when the config is checked.

### Port and log level

```bash
VOICEKIT_PORT=9000 docker compose up   # run on a different port
RUST_LOG=debug docker compose up       # verbose logging
```

### Updating

```bash
docker compose pull
docker compose up
```

Models are not re-downloaded unless their checksums change.

A new version can add settings. `config-init` checks your existing `config.toml` against the new version before anything else starts. If a setting is missing, it stops and tells you which one, for example:

```
[config-init] ERROR: /data/config.toml does not work with this version of voicekit:
    ...
           missing field `first_chunk_min_chars`
```

Print the new template, copy the missing setting into your config, and start again:

```bash
docker compose run --rm --entrypoint cat config-init /etc/voicekit/config.template.toml
nano ./voicekit-data/config.toml
docker compose up
```

### Requirements

- Docker 24+
- About 1.1 GB of disk for the model weights, plus the Docker image
- 8 GB RAM minimum (16 GB recommended)

## Python SDK

```bash
pip install voicekit-py
```

The SDK handles the WebSocket protocol, microphone capture, and playback. See the [SDK README](sdks/voicekit-py/README.md) or [voicekit-py on PyPI](https://pypi.org/project/voicekit-py).

## I want to modify or contribute to Voicekit

Clone the repo and build from source.

### Prerequisites

- Rust 1.92+
- CMake, `pkg-config`, `libclang`, `libespeak-ng-dev`, and `libasound2-dev` (for building)
- The ONNX Runtime shared library, loaded at runtime. For example `pip install onnxruntime`, then set `ORT_DYLIB_PATH` to its `libonnxruntime.so`. The path in the `Makefile` is only a default; set `ORT_DYLIB_PATH` in your environment or in a `.env` file.
- Python 3.12+ with [uv](https://docs.astral.sh/uv/) (for the Python SDK and scripts)

### Setup

```bash
git clone https://github.com/Festuskipkoech/voice-kit.git
cd voice-kit

# Download models into ./models
make models

# Run all unit tests (no models required)
make test

# Run the server locally
cp config.template.toml config.local.toml
make run
```

### Common commands

```bash
make build              # release build
make test               # unit tests, no models needed
make test-scripts       # tests for the Python scripts
make check-models       # check models.toml against Hugging Face (needs network)
make test-integration   # integration tests (models required)
make test-e2e           # full pipeline with real models (models required)
make lint               # cargo clippy, including tests
make fmt                # cargo fmt
make py-test            # Python SDK tests
make ci                 # everything CI runs, no models needed
make probe-loop         # talk to the whole pipeline from the terminal, with timings
```

Pushes to `main` run the same checks in CI. When they pass, CI builds the Docker image and publishes it to `ghcr.io/festuskipkoech/voicekit`.

### Read these first

| Document | What it covers |
| -------- | -------------- |
| [Docs/ARCHITECTURE.md](Docs/ARCHITECTURE.md) | Package layers, engine traits, config schema, Docker deploy model, latency budget |
| [Docs/FLOW.md](Docs/FLOW.md) | One WebSocket session start to finish - VAD decisions, STT dispatch, LLM streaming, sentence buffer, TTS, edge cases |
| [Docs/PROTOCOL.md](Docs/PROTOCOL.md) | Wire protocol spec - frame types, audio format, handshake, close codes, SDK checklist |
| [Docs/DIAGRAM.md](Docs/DIAGRAM.md) | Visual architecture - pipeline diagram, layer stack, trait system, Docker diagram |

Start with [Docs/ARCHITECTURE.md](Docs/ARCHITECTURE.md) before writing any Rust. Read [Docs/FLOW.md](Docs/FLOW.md) before touching the session loop.

### Packages

| Package           | What it is                                                                    |
| ----------------- | ----------------------------------------------------------------------------- |
| `voicekit-core`   | Rust crate - all inference logic, traits, session loop                        |
| `voicekit-server` | Binary + Docker image - WebSocket server                                      |
| `voicekit-py`     | Python SDK - [published on PyPI](https://pypi.org/project/voicekit-py)        |
| `voicekit-probe`  | Developer tool - try one stage, or the whole pipeline, from the terminal      |

`voicekit-cli` is paused and not part of the current release.

## License

MIT
