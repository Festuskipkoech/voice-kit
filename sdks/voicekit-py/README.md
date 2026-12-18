# voicekit-py

Python SDK for the [Voicekit](https://github.com/Festuskipkoech/voice-kit#readme) voice-agent server.

Voicekit is a low-latency voice pipeline: microphone audio goes in, synthesised speech comes out. This SDK handles the WebSocket protocol, audio capture, and playback so you can build voice-enabled applications in a few lines of Python.

The SDK is only the client. It needs a running Voicekit server, so start one first (step 1).

## Requirements

- Python 3.12+
- Docker 24+ for the server (see step 1)
- On Linux, the PortAudio library for microphone and speaker access: `sudo apt install libportaudio2`

## Step 1: start the server

The server runs as a Docker image. You do not need to clone the repository.

```bash
mkdir voicekit && cd voicekit
curl -O https://raw.githubusercontent.com/Festuskipkoech/voice-kit/main/docker-compose.yml

docker compose run --rm config-init   # writes ./voicekit-data/config.toml
docker compose up                     # downloads the models (about 1.1 GB, first run only), then starts the server
```

The server is ready when the log shows:

```
INFO voicekit_core::server: all engines loaded
INFO voicekit_core::server: listening addr=0.0.0.0:8080
```

The server has no authentication yet. Do not expose port 8080 to the internet.

Configuration, updating, and requirements are covered in the
[main README](https://github.com/Festuskipkoech/voice-kit#readme).

## Step 2: install the SDK

```bash
pip install voicekit-py
# or
uv add voicekit-py
```

## Quickstart

```python
import asyncio
from voicekit import VoicekitClient, SessionConfig
from voicekit.audio import AudioCapture, AudioPlayer


async def main():
    async with VoicekitClient("ws://localhost:8080") as client:
        await client.start_session(SessionConfig())

        async with AudioCapture() as cap, AudioPlayer() as player:
            await client.run(on_audio=player.play, capture=cap)


asyncio.run(main())
```

Speak into your microphone. The server transcribes your words, generates a response, and streams synthesised audio back to your speakers.

A fuller example is in the repository:
[`examples/talk.py`](https://github.com/Festuskipkoech/voice-kit/blob/main/sdks/voicekit-py/examples/talk.py).

## API

### `VoicekitClient(url, *, open_timeout=10.0)`

Async context manager that owns the WebSocket connection.

```python
async with VoicekitClient("ws://localhost:8080") as client:
    ...
```

| Method                  | Description                                                                                         |
| ----------------------- | --------------------------------------------------------------------------------------------------- |
| `start_session(config)` | Send session config and wait for server acknowledgement. Must be called before sending audio.       |
| `send_audio(samples)`   | Send one 512-sample float32 frame to the server.                                                    |
| `receive_audio()`       | Async generator that yields float32 audio frames as they arrive.                                    |
| `run(on_audio, capture)` | Convenience method: runs send and receive loops concurrently.                                      |
| `connected`             | `True` if the WebSocket is currently open.                                                          |

### `SessionConfig`

Optional overrides sent to the server at session start. Fields left as `None` use the server's configured defaults.

```python
SessionConfig(
    voice="af_heart",  # TTS voice ID
    system_prompt="...",  # override the LLM system prompt
    vad_threshold=0.5,  # VAD sensitivity (0-1)
    silence_ms=800,  # ms of silence before VAD fires
)
```

**The server rejects every override by default.** Sending a field the server does not allow raises `PolicyError`. To allow overrides, set the matching switch in the server's `config.toml` and restart it:

```toml
[session_policy]
allow_system_prompt_override = true
allow_voice_override = true
allow_vad_override = true
```

```bash
nano ./voicekit-data/config.toml
docker compose restart voicekit-server
```

If the editor says permission denied, the file was created by an older version and is owned by root. Run `sudo chmod 666 ./voicekit-data/config.toml` once.

### `AudioCapture` / `AudioPlayer`

Thin wrappers around `sounddevice` that produce and consume 512-sample float32 frames at the correct sample rates (16 kHz mic, 24 kHz TTS).

```python
async with AudioCapture() as cap, AudioPlayer() as player:
    async for frame in cap:
        await client.send_audio(frame)
```

### Exceptions

| Exception           | When raised                                                          |
| ------------------- | -------------------------------------------------------------------- |
| `HandshakeError`    | Server rejected the session config                                   |
| `PolicyError`       | Server policy forbids the requested override (subclass of `HandshakeError`) |
| `ProtocolError`     | Server sent an unexpected frame                                      |
| `NotConnectedError` | Method called before connecting                                      |

## Wire protocol

- Mic audio (client to server): binary frames, 512 x float32-LE, 16 kHz
- TTS audio (server to client): binary frames, float32-LE, 24 kHz
- Control frames: JSON text (`session.config`, `session.ready`, `session.error`)

The full specification is in
[`Docs/PROTOCOL.md`](https://github.com/Festuskipkoech/voice-kit/blob/main/Docs/PROTOCOL.md).

## Development

From a clone of the repository:

```bash
cd sdks/voicekit-py
uv sync
uv run pytest
```

or run `make py-test` from the repository root.

## Links

- [Voicekit server and documentation](https://github.com/Festuskipkoech/voice-kit#readme)
- [Issues](https://github.com/Festuskipkoech/voice-kit/issues)

## License

MIT
