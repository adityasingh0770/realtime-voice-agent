# Real-Time Multimodal Voice Agent

A streaming voice assistant that **watches your webcam and listens to your microphone at the
same time**, reasons over both with a vision-language model, and **talks back with streamed
speech**. You can **interrupt it at any moment**.

- **Event-driven pipeline** in one Python process: FastAPI WebSocket → Silero VAD → Deepgram
  streaming ASR → keyframe-filtered vision → Gemini / Groq / OpenAI VLM → Deepgram Aura streaming TTS.
- **Low time-to-first-audio** comes from speculative generation during the user's pause,
  semantic eager endpointing, warm connections and sentence-level TTS streaming.
- **Barge-in**: generation and playback are cancelled within milliseconds of detection.
  Wordless "interruptions" (coughs) resume the answer, and early endpoints re-open the turn.
- **Measurable**: every turn is logged with a per-stage timeline. Benchmarks for TTFAB,
  visual-verbal accuracy, barge-in, VAD precision and frame filtering are included.

The design, the experiments and the results are in **[REPORT.md](REPORT.md)**.

---

## Quick start

**Replace Groq with Gemini:** add `GEMINI_API_KEY` and set `LLM_PROVIDER=gemini`
in your local `.env`, keep the Deepgram key, then restart. The default model is
`gemini-3.5-flash-lite`; it supports camera images and streaming text on an eligible
free-tier project. See [Gemini setup](docs/GEMINI_SETUP.md) for key creation,
configuration, quotas and verification. When `LLM_PROVIDER=auto`, a configured
Gemini key selects Gemini alone, with no automatic paid fallback.

Requirements: Python 3.11+ and a browser (Chrome or Edge). No GPU is needed: all model
inference runs either on the CPU (VAD, frame filtering) or in the cloud (ASR, VLM, TTS).

```powershell
.\scripts\setup.ps1             # Windows: venv, dependencies, Silero model, runs the tests
```
```sh
sh scripts/setup.sh             # Linux / macOS
```

Put `GEMINI_API_KEY` and `DEEPGRAM_API_KEY` in `.env` (created from `.env.example`), using an eligible free-tier project:

| key | where | used for |
|---|---|---|
| `GEMINI_API_KEY` | https://aistudio.google.com/api-keys | Gemini replacement for reasoning and camera understanding (`gemini-3.5-flash-lite`) |
| `GROQ_API_KEY` | https://console.groq.com/keys | vision-language model (`qwen/qwen3.8-27b`) |
| `DEEPGRAM_API_KEY` | https://console.deepgram.com | streaming speech-to-text (`nova-3`) and TTS (`aura-2`) |
| `OPENAI_API_KEY` *(optional)* | https://platform.openai.com/api-keys | backup or main vision-language model (`gpt-4.1-mini`), much larger limits |

Without a Gemini key, configuring both Groq and OpenAI tries Groq first and OpenAI takes over the
moment Groq is rate limited, so the user hears an answer instead of an apology.

```powershell
.\.venv\Scripts\python -m server.main
```

Open http://127.0.0.1:8000, click **Start** and allow camera and microphone. **Use headphones**
so the agent does not hear itself. Only one tab can talk to the agent at a time: opening a
second tab takes over and the first one stops, so you never hear two voices.

The page shows the camera with the live state (listening / you're speaking / thinking /
speaking), a round bubble with the latest keyframe the model sees, a session timer, the
conversation, per-turn latency with a stage-by-stage bar, the keyframe strip and the settings.

**No keys?** The server starts in **mock mode** (`PROVIDERS=mock`). The real VAD, vision
filter, turn-taking, barge-in, transport and metrics all run, with simulated ASR/LLM/TTS
timings. This is what the tests and CI use.

**Docker:**
```sh
cp .env.example .env   # add keys
docker compose up --build    # -> http://localhost:8000
```

---

## Architecture

```mermaid
flowchart LR
  subgraph Browser
    MIC[Mic: AudioWorklet<br/>48k -> 16k PCM, 32 ms frames]
    CAM[Camera: canvas -> JPEG<br/>4 fps, backpressure skip]
    PLAY[Gap-free player<br/>stop / resume buffers]
  end
  subgraph Server["Server (asyncio, one task per stage)"]
    RX[WS reader<br/>never blocks]
    AP[Audio pipeline<br/>Silero VAD + segmenter<br/>ASR gating + pre-roll]
    ASR[Deepgram streaming ASR<br/>Finalize on pause]
    VS[Vision service<br/>worker thread<br/>keyframe selector + buffer]
    TM[Turn manager<br/>actor / state machine]
    RUN[Response run<br/>VLM stream -> chunker -> TTS stream]
    OUT[Outbound writer<br/>priority queue]
  end
  MIC -- 0x01 audio --> RX --> AP
  CAM -- 0x02 jpeg --> RX --> VS
  AP -- audio (speech only) --> ASR
  AP -- START/PAUSE/EAGER/RESUME/END --> TM
  ASR -- interim/final --> TM
  TM -- select images --> VS
  TM -- start / commit / cancel --> RUN
  RUN -- 0x10 audio --> OUT
  TM -- control: interrupt, resume, metrics --> OUT
  OUT --> PLAY
```

**Decoupling.** Ingestion (reader, VAD, vision), inference (turn manager, response runs) and
rendering (outbound writer, browser player) are separate tasks joined by queues.
- The reader only enqueues.
- CPU-heavy vision work runs on its own thread, so it never delays audio.
- The turn manager is an *actor*: all conversation state changes happen in one task, in
  event order, so there are no races.
- The outbound writer has a priority lane, so an `interrupt` overtakes queued audio.

### One turn, step by step
1. The **VAD** (Silero, 32 ms frames) confirms speech after 64 ms. The pre-roll audio is
   flushed to the ASR. The LLM and TTS connections are pre-warmed while the user talks.
2. At **160 ms of silence (PAUSE)** we ask Deepgram to *Finalize*. We then start a
   **speculative response** (VLM + TTS) on the transcript so far, and hold its audio back.
3. At **256 ms (EAGER)**, if the transcript looks like a finished sentence or question,
   the turn is committed. Otherwise we wait for **480 ms (END)**.
4. **Commit:** if the final transcript matches the speculation, the held audio is released at
   once (a "speculation hit"). Otherwise the run restarts with the final text.
5. LLM tokens become clauses and sentences, which go to TTS. The first chunk is cut as early as
   possible (first clause, at least 18 chars).
6. If the user speaks while the agent is audible (stricter VAD profile: p ≥ 0.7 for 96 ms),
   this is **barge-in**. The client is told to stop first, then the LLM stream and the TTS
   socket are torn down. If the "interruption" yields no words, the answer **resumes**. If it
   follows an eager commit within 1.5 s, it is the **same turn continuing**: the answer is
   dropped and the words are merged.

### Visual pipeline (token budget)
Each image costs a fixed ~2k prompt tokens on the Groq VLM, so sending every frame is
impossible. The pipeline works in four steps:
- **Cheap features.** Each frame is decoded at 1/8 scale in the DCT domain (~0.6 ms).
- **Local change detection.** We compare luminance and colour on an 8×6 grid and look at the
  two most-changed cells. This ignores noise, exposure flicker and camera shake, but catches
  small objects and colour-only changes.
- **Settle wait.** During motion we wait for the scene to settle and keep the sharpest frame.
  Brief events are kept too.
- **Mosaic.** At turn time, the freshest view plus the most salient earlier keyframe from the
  utterance window are tiled into **one** labelled image ("4.2s ago | now"). That gives
  temporal context for the token cost of a single image.
- **Vision gate.** The image is attached only when the question looks visual ("what colour…",
  "what am I holding", "read this"). "Tell me a joke" goes text-only: about 80 ms to the
  first token and ~300 tokens, instead of ~350 ms and ~2,100 tokens. `VISION_GATE=always`
  turns this off.

### Rate limits (free tier)
Groq's free tier allows about 7,000 input tokens per minute for the vision model, which is
roughly three image questions a minute, and 200,000 tokens per day. The server keeps a token
bucket that refills like Groq's meter, corrected with the real `usage` and with the "Used"
figure in any 429 response. Other tabs using the same key are counted that way too. With it:
- a speculative answer starts only if the budget would still cover the real answer after a
  miss;
- if an image would not fit, the answer is given without it (the model is told why);
- once the daily quota is used up, images and speculation stop until Groq's retry time;
- with `OPENAI_API_KEY` set, a limited Groq request is re-sent to OpenAI before any word is
  spoken (`server/llm/fallback.py`), and Groq is skipped until its back-off ends;
- if every provider still refuses, the agent *says* it is rate limited instead of staying
  silent.

---

## Benchmarks

Start the server, then (`--url ws://127.0.0.1:8000/ws` by default):

```powershell
.\.venv\Scripts\python -m bench.run_bench --runs 3              # TTFAB + visual accuracy, 9 questions x 3
.\.venv\Scripts\python -m bench.run_bench --runs 2 --bargein    # also interrupt every answer
.\.venv\Scripts\python -m bench.bench_vad                       # VAD precision under noise (offline)
.\.venv\Scripts\python -m bench.bench_vision                    # frame filtering vs baselines (offline)
```

- `bench.run_bench` is a headless client. It speaks the same protocol as the browser and plays
  recorded questions in **real time** while showing synthetic scenes with known answers (red
  circle, the word BANANA, three squares, …). It measures TTFAB from the true end of speech to
  the first audio byte received, checks the spoken answer for the expected keyword, and
  measures barge-in from the onset of the interrupting voice.
- The assets are in `bench/assets`. Regenerate them with `python -m bench.make_assets --tts sapi`
  (Windows voices, offline) or `--tts deepgram`.
- Every live turn is also appended to `metrics/session-*.jsonl`. `GET /api/metrics/summary`
  returns p50/p90/p95 for all stages.

## Tests
```powershell
.\.venv\Scripts\python -m pytest -q
```
The test suite covers:
- chunker and think-tag filtering;
- LLM clients against a fake HTTP server: streaming, rejected fields, daily vs per-minute
  limits, no-credit errors, Groq → OpenAI failover;
- token budget, vision gate, degradation, echo guard, one active session;
- VAD state machine and barge-in profile;
- keyframe filter: noise, flicker, shake, colour changes, mosaic;
- turn manager: speculation hit/cancel, barge-in under 150 ms, false endpoint, wordless-interruption resume;
- a full WebSocket end-to-end run in mock mode.

## Configuration
Every latency and quality knob is an environment variable; see `.env.example` and
`server/config.py`. The most useful ones:

| variable | default | effect |
|---|---|---|
| `VAD_SPECULATE_MS` | 160 | silence before speculative generation starts |
| `VAD_EAGER_MS` / `VAD_END_MS` | 256 / 480 | silence before committing a complete-looking / any turn |
| `BARGEIN_THRESHOLD` / `BARGEIN_MS` | 0.7 / 96 | how sure and how long user speech must be to interrupt |
| `VISION_MODE` | mosaic | `mosaic` (N frames in 1 image), `multi` (N images), `latest` |
| `SPEC_MAX_ATTEMPTS` | 0 for live Gemini; 3 otherwise | cap on speculative LLM calls per turn (rate limits) |
| `LLM_PROVIDER` | auto | Gemini alone when its key is configured; otherwise existing Groq/OpenAI selection. Explicit `gemini`, `groq`, `openai`, or a primary+backup pair |
| `GEMINI_MODEL` | gemini-3.5-flash-lite | Gemini image input and streaming text model |
| `GEMINI_REASONING_EFFORT` | minimal | near-off thinking for short voice answers |
| `GEMINI_MAX_TOKENS` | 1024 | combined output/thinking token cap |
| `GEMINI_INPUT_TPM` | 0 | optional local Gemini token cap; does not remove Google's project quotas |
| `GROQ_MODEL` | qwen/qwen3.8-27b | any Groq vision model |
| `OPENAI_MODEL` | gpt-4.1-mini | any OpenAI vision model; images are sent with `detail=low` |
| `DEEPGRAM_HOST` | api.deepgram.com | `api.eu.deepgram.com` was ~200 ms faster for ASR finalize from India |
| `LLM_INPUT_TPM` | 7000 | Groq input-token limit per minute (live only); 0 = unlimited |
| `OPENAI_INPUT_TPM` | 0 | optional client-side limit for OpenAI (paid tiers are large) |
| `VISION_GATE` | auto | `auto` (image only for visual questions), `always`, `never` |

## Project layout
```
server/
  main.py              FastAPI app, /ws endpoint, provider wiring
  session.py           per-connection wiring: reader, audio pipeline, outbound writer
  protocol.py          binary framing
  config.py            all tunables
  metrics.py           per-turn timelines, JSONL log, percentiles
  audio/vad.py         Silero (ONNX) + energy VAD, turn-taking segmenter
  asr/                 Deepgram streaming ASR, mock
  vision/              keyframe selector, visual buffer + mosaic, vision service
  llm/                 Groq streaming client, mock
  tts/                 Deepgram streaming TTS with a warm spare socket, mock
  pipeline/            turn manager (actor), response run, sentence chunker
web/                   browser client (AudioWorklet capture, gap-free player, dashboard)
bench/                 benchmark client, VAD + vision benchmarks, assets, results
tests/                 pytest suite
```

## Recording the demo video (about 3 minutes)
1. Show the terminal starting the server with `providers=live`, then open the page and click Start.
2. **Visual Q&A:** hold up an object ("What am I holding?"), then something with text ("What
   does this say?"). Point at the TTFAB number and the stage bar after each answer.
3. **Visual memory:** show an object, put it away, then ask "What did I just show you?".
   Point at the keyframe strip.
4. **Barge-in:** ask for a long explanation and interrupt mid-sentence. Show the barge-in line
   (detect / cancel / stop times).
5. **False interruption:** cough while it speaks. It pauses, then resumes.
6. End with `python -m bench.run_bench --runs 3` output and the VAD/vision tables.

## Limitations
- Latency depends on the network path to Groq and Deepgram, and on the free tier. Groq
  answered text in ~80 ms and image questions in ~350 ms from India; Deepgram's EU region was
  faster than the US one. REPORT.md §6 has the measured live numbers.
- On Groq's free tier alone the agent can answer about three image questions per minute and
  runs out of daily quota after roughly 100 image questions. Beyond that it answers without
  the image or says it is rate limited; an explicitly configured backup can help, but every provider still has its own limits. Gemini also has free-tier project quotas.
- The semantic endpoint check is a text heuristic (punctuation + continuation words). An
  audio-based end-of-turn model such as Pipecat's Smart Turn v3 would be the next step.
- Benchmark speech is synthetic (TTS voices), and the scenes are synthetic shapes with exact
  ground truth. The live webcam demo covers real-world conditions.
