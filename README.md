# Real-Time Multimodal Voice Agent

A streaming voice assistant that **watches your webcam and listens to your microphone at the
same time**, reasons over both with a vision-language model, and **talks back with streamed
speech**. You can **interrupt it at any moment**.

- **Event-driven pipeline** in one Python process: FastAPI WebSocket → Silero VAD → Deepgram
  streaming ASR → keyframe-filtered vision → Groq VLM (Qwen-VL) → Deepgram Aura streaming TTS.
- **Latency optimization** uses budget-aware text speculation during pauses,
  eager endpointing, warm connections and clause-level TTS streaming. Visual turns use fresh evidence after commit.
- **Barge-in**: priority interrupts cancel response tasks and stop scheduled browser audio.
  Wordless "interruptions" (coughs) resume the answer, and early endpoints re-open the turn.
- **Measurable**: every turn is logged with a per-stage timeline. Benchmarks for TTFAB,
  visual-verbal accuracy, barge-in, VAD precision and frame filtering are included.

The design, the experiments and the results are in **[REPORT.md](REPORT.md)**.

**Readiness:** the live <500 ms target is not met in the retained evidence, and actual
audio-device stopping within 150 ms is not yet verified. Mock benchmarks are simulations.
See [SUBMISSION.md](SUBMISSION.md) for every requirement, the three required deliverables,
remaining acceptance work and portal details to confirm.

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

For live mode, configure keys in `.env` (created from `.env.example`) only where the account
has a no-charge allowance consistent with your budget. Key creation does not make a service unlimited or free:

| key | where | used for |
|---|---|---|
| `GROQ_API_KEY` | https://console.groq.com/keys | vision-language model (`qwen/qwen3.8-27b`) |
| `GEMINI_API_KEY` | https://aistudio.google.com/api-keys | Gemini replacement for reasoning and camera understanding (`gemini-3.5-flash-lite`) |
| `DEEPGRAM_API_KEY` | https://console.deepgram.com | streaming speech-to-text (`nova-3`) and TTS (`aura-2`) |
| `OPENAI_API_KEY` *(optional, potentially billable)* | https://platform.openai.com/api-keys | backup or main vision-language model (`gpt-4.1-mini`); leave disabled for a no-paid-services submission |

An optional dual-provider configuration tries Groq first and OpenAI on eligible failures
before any text is spoken. This does not guarantee availability and is not needed for the
user's no-paid-services configuration; use `LLM_PROVIDER=groq` to select Groq alone.

```powershell
.\.venv\Scripts\python -m server.main
```

Open http://127.0.0.1:8000, click **Start** and allow camera and microphone. **Use headphones**
so the agent does not hear itself. Only one tab can talk to the agent at a time: opening a
second tab takes over and the first one stops, so you never hear two voices.

The page uses an Apple-inspired interface with system typography, semantic light/dark colours,
an uncluttered camera preview, and a conversation panel. **Session Details** reveals latency,
visual memory, provider information, and camera settings. The evidence thumbnail shows the
actual frame used for an answer, rather than an unrelated earlier keyframe.

### Camera questions

The setup scripts now install MediaPipe and download two small, checksum-verified models
(about 13 MB combined) into `models/`. To add them to an existing installation:

```powershell
.\.venv\Scripts\python -m pip install -r requirements-dev.txt
.\.venv\Scripts\python scripts/download_vision_models.py
```

- **Finger counts** use local hand landmarks and joint geometry, supporting either hand and
  mirrored views. Keep raised fingers clearly visible and separated.
- **Shirt colours** use a detected torso region and its dominant colour. Mixed patterns,
  occlusion, poor light, and missing shoulders can make a local result uncertain.
- Successful local checks go through the same TTS and playback queue as other answers and
  consume no image/LLM API tokens. They do not start a second assistant voice.
- Other visual questions, or uncertain local checks, use the configured VLM when its quota permits.
- Present-tense questions use the freshest camera frame, even for small changes that the
  keyframe filter did not retain. Historical questions can still use the selected frame history.
- Visual questions do not run speculative image requests. This preserves image quota and avoids
  answering from a frame captured before the user finished showing their hand or object.
- Missing or stale frames and exhausted quotas produce an explicit status/notice. The system
  no longer silently asks a text-only model to answer a question that requires camera evidence.

The local path removes the cloud image quota for the two supported checks; speech recognition
and synthesis still use the existing configured services. Groq has free-tier limits, Deepgram
uses its account allowance or trial credits, and the optional OpenAI adapter may incur charges.
These services are not an unlimited, entirely offline stack. No additional paid provider is
required by the camera fixes.

### Interface and playback checks

The design follows [Apple Design Skill](https://github.com/dickwu/apple-design-skill), with
attribution in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). It follows the system appearance,
supports keyboard focus and reduced motion/transparency, and keeps camera colours unfiltered.
Controls remain usable at narrow widths. All interface icons are inline custom SVGs; no Apple
fonts, SF Symbols, or external font/icon services are loaded.

```powershell
.\.venv\Scripts\python -m pytest -q
node --test tests/test-playback.cjs
```

The browser playback tests cover duplicate packets, sequential chunks, superseded responses,
late audio after interruption, and stale resume events. Backend tests cover fresh versus stale
frames, local answers under exhausted image quota, uncertain detector fallback, and visual
requests retaining their evidence.

**No keys?** Explicitly select **mock mode** (`PROVIDERS=mock`). The real VAD, vision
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
   budget-permitting **speculative text response** on the transcript so far and hold its
   audio back. Visual turns skip speculation and select fresh evidence at commit.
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
Image payloads are expensive relative to the configured token allowance; the budget uses
an estimated image cost corrected by observed usage. The pipeline uses these techniques:
- **Cheap features.** Each frame is decoded at 1/8 scale in the DCT domain (measured feature
  cost is recorded by the offline benchmark, separately from full image/inference work).
- **Local change detection.** We compare luminance and colour on an 8×6 grid and look at the
  two most-changed cells. This ignores noise, exposure flicker and camera shake, but catches
  small objects and colour-only changes.
- **Settle wait.** During motion we wait for the scene to settle and keep the sharpest frame.
  Brief events are kept too.
- **Mosaic.** For temporal questions, the current view and a selected earlier keyframe can
  be tiled into **one** labelled image ("4.2s ago | now"). Current-only questions use the
  freshest frame. Mosaic reduces image payload count while reducing per-tile detail.
- **Vision gate.** The image is attached only when the question looks visual ("what colour…",
  "what am I holding", "read this"). "Tell me a joke" goes text-only, saving image
  prompt tokens and prefill work. Provider timings depend on the actual run. `VISION_GATE=always`
  turns this off.

### Rate limits (free tier)
The development configuration uses a 7,000 input-token/minute estimate and has encountered
daily provider limits. Actual allowances vary by account/model. The server keeps a token
bucket corrected with real `usage` and with supported 429 responses. Other clients using
the same key may consume shared allowance. With it:
- a speculative answer starts only if the budget would still cover the real answer after a
  miss;
- supported local camera checks can answer without image API tokens; otherwise a visual
  question without image budget receives an explicit notice, not a blind text-only guess;
- once the daily quota is used up, images and speculation stop until Groq's retry time;
- with `OPENAI_API_KEY` set, a limited Groq request is re-sent to OpenAI before any word is
  spoken (`server/llm/fallback.py`), and Groq is skipped until its back-off ends;
- if every provider still refuses, the agent *says* it is rate limited instead of staying
  silent.

---

## Benchmarks

Use an **isolated mock server on port 8001**, so the benchmark cannot take over your live
app session. In a separate terminal, set `PROVIDERS=mock`, `PORT=8001` and `LLM_INPUT_TPM=0`,
then run `python -m server.main`. From another terminal:

```powershell
.\.venv\Scripts\python -m bench.run_bench --url ws://127.0.0.1:8001/ws --runs 3 --check
.\.venv\Scripts\python -m bench.run_bench --url ws://127.0.0.1:8001/ws --runs 1 --bargein --check
.\.venv\Scripts\python -m bench.bench_vad                       # VAD precision under noise (offline)
.\.venv\Scripts\python -m bench.bench_vision                    # frame filtering vs baselines (offline)
```

- `bench.run_bench` is a headless client. It speaks the same protocol as the browser and sends
  recorded questions in **real time** while showing synthetic scenes with known answers (red
  circle, the word BANANA, three squares, …). It measures first-audio arrival from the last
  energy-positive input frame sent, a 32 ms speech-end proxy. It does not render audio:
  interruption ACKs and playback duration are simulated. Keyword + vision presence is a
  quality proxy requiring manual review; mock answers are ungraded.
- Live servers are refused before opening a session unless `--allow-live` is explicit.
  Live tests consume provider quota/credits and replace the server's existing active session.
  Run them only with an allowed account/configuration. Use the manual acceptance plan for
  real visual accuracy and audible-stop validation.
- Artifacts include source/asset hashes, environment and counts of failures/notices/missing
  audio. The under-500 ms rate uses all attempted cases; errors are not silently removed.
  `--check` detects missing response/interrupt evidence; it does not enforce latency or accuracy.
- The assets are in `bench/assets`. Regenerate them with `python -m bench.make_assets --tts sapi`
  (Windows voices, offline) or `--tts deepgram`.
- Every live turn is also appended to `metrics/session-*.jsonl` (including transcript text;
  review before sharing). `GET /api/metrics/summary` returns p50/p90/p95 with measurement
  definitions. Server TTFAB measures audio enqueue; playback ACKs are not acoustic timings.
- Curated synthetic/historical artifacts are indexed in [evidence/README.md](evidence/README.md).

## Tests
```powershell
.\.venv\Scripts\python -m pytest -q
node --test tests/test-playback.cjs
```
The current audit passed 82 Python tests and 5 player tests, covering:
- chunker and think-tag filtering;
- LLM clients against a fake HTTP server: streaming, rejected fields, daily vs per-minute
  limits, no-credit errors, Groq → OpenAI failover;
- token budget, vision gate, degradation, echo guard, one active session;
- VAD state machine and barge-in profile;
- keyframe filter: noise, flicker, shake, colour changes, mosaic;
- turn manager: speculation hit/cancel, mocked interruption timing, false endpoint, wordless-interruption resume;
- fresh/stale camera evidence, supported local checks and quota/uncertainty handling;
- honest metric populations, zero/negative/missing timings and live-benchmark safety;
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
| `LLM_INPUT_TPM` | 7000 | local Groq input-token budget per minute; 0 disables this local cap, not provider limits |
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

## Recording the demo video

Use [docs/DEMO_SCRIPT.md](docs/DEMO_SCRIPT.md) for a suggested 3-5 minute recording showing
both simulation and real task execution. The PDF does not prescribe a video duration.
Complete [docs/MANUAL_ACCEPTANCE.md](docs/MANUAL_ACCEPTANCE.md) first and distinguish actual
measurements from protocol-only or simulated results.

## Limitations
- Historical live latency exceeded the target; [REPORT.md](REPORT.md) includes sample counts,
  failure rates and stage definitions. Current-camera latency and accuracy need live evaluation.
- Cloud limits vary by account and model. Local checks cover finger count and shirt colour,
  not arbitrary visual questions. A permanently free live ASR/TTS path is still an open requirement
  for this user's budget; a trial allowance is not an unlimited free service.
- Some audio/output/provider queues and total text input remain unbounded. Stress testing
  and explicit overload/context policies are needed before claiming long-session robustness.
- The semantic endpoint check is a text heuristic (punctuation + continuation words). An
  audio-based end-of-turn model such as Pipecat's Smart Turn v3 would be the next step.
- Benchmark speech and scenes are synthetic. A recorded and manually graded webcam/microphone
  evaluation is still needed to establish real-world behaviour.
