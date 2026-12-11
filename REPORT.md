# Report: Real-Time Multimodal Voice Agent

**Goal:** a streaming assistant that hears the microphone and sees the webcam continuously,
answers with streamed speech starting **< 500 ms after the user stops talking (TTFAB)**, and
stops within **150 ms** when the user interrupts.

**Result in one paragraph.** The four phases are implemented as decoupled asyncio stages behind
a single WebSocket. The latency budget is attacked in four ways:
- *ending the turn earlier* (semantic eager endpointing);
- *starting the work before the turn ends* (speculative VLM + TTS during the user's pause,
  audio held until commit);
- *removing set-up costs* (pre-warmed HTTP/TLS and TTS sockets);
- *making the first sound smaller* (first-clause TTS chunking).

Measured results:
- **Barge-in:** the server cancels generation in **< 1 ms** after detection, and the client
  stops playback **~1.4 ms** after detection. From the first frame of the user's interrupting
  voice to the stop command, it takes **~96 ms** (p95 103 ms), most of which is the
  deliberate 64–96 ms VAD confirmation window.
- **Vision:** the keyframe filter keeps **3.3 %** of camera frames with **100 %** recall of
  visual events. It needs 3× fewer images than 0.5 fps sampling and 6× fewer than 1 fps for
  the same recall, at 0.7 ms CPU per frame.
- **VAD:** Silero VAD reaches **F1 0.94–0.97** from clean audio down to 5 dB SNR, with
  0 false starts.
- **TTFAB:** with the pipeline's own overheads measured and the models' timings simulated,
  client TTFAB is **mean 463 ms, median 454 ms** (85 % of turns < 500 ms). Live numbers with Groq + Deepgram are in §6 and depend on the
  network path to the providers.

**Requirement map.**

| requirement | where | status |
|---|---|---|
| webcam + mic streamed to the server over one connection | `web/app.js`, `server/session.py` | done |
| VAD with low false starts under noise | `server/audio/`, §2 | F1 0.94–0.97, 0 false starts |
| keyframe filtering / token optimisation | `server/vision/`, §3 | 3.3 % of frames kept, 100 % event recall |
| streamed ASR → VLM → TTS with sentence chunking | `server/pipeline/`, §4 | done |
| TTFAB < 500 ms | §6 | met with simulated model timings (mean 463 ms); live from India on free tiers ~0.8–1.2 s, explained in §6 |
| barge-in < 150 ms | §5 | ~96 ms voice onset → stop (p95 103 ms); server cancel < 1 ms |
| one coherent voice, robust to limits | §6b | single active session, Groq → OpenAI failover, spoken notices instead of silence |
| reproducibility | §9, CI | 38 tests; CI also builds the Docker image and runs an end-to-end benchmark inside it |

---

## 1. System overview

```
Browser ── one WebSocket ──► Server (Python 3.12, FastAPI, asyncio)
  mic  : AudioWorklet, 48 kHz -> 16 kHz int16, 32 ms frames      (0x01)
  cam  : canvas -> JPEG q0.7, 4 fps, skipped under backpressure   (0x02)
  out  : TTS PCM 24 kHz with (turn_id, seq) header                (0x10)
  ctrl : JSON (state, transcript, metrics, interrupt, resume, ping/pong)
```

| stage | component | runs on |
|---|---|---|
| VAD | Silero VAD v5 (ONNX, 0.13 ms / frame) + hysteresis segmenter | CPU, event loop |
| ASR | Deepgram `nova-3` streaming, `Finalize` on pause | cloud, persistent WS |
| Vision | local-change keyframe selector + visual buffer + mosaic | CPU, 1 worker thread |
| Reasoning | Groq `qwen/qwen3.8-27b` (vision), streaming, thinking disabled | cloud, warm HTTP/1.1 pool |
| TTS | Deepgram `aura-2` streaming WS, one socket per response from a warm spare | cloud |
| Orchestration | `TurnManager` actor + `ResponseRun` (LLM → chunker → TTS) | event loop |

The cloud providers were chosen for a concrete reason. The development laptop has no GPU, and
running a VLM plus ASR plus TTS locally on CPU cannot approach 500 ms. All providers sit
behind small interfaces (`ASRStream`, `stream()`, `TTSEngine`) with **mock implementations**,
so the whole system runs and is tested offline.

## 2. Phase 1: streaming ingestion and VAD

**Transport.** A single WebSocket with a 1-byte kind prefix keeps audio, video and control in
order on one connection, which makes it simple to measure. Robustness features:
- **Backpressure at both ends.** The browser drops camera frames (never audio) when
  `ws.bufferedAmount > 256 KB`. The server's vision queue holds 2 frames and drops the oldest,
  so fresh frames win. Drops are counted in `dropped_backpressure`.
- **The reader never blocks.** Audio and video are queued to their own tasks, and heavy
  vision work is on a separate thread. Malformed control messages are logged and ignored.
- **Reconnects.** The browser reconnects with exponential backoff and keeps capturing. The
  Deepgram ASR socket reconnects with backoff and sends `KeepAlive` while idle. TTS sockets
  are refreshed before they go stale.
- **Liveness.** A ping/pong every 2 s shows the RTT in the UI.

**VAD.** Silero VAD v5 runs through `onnxruntime` with its recurrent state and 64-sample
context carried across frames, at **0.13 ms per 32 ms frame**. The pip package is installed
with `--no-deps`, so torch is not needed. A deterministic segmenter counts *audio frames*, not
wall-clock time, and turns probabilities into events:

| event | rule (defaults) | used for |
|---|---|---|
| START | p ≥ 0.5 for 64 ms (p ≥ 0.7 for 96 ms while the agent is audible) | new turn / barge-in |
| PAUSE | 160 ms below 0.35 (hysteresis) | ASR Finalize + speculative response |
| EAGER | 256 ms of silence | commit if the transcript looks complete |
| RESUME | speech again after PAUSE | cancel speculation |
| END | 480 ms of silence | commit unconditionally |

Audio is **gated**: only speech, plus a 320 ms pre-roll, is streamed to the ASR. This saves
ASR cost and gives clean utterance boundaries.

**Precision benchmark** (`bench/bench_vad.py`). Ten spoken utterances were shuffled into
streams with random 0.6–2.5 s pauses (2 shuffles per condition, 20 utterances), with noise
mixed in at fixed SNR. Frame labels come from the clean speech energy.

| condition | VAD | precision | recall | F1 | utterances detected | false starts | onset detect |
|---|---|---|---|---|---|---|---|
| clean | **Silero** | 0.964 | 0.977 | **0.971** | 20/20 | 0 | 64 ms |
| clean | energy | 0.849 | 1.0 | 0.919 | 20/20 | 0 | — |
| white 10 dB | **Silero** | 0.941 | 0.964 | **0.952** | 20/20 | 0 | 64 ms |
| white 10 dB | energy | 0.34 | 1.0 | 0.508 | 0/20 | 0 | — |
| white 5 dB | **Silero** | 0.937 | 0.966 | **0.952** | 20/20 | 0 | 64 ms |
| pink 5 dB | **Silero** | 0.917 | 0.967 | **0.942** | 20/20 | 0 | 64 ms |
| pink 5 dB | energy | 0.34 | 1.0 | 0.508 | 0/20 | 0 | — |
| keyboard clicks 0 dB | **Silero** | 0.96 | 0.95 | **0.955** | 20/20 | 0 | 72 ms |
| keyboard clicks 0 dB | energy | 0.645 | 1.0 | 0.784 | 20/20 | 1 | — |

Under steady noise the energy VAD sees "speech" everywhere, so it never ends a segment. Silero
stays above 0.94 F1 everywhere, with no false starts. The 2–4 "splits" per 20 utterances are
the two-sentence utterance being segmented at its sentence break, which is correct behaviour
(the full table is in `bench/results/vad_precision.json`).

## 3. Phase 2: dynamic visual buffering and token optimisation

**Cost model.** On Groq, one image is ~2,048 prompt tokens regardless of size. Sending every
frame of a 3 s utterance at 5 fps would cost ~30k tokens per turn, and even 1 fps sampling
would cost ~123k image tokens per minute.

**Filter design (`server/vision/keyframes.py`):**
1. **Two-tier decode.** Every frame is decoded at 1/8 scale in the DCT domain (`Image.draft`).
   A 64×48 luminance signature, normalised for exposure and contrast, plus two opponent-colour
   channels, take **~0.7 ms**. Only kept frames are fully decoded (358 of 390 frames are never
   fully decoded).
2. **Local change metric.** The signature is split into an 8×6 grid and we score the mean of
   the 2 most-changed cells, the larger of luminance and colour. Measured on the benchmark
   stream:
   - nuisances (noise, ±8 % exposure flicker, ±3 px shake) score ≤ 0.047;
   - the smallest real event (a card) scores 0.116, and large objects 0.57–0.70.

   A global mean difference cannot make this separation: a card scored the same as camera
   shake (0.016). An early version also missed colour-only changes (red ↔ blue have similar
   luminance), which is why the colour channels were added.
3. **Settle-then-pick.** A change opens a candidate window. We commit once motion drops below
   the threshold (otherwise blurred mid-motion frames would be kept), or after 600 ms. If the
   scene reverts after ≥ 200 ms, the brief event is still kept. A static scene is refreshed
   every 15 s.

**Benchmark** (`bench/bench_vision.py`). A 78 s synthetic stream at 5 fps has exact ground
truth. It contains 11 visual events: objects placed and removed, a card flashed for 0.6 s, a
ball held up for 1 s, and a colour-only swap. It also contains nuisances: noise, exposure
flicker, camera shake, motion blur, and a 20 s static stretch.

| strategy | frames kept | keep ratio | event recall | redundant | blurry kept | image tokens / min |
|---|---|---|---|---|---|---|
| every frame | 390 | 100 % | 1.0 | 379 | 12 | 614,400 |
| uniform 1 fps | 78 | 20 % | 1.0 | 67 | 2 | 122,880 |
| uniform 0.5 fps | 39 | 10 % | 1.0 | 28 | 2 | 61,440 |
| naive frame-diff > 0.005 | 69 | 17.7 % | 1.0 | 58 | 12 | 108,701 |
| naive frame-diff > 0.01 | 40 | 10.3 % | 0.727 | 30 | 12 | 63,015 |
| naive frame-diff > 0.02 | 20 | 5.1 % | 0.545 | 12 | 12 | 31,507 |
| **ours** | **13** | **3.3 %** | **1.0** | 2 (planned refreshes) | 1 | **20,480** |

**Per-turn selection** (`server/vision/buffer.py`). The VLM receives the freshest view plus the
most salient earlier keyframe from the utterance window (highest change score). In `mosaic`
mode these are tiled into **one** labelled image ("4.2s ago | now") with a caption that says
which tile is current. That gives temporal grounding (the "what did I show you before?" test
case) for **2,048 tokens instead of 4,096** (`multi`) or ~30,000 (all frames). Selection and
encoding run during the speculative phase, off the critical path, and are cached.

## 4. Phase 3: pipelined streaming inference

The latency budget from the end of speech to the first audio byte, and what each technique
removes:

| cost | naive sequential pipeline | this system |
|---|---|---|
| deciding the user is done | fixed 500–800 ms silence | 256 ms if the transcript is complete (semantic eager endpoint), else 480 ms |
| ASR final transcript | wait for endpointing | `Finalize` at 160 ms; usually back before commit |
| VLM time-to-first-token | after commit | **starts at 160 ms of silence** (speculative), overlapping the endpoint wait |
| TTS first byte | after the full LLM reply | first clause (≥ 18 chars) streamed to a pre-opened socket |
| connection set-up | TLS per request | pooled keep-alive HTTP + warm-up on speech start; a spare TTS socket |

**Speculation.**
- At PAUSE the response starts on the current transcript, and its audio is **held**.
- If the user resumes, the run is cancelled (no audio ever leaves the server).
- At commit, if the final transcript equals the speculated one (normalised), the held audio is
  released instantly. Otherwise the run restarts.
- Speculation is capped at 3 attempts per turn to protect the provider's rate limits (the
  same idea as LiveKit's `preemptive_generation` retry cap).

**Semantic eager endpointing.** If the final transcript ends in sentence punctuation and not in
a continuation word ("and", "the", "um", …), the turn ends at 256 ms instead of 480 ms. When
this is wrong (the user continues within 1.5 s, before the answer is really audible), the
system treats it as a **continuation**: the answer is withdrawn and the new words are merged
into the same turn, instead of producing two half-turns.

**Chunking.** The first chunk is cut at the first clause boundary ≥ 18 chars, and later chunks
are whole sentences. Decimals ("3.5") and abbreviations ("e.g.") are not split. Markdown and
any `<think>` reasoning are stripped even when the tags are split across tokens.
`reasoning_effort="none"` disables Qwen3 thinking, with an automatic retry without the field
if a model rejects it.

**Conversation context.**
- The history keeps the last 6 exchanges as text. Images are re-selected every turn rather
  than accumulated, which keeps prompts small.
- After a barge-in, the assistant's history entry is truncated to what the user actually
  heard. This is estimated from the client-reported played milliseconds and per-chunk audio
  boundaries, then marked "[interrupted by the user]".

**Measurement method.** `bench/run_bench.py` is a headless client using the real protocol.
- It streams recorded questions **in real time** (32 ms per frame) while sending scene images
  at 4 fps.
- **Client TTFAB** = arrival of the first TTS audio byte − the moment the question's last
  voiced frame was sent. This includes the VAD hangover, both network directions and every
  server stage.
- The server also logs a per-stage timeline for every turn (`metrics/*.jsonl`).
- **Visual-verbal accuracy:** each of the 9 questions has a synthetic scene with one correct
  answer (colour, word, count, shape, number, direction, sign text, and one temporal question
  whose answer is only in an *earlier* frame). The spoken answer is checked for the expected
  keyword.

## 5. Phase 4: interruption handling (barge-in)

1. While the agent is audible, the VAD uses a stricter profile (p ≥ 0.7 for 96 ms) so echo or
   noise does not trigger it. Browser AEC is on; headphones are recommended.
2. On START the **client is told first**: the `interrupt` message uses a priority lane that
   overtakes queued audio. The player stops every scheduled buffer at once, and the outbound
   writer drops any remaining audio of that turn.
3. Then the LLM HTTP stream is closed (generation stops) and the turn's TTS socket is dropped.
   Each response has its own TTS socket, so no stale audio can leak into the next turn.
4. **False interruptions.** If the interrupting sound produces no words (a cough, a door), the
   client resumes the unplayed buffered audio within a 3 s window, as LiveKit's
   `resume_false_interruption` does.

| barge-in metric (ms, 18 interruptions) | mean | p50 | p95 |
|---|---|---|---|
| client: onset of interrupting speech → `interrupt` received | 96.1 | 100.4 | 103.2 |
| server: onset → VAD barge-in decision | 60.3 | 66.5 | 69.6 |
| server: decision → LLM + TTS cancelled | 0.1 | 0.1 | 0.3 |
| server decision → client playback stopped (ack) | 1.3 | 1.2 | 1.9 |

`server_cancel` and `detect→client stop` are well under the 150 ms target. The
onset→stop-command figure includes the deliberate VAD confirmation window and is still under
150 ms. Audio already inside the browser's output buffer adds a few ms of device latency.

## 6. TTFAB results

**Pipeline overhead (mock providers, 27 turns).** Mock mode replaces the three cloud models
with stand-ins of realistic timing (ASR finalize 60 ms, LLM first token 180 ms, TTS first byte
90 ms). Everything else is real: VAD on recorded speech, vision, speculation, chunking and
transport. This isolates the system's own contribution.

| metric (ms) | n | mean | p50 | p90 | p95 | min | max |
|---|---|---|---|---|---|---|---|
| **TTFAB, client-measured** (end of speech → first audio byte) | 27 | **463.2** | **453.9** | 511.4 | 521.8 | 415.8 | 537.2 |
| TTFAB, server-measured | 27 | 437.7 | 433.8 | 467.6 | 480.1 | 384.8 | 487.4 |
| endpoint wait (end of speech → turn committed) | 27 | 281.8 | 253.4 | 358.8 | 480.2 | 222.1 | 487.4 |
| ASR finalize | 27 | 57.4 | 62.8 | 64.8 | 65.2 | 34.1 | 69.1 |
| LLM time to first token (mock) | 27 | 174.7 | 175.8 | 191.2 | 191.7 | 155.5 | 192.2 |
| TTS time to first byte (mock) | 27 | 87.7 | 88.4 | 101.2 | 101.5 | 66.1 | 101.8 |
| LLM start after end of speech | 27 | 168.5 | 172.5 | 189.3 | 190.2 | 140.9 | 192.9 |

- 85 % of turns under 500 ms client-side; speculation hit rate 100 %; median prompt 2,248 tokens
  (one mosaic image + text).
- The turns above 500 ms are those where the transcript did not look complete, so the system
  waited for the full 480 ms hangover (endpoint wait p95 = 480 ms). This is the trade-off for
  not cutting users off mid-sentence. Lowering `VAD_END_MS` to 400 moves p95 under 500 ms at
  the cost of more false endpoints.
- About 170 ms of the budget is the simulated LLM first token. With mock timings, the server
  adds roughly 440 − (ASR 57 + LLM 175 + TTS 88) ≈ 120 ms of its own, almost all of it the
  deliberate 160 ms pause-to-speculate wait that overlaps the endpoint wait.
- A barge-in run (18 turns) gave the same TTFAB (mean 470, p50 456).

**Live providers (Groq + Deepgram, free tiers, measured from India, 11 Dec 2026).**
Measured per stage, with direct probes and 18 benchmark turns:

| stage (ms) | measured | note |
|---|---|---|
| ASR finalize → final transcript | p50 170 (152–215) | Deepgram **EU** endpoint; the US endpoint measured 390–480 |
| endpoint wait (end of speech → commit) | p50 ~350 | eager commit as soon as the final transcript arrives |
| VLM first token, text only | 100–160 | Groq answers text fast from here |
| VLM first token, with one image | 340–480 | the image adds ~250–300 ms of prefill |
| TTS first byte | 200–280 | Deepgram **EU**; the US endpoint measured ~320 |
| **TTFAB, client-measured** | **~0.8–0.86 s text, ~1.0 s with image** | without speculation (see below) |

**Benchmark run with images (9 questions, 40 s apart, `bench-20261211-214755-live.json`).**
A browser tab was also connected for part of the run, and the account reached Groq's
**daily** free limit (200,000 tokens/day) during question 7.

| metric (ms) | n | mean | p50 | p90 | min | max |
|---|---|---|---|---|---|---|
| TTFAB, client-measured | 6 | 1182 | 1165 | 1524 | 663 | 1602 |
| endpoint wait | 6 | 367 | 337 | 449 | 309 | 501 |
| ASR finalize (EU) | 6 | 174 | 165 | 204 | 152 | 223 |
| VLM first token | 6 | 555 | 486 | 902 | 122 | 931 |
| TTS first byte (EU) | 6 | 252 | 266 | 286 | 203 | 288 |

- Visual answers: 5 of the 6 answered questions had the image. Four of those were right (red
  circle, BANANA, triangle, 42) and one was wrong (five squares instead of three). The other
  answered question had no image, so the model asked to repeat.
- Speculation hit 2 of 9 times.
- The last 3 questions got no answer:
  - Groq refused every request (daily limit reached);
  - Deepgram refused new speech connections (HTTP 429) while two sessions were open.

  Both are now handled: the budget ignores daily-limit figures, and a refused speech socket is
  retried with back-off. A daily limit can only be fixed by waiting or by a paid tier.

Visual answers were correct when the image was sent ("The circle in front of you is red",
"The number on the screen is 42", "The star is green", "It says STOP"). One count was
wrong ("five" blue squares instead of three).

**Why live TTFAB is above 500 ms here, and what would fix it:**
- **The provider stages alone exceed the budget for image questions.** VLM first token with an
  image (~400 ms) plus TTS first byte (~250 ms) is ~650 ms, before any endpointing. Text-only
  turns come out at ~0.8 s.
- **The free tier disables speculation most of the time.** Groq allows ~7,000 input tokens per
  minute, and one image costs ~1,800 tokens. A speculative image request plus a possible retry
  needs ~4,200 tokens available, so the budget logic (§6b) usually waits for the commit
  instead. With speculation, the VLM call would start ~190 ms earlier (at 160 ms of silence
  instead of ~350 ms). Mock mode (100 % hit rate) shows this is where the system gets under
  500 ms.
- **Levers, in order of impact:**
  1. a paid tier or a higher rate limit, so speculation is always on;
  2. Groq's own TTS (Orpheus), co-located with the VLM (it needs the terms accepted in the
     Groq console);
  3. a server next to the providers instead of a laptop in India.

To reproduce, close every browser tab (they share the same token budget), then run:
`python -m bench.run_bench --runs 1 --gap 40`

### 6b. Rate limits and robustness (added after the first live run)
The first live run on the free tier failed in a way mock mode could not show. Speculative
image requests used up the 7,000 tokens/min budget, and the committed answers got HTTP 429.
**The agent went silent on 8 of 9 questions.** Fixes, each covered by a test in
`tests/test_budget.py`:
- **Token bucket.** It mirrors Groq's input-tokens-per-minute meter, which refills
  continuously (a 429 saying "Used 5,826 … try again in 9.0 s" matches the refill rate
  exactly). It is corrected with the real `usage` and synced from the "Used" figure in any
  429, so other tabs using the same key are accounted for.
- **Budget-aware speculation.** A speculative run starts only if the budget would still
  cover the real answer after a miss.
- **Vision gate.** The image is attached only to questions that look visual: about 300
  tokens instead of 2,100 for "tell me a joke", and a faster first token.
- **Graceful degradation.** If an image does not fit, the model answers from text and is
  told why. If the provider still refuses, the agent speaks a one-line notice. It never goes
  silent.
- **Echo guard.** Live testing on laptop speakers showed the agent "interrupted" by its own
  voice (transcripts like "Deloitte is a global…", repeating its previous answer). An
  interruption whose transcript is mostly a contiguous run of what the agent was saying at
  that moment is now ignored, and playback resumes. Headphones are still recommended.
- **Daily quota.** The 200,000 tokens/day limit ran out during testing. A daily 429 now stops
  image requests and speculation until Groq's retry time, and the model is told it cannot
  see the camera so it says so honestly. A parser bug read "try again in 1m30s" as 30 s; it
  now handles minutes and hours.
- **One voice.** A user heard two voices at once. A second click on Start while the camera
  was still opening had created a second socket and server session in the same page, and both
  answered. Now Start runs once, a page never holds two sockets, the server keeps one active
  session (a newer tab takes over and the old one is muted and told why, without
  reconnecting), and the player never plays two answers at once (`test_second_connection_replaces_the_first`).
- **Provider failover.** `server/llm/fallback.py` puts Groq first (fastest first token) and
  OpenAI second. A request goes to OpenAI when Groq is known to be limited (a recent 429, its
  daily quota, or too little per-minute budget for an image turn), and a Groq 429 *before any
  text* re-sends the same request to OpenAI, so the user hears one answer instead of an
  apology. OpenAI images go with `detail=low`, which costs far fewer tokens than on Groq and
  loses nothing, because keyframes are already ≤ 512 px. Each turn records which model
  answered. A bad key or no credit is reported as such, not as a rate limit.

**Regression check after these changes (mock providers, 27 turns with barge-in, 11 Dec 2026):**
client TTFAB mean 478 ms / p50 486 ms (78 % < 500 ms), speculation hit rate 100 %, barge-in
voice onset → interrupt mean 95 ms / p95 106 ms, server cancel 0.1 ms. This matches the
original run within mock-timing jitter. Note: a `.env` written for live use had been
applying the 7,000 tokens/min limit to mock mode too (mean 624 ms, speculation skipped); the
limit now applies to live providers only.

## 7. Design decisions and trade-offs

| decision | why | cost |
|---|---|---|
| cascaded ASR → VLM → TTS rather than a speech-to-speech model | every stage is observable and swappable, and the VLM can see images | more hops, so latency must be engineered (§4) |
| WebSocket rather than WebRTC | one ordered channel, easy to measure and debug, works through any proxy | no built-in jitter buffer or AEC; browser AEC + a client playout queue are used instead |
| speculative audio held, not played | instant release on commit with no risk of talking over the user | wasted LLM/TTS calls when speculation misses (capped at 3) |
| text heuristic for end-of-turn | zero latency, no model download | less accurate than audio-based models (Smart Turn v3); mitigated by turn continuation |
| mosaic of keyframes | temporal context at one image's token cost | lower resolution per tile |
| one TTS socket per response | cancellation is just "drop the socket" | one connect per turn, hidden by the warm spare |

## 8. What I would do next
- Replace the text heuristic with an audio end-of-turn model (Pipecat Smart Turn v3, BSD
  licensed, ONNX).
- Deepgram Flux (turn detection inside the recogniser) to remove the separate Finalize round trip.
- Deploy the server next to the providers and measure the network share of TTFAB separately.
- Measure OpenAI's first token from India against Groq's on the same benchmark, and route
  per turn by measured latency rather than a fixed order.
- Add question-aware frame selection: weight keyframes by similarity to the question
  (e.g. a CLIP score), following the keyframe/key-token selection literature (KTV,
  StreamingTOM).

## 9. Reproducing everything
```powershell
.\scripts\setup.ps1                                  # deps + tests (38 pass)
.\.venv\Scripts\python -m bench.bench_vad            # §2 table
.\.venv\Scripts\python -m bench.bench_vision         # §3 table
$env:PROVIDERS="mock"; .\.venv\Scripts\python -m server.main   # in one terminal
.\.venv\Scripts\python -m bench.run_bench --runs 3 ; .\.venv\Scripts\python -m bench.run_bench --runs 2 --bargein
```
Raw results are written to `bench/results/`.

### References (state of the art consulted)
- LiveKit Agents: preemptive generation and turn tuning — https://docs.livekit.io/agents/logic/turns/tuning/
- LiveKit: resuming after false interruptions — https://cdn.jsdelivr.net/gh/livekit/agents@main/examples/voice_agents/resume_interrupted_agent.py
- Pipecat Smart Turn (open end-of-turn model) — https://github.com/pipecat-ai/smart-turn
- Cresta: engineering sub-second voice agent latency — https://cresta.com/blog/engineering-for-real-time-voice-agent-latency
- Deepgram: audio pre-processing and barge-in — https://developers.deepgram.com/guides/deep-dives/audio-preprocessing-barge-in
- StreamingTOM: streaming token compression for video LLMs — https://arxiv.org/abs/2510.18269v2
- KTV: keyframes and key tokens selection — https://arxiv.org/html/2602.03615
