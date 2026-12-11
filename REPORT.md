# Technical report: Real-Time Multimodal Voice Agent

Status: engineering prototype with tested streaming components. **The live sub-500 ms target is not achieved in the retained evidence, and actual browser/audio-device barge-in within 150 ms remains unverified.** This report separates implementation, offline tests, historical results and outstanding acceptance work.

The assignment requires continuous webcam and microphone ingestion, visual context selection, conversational memory, streamed speech, TTFAB below 500 ms after the user finishes speaking, and cancellation of generation and playback within 150 ms of an interruption. The complete submission checklist is in [SUBMISSION.md](SUBMISSION.md).

## 1. Requirement coverage

| Requirement / rubric | Implementation | Evidence and remaining work |
|---|---|---|
| Ingestion + VAD (15 points) | One WebSocket, AudioWorklet PCM capture, Silero ONNX VAD, audio gating and pre-roll | Offline VAD/noise benchmark and protocol tests; long-session, poor-network and real microphone acceptance still needed |
| Visual buffering (15 points) | Change-aware keyframes, bounded vision queue/history, current-frame selection and temporal mosaic | Synthetic filter baseline comparison; new local finger/shirt checks need a larger labelled webcam evaluation |
| Streaming inference + TTFAB + accuracy (25 points) | Streaming ASR, token-stream LLM, clause-stream TTS, overlapping tasks, warm connections | Historical live mean 1181.6 ms over 6 audio arrivals from 9 attempts; 0/9 below 500 ms. Current implementation needs a fresh live run and manual visual grading |
| Barge-in (15 points) | Priority interrupt message, discarded cancelled audio, stopped browser sources, cancelled local response tasks | Unit/playback tests and headless control-message timings; no acoustic stop measurement or remote-provider compute-stop acknowledgement |
| Architecture (15 points) | Async stages for input, vision, turn management, inference and output; image work on one worker thread | Components are decoupled. Some non-vision queues remain unbounded and require an overload policy/stress test |
| Reproducibility (15 points) | README, setup scripts, Dockerfile, offline assets, CI, per-turn JSONL, source/asset fingerprints | Local tests pass. Current Docker image has not been built on this machine; final source link, curated evidence and demo recording must be checked before submission |

WebSocket satisfies the brief's choice of WebSockets **or** WebRTC. Both transports are not required. A Python implementation and CPU/cloud split are design choices; the brief does not prescribe a language, model, provider or GPU.

## 2. Architecture and data flow

```text
Browser microphone -> 16 kHz int16 PCM, 32 ms frames --+
Browser camera ----> JPEG at up to 4 fps -------------+--> WebSocket reader
                                                         | audio -> VAD -> streaming ASR
                                                         | video -> keyframe worker -> visual buffer
                                                         v
                                                TurnManager actor + conversation history
                                                         |
                                       current evidence / selected temporal evidence
                                                         |
                                  supported local camera check OR streaming vision LLM
                                                         |
                                               clause chunker -> streaming TTS
                                                         |
                                        one turn-tagged PCM stream -> browser player
```

Control messages use JSON; binary frames have a kind byte. Outgoing audio includes a turn ID and sequence number. The browser rejects duplicates and late audio from cancelled/superseded turns. A newer connection replaces the previous active session, so the deployment currently supports one active speaking session. It is not a concurrent multi-user service.

The measured development machine has an Intel Core i5-1335U, Intel Iris Xe graphics and about 15.7 GiB usable RAM. General ASR, VLM reasoning and TTS currently use configured cloud services; local VAD, image filtering, hand landmarks and pose/colour checks use CPU. Benchmark artifacts record OS, Python/library versions, source hash, Git revision/dirty state, and asset hashes. A source hash identifies the working tree even before a release commit is created.

## 3. Phase 1: ingestion and VAD

The browser captures microphone audio through AudioWorklet and sends 32 ms frames. Camera capture runs continuously and skips frames when WebSocket buffered data is high. The server's two-frame vision queue drops old frames, favouring freshness. VAD gates ASR traffic and retains pre-roll so initial consonants are not intentionally discarded.

Defaults are 64 ms speech confirmation; a 160 ms pause triggers ASR finalization; eager endpointing can commit a complete-looking transcript after 256 ms silence; the fallback endpoint is 480 ms. While the agent is audible, confirmation uses a stricter threshold and nominal 96 ms speech window. Frame scheduling and probability history affect observed wall-clock timing.

The endpoint-completeness decision is a text heuristic. Continuation handling can withdraw an eager answer and merge resumed speech. Browser acoustic echo cancellation and an echo-text guard help avoid responding to synthesized speech, but speakerphone/double-talk robustness still needs real device tests.

`bench/bench_vad.py` compares Silero with an energy baseline on recorded synthetic speech with added noise. Historical clean-to-5 dB conditions gave roughly F1 0.94-0.97. Labels derive from clean-speech energy, not independent human annotation, so this is a controlled regression test rather than universal VAD accuracy. Full tables are retained with the evidence.

## 4. Phase 2: visual context and local checks

The keyframe selector uses a small luminance/colour signature and local change scores. Candidate settling avoids retaining only blurred transition frames. Refresh frames retain a static scene over time. The buffer selects a current view or labelled temporal frames; a mosaic reduces the number of attached image payloads at the cost of per-tile detail. Token estimates depend on the configured model and are not provider-independent billing measurements.

Present-tense questions use the latest received frame even if a subtle finger change did not cross the keyframe threshold. Frames older than the freshness limit are rejected. Historical questions preserve selected temporal context. The UI evidence thumbnail shows the actual selected evidence.

Two narrow visual tasks can avoid a VLM call:

- Finger counting: MediaPipe hand landmarks plus joint geometry, including either hand and mirrored views.
- Shirt colour: a pose-guided torso crop and dominant colour classification.

Uncertain local results defer to the configured VLM when available. Missing evidence or exhausted image quota produces an explicit notice rather than silently asking a text-only model to guess. Local answers still use the same ASR/TTS and playback path; they do not make the whole assistant offline. Small example-image smoke tests are not a representative finger-count or clothing-colour accuracy study. Occlusion, closed/curled hands, lighting, patterned clothing and partial bodies remain difficult.

The historical filter experiment contains **390 synthetic frames over 78 seconds and 11 labelled events**. The selector kept 13 frames (3.3%) and retained all 11 events; 0.5 fps sampling kept 39 frames and 1 fps kept 78 for the same event recall. One retained frame was labelled blurry. These results concern selection on that sequence, not real-world perception accuracy or total runtime API token savings. The current-frame answer path also processes recent frames beyond retained historical keyframes.

## 5. Phase 3: streamed response generation

ASR finalization overlaps endpointing. Non-visual turns may speculate during a pause when budget permits; generated audio is held until commit and discarded if speech resumes. Visual questions deliberately skip speculative image calls to preserve quota and use evidence close to the actual question. Old runs with 100% speculative hits do not describe the current visual path.

The LLM token stream feeds a clause/sentence chunker while the TTS stream emits PCM. The first clause can reach TTS before the entire answer is generated. Warm connections reduce setup overhead. The player schedules chunks consecutively through one AudioContext. Duplicate packets, stale resumes, interrupted audio and superseded responses are covered by regression tests.

Conversation history retains a limited number of text turns. A hard combined text/token budget and long-utterance policy are still needed for pathological inputs; a turn-count cap alone does not bound every prompt. Image budget estimates and rate-limit backoff prevent some quota waste, but they cannot make an unavailable provider answer.

## 6. Measurement definitions and evidence

| Metric | Actual boundary | Limitation |
|---|---|---|
| Headless client `ttfab_client_ms` | Last energy-positive input frame sent -> first audio packet received, on one client clock | Energy threshold is -35 dB relative to peak in 32 ms frames; approximate utterance boundary, no speaker playback |
| Server `ttfab_ms` | Server VAD last voiced frame arrival -> first audio enqueued for socket output | Excludes outbound queue/socket/device delay |
| Server `ttfab_client_ms` | Server VAD last voiced frame arrival -> browser playback-start ACK received | Different from the headless field of the same name; ACK includes return transit and is not an acoustic onset |
| Headless onset-to-interrupt | Interruption's first energy-positive frame sent -> interrupt control message received | Measures control path only |
| `server_cancel_ms` | Detection -> local cancel handler returned | Does not prove remote provider stopped compute or every task has completed cleanup |
| `client_stop_ms`, legacy `onset_to_silence_ms` | Detection/onset -> playback-stop ACK received | Headless client simulates ACKs and played duration; neither proves actual audible silence |
| `accuracy` / `correct` | Expected keyword with vision evidence attached, on non-notice responses | Proxy only; negations and plausible hallucinations require manual grading; mock responses are ungraded |

The revised statistics exclude errors/notices from response latency percentiles, reject nonfinite/negative TTFAB, accept a valid zero, and use **all attempted cases** as the under-500 ms rate denominator. Interrupted server turns are excluded from completed-response percentiles; headless interruption tests can still measure the first audio arrival of an interrupted response. Counts and population definitions accompany the results. Diagnostic log events are no longer counted as barge-ins.

### Historical results, before the latest camera and measurement changes

| Artifact | Mode | Attempts / audio arrivals | Client TTFAB mean / p95 | Interpretation |
|---|---|---|---|---|
| `bench-20261211-210234-mock.json` | Simulated ASR/LLM/TTS | 27 / 27 | 463.2 / 521.8 ms | 85.2% below 500 ms; simulation, not live compliance |
| `bench-20261211-214755-live.json` | Live providers | 9 / 6 | 1181.6 / 1562.8 ms | No attempt below 500 ms; quota/provider failures and one response without image evidence |
| `bench-20261211-223516-mock.json` | Simulated providers, interruptions | 27 / 27 | 477.7 / 520.4 ms | 77.8% below 500 ms; interrupt-command mean 95.2 ms, p95 105.9 ms; simulated playback ACK |

Other retained historical runs include failed/limited configurations and are included in the evidence index. Historical JSON uses its original schema; it has not been silently rewritten using the new definitions. Old keyword-match accuracy is not a manually verified accuracy score.

### Current offline regression

<!-- CURRENT_RESULTS_START -->
Two new runs used an isolated mock server on port 8001, separate from the live app:

| Artifact | Attempts / valid first-audio arrivals | Client TTFAB mean / p50 / p95 / max | <500 ms rate |
|---|---|---|---|
| `bench-20261211-233336-mock.json` | 27 / 27 | 585.2 / 560.5 / 775.6 / 812.3 ms | 0/27 |
| `bench-20261211-233804-mock.json` (interruptions) | 9 / 9 | 605.3 / 584.2 / 727.5 / 817.2 ms | 0/9 |

Both passed the harness's response/evidence checks, with no reported errors/notices or missing initial audio. The nine interruption controls arrived in mean 99.6 ms, p95 121.5 ms, maximum 124.0 ms from the benchmark's speech-onset proxy. Playback ACKs were simulated, so these are **not** actual speaker-stop measurements. Mock answers are ungraded and do not answer the visual tasks through a real VLM.

**Neither current mock run meets the 500 ms goal.** Speculation was skipped for these visual questions by design. The higher latency than earlier speculative runs is reported rather than hidden. The general live path needs further engineering and final acceptance; narrowing a task to local finger/colour checks does not prove the full challenge solved.

Each run includes its captured source fingerprint and environment. Final documentation, setup error checks and offline benchmark JSON serialization were edited after these runs; the final release still needs its own frozen-revision acceptance. See [the evidence index](evidence/README.md) for all retained runs, not just the fastest ones.
<!-- CURRENT_RESULTS_END -->

The current local suite passes **82 Python tests and 5 browser-player unit tests**. The player tests use a controlled AudioContext stand-in; they verify scheduling/cancellation logic rather than physical sound. One dependency deprecation warning is recorded. JavaScript syntax and whitespace checks pass. These checks do not substitute for webcam/microphone acceptance or a live benchmark. No new paid provider calls were made for this audit.

## 7. Phase 4: interruption handling

On a confirmed user speech start, an urgent interrupt message overtakes queued audio. The outbound writer drops subsequent audio for that turn. Browser playback stops scheduled sources and rejects late packets. The server requests cancellation of LLM/TTS tasks and closes or cancels the stream interfaces. Wordless false interruptions can resume remaining audio; the resume must belong to the current response.

The protocol path has historical sub-150 ms timings, but the full requirement remains open: demonstrate speech onset to browser output stopping, and independently establish local generation task cancellation. Add browser-clock timestamps for VAD onset correlation, interrupt receipt, source stop and audio output, using loopback/recorded output for an acoustic check. Report worst case and tail percentiles across repeated interruptions, including double-talk. Do not label a simulated ACK as measured silence.

## 8. Free-use constraints and optimization priorities

The user requires no paid services. The current stack is **not an unlimited free/offline live assistant**: Groq has account limits, Deepgram depends on account/trial allowance, and the optional OpenAI adapter can incur charges. OpenAI is not required and should remain disabled for this submission constraint. Mock mode is free but does not perform real conversational reasoning. Local camera checks remove only the supported tasks' VLM quota dependency.

Highest-priority engineering work is:

1. Validate an actual no-charge live ASR/TTS route or implement local adapters and benchmark them on the target laptop. A local model's speed cannot be assumed to satisfy 500 ms.
2. Profile the final live configuration using identical assets and a frozen source revision. Historical live stage times show VLM first token and TTS startup as major costs. Cache/warm reusable sessions and emit a short **correct** first clause; filler acknowledgements must not be counted as successful answers.
3. Tune endpointing against false-cutoff and noise tests. A 480 ms fallback leaves almost no 500 ms budget for work that begins after the endpoint. Lowering it blindly risks interrupting users and does not fix provider latency.
4. Retain the local fast path and fresh evidence preview, and measure both accuracy and latency on unseen hands/clothing. Extend supported local tasks only when evaluation shows a clear benefit.
5. Add bounded queues and explicit overload/disconnect behaviour for audio, output and provider streams; cap total text context; test slow clients and long sessions. Do not silently accumulate seconds of stale audio.
6. Run ablations with and without keyframe selection, connection warming and permitted text speculation. Report resource/latency/accuracy changes, not just a best-case mean.

Useful distinguishing features already present are fresh visual evidence, narrow on-device camera answers, honest quota/uncertainty handling and a single consistent voice. The strongest remaining improvement is trustworthy evidence that the core targets work.

## 9. Reproduce and review

Use the setup instructions in README. Offline fixtures are checked in; regenerating them is optional. In a separate terminal, launch an isolated test server:

```powershell
$env:PROVIDERS = "mock"
$env:PORT = "8001"
$env:LLM_INPUT_TPM = "0"
.\.venv\Scripts\python -m server.main
```

In another terminal:

```powershell
.\.venv\Scripts\python -m pytest -q
node --test tests/test-playback.cjs
.\.venv\Scripts\python -m bench.run_bench --url ws://127.0.0.1:8001/ws --runs 3 --gap 0.3 --check
.\.venv\Scripts\python -m bench.run_bench --url ws://127.0.0.1:8001/ws --runs 1 --bargein --gap 0.3 --check
.\.venv\Scripts\python -m bench.bench_vad
.\.venv\Scripts\python -m bench.bench_vision
```

The headless client preflights `/api/health` and refuses live mode unless `--allow-live` is supplied explicitly. It also takes over the server's single active session; use a separate port. `--check` fails on missing audio/errors/notices or requested interruption evidence; it does **not** enforce the 500/150 ms targets or semantic correctness.

Docker and CI definitions exist, but successful CI and a clean-machine Docker run for the final revision still need to be verified. Review the evidence index and [manual acceptance plan](docs/MANUAL_ACCEPTANCE.md), then record the [demo](docs/DEMO_SCRIPT.md). Freeze and publish the reviewed source revision before sending the repository link. Keep `.env`, user transcripts/metrics and virtual environments out of the submission.

## 10. References and attribution

- Assignment: [Topcoder challenge](https://www.topcoder.com/opportunities/challenge/4170bd94-996f-40cb-9c2d-c0afd57c3fb0), supplied six-page PDF. Requirement text is the source of acceptance targets; the final portal timeline/forum/scorecard must also be checked.
- [Silero VAD](https://github.com/snakers4/silero-vad), [MediaPipe](https://github.com/google-ai-edge/mediapipe), [Hand Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker), [Pose Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/pose_landmarker).
- [Groq documentation](https://console.groq.com/docs/overview), [Deepgram documentation](https://developers.deepgram.com/).
- UI reference and retained MIT notice: [Apple Design Skill](https://github.com/dickwu/apple-design-skill), [third-party notices](THIRD_PARTY_NOTICES.md). Model downloads use versioned upstream URLs and SHA-256 validation.
