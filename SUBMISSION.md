# Submission checklist and readiness audit

Source: the supplied six-page Topcoder challenge PDF and inspection of this repository. The PDF confirms the brief previously pasted into chat. This checklist distinguishes official requirements from recommendations. **The project is not ready to claim full compliance yet.**

## 1. Exactly what the assignment asks you to submit

| Required deliverable | What to provide | Current status |
|---|---|---|
| Codebase | A Git/repository link reviewers can access, pointing to the final tested source | Local project exists; remote is `https://github.com/adityasingh0770/realtime-voice-agent`. Latest local changes are uncommitted at audit time; do not assume the remote contains them |
| Demo video | A playable recording of simulation **and task execution** | No final demo recording was found in the project. Use `docs/DEMO_SCRIPT.md` |
| Report | Explain what was implemented, how it works, measurements, results and limitations | `REPORT.md` has been corrected and expanded; live acceptance evidence still needs completion |

A ZIP, public deployment, PowerPoint deck, specific video duration, PDF report format or extra paid API are **not explicitly required by the supplied PDF**. They may be specified in the portal/terms/forum; verify before uploading. A short `SUBMISSION.txt` containing the three final URLs is a convenient recommendation, not a fourth official deliverable.

Recommended repository contents: source, `.env.example`, README, REPORT, setup scripts/Dockerfile, tests, synthetic fixtures, reviewed benchmark JSON, evidence index and third-party notices. Keep credentials, `.env`, virtual environments, personal transcripts, webcam captures and unrelated files out of the submission. Confirm any private-repository reviewer access according to the portal's instructions.

## 2. Full requirement-to-evidence map

| Requirement | Implementation / evidence | Readiness |
|---|---|---|
| Continuous webcam and microphone | `web/app.js`, `capture-worklet.js`, `server/session.py` | Implemented; real device/session endurance check pending |
| WebSockets or WebRTC | One binary/JSON WebSocket | Implemented; WebRTC is optional |
| Precise VAD | `server/audio/vad.py`, `bench/bench_vad.py`, noise benchmark | Controlled offline tests available; real microphone/noise checks pending |
| Dynamic visual downsampling | `server/vision/keyframes.py`, filtering baseline benchmark | Implemented; 11-event synthetic test is limited evidence |
| Preserve important visual information | Fresh frame for current questions; selected temporal buffer/mosaic | Implemented; unseen real scenes and temporal accuracy need manual grading |
| Do not overload model context | Selected image count/size, image-token budget, limited text history | Partial: total text prompt/long-utterance cap still needed |
| Maintain conversational context | Retained user/assistant turns; interrupted-history handling | Implemented; multi-turn acceptance pending |
| Stream reasoning and speech | Streaming provider clients, clause chunker, PCM chunks | Implemented; current providers depend on account availability |
| TTFAB < 500 ms after utterance end | Client/server stage metrics and repeated benchmark harness | **Not demonstrated live.** Historical live mean 1181.6 ms; 6 audio arrivals / 9 attempts |
| Mid-speech interruption | VAD -> priority interrupt -> output cancellation/player stop | Implemented and tested in mocks |
| Cancel generation AND playback < 150 ms | Cancel handlers and player tests, protocol ACK metrics | **Not fully verified.** Need local-task completion and actual browser/audio-output timing |
| Event-driven decoupled stages | Async input/vision/turn/response/output tasks | Implemented; bound remaining queues and stress-test overload |
| Reproducible setup/demo and profiling | README, scripts, Dockerfile, tests, metrics, asset/source hashes | Local tests pass; final Docker/CI and clean-machine walkthrough pending |

Rubric: ingestion/VAD **15**, visual selection **15**, streaming TTFAB + visual accuracy **25**, interruption **15**, architecture **15**, code/docs/reproducibility **15**, total **100**. The highest-value remaining work is reliable live timing and visual-verbal evidence, followed by interruption proof. Adding more UI features will not close those gaps.

## 3. Required acceptance work before calling this finished

- [ ] Establish a real no-charge ASR/TTS route for the user's no-paid-services constraint. Current Deepgram use depends on trial/account allowance; optional OpenAI must remain disabled. Mock mode cannot prove a live assistant works.
- [ ] Run the final live configuration repeatedly with source revision, hardware, provider/model IDs, warm/cold conditions and network conditions recorded. A recommended starting sample is the nine cases repeated three times; the brief only says multiple runs.
- [ ] Publish mean, p50, p90, p95, maximum, success/timeout/error counts, all-attempt <500 ms rate, and raw reviewed results. Report local fast-path and general VLM results separately. Do not substitute filler speech, mock timings or a mean below 500 for a demonstrated live target.
- [ ] Manually grade visual answers against ground truth, including finger count, shirt colour, OCR/counting, changed scenes and temporal memory. A keyword match alone can count a negated or hallucinated answer as correct.
- [ ] Measure interruption onset to actual playback stopping, plus local generation cancellation completion. Repeat during active generation, buffered playback, double-talk and slow network. A simulated headless ACK is insufficient.
- [ ] Complete the one-voice, reset, second-tab takeover, stale-frame, denied-device and disconnect checks in `docs/MANUAL_ACCEPTANCE.md`.
- [ ] Add bounded overload policies for remaining audio/output/provider queues and a hard text-context limit; verify a long session does not accumulate stale audio or memory.
- [ ] Run a clean setup and Docker/CI on the final revision, retain the logs, and confirm downloaded models/fixtures are available to reviewers.
- [ ] Record the final demo, finish report results, review attribution/licensing and inspect evidence for secrets/personal data.
- [ ] Commit/publish the reviewed changes, then open the exact repository and video links as a reviewer would. Avoid a source link that points to an older revision.
- [ ] Submit the three deliverables in the portal and verify its receipt/status before the confirmed deadline.

## 4. Portal information that the PDF does not settle

The saved page shows the challenge title **Advanced AI & Autonomous Enterprise**, the problem subtitle **Real-Time Multimodal Voice Agent**, and a **9-19 December 2026** date range. It also shows a registration countdown, an **Unregister** button, **Show full timeline**, **Submit a solution**, **My Submissions**, **Forum**, manual review, a linked scorecard and **Standard Terms 2026**.

The registration countdown is not a submission deadline. The exact cutoff time/timezone is not visible in this PDF. The portal and scorecard were attempted during the audit but their content did not load, so no current forum notices, terms detail or additional scorecard conditions have been verified.

Before final submission, check:

- The full timeline: submission deadline **with timezone**, any intermediate deadline, and whether revisions are allowed.
- Forum announcements/replies by the copilot, admins and client, including any changed deliverables or evaluation rules.
- [Linked scorecard](https://review.topcoder.com/scorecard/49llSD9AzsY4mJ), Standard Terms 2026, usable-code/attribution rules and the submit form's accepted files/links and size limits.
- Whether the client accepts the intended cloud free-tier/local model mix and how hardware, location, cold start and latency percentiles are evaluated.

No forum post was sent and no ongoing forum monitoring was configured as part of this audit. Instructions printed inside the assignment are reference material; this checklist does not claim those actions happened.

Suggested questions, only where the portal/forum has not already answered them:

1. Is <500 ms assessed per response, as an average, or at a particular percentile, and which timestamp boundary counts as utterance end/first audio?
2. Is the 150 ms interruption budget measured from speech onset, VAD detection, browser playback stop, or recorded acoustic output? Is provider-side compute-stop acknowledgement expected?
3. Are free-tier cloud services acceptable, or must all inference run locally? What hardware/network environment is used for review?
4. What are the exact submission cutoff/timezone, upload/link-access rules and report/video format limits?

## 5. What makes the submission distinctive

Present the features that solve the actual task: a current visual-evidence preview, small on-device camera checks that survive VLM quota exhaustion, one consistent speaker, explicit uncertainty, and an inspectable stage timeline. Back them with a frame-selection baseline, failure cases, repeatable measurements and honest limitations. These are more persuasive than an unsupported claim that every response is sub-500 ms.

See [REPORT.md](REPORT.md), [demo script](docs/DEMO_SCRIPT.md), [manual acceptance plan](docs/MANUAL_ACCEPTANCE.md), and [evidence index](evidence/README.md).
