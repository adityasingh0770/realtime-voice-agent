# Evidence index

These files support the audit, not a claim that the challenge targets have been met. All benchmark speech/scenes are controlled fixtures. No personal `metrics/session-*.jsonl` logs or webcam frames are included. Historical failures and slower runs are retained to avoid presenting only the fastest results.

## Streaming runs

`historical/` contains older runs made before the latest camera and measurement changes. Their old summaries retain the original definitions and may include failed/incomplete turns or keyword-only quality scores. `audit-runs/` uses the revised schema, counts all attempts in the deadline rate and records its actual source fingerprint/environment. Later documentation/setup/offline-JSON edits mean final-release acceptance must still be rerun.

| Artifact | Provider mode | Attempts / audio arrivals | Client TTFAB mean / p95 (ms) | Recorded errors |
|---|---|---|---|---|
| [bench-20261211-210234-mock.json](historical/bench-20261211-210234-mock.json) | mock | 27 / 27 | 463.2 / 521.8 | 0 |
| [bench-20261211-210433-mock.json](historical/bench-20261211-210433-mock.json) | mock | 18 / 18 | 470.0 / 521.0 | 0 |
| [bench-20261211-211622-live.json](historical/bench-20261211-211622-live.json) | live | 9 / 1 | 1554.6 / 1554.6 | 8 |
| [bench-20261211-212827-live.json](historical/bench-20261211-212827-live.json) | live | 9 / 8 | 860.3 / 999.8 | 0 |
| [bench-20261211-213511-live.json](historical/bench-20261211-213511-live.json) | live | 9 / 9 | 945.4 / 1082.3 | 0 |
| [bench-20261211-214755-live.json](historical/bench-20261211-214755-live.json) | live | 9 / 6 | 1181.6 / 1562.8 | 3 |
| [bench-20261211-223157-mock.json](historical/bench-20261211-223157-mock.json) | mock | 27 / 27 | 624.3 / 1017.2 | 0 |
| [bench-20261211-223516-mock.json](historical/bench-20261211-223516-mock.json) | mock | 27 / 27 | 477.7 / 520.4 | 0 |
| [bench-20261211-233336-mock.json](audit-runs/bench-20261211-233336-mock.json) | mock | 27 / 27 | 585.2 / 775.6 | 0 |
| [bench-20261211-233804-mock.json](audit-runs/bench-20261211-233804-mock.json) | mock | 9 / 9 | 605.3 / 727.5 | 0 |

Mock ASR/LLM/TTS are simulated; mock speech is not a successful visual-verbal answer. The headless client never plays audio: interruption controls are timed, but playback ACKs/duration are simulated. Neither an ACK nor a cancel-handler return proves actual acoustic silence or remote compute cancellation. The revised <500 ms rate includes failed/missing attempts; historical percentile populations differ. See REPORT for exact boundaries and limitations.

## Offline and test evidence

- [VAD results](offline/vad_precision.json): two deterministic speech shuffles per condition, noise conditions, Silero/energy baselines; clean energy proxy labels rather than human annotation. Undefined onset medians are JSON `null`.
- [Visual filter results](offline/vision_filter.json): 390 synthetic frames / 11 events; seven strategies. Image token numbers are fixed-cost estimates and CPU timing covers feature computation only.
- [Python test log](checks/audit-pytest.txt): 82 passed, one dependency deprecation warning.
- [Player test log](checks/audit-playback.txt): five scheduling/cancellation tests with a controlled audio stand-in.
- [Validation status](checks/validation.json): includes explicit NOT RUN/PENDING items.

The [export manifest](manifest.json) records original/export SHA-256 hashes and any redaction counts. Credentials/account IDs are redacted where present; summaries are not recomputed to hide old failures. JSON is strict and contains no NaN/Infinity. [SHA256SUMS.txt](SHA256SUMS.txt) verifies the exported artifacts. Review every artifact before publishing, and retain the same evidence alongside the final source release.
