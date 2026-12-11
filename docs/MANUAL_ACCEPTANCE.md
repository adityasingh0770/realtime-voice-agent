# Manual acceptance plan

These are **pending tests**, not claims of passed live acceptance. Record the final revision, date, machine, browser/version, provider/model, room lighting/noise and network conditions. Preserve only consented, reviewed evidence. Use PASS / FAIL / NOT RUN, actual answer/timing, and evidence link for every case.

## Live functional checks

| ID | Action | Expected behaviour | Result |
|---|---|---|---|
| A01 | Start once; immediately click again while devices open | One capture, one connection, one voice | NOT RUN |
| A02 | Open another app tab and start it | New session takes over; old one stops speaking/reconnecting | NOT RUN |
| A03 | Ask two consecutive questions, including a pronoun follow-up | Relevant context and one answer per turn | NOT RUN |
| A04 | Interrupt a long response with a new question | Old generation/playback cancelled; new answer without overlap or late old audio | NOT RUN |
| A05 | Interrupt when the model is still generating, then when only buffered audio is playing | Both states cancel; timestamps/evidence recorded | NOT RUN |
| A06 | Cough or make a short wordless sound during playback | No second answer; any resume belongs to the current response | NOT RUN |
| A07 | Press Start Fresh during generation/playback | Audio stops immediately; next answer uses a fresh conversation | NOT RUN |
| A08 | Stop, then start again; repeat several times | No retained microphone/camera tracks, duplicate players or stale answer | NOT RUN |
| A09 | Deny microphone/camera permission, then restore it | Clear recovery/error state; no partial leaked session | NOT RUN |
| A10 | Briefly disconnect/reconnect network | Clear status, no old audio replay/overlap, fresh camera evidence after recovery | NOT RUN |
| A11 | Run with exhausted image budget/provider unavailable | Supported local checks still use fresh evidence; other camera questions abstain/notify rather than guess | NOT RUN |
| A12 | Run with laptop speakers and true double-talk | Record echo/false-interruption behaviour; no self-conversation | NOT RUN |
| A13 | Speak with pauses, then continue an apparently complete sentence | Avoid repeated/cut-off answers; document any false endpoint | NOT RUN |
| A14 | Slow the client/network and run an extended session | Bounded memory/queues or explicit overload handling; no growing stale-audio delay | NOT RUN |

## Labelled camera checks

Record ground truth **before** asking and grade the full answer manually. Track wrong answers and abstentions separately. An abstention is safer than a guess but is not a correct answer for task accuracy.

- Finger counts 0-5 for each hand; mirrored/rotated views; two hands with known totals; changes followed by "And now?". Include unseen backgrounds and a second person where consent permits.
- Ambiguous cases: crossed/curled fingers, partly hidden hand, motion blur, hand outside the frame. Record confident mistakes separately.
- Shirt colours: red, green, blue, black, white, grey and mixed/patterned clothing under at least two lighting conditions. Check the selected torso/evidence, not a background object.
- General VLM: unfamiliar object colour, counting objects, text on a card and an arrow direction. Verify evidence was used and the answer addresses the question.
- Freshness: change a small hand detail without moving the whole scene, change shirt/object, disconnect camera and wait beyond the stale-frame limit. Old frames must not be presented as current.
- Temporal memory: show CAT, replace with DOG, ask what was before; separately ask what is visible now.

Recommended result columns: `case_id, revision, mode, ground_truth, question, answer, vision_used, model_used, correct, abstained, error, ttfab_ms, evidence_reference`. Do not sum local-task and general-VLM accuracy into a single unlabeled number.

## Performance acceptance

- Freeze revision/configuration. Separate cold and warm runs, local fast path and cloud VLM, and different network conditions.
- For TTFAB, use one clock for utterance-end and first-byte observation or documented clock synchronization. Manually annotate speech ends or describe the 32 ms energy-proxy uncertainty. Count errors, notices and timeouts among all attempts.
- Report sample count, mean, median, p90/p95, maximum and <500 ms rate. Clarify any early output; filler or an incorrect answer is not successful task completion.
- For interruption, capture speech onset, detection, interrupt receipt, browser source stop, loopback/audio silence and generation task completion. State which boundaries were actually observed. Server ACK timing is not acoustic silence or provider compute cancellation.
- Check onset-to-stop and cancellation against 150 ms on repeated trials; publish slow/error cases. The brief does not specify a percentile, so confirm its evaluation rule rather than inventing one.
- Measure CPU/RAM and queue depths during a long run. Compare frame retention/event recall with fixed-fps baselines and test that important brief events survive filtering.
