# Demo recording plan

Suggested duration: 3-5 minutes. The supplied PDF does not set a length. Record the actual microphone, webcam, app audio and screen so a reviewer can see what was shown, hear the question and answer, and observe interruptions. A terminal simulation alone does not show real visual task execution.

## Before recording

- Use the final tested source revision and display it in the opening terminal. State hardware, model/provider IDs and whether each segment is live or simulated.
- Confirm account allowance and the no-paid-services constraint. Do not enable optional paid fallback. Never expose `.env`, keys, personal logs or unrelated camera content on screen.
- Test input/output levels, headphones or echo cancellation, readable framing and a clearly visible hand/torso. Keep neutral lighting and unfiltered camera colours.
- Open Session Details only when showing evidence and metrics; keep the conversation view clear during interaction.

## Recording sequence

| Approximate time | Show | Evidence to capture |
|---|---|---|
| 0:00-0:25 | Start command, final revision, app, mode and model/provider names | Reviewer can identify exactly what is running; distinguish mock/live |
| 0:25-1:20 | Ask finger count, change the count and ask "And now?"; ask shirt colour | Visible ground truth, actual current evidence thumbnail and one spoken answer. Include a changed pose rather than repeating a fixed canned example |
| 1:20-2:00 | Show an unfamiliar object/text card; ask a grounded question and a follow-up; show one item, replace it, ask about the previous item | General vision plus conversational/temporal context, with correct current-versus-past evidence. Do not present local finger detection as general VLM accuracy |
| 2:00-2:40 | Request a longer answer, interrupt mid-sentence, then ask the new question | Old playback stops, new answer has one voice, no late overlap. Show browser/loopback measurements if available; label protocol-only timings honestly |
| 2:40-3:10 | Briefly cover the camera or present an ambiguous hand | Appropriate uncertainty, no made-up visual answer, recovery when evidence returns |
| 3:10-4:00 | Run/show the offline simulation and benchmark artifact; show VAD/filter comparisons | Simulation requirement covered, explicit mock label, raw artifact path/source hash, samples, errors and percentiles |
| 4:00-4:30 | Show reproducible setup, test result and result/limitation table | All three deliverables accessible; claims match REPORT |

If latency is above target, say so and show the actual numbers and bottleneck. Avoid cuts that conceal errors or replace slow responses with a faster unrelated run. A short edited overview can accompany a longer continuous evidence clip.

## Verify the final video

- The link plays with both question and assistant audio audible and synchronized to the camera.
- Text and measurements are readable; the app speaks with one voice.
- Live execution and simulation are clearly distinguished.
- Any captions with timing/accuracy match the exact final evidence, and personal data/keys are absent.
- Test the reviewer's access permissions and include the final video URL in the submission.
