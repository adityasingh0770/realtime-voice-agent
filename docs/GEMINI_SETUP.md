# Replace Groq with Gemini's free tier

Gemini replaces the reasoning and camera-understanding provider. The microphone,
VAD, keyframe filtering, interruption handling and Deepgram
speech input/output keep using their existing pipeline.

1. Create a Gemini API key in [Google AI Studio](https://aistudio.google.com/api-keys).
   Use a project with an active free tier. Key creation does not guarantee model
   quota; check the project's [active limits](https://aistudio.google.com/rate-limit).
2. Edit the existing `.env` in the repository root:

   ```dotenv
   GEMINI_API_KEY=your_key_here
   LLM_PROVIDER=gemini
   GEMINI_MODEL=gemini-3.5-flash-lite
   VISION_GATE=auto
   ```

   Keep the existing `DEEPGRAM_API_KEY`. A Groq key is not required when Gemini is
   selected. `LLM_PROVIDER=auto` also selects Gemini alone when its key is set;
   it does not silently enable an OpenAI backup in that configuration.
3. Restart the Python server from the repository root:

   ```powershell
   .\.venv\Scripts\python.exe -m server.main
   ```

4. Refresh http://127.0.0.1:8000 and click Start. Check
   http://127.0.0.1:8000/api/health: `llm.active_provider` should be `gemini`.
   The offline configuration command is:

   ```powershell
   .\.venv\Scripts\python.exe -m server.llm.diagnostics
   ```

Gemini 3.5 Flash-Lite supports image input and text output, and is currently listed
with free input/output pricing on the Standard free tier. This app uses Google's
OpenAI-compatible streaming endpoint and adds no SDK dependency. It defaults to
minimal thinking, allows 1,024 output/thinking tokens, and skips speculative
requests on live Gemini turns to conserve the project's request allowance.
The system prompt still requests short spoken answers. Use
`SPEC_MAX_ATTEMPTS` to explicitly override speculation if your quota allows it.

The free tier still has request and token quotas per Google project; another key
for that project does not provide a separate quota. An exhausted daily quota,
zero quota, invalid key and missing key receive different diagnostics. Setting
`GEMINI_INPUT_TPM=0` disables only the optional local token cap. Google continues
to enforce its own quotas. The app does not enable billing or call paid fallback
providers when `LLM_PROVIDER=gemini` is selected.

Use an eligible free-tier project if no charges are acceptable. The free service's
data-use terms apply to images and prompts sent to Google. Deepgram keeps its own
account allowance and limits. Re-benchmark latency after changing providers;
passing tests does not establish the challenge's sub-500 ms audio target.

Keep `.env` out of Git. Rotate any key shared in chat and update only the local
`.env` entry with its replacement.

References:

- [Model capabilities](https://aistudio.google.com/docs/models/gemini-3.5-flash-lite)
- [OpenAI-compatible streaming and vision](https://aistudio.google.com/docs/openai)
- [Free-tier pricing](https://aistudio.google.com/docs/pricing#gemini-3.5-flash-lite)
- [Project rate limits](https://aistudio.google.com/docs/rate-limits)
