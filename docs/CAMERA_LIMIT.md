# Camera-limit troubleshooting

The daily-limit message is generated after the configured language model reports
an exhausted quota. It is not a browser camera permission error. The retry time
comes from the provider; another request may use the available quota before then.

Run this from the repository root to check which providers are configured without
making API calls or printing keys:

```powershell
.\.venv\Scripts\python.exe -m server.llm.diagnostics
```

The running server's `http://127.0.0.1:8000/api/health` endpoint also shows the active
provider, whether a backup is enabled, and the in-memory daily cooldown. Those
cooldowns reflect errors this process has seen, not a fresh provider quota check.

## Continue with free allowances

Keep `LLM_PROVIDER=groq` (or `auto` with only a Groq key) and
`VISION_GATE=auto`. Wait for the provider's quota to recover before asking more
general camera questions. Finger counts and shirt colours can already use the
local detector when it confidently detects the requested subject. Other visual
questions still need a vision-language model with available quota.

Ordinary requests such as "Say hello", "Who is Albert Einstein?", "Explain how to
count in Python", and "Describe photosynthesis" now stay on the text path. They
will no longer receive a camera-limit notice just because of those words. They
still need available language-model tokens and working speech services.

## Enable the existing backup

If paid API usage is acceptable, create an OpenAI API key with available API credit
and edit the existing `.env` entries locally:

```dotenv
OPENAI_API_KEY=your_api_key_here
LLM_PROVIDER=auto
VISION_GATE=auto
```

Keep the existing Groq and Deepgram keys. Restart the server after changing `.env`.
`LLM_PROVIDER=auto` selects both providers when both language-model keys are set;
setting it explicitly to `groq` disables the backup even if an OpenAI key exists.
OpenAI API usage has its own billing and limits. A ChatGPT subscription does not
itself provide unlimited API usage.

Alternatively, obtain a higher quota for the existing Groq organization. Creating
another key in that same organization does not create a separate quota. Setting
`LLM_INPUT_TPM=0`, clearing chat history, or restarting cannot increase the
provider's quota. `VISION_GATE=never` disables camera reasoning and is unsuitable
for demonstrating the challenge's visual requirements.

Useful account pages:

- [Groq organization limits](https://console.groq.com/settings/limits)
- [Groq rate-limit documentation](https://console.groq.com/docs/rate-limits)
- [OpenAI API keys](https://platform.openai.com/api-keys)
- [OpenAI API billing](https://platform.openai.com/settings/organization/billing/overview)
