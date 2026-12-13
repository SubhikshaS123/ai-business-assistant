# Task 1: Customer Support Reply Generator

A Python script that drafts customer support replies with a Large Language Model (LLM). It supports three tones, compares three prompt designs on the same message, flags drafts that need human review, and logs every prompt and response.

Built for the Mavrista Technologies Prompt Engineering internship.

## Setup

1. Create a free Groq API key at https://console.groq.com
2. Install the dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Set your key as an environment variable (never commit it to GitHub):
   ```bash
   export GROQ_API_KEY="your-key"              # macOS / Linux
   $env:GROQ_API_KEY="your-key"                # Windows PowerShell
   ```

## Usage

```bash
# One reply in a chosen tone (default prompt variant: B_structured)
python support_reply_generator.py "My order arrived broken" --tone apologetic

# Compare all three prompt variants on the same message
python support_reply_generator.py "How do I reset my password?" --compare

# Choose a specific variant
python support_reply_generator.py "I want a refund" --variant C_few_shot --tone formal

# Enter the message interactively
python support_reply_generator.py
```

Run the offline tests (no API key needed):

```bash
python -m unittest discover tests
```

## Prompt variants

| Variant | Design | Purpose |
|---|---|---|
| `A_basic` | Minimal zero-shot prompt, no format or constraints | Baseline to show what happens without prompt engineering |
| `B_structured` | Role, task, tone guide, constraints, and a strict output format | Main production-style prompt |
| `C_few_shot` | Two worked examples before the real message | Shows whether examples improve format consistency |

## Features

- **Tone control:** formal, friendly, or apologetic, each with its own instructions.
- **Confidence flag:** the model rates its confidence (HIGH, MEDIUM, LOW), says whether a human should review, and gives a reason.
- **Safety default:** a draft is marked for review unless the output parsed correctly, the confidence is HIGH, and the model did not ask for review.
- **Malformed-output handling:** if the model ignores the format, the raw text is shown and the draft is flagged for review. The script does not crash.
- **Logging:** every run appends a JSON line to `logs/support_replies.jsonl` with the timestamp, variant, tone, model, temperature, input, full prompt, raw response, and parsed fields.

## Project files

```
task1-support-reply-generator/
├── support_reply_generator.py   # main script
├── tests/
│   └── test_parse_response.py   # offline parser tests
├── logs/                        # prompt/response log (created automatically)
├── requirements.txt
└── README.md
```

## Known limitations

- Confidence is self-reported by the model, so it is a useful signal but not a guarantee. Human review is still required.
- The model may invent details such as order numbers or policies. The prompt forbids this, but the output must still be checked.
- Results vary between runs. Temperature is set to 0.3 to reduce variation, but it is not zero.
- Output format compliance depends on the model. Malformed responses are caught, but they are not repaired.
- Only three hand-written test examples are included in the few-shot variant, so it may not generalise to every kind of message.
