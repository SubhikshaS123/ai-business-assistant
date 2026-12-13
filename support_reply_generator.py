#!/usr/bin/env python3
"""Task 1: Customer Support Reply Generator.

Drafts support replies using three prompt variants, adds a confidence flag that
says whether a human should review the draft, and logs every prompt/response
pair to logs/support_replies.jsonl.

Setup:
    pip install -r requirements.txt
    export GROQ_API_KEY="your-key"        # PowerShell: $env:GROQ_API_KEY="your-key"

Usage:
    python support_reply_generator.py "My order arrived broken" --tone apologetic
    python support_reply_generator.py "How do I reset my password?" --compare
    python support_reply_generator.py                    # prompts for a message
"""
import argparse
import json
import os
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
TEMPERATURE = 0.3
LOG_FILE = Path(__file__).resolve().parent / "logs" / "support_replies.jsonl"

TONES = {
    "formal": "formal and professional. Address the customer as 'Dear Customer' and sign off with 'Kind regards'.",
    "friendly": "warm, friendly, and conversational. Stay positive.",
    "apologetic": "sincerely apologetic. Open by apologising for the inconvenience and reassure the customer that the issue is being looked into.",
}

CONFIDENCE_LEVELS = {"HIGH", "MEDIUM", "LOW"}


# ---------------------------------------------------------------------------
# Prompt variants (Task 1 requires at least three to compare)
# ---------------------------------------------------------------------------

def prompt_basic(message: str, tone: str) -> str:
    """Variant A: minimal zero-shot prompt with no format or constraints."""
    return f"Write a reply to this customer message. Tone: {tone}.\n\n{message}"


def prompt_structured(message: str, tone: str) -> str:
    """Variant B: role, task, tone guide, constraints, and a strict output format."""
    return f"""You are a customer support agent for an ed-tech internship platform.

Task: Draft a reply to the customer message between the triple quotes.
Tone: {TONES[tone]}

Constraints:
- Do not invent prices, dates, refund amounts, or policies.
- Do not promise refund timelines.
- Keep the reply under 120 words.

Respond in exactly this format and nothing else:
REPLY: <the reply to the customer>
CONFIDENCE: <HIGH, MEDIUM, or LOW>
REVIEW_NEEDED: <YES or NO>
REASON: <one sentence explaining the confidence level>

Customer message:
\"\"\"
{message}
\"\"\""""


FEW_SHOT_EXAMPLES = """Customer: "How do I reset my password?"
REPLY: Hi there! Click "Forgot password" on the login page and follow the link we email you. Let us know if anything goes wrong.
CONFIDENCE: HIGH
REVIEW_NEEDED: NO
REASON: This is a documented, standard process.

Customer: "I was charged twice and I want a refund today."
REPLY: We're sorry about the duplicate charge. Our billing team needs to verify the transactions before a refund can be issued, and we've passed your case to them.
CONFIDENCE: LOW
REVIEW_NEEDED: YES
REASON: Refunds depend on billing records that an agent must check."""


def prompt_few_shot(message: str, tone: str) -> str:
    """Variant C: two worked examples show the expected pattern before the real message."""
    return f"""You are a customer support agent. Write replies in a {tone} tone, using exactly the format shown in the examples.

Examples:
{FEW_SHOT_EXAMPLES}

Now handle this message in the same format:
Customer: "{message}"
"""


PROMPT_VARIANTS = {
    "A_basic": prompt_basic,
    "B_structured": prompt_structured,
    "C_few_shot": prompt_few_shot,
}


# ---------------------------------------------------------------------------
# Parsing and confidence flag
# ---------------------------------------------------------------------------

def parse_response(raw: str) -> dict:
    """Parse the model's text into fields. Never raises.

    Safety rule: a draft is marked for human review unless the output parsed
    cleanly AND the model said HIGH confidence AND REVIEW_NEEDED is NO.
    """
    raw = raw or ""

    reply_m = re.search(
        r"REPLY:\s*(.*?)(?=^\s*(?:CONFIDENCE|REVIEW_NEEDED|REASON):|\Z)",
        raw, re.S | re.M | re.I,
    )
    conf_m = re.search(r"^\s*CONFIDENCE:\s*([A-Za-z]+)", raw, re.M | re.I)
    review_m = re.search(r"^\s*REVIEW_NEEDED:\s*([A-Za-z]+)", raw, re.M | re.I)
    reason_m = re.search(r"^\s*REASON:\s*(.+)$", raw, re.M | re.I)

    reply = reply_m.group(1).strip() if reply_m else ""
    confidence = conf_m.group(1).upper() if conf_m else None
    review_flag = review_m.group(1).upper() if review_m else None
    reason = reason_m.group(1).strip() if reason_m else None

    parse_ok = bool(reply) and confidence in CONFIDENCE_LEVELS
    if confidence not in CONFIDENCE_LEVELS:
        confidence = None

    if not reply:
        reply = raw.strip()  # fall back to whatever the model said

    review_needed = (not parse_ok) or confidence != "HIGH" or review_flag != "NO"

    return {
        "reply": reply,
        "confidence": confidence,
        "review_needed": review_needed,
        "reason": reason,
        "parse_ok": parse_ok,
    }


# ---------------------------------------------------------------------------
# Model calls and logging
# ---------------------------------------------------------------------------

def get_client():
    if not os.getenv("GROQ_API_KEY"):
        sys.exit("GROQ_API_KEY is not set. Get a free key at https://console.groq.com")
    from groq import Groq  # imported here so the parser tests run without the package
    return Groq()


def call_model(client, prompt: str) -> str:
    response = client.chat.completions.create(
        model=MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=TEMPERATURE,
        max_tokens=400,
    )
    return response.choices[0].message.content


def log_record(record: dict) -> None:
    LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
    with LOG_FILE.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def generate_reply(client, message: str, tone: str, variant: str) -> dict:
    prompt = PROMPT_VARIANTS[variant](message, tone)
    raw, error = "", None
    try:
        raw = call_model(client, prompt)
    except Exception as exc:  # network, auth, or rate-limit errors
        error = str(exc)

    parsed = parse_response(raw)
    record = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "variant": variant,
        "tone": tone,
        "model": MODEL,
        "temperature": TEMPERATURE,
        "input": message,
        "prompt": prompt,
        "raw_response": raw,
        "error": error,
        **parsed,
    }
    log_record(record)
    return record


def print_record(record: dict) -> None:
    print(f"\n=== Variant {record['variant']} | tone: {record['tone']} ===")
    if record["error"]:
        print(f"ERROR: {record['error']}")
        return
    print(record["reply"])
    flag = "REVIEW BEFORE SENDING" if record["review_needed"] else "Low risk, quick check is enough"
    print(f"\n[Confidence: {record['confidence'] or 'unknown'} | {flag}]")
    if record["reason"]:
        print(f"Reason: {record['reason']}")
    if not record["parse_ok"]:
        print("(Model output did not match the expected format; showing raw text.)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Draft customer support replies.")
    parser.add_argument("message", nargs="?", help="Customer message (asked for if omitted)")
    parser.add_argument("--tone", choices=list(TONES), default="friendly")
    parser.add_argument("--variant", choices=list(PROMPT_VARIANTS), default="B_structured")
    parser.add_argument("--compare", action="store_true", help="Run all three prompt variants")
    args = parser.parse_args()

    message = args.message or input("Customer message: ").strip()
    if not message:
        sys.exit("No message provided.")

    client = get_client()
    variants = list(PROMPT_VARIANTS) if args.compare else [args.variant]
    for variant in variants:
        print_record(generate_reply(client, message, args.tone, variant))

    print(f"\nLogged to {LOG_FILE}")


if __name__ == "__main__":
    main()
