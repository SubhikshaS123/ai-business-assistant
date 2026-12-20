import json
import os
import re
import sys

from groq import Groq

MODEL = "openai/gpt-oss-20b"

PROMPT_TEMPLATE = """You extract information from resumes.

Return ONLY a valid JSON object with exactly these keys:
- "name": the candidate's full name as a string, or null
- "skills": a list of skill strings, or an empty list
- "years_experience": the total years of experience as a number, or null
- "education": the highest qualification as a string, or null

Rules:
- If a field is not stated, use null (or an empty list for skills).
- Never guess or invent information.
- Do not include any text, explanation, or code fences outside the JSON.

Resume:
\"\"\"
{resume}
\"\"\"
"""


def ask_model(client, resume_text):
    response = client.chat.completions.create(
        model=MODEL,
        messages=[{"role": "user", "content": PROMPT_TEMPLATE.format(resume=resume_text)}],
        temperature=0,
    )
    return response.choices[0].message.content


def extract_json(text):
    """Find the JSON object inside the reply. Returns a dict, or None if not found."""
    if not text:
        return None
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        return None
    try:
        data = json.loads(match.group(0))
    except json.JSONDecodeError:
        return None
    return data if isinstance(data, dict) else None


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("Usage: python extractor.py data\\resume1.txt")
    if not os.getenv("GROQ_API_KEY"):
        sys.exit("GROQ_API_KEY is not set in this window.")

    with open(sys.argv[1], encoding="utf-8") as f:
        resume_text = f.read()

    client = Groq()
    raw = ask_model(client, resume_text)

    print("RAW REPLY:")
    print(raw)
    print("\nPARSED:")
    print(extract_json(raw))