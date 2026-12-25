import json
import os
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

from groq import Groq

MODEL = "openai/gpt-oss-20b"
DOC_PATH = Path("data") / "handbook.txt"
LOG_FILE = Path("logs") / "document_qa_log.jsonl"

PROMPT_TEMPLATE = """You answer questions using only the document provided between the markers.

Rules:
- Use only the text between the markers. Do not use outside knowledge.
- If the answer is not in the text, reply with exactly this and nothing else: not found in document
- If the answer is in the text, first write the section heading on one line, then write the answer in one or two sentences.
- Keep the answer under 60 words.

Document:
<<<
{section}
>>>

Question: {question}
"""

STOPWORDS = {
    "the", "a", "an", "of", "to", "in", "is", "can", "how", "what", "many",
    "per", "for", "and", "or", "be", "by", "on", "at", "it", "this", "that",
    "with", "from",
}


def load_sections(path):
    """Split the handbook into (heading, body) pairs. A heading is a short
    title-case line that does not end with a full stop."""
    lines = path.read_text(encoding="utf-8").splitlines()
    sections = []
    heading, body = None, []
    for line in lines:
        stripped = line.strip()
        if not stripped:
            continue
        is_heading = (
            stripped.istitle()
            and len(stripped.split()) <= 5
            and not stripped.endswith(".")
        )
        if is_heading:
            if heading is not None and body:
                sections.append((heading, "\n".join(body)))
            heading, body = stripped, []
        elif heading is not None:
            body.append(stripped)
    if heading is not None and body:
        sections.append((heading, "\n".join(body)))
    return sections


def words(text):
    return {w for w in re.findall(r"[a-z]+", text.lower()) if w not in STOPWORDS}


def best_section(question, sections):
    """Return (heading, body, score) for the section sharing the most words with the question."""
    q_words = words(question)
    scored = []
    for heading, body in sections:
        overlap = len(q_words & words(heading + " " + body))
        scored.append((overlap, heading, body))
    scored.sort(key=lambda s: s[0], reverse=True)
    score, heading, body = scored[0]
    return heading, body, score


def ask(client, question, heading, body):
    section_text = f"{heading}\n{body}"
    prompt = PROMPT_TEMPLATE.format(section=section_text, question=question)
    response = client.chat.completions.create(
        model=MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0,
    )
    return prompt, response.choices[0].message.content.strip()


def log_entry(entry):
    LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(entry, ensure_ascii=False)
    with LOG_FILE.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def main():
    if len(sys.argv) < 2:
        sys.exit('Usage: python document_qa.py "your question"')
    if not os.getenv("GROQ_API_KEY"):
        sys.exit("GROQ_API_KEY is not set in this window.")

    question = " ".join(sys.argv[1:])
    sections = load_sections(DOC_PATH)
    if not sections:
        sys.exit(f"No sections found in {DOC_PATH}")

    heading, body, score = best_section(question, sections)
    client = Groq()
    prompt, answer = ask(client, question, heading, body)

    print(f"Section chosen: {heading} (matching words: {score})")
    print(f"\nANSWER:\n{answer}")

    log_entry({
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "question": question,
        "section_chosen": heading,
        "match_score": score,
        "prompt": prompt,
        "answer": answer,
    })
    print(f"\nLogged to {LOG_FILE}")


if __name__ == "__main__":
    main()