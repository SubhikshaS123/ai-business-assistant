import sys
from datetime import datetime, timezone
from pathlib import Path

from groq import Groq

from extractor import ask_model, extract_json

DATA_DIR = Path("data")
LOG_FILE = Path("logs") / "screener_log.jsonl"

# Your checklist: each rule returns True if the candidate meets it
CHECKLIST = {
    "Python": lambda f: "python" in f["skills"],
    "SQL": lambda f: "sql" in f["skills"],
    "2+ years": lambda f: isinstance(f["years_experience"], (int, float)) and f["years_experience"] >= 2,
}


def clean_fields(data):
    """Make the parsed data safe to work with, even if some values are missing."""
    skills = data.get("skills") or []
    if not isinstance(skills, list):
        skills = []
    return {
        "name": data.get("name"),
        "skills": [str(s).lower() for s in skills],
        "years_experience": data.get("years_experience"),
        "education": data.get("education"),
    }


def log_result(entry):
    LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
    with LOG_FILE.open("a", encoding="utf-8") as f:
        f.write(__import__("json").dumps(entry, ensure_ascii=False) + "\n")


def process_file(client, path):
    resume_text = path.read_text(encoding="utf-8")
    error = None
    try:
        raw = ask_model(client, resume_text)
    except Exception as exc:
        raw = ""
        error = str(exc)

    data = extract_json(raw)
    log_result({
        "file": path.name,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "raw_reply": raw,
        "error": error,
        "parsed": data,
    })

    if data is None:
        return {"file": path.name, "name": "-", "years": "-", "matched": [], "score": 0, "review": "yes"}

    fields = clean_fields(data)
    matched = [label for label, check in CHECKLIST.items() if check(fields)]
    needs_review = fields["name"] is None or fields["years_experience"] is None

    return {
        "file": path.name,
        "name": fields["name"] or "-",
        "years": fields["years_experience"] if fields["years_experience"] is not None else "none",
        "matched": matched,
        "score": len(matched),
        "review": "yes" if needs_review else "no",
    }


def print_table(rows):
    print(f"\n{'File':<16}{'Name':<18}{'Years':<8}{'Score':<8}{'Review':<8}Matched")
    print("-" * 80)
    for r in rows:
        print(f"{r['file']:<16}{r['name']:<18}{str(r['years']):<8}{str(r['score']) + '/3':<8}{r['review']:<8}{', '.join(r['matched']) or 'none'}")


def main():
    if not __import__("os").getenv("GROQ_API_KEY"):
        sys.exit("GROQ_API_KEY is not set in this window.")

    files = sorted(DATA_DIR.glob("*.txt"))
    if not files:
        sys.exit(f"No .txt files found in {DATA_DIR}")

    client = Groq()
    rows = [process_file(client, path) for path in files]
    print_table(rows)
    print(f"\nLog saved to {LOG_FILE}")


if __name__ == "__main__":
    main()