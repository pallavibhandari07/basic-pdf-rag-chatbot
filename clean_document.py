"""Clean extracted PDF page text by removing control characters and extra whitespace."""

import json
import re
from pathlib import Path

INPUT_PATH = Path("data/pages.json")
OUTPUT_PATH = Path("data/cleaned.json")


def clean_text(text: str) -> str:
    """Strip control characters and collapse runs of whitespace."""
    cleaned = re.sub(r"[\x00-\x08\x0b-\x1f\x7f]", " ", text)
    return re.sub(r"\s+", " ", cleaned).strip()


def clean_document(
    input_path: Path = INPUT_PATH,
    output_path: Path = OUTPUT_PATH,
) -> list[dict]:
    """Read extracted pages, clean each page's text, and write cleaned JSON."""
    if not input_path.exists():
        raise FileNotFoundError(
            f"Input pages file not found at '{input_path}'. Run load_document.py first."
        )

    pages = json.loads(input_path.read_text(encoding="utf-8"))
    cleaned_pages = [
        {"page": page["page"], "text": clean_text(page.get("text", ""))}
        for page in pages
    ]

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(cleaned_pages, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return cleaned_pages


if __name__ == "__main__":
    result = clean_document()
    print(f"Cleaned {len(result)} page(s) -> {OUTPUT_PATH}")
