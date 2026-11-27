"""Split cleaned pages into overlapping fixed-size character chunks."""

import json
from pathlib import Path

CHUNK_SIZE = 500
CHUNK_OVERLAP = 100
INPUT_PATH = Path("data/cleaned.json")
OUTPUT_PATH = Path("data/chunks.json")


def chunk_pages(
    cleaned_pages: list[dict],
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
) -> list[dict]:
    """Split an in-memory list of cleaned page dicts into overlapping chunks."""
    if chunk_size <= 0:
        raise ValueError(f"CHUNK_SIZE must be > 0, got {chunk_size}.")
    if not (0 <= chunk_overlap < chunk_size):
        raise ValueError(
            f"CHUNK_OVERLAP must satisfy 0 <= CHUNK_OVERLAP < CHUNK_SIZE, "
            f"got overlap={chunk_overlap}, size={chunk_size}."
        )

    step = chunk_size - chunk_overlap
    chunks: list[dict] = []
    chunk_number = 0

    for page_item in cleaned_pages:
        page_num = int(page_item["page"])
        text = page_item.get("text", "")
        if not text:
            continue

        for start in range(0, len(text), step):
            piece = text[start : start + chunk_size].strip()
            if piece:
                chunks.append(
                    {
                        "id": f"chunk_{chunk_number}",
                        "page": page_num,
                        "text": piece,
                    }
                )
                chunk_number += 1
            if start + chunk_size >= len(text):
                break

    return chunks


def create_chunks(
    input_path: Path = INPUT_PATH,
    output_path: Path = OUTPUT_PATH,
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
) -> list[dict]:
    """Chunk each cleaned page using a sliding window and persist to JSON."""
    if not input_path.exists():
        raise FileNotFoundError(
            f"Cleaned pages file not found at '{input_path}'. Run clean_document.py first."
        )

    cleaned_pages = json.loads(input_path.read_text(encoding="utf-8"))
    chunks = chunk_pages(
        cleaned_pages,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(chunks, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return chunks


if __name__ == "__main__":
    created = create_chunks()
    print(f"Created {len(created)} chunk(s) -> {OUTPUT_PATH}")
