"""Load text per page from a PDF document and save it as JSON."""

import json
from pathlib import Path
from pypdf import PdfReader

PDF_PATH = Path("documents/sample.pdf")
OUTPUT_PATH = Path("data/pages.json")


def load_document(
    pdf_path: Path = PDF_PATH,
    output_path: Path = OUTPUT_PATH,
) -> list[dict]:
    """Extract 1-indexed page text from a PDF file and persist to JSON."""
    if not pdf_path.exists():
        raise FileNotFoundError(
            f"PDF file not found at '{pdf_path}'. Place a text-based PDF at '{PDF_PATH}'."
        )

    reader = PdfReader(str(pdf_path))
    pages: list[dict] = []
    has_selectable_text = False

    for page_number, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        if text.strip():
            has_selectable_text = True
        pages.append({"page": page_number, "text": text})

    if not has_selectable_text:
        raise ValueError(
            f"No selectable text found in '{pdf_path}'. "
            "Ensure the PDF is text-based rather than a scanned image."
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(pages, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return pages


if __name__ == "__main__":
    loaded_pages = load_document()
    print(f"Loaded {len(loaded_pages)} page(s) -> {OUTPUT_PATH}")
