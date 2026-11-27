# Basic PDF RAG Chatbot & Visual Workbench

A modular Retrieval-Augmented Generation (RAG) pipeline and visual inspection workbench for PDF documents using `pypdf`, `sentence-transformers`, `chromadb`, a cross-encoder reranker, Google Gemini (`google-genai`), and FastAPI.

## Project Structure

- `load_document.py` — Extracts page-level text from `documents/sample.pdf` into `data/pages.json`.
- `clean_document.py` — Normalizes whitespace and strips control characters into `data/cleaned.json`.
- `chunk_document.py` — Splits cleaned pages into overlapping 500-character chunks (`CHUNK_OVERLAP = 100`) into `data/chunks.json`.
- `embeddings.py` — Loads `sentence-transformers/all-MiniLM-L6-v2` and generates normalized embeddings.
- `vector_database.py` — Persists chunk vectors in ChromaDB (`./chroma_db`, collection `rag_documents`) and retrieves top-k candidates.
- `cross_encoder.py` — Reranks vector search candidates using `cross-encoder/ms-marco-MiniLM-L-6-v2`.
- `chatbot.py` — Grounded study-tutor Q&A using `gemini-3.8-flash` with strict document-only prompting and interactive CLI loop.
- `evaluation.py` — Computes `Hit Rate@k` retrieval evaluation over `test_dataset`.
- `app.py` — FastAPI backend serving both live RAG mode and an automatic zero-dependency Demo Mode.
- `static/index.html` — Visual workbench to inspect chunks, compare vector search vs. cross-encoder reranking, and run evaluations.

## Setup

1. Create and activate a virtual environment:

   ```bash
   python3 -m venv venv
   source venv/bin/activate
   ```

2. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

3. Add your PDF document:

   Place a text-based PDF at `documents/sample.pdf`.

4. Configure your Gemini API key:

   ```bash
   cp .env.example .env
   ```

   Edit `.env` and replace `put_your_gemini_api_key_here` with your real `GEMINI_API_KEY`.

## Running the CLI Pipeline (in Order)

Execute each stage sequentially:

```bash
python load_document.py
python clean_document.py
python chunk_document.py
python vector_database.py
python chatbot.py
```

To run retrieval evaluation from the CLI:

```bash
python evaluation.py
```

## Launching the FastAPI Web UI

Start the workbench server:

```bash
python app.py
```

Then open [http://127.0.0.1:8000](http://127.0.0.1:8000) in your browser.

- If `documents/sample.pdf`, `sentence-transformers`, and a valid `GEMINI_API_KEY` are present, the workbench boots in **Live Mode** automatically.
- Otherwise, it boots in **Demo Mode** with a built-in 3-page AI/ML/RAG document so you can immediately inspect chunking, retrieval, reranking, and evaluation.

## Configuring `test_dataset` in `evaluation.py`

Open `evaluation.py` and edit `test_dataset` to match questions and expected chunk IDs (or text snippets) from your own `documents/sample.pdf`:

```python
test_dataset = [
    {
        "question": "Your domain question here?",
        "relevant_ids": ["chunk_0"],
    },
    # You can also use a "relevant_text" substring fallback if chunk IDs shift:
    {
        "question": "Another question?",
        "relevant_ids": ["chunk_4"],
        "relevant_text": "exact phrase expected in a retrieved chunk",
    },
]
```

After editing `data/chunks.json` (by running `chunk_document.py`), inspect the chunk IDs in `data/chunks.json` or the Web UI's **Document Chunks** rail to verify the `relevant_ids` for your questions.
