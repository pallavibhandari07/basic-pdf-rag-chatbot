"""FastAPI backend for the PDF RAG Chatbot & Visual Workbench."""

import importlib.util
import math
import os
import re
from collections import Counter
from pathlib import Path
from typing import Optional

import uvicorn
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from chunk_document import CHUNK_OVERLAP, CHUNK_SIZE, chunk_pages, create_chunks
from clean_document import clean_document, clean_text
from evaluation import hit_rate_at_k, test_dataset
from load_document import PDF_PATH, load_document

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
NOT_FOUND_MESSAGE = "I don't know. The answer is not in the document."

DEMO_PAGES = [
    {
        "page": 1,
        "text": (
            "Artificial Intelligence (AI) refers to computer systems designed to perform "
            "tasks that typically require human intelligence, such as visual perception, "
            "speech recognition, reasoning, and decision-making. Narrow AI specializes in "
            "a single well-defined domain like translation or spam filtering, whereas "
            "Artificial General Intelligence (AGI) remains a theoretical goal aimed at "
            "broad human-level adaptability across unfamiliar tasks."
        ),
    },
    {
        "page": 2,
        "text": (
            "Machine Learning (ML) is a core subfield of AI where algorithms learn patterns "
            "from data instead of following explicit hand-coded rules. The three main "
            "paradigms are supervised learning (training on labeled examples for "
            "classification or regression), unsupervised learning (discovering hidden "
            "clusters or structure in unlabeled data), and reinforcement learning "
            "(learning optimal actions through trial-and-error reward signals)."
        ),
    },
    {
        "page": 3,
        "text": (
            "Deep Learning uses multi-layered neural networks, including Transformer "
            "architectures, to model complex language and vision representations. "
            "Retrieval-Augmented Generation (RAG) pairs dense vector search with a "
            "cross-encoder reranker so a language model grounds its answers in verified "
            "document chunks. By citing retrieved passages and refusing unsupported "
            "queries, RAG substantially reduces LLM hallucinations and keeps knowledge "
            "traceable to source pages."
        ),
    },
]

STATE: dict = {
    "mode": "demo",
    "pages": [],
    "cleaned_pages": [],
    "chunks": [],
}

app = FastAPI(title="PDF RAG Workbench", version="1.0.0")
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


class AskRequest(BaseModel):
    question: str
    top_k: int = 5
    fetch_k: int = 10


class EvaluateRequest(BaseModel):
    k: int = 5
    dataset: Optional[list[dict]] = None


def _has_real_api_key() -> bool:
    """Return True only when GEMINI_API_KEY is set and not the placeholder value."""
    load_dotenv(override=True)
    key = os.getenv("GEMINI_API_KEY", "").strip()
    return bool(key) and key != "put_your_gemini_api_key_here"


def _sentence_transformers_installed() -> bool:
    return importlib.util.find_spec("sentence_transformers") is not None


def _build_status() -> dict:
    pdf_exists = PDF_PATH.exists()
    api_key_set = _has_real_api_key()
    st_installed = _sentence_transformers_installed()
    return {
        "pdf_exists": pdf_exists,
        "api_key_set": api_key_set,
        "sentence_transformers_installed": st_installed,
        "live_ready": pdf_exists and st_installed and api_key_set,
        "active_mode": STATE["mode"],
        "pages_count": len(STATE["pages"]),
        "chunks_count": len(STATE["chunks"]),
        "default_dataset": test_dataset,
    }


def _tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def _cosine_similarity(tokens_a: list[str], tokens_b: list[str]) -> float:
    if not tokens_a or not tokens_b:
        return 0.0
    counts_a = Counter(tokens_a)
    counts_b = Counter(tokens_b)
    shared = set(counts_a) & set(counts_b)
    if not shared:
        return 0.0
    dot = sum(counts_a[t] * counts_b[t] for t in shared)
    norm_a = math.sqrt(sum(v * v for v in counts_a.values()))
    norm_b = math.sqrt(sum(v * v for v in counts_b.values()))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


def _demo_vector_search(question: str, top_k: int = 10) -> list[dict]:
    """Token cosine similarity search over in-memory chunks for Demo Mode."""
    q_tokens = _tokenize(question)
    scored: list[dict] = []
    for chunk in STATE["chunks"]:
        sim = _cosine_similarity(q_tokens, _tokenize(chunk["text"]))
        scored.append(
            {
                "id": chunk["id"],
                "text": chunk["text"],
                "page": chunk["page"],
                "distance": round(1.0 - sim, 6),
                "similarity": round(sim, 6),
            }
        )
    scored.sort(key=lambda item: item["distance"])
    return scored[:top_k]


def _demo_rerank(question: str, top_k: int = 5, fetch_k: int = 10) -> tuple[list[dict], list[dict]]:
    """Simulate two-stage retrieval: token cosine vector search + phrase/overlap rerank."""
    vector_results = _demo_vector_search(question, top_k=fetch_k)
    q_clean = re.sub(r"\s+", " ", question.lower()).strip()
    q_tokens = set(_tokenize(question))
    stopwords = {
        "what", "is", "are", "the", "a", "an", "in", "of", "to", "and",
        "or", "how", "does", "do", "from", "for", "with", "on", "by",
    }
    content_tokens = q_tokens - stopwords or q_tokens

    reranked: list[dict] = []
    for idx, item in enumerate(vector_results, start=1):
        text_lower = item["text"].lower()
        doc_tokens = set(_tokenize(item["text"]))
        overlap = len(content_tokens & doc_tokens)
        overlap_ratio = overlap / max(len(content_tokens), 1)
        phrase_bonus = 0.0
        if len(q_clean) > 4 and q_clean in text_lower:
            phrase_bonus += 1.5
        # Bigram match bonus to reward multi-word concept alignment
        q_words = [w for w in _tokenize(question) if w not in stopwords]
        for i in range(len(q_words) - 1):
            bigram = f"{q_words[i]} {q_words[i + 1]}"
            if bigram in text_lower:
                phrase_bonus += 0.45

        cosine_sim = 1.0 - item["distance"]
        # Negative-capable logit-like score so totally unrelated queries fall below 0.0
        if overlap == 0 and cosine_sim == 0.0:
            score = -2.5
        else:
            score = (cosine_sim * 2.0) + (overlap_ratio * 2.5) + phrase_bonus - 0.35

        reranked.append(
            {
                **item,
                "vector_rank": idx,
                "rerank_score": round(float(score), 4),
            }
        )

    reranked.sort(key=lambda item: item["rerank_score"], reverse=True)
    top_results = reranked[:top_k]
    for new_rank, item in enumerate(top_results, start=1):
        item["rerank_rank"] = new_rank
        item["rank_delta"] = item["vector_rank"] - new_rank
    return vector_results, top_results


def _run_demo_ingest() -> dict:
    cleaned = [
        {"page": page["page"], "text": clean_text(page["text"])}
        for page in DEMO_PAGES
    ]
    chunks = chunk_pages(cleaned, chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
    STATE["mode"] = "demo"
    STATE["pages"] = DEMO_PAGES
    STATE["cleaned_pages"] = cleaned
    STATE["chunks"] = chunks
    return {
        "message": "Ingested built-in 3-page demo document (Demo Mode).",
        "chunks": chunks,
        **_build_status(),
    }


def _attach_rank_metadata(
    vector_results: list[dict],
    reranked_results: list[dict],
) -> list[dict]:
    vector_rank_map = {
        item["id"]: idx for idx, item in enumerate(vector_results, start=1)
    }
    annotated: list[dict] = []
    for new_rank, item in enumerate(reranked_results, start=1):
        v_rank = vector_rank_map.get(item["id"], new_rank)
        annotated.append(
            {
                **item,
                "vector_rank": v_rank,
                "rerank_rank": new_rank,
                "rank_delta": v_rank - new_rank,
            }
        )
    return annotated


@app.get("/")
def serve_index():
    return FileResponse(str(STATIC_DIR / "index.html"))


@app.get("/api/status")
def get_status():
    return _build_status()


@app.post("/api/ingest")
def ingest_document(use_demo: bool = Query(default=True)):
    if not use_demo and PDF_PATH.exists():
        pages = load_document()
        cleaned = clean_document()
        chunks = create_chunks()
        STATE["pages"] = pages
        STATE["cleaned_pages"] = cleaned
        STATE["chunks"] = chunks

        if _sentence_transformers_installed():
            from vector_database import store_vectors

            store_vectors()
            STATE["mode"] = "live"
            message = f"Indexed {len(chunks)} chunk(s) from {PDF_PATH} into ChromaDB (Live Mode)."
        else:
            STATE["mode"] = "demo"
            message = (
                f"Loaded {len(chunks)} chunk(s) from {PDF_PATH}, but sentence-transformers "
                "is not installed; using Demo Mode retrieval."
            )

        return {
            "message": message,
            "chunks": chunks,
            **_build_status(),
        }

    return _run_demo_ingest()


@app.post("/api/ask")
def ask_endpoint(payload: AskRequest):
    question = payload.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Question must not be empty.")

    if not STATE["chunks"]:
        _run_demo_ingest()

    used_fallback = False

    if STATE["mode"] == "live":
        from chatbot import MIN_RERANK_SCORE, ask_question
        from cross_encoder import rerank_documents
        from vector_database import retrieve_documents

        vector_results = retrieve_documents(question, top_k=payload.fetch_k)
        raw_reranked = rerank_documents(
            question,
            top_k=payload.top_k,
            fetch_k=payload.fetch_k,
        )
        reranked_results = _attach_rank_metadata(vector_results, raw_reranked)

        try:
            answer = ask_question(question)
        except Exception as exc:
            used_fallback = True
            if not reranked_results or reranked_results[0].get("rerank_score", -1.0) < MIN_RERANK_SCORE:
                answer = NOT_FOUND_MESSAGE
            else:
                top_doc = reranked_results[0]
                answer = (
                    f"[Notice: Gemini generation fell back ({type(exc).__name__}: {exc})]\n\n"
                    f"Top grounded excerpt [Page {top_doc['page']}]:\n{top_doc['text']}"
                )
    else:
        vector_results, reranked_results = _demo_rerank(
            question,
            top_k=payload.top_k,
            fetch_k=payload.fetch_k,
        )
        if not reranked_results or reranked_results[0]["rerank_score"] <= 0.0:
            answer = NOT_FOUND_MESSAGE
        else:
            top_docs = [d for d in reranked_results[:2] if d["rerank_score"] > 0.0]
            cited_lines = [
                f"[Page {doc['page']}] {doc['text']}" for doc in top_docs
            ]
            answer = (
                "Demo Mode (grounded extractive synthesis from top reranked chunks):\n\n"
                + "\n\n".join(cited_lines)
            )

    return {
        "mode": STATE["mode"],
        "question": question,
        "answer": answer,
        "used_fallback": used_fallback,
        "vector_results": vector_results,
        "reranked_results": reranked_results,
    }


@app.post("/api/evaluate")
def evaluate_endpoint(payload: EvaluateRequest):
    k = max(1, payload.k)
    dataset = payload.dataset if payload.dataset is not None else test_dataset

    if not STATE["chunks"]:
        _run_demo_ingest()

    rows: list[dict] = []
    for item in dataset:
        question = item["question"]
        relevant_ids = item.get("relevant_ids") or []
        relevant_text = (item.get("relevant_text") or "").strip().lower()

        if STATE["mode"] == "live":
            from cross_encoder import rerank_documents

            results = rerank_documents(question, top_k=k, fetch_k=max(10, k))
        else:
            _, results = _demo_rerank(question, top_k=k, fetch_k=max(10, k))

        retrieved_ids = [doc["id"] for doc in results]
        if relevant_ids:
            hit = hit_rate_at_k(retrieved_ids, relevant_ids, k=k)
        elif relevant_text:
            hit = int(
                any(relevant_text in doc.get("text", "").lower() for doc in results[:k])
            )
        else:
            hit = 0

        if hit == 0 and relevant_ids and relevant_text:
            hit = int(
                any(relevant_text in doc.get("text", "").lower() for doc in results[:k])
            )

        rows.append(
            {
                "question": question,
                "relevant_ids": relevant_ids,
                "retrieved_ids": retrieved_ids[:k],
                "top_score": results[0].get("rerank_score") if results else None,
                "hit": hit,
            }
        )

    total = len(rows)
    hits = sum(row["hit"] for row in rows)
    hit_rate = round((hits / total), 4) if total else 0.0

    return {
        "k": k,
        "total": total,
        "hits": hits,
        "hit_rate": hit_rate,
        "rows": rows,
    }


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)
