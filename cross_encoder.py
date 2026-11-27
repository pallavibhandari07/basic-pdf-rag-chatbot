"""Cross-encoder reranking over initial vector search candidates."""

from sentence_transformers import CrossEncoder

from vector_database import retrieve_documents

RERANKER_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"
reranker = CrossEncoder(RERANKER_NAME)


def rerank_documents(
    question: str,
    top_k: int = 5,
    fetch_k: int = 10,
) -> list[dict]:
    """Retrieve vector candidates, score them with a cross-encoder, and return top_k."""
    candidates = retrieve_documents(question, top_k=fetch_k)
    if not candidates or top_k <= 0:
        return []

    pairs = [[question, item["text"]] for item in candidates]
    scores = reranker.predict(pairs)

    for item, score in zip(candidates, scores):
        item["rerank_score"] = float(score)

    candidates.sort(key=lambda item: item["rerank_score"], reverse=True)
    return candidates[:top_k]
