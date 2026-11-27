"""Retrieval evaluation helpers using Hit Rate@k."""

test_dataset = [
    {
        "question": "What is Artificial Intelligence and how does narrow AI differ from general AI?",
        "relevant_ids": ["chunk_0"],
        "relevant_text": "Artificial Intelligence",
    },
    {
        "question": "What are the three main types of Machine Learning?",
        "relevant_ids": ["chunk_1"],
        "relevant_text": "supervised learning",
    },
    {
        "question": "How does Retrieval-Augmented Generation reduce LLM hallucinations?",
        "relevant_ids": ["chunk_2"],
        "relevant_text": "Retrieval-Augmented Generation",
    },
]


def hit_rate_at_k(retrieved_ids: list[str], relevant_ids: list[str], k: int = 5) -> int:
    """Return 1 if any relevant chunk ID appears in the top-k retrieved IDs, else 0."""
    return int(any(doc_id in relevant_ids for doc_id in retrieved_ids[:k]))


def evaluate_retrieval(dataset: list[dict], k: int = 5) -> float:
    """Evaluate reranked retrieval across dataset and return aggregate Hit Rate@k."""
    from cross_encoder import rerank_documents

    if not dataset:
        print(f"Dataset is empty. Hit Rate@{k}: 0.0000")
        return 0.0

    hits = 0
    for idx, item in enumerate(dataset, start=1):
        question = item["question"]
        relevant_ids = item.get("relevant_ids") or []
        relevant_text = (item.get("relevant_text") or "").strip().lower()

        results = rerank_documents(question, top_k=k, fetch_k=max(10, k))
        retrieved_ids = [doc["id"] for doc in results]

        if relevant_ids:
            hit = hit_rate_at_k(retrieved_ids, relevant_ids, k=k)
        elif relevant_text:
            hit = int(
                any(relevant_text in doc.get("text", "").lower() for doc in results[:k])
            )
        else:
            hit = 0

        # Fallback check on relevant_text if relevant_ids missed and relevant_text was provided
        if hit == 0 and relevant_ids and relevant_text:
            hit = int(
                any(relevant_text in doc.get("text", "").lower() for doc in results[:k])
            )

        hits += hit
        status = "HIT" if hit else "MISS"
        print(
            f"[{idx}/{len(dataset)}] {status} | Q: {question}\n"
            f"  Expected: {relevant_ids or relevant_text} | Retrieved@{k}: {retrieved_ids[:k]}"
        )

    score = hits / len(dataset)
    print(f"\nHit Rate@{k}: {hits}/{len(dataset)} = {score:.4f}")
    return score


if __name__ == "__main__":
    evaluate_retrieval(test_dataset, k=5)
