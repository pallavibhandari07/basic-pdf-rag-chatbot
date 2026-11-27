"""Embedding wrapper using sentence-transformers/all-MiniLM-L6-v2."""

from sentence_transformers import SentenceTransformer

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
embedding_model = SentenceTransformer(MODEL_NAME)


def create_embeddings(texts: list[str]):
    """Generate L2-normalized embeddings for a list of strings."""
    if not texts:
        return []
    return embedding_model.encode(
        texts,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
