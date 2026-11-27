"""ChromaDB persistent vector store and semantic retrieval helper."""

import json
from pathlib import Path
import chromadb

from embeddings import create_embeddings

CHUNKS_PATH = Path("data/chunks.json")
DB_PATH = "./chroma_db"
COLLECTION_NAME = "rag_documents"

client = chromadb.PersistentClient(path=DB_PATH)
collection = client.get_or_create_collection(
    name=COLLECTION_NAME,
    metadata={"hnsw:space": "cosine"},
)


def store_vectors(chunks_path: Path = CHUNKS_PATH) -> int:
    """Clear existing collection records, embed all chunks, and store them in ChromaDB."""
    if not chunks_path.exists():
        raise FileNotFoundError(
            f"Chunks file not found at '{chunks_path}'. Run chunk_document.py first."
        )

    chunks = json.loads(chunks_path.read_text(encoding="utf-8"))
    existing = collection.get()
    existing_ids = existing.get("ids") or []
    if existing_ids:
        collection.delete(ids=existing_ids)

    if not chunks:
        return 0

    ids = [chunk["id"] for chunk in chunks]
    documents = [chunk["text"] for chunk in chunks]
    metadatas = [{"page": int(chunk["page"])} for chunk in chunks]
    embeddings = create_embeddings(documents)
    embeddings_list = (
        embeddings.tolist() if hasattr(embeddings, "tolist") else list(embeddings)
    )

    collection.add(
        ids=ids,
        documents=documents,
        embeddings=embeddings_list,
        metadatas=metadatas,
    )
    return len(chunks)


def retrieve_documents(question: str, top_k: int = 5) -> list[dict]:
    """Query ChromaDB with an embedded question and return top matching chunks."""
    total = collection.count()
    if total == 0 or top_k <= 0:
        return []

    query_embedding = create_embeddings([question])
    query_list = (
        query_embedding.tolist()
        if hasattr(query_embedding, "tolist")
        else list(query_embedding)
    )
    n_results = min(top_k, total)
    results = collection.query(
        query_embeddings=query_list,
        n_results=n_results,
        include=["documents", "metadatas", "distances"],
    )

    ids = (results.get("ids") or [[]])[0]
    docs = (results.get("documents") or [[]])[0]
    metas = (results.get("metadatas") or [[]])[0]
    distances = (results.get("distances") or [[]])[0]

    retrieved: list[dict] = []
    for doc_id, text, meta, distance in zip(ids, docs, metas, distances):
        retrieved.append(
            {
                "id": doc_id,
                "text": text,
                "page": int((meta or {}).get("page", 0)),
                "distance": float(distance),
            }
        )
    return retrieved


if __name__ == "__main__":
    count = store_vectors()
    print(f"Stored {count} chunk vector(s) in '{COLLECTION_NAME}' at '{DB_PATH}'")
