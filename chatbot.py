"""Grounded Gemini study-tutor chatbot backed by cross-encoder reranked retrieval."""

import os
from dotenv import load_dotenv
from google import genai

from cross_encoder import rerank_documents

load_dotenv()

API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
client = genai.Client(api_key=API_KEY) if API_KEY else None

GEMINI_MODEL = "gemini-3.8-flash"
MIN_RERANK_SCORE = 0.0
NOT_FOUND_MESSAGE = "I don't know. The answer is not in the document."


def ask_question(question: str) -> str:
    """Answer a question strictly from reranked document chunks using Gemini."""
    docs = rerank_documents(question, top_k=5, fetch_k=10)
    if not docs:
        return NOT_FOUND_MESSAGE

    best_score = docs[0].get("rerank_score", float("-inf"))
    if best_score < MIN_RERANK_SCORE:
        return NOT_FOUND_MESSAGE

    if client is None:
        raise RuntimeError(
            "GEMINI_API_KEY is not configured. Add it to your .env file."
        )

    context = "\n\n".join(
        f"[Page {doc['page']}] {doc['text']}" for doc in docs
    )
    prompt = (
        "You are a helpful, accurate study tutor. Answer the user's question using ONLY "
        "the provided document excerpts below. Cite page numbers like [Page X] when "
        "stating facts. If the excerpts do not contain enough information to answer the "
        f"question, reply with exactly: \"{NOT_FOUND_MESSAGE}\"\n\n"
        f"Document Excerpts:\n{context}\n\n"
        f"Question: {question}\n\n"
        "Answer:"
    )

    response = client.models.generate_content(
        model=GEMINI_MODEL,
        contents=prompt,
    )
    text = (response.text or "").strip()
    return text or NOT_FOUND_MESSAGE


if __name__ == "__main__":
    print("PDF RAG Chatbot ready. Type 'exit' or 'quit' to stop.\n")
    while True:
        try:
            user_question = input("Ask a question: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if not user_question:
            continue
        if user_question.lower() in {"exit", "quit"}:
            print("Goodbye!")
            break

        print("\nAnswer:")
        print(ask_question(user_question))
        print()
