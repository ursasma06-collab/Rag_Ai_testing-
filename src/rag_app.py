from __future__ import annotations
 
from functools import lru_cache
from typing import Any
 
import chromadb
import requests
from sentence_transformers import SentenceTransformer
 
from src.config import (
    CHROMA_DIR,
    COLLECTION_NAME,
    EMBEDDING_MODEL,
    MODEL,
    OLLAMA_CHAT_URL,
)
 
 
@lru_cache(maxsize=1)
def get_embedding_model() -> SentenceTransformer:
    """Load the embedding model once per Python process."""
    return SentenceTransformer(EMBEDDING_MODEL)
 
 
@lru_cache(maxsize=1)
def get_collection():
    """Open the persistent ChromaDB collection."""
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    return client.get_or_create_collection(name=COLLECTION_NAME)
 
 
def retrieve_context(question: str, n_results: int = 3) -> list[dict[str, Any]]:
    """Return the most relevant policy chunks and their source metadata."""
    if not isinstance(question, str) or not question.strip():
        raise ValueError("Question must not be empty.")
 
    collection = get_collection()
    if collection.count() == 0:
        raise RuntimeError(
            "Knowledge base is empty. Run: python build_knowledge_base.py"
        )
 
    query_embedding = get_embedding_model().encode(question).tolist()
    result = collection.query(
        query_embeddings=[query_embedding],
        n_results=min(n_results, collection.count()),
        include=["documents", "metadatas", "distances"],
    )
 
    documents = (result.get("documents") or [[]])[0]
    metadatas = (result.get("metadatas") or [[]])[0]
    distances = (result.get("distances") or [[]])[0]
 
    return [
        {
            "text": document,
            "source": (metadata or {}).get("source", "unknown"),
            "distance": distances[index] if index < len(distances) else None,
        }
        for index, (document, metadata) in enumerate(zip(documents, metadatas))
    ]
 
 
def ask_question(question: str) -> dict[str, Any]:
    """Retrieve policy context and ask Ollama to answer only from that context."""
    retrieved = retrieve_context(question)
    context_text = "\n\n".join(
        f"Source: {item['source']}\nContent: {item['text']}"
        for item in retrieved
    )
 
    prompt = f"""You are an Enterprise HR AI Assistant.
Answer the employee question using only the provided policy documents.
If the information is not available, clearly state that the policy does not
provide this information. Do not invent policy information.
 
QUESTION:
{question}
 
CONTEXT:
{context_text}
 
Provide:
1. Answer
2. Sources used
"""
 
    response = requests.post(
        OLLAMA_CHAT_URL,
        json={
            "model": MODEL,
            "messages": [{"role": "user", "content": prompt}],
            "stream": False,
        },
        timeout=180,
    )
    response.raise_for_status()
    answer = response.json()["message"]["content"]
 
    return {
        "question": question,
        "context": retrieved,
        "answer": answer,
        "sources": sorted({item["source"] for item in retrieved}),
    }
 
 
if __name__ == "__main__":
    user_question = input("Enter your HR question: ").strip()
    if not user_question:
        print("Please enter a question.")
    else:
        result = ask_question(user_question)
        print("\n===== AI RESPONSE =====\n")
        print(result["answer"])
        print("\n===== RETRIEVED SOURCES =====\n")
        for source in result["sources"]:
            print(source)
