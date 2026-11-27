from pathlib import Path
 
import chromadb
from sentence_transformers import SentenceTransformer
 
from src.config import (
    CHROMA_DIR,
    COLLECTION_NAME,
    EMBEDDING_MODEL,
    KB_DIR,
)
 
 
def build_database() -> int:
    """Index every .txt policy file in knowledge_base/ into ChromaDB."""
    files = sorted(KB_DIR.glob("*.txt"))
    if not files:
        raise RuntimeError(f"No policy documents found in {KB_DIR}")
 
    documents = [path.read_text(encoding="utf-8") for path in files]
    ids = [path.name for path in files]
    metadatas = [{"source": path.name} for path in files]
 
    embedding_model = SentenceTransformer(EMBEDDING_MODEL)
    embeddings = embedding_model.encode(documents).tolist()
 
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    collection = client.get_or_create_collection(name=COLLECTION_NAME)
    collection.upsert(
        ids=ids,
        documents=documents,
        embeddings=embeddings,
        metadatas=metadatas,
    )
 
    print("Knowledge Base Created Successfully!")
    print(f"Documents indexed: {len(documents)}")
    return len(documents)
 
 
if __name__ == "__main__":
    build_database()