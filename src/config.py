from pathlib import Path
 
ROOT_DIR = Path(__file__).resolve().parent.parent
KB_DIR = ROOT_DIR / "knowledge_base"
CHROMA_DIR = ROOT_DIR / "chroma_db"
OLLAMA_CHAT_URL = "http://localhost:11434/api/chat"
MODEL = "llama3"
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
COLLECTION_NAME = "hr_policies"