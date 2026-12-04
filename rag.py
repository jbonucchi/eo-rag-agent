"""Simple local RAG utilities using sentence-transformers + Chroma."""

from pathlib import Path
from typing import List
import chromadb
from sentence_transformers import SentenceTransformer

class LocalRAG:
    def __init__(self, docs_dir: str = "data/docs", collection_name: str = "eo_docs"):
        self.docs_dir = Path(docs_dir)
        self.embedder = SentenceTransformer("all-MiniLM-L6-v2")
        self.client = chromadb.Client()  # in-memory for starter; switch to PersistentClient for disk
        self.collection = self.client.get_or_create_collection(collection_name)
        self._index_docs()

    def _index_docs(self):
        if self.collection.count() > 0:
            return  # already indexed
        docs = []
        ids = []
        for i, path in enumerate(self.docs_dir.glob("*.md")):
            text = path.read_text()
            docs.append(text)
            ids.append(f"doc_{i}")
        if docs:
            embeddings = self.embedder.encode(docs).tolist()
            self.collection.add(documents=docs, embeddings=embeddings, ids=ids)

    def retrieve(self, query: str, n_results: int = 2) -> List[str]:
        q_emb = self.embedder.encode([query]).tolist()
        results = self.collection.query(query_embeddings=q_emb, n_results=n_results)
        return results["documents"][0] if results["documents"] else []
