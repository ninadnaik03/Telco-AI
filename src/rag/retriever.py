import faiss
import json
import numpy as np
from sentence_transformers import SentenceTransformer

from src.rag.documents import select_valid_documents

class Retriever:
    def __init__(self, index_path, data_path, embedding_model):
        self.index = faiss.read_index(index_path)

        with open(data_path, "r") as f:
            self.data = json.load(f)

        if not isinstance(self.data, list):
            raise ValueError("knowledge base must be a JSON array")
        if self.index.ntotal > len(self.data):
            raise ValueError(
                f"FAISS index contains {self.index.ntotal} vectors but knowledge base has {len(self.data)} documents"
            )
        for position, document in enumerate(self.data):
            document.setdefault("id", f"telecom-kb-{position}")

        self.embedder = SentenceTransformer(embedding_model)

    def search(self, query, top_k=5):
        if not self.data or self.index.ntotal == 0 or top_k <= 0:
            return []
        limit = min(int(top_k), self.index.ntotal, len(self.data))
        q_emb = np.asarray(self.embedder.encode([query]), dtype=np.float32)
        _, indices = self.index.search(q_emb, limit)
        return select_valid_documents(self.data, indices[0])
