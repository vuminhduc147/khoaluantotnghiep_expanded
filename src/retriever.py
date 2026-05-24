"""
retriever.py
BM25Retriever đơn giản nhưng đầy đủ cho prototype.
Hỗ trợ load corpus JSON, retrieve Top-K.
"""

import json
import logging
from rank_bm25 import BM25Okapi
from typing import List, Dict
from src.config import DEFAULT_CONFIG

logger = logging.getLogger(__name__)

class BM25Retriever:
    def __init__(self, corpus_path: str = None, config=DEFAULT_CONFIG):
        self.config = config
        path = corpus_path or config.corpus_path
        with open(path, "r", encoding="utf-8") as f:
            self.corpus = json.load(f)
        self.texts = [item["text"] for item in self.corpus]
        tokenized = [t.split() for t in self.texts]
        self.bm25 = BM25Okapi(tokenized)
        logger.info(f"Loaded corpus with {len(self.corpus)} documents")

    def retrieve(self, query: str, top_k: int = None) -> List[Dict]:
        k = top_k or self.config.top_k
        scores = self.bm25.get_scores(query.split())
        top_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:k]
        results = []
        for idx in top_indices:
            results.append({
                "id": self.corpus[idx].get("id", idx),
                "text": self.texts[idx],
                "score": float(scores[idx])
            })
        return results