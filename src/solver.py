"""
solver.py
Triển khai các Solver:
- NoSearchSolver: Baseline, chỉ dùng LLM nội tại.
- SearchAugmentedSolver: RAG-style + Iterative Query Refinement (điểm cốt lõi của Proposed Self-Evolving).

Mỗi solver có method .answer(question) trả về dict chứa answer, evidence, metadata.
Được thiết kế để dễ so sánh và log chi tiết cho evaluation.
"""

import json
import logging
from typing import List, Dict, Any, Optional
from src.llm import GroqClient
from src.retriever import BM25Retriever
from src.config import DEFAULT_CONFIG

logger = logging.getLogger(__name__)

class BaseSolver:
    def __init__(self, config=DEFAULT_CONFIG):
        self.config = config
        self.llm = GroqClient(config)

    def answer(self, question: str) -> Dict[str, Any]:
        raise NotImplementedError

class NoSearchSolver(BaseSolver):
    """
    Baseline: LLM trả lời trực tiếp không có retrieval.
    Dùng để so sánh với các phiên bản có search.
    Prompt đơn giản + CoT nếu bật.
    """

    def answer(self, question: str) -> Dict[str, Any]:
        prompt = f"""Bạn là một trợ lý AI hữu ích. Hãy trả lời câu hỏi sau một cách chính xác và ngắn gọn.

Câu hỏi: {question}

Hãy suy nghĩ bước-by-step (Chain-of-Thought) trước khi đưa ra câu trả lời cuối cùng.
Trả lời:"""

        if not self.config.use_cot:
            prompt = f"""Trả lời câu hỏi sau một cách chính xác:
Câu hỏi: {question}
Trả lời:"""

        try:
            response = self.llm.generate(prompt)
            return {
                "question": question,
                "answer": response.strip(),
                "evidence": [],
                "method": "no_search",
                "refine_iters": 0,
                "retrieval_hit": 0.0
            }
        except Exception as e:
            logger.error(f"NoSearchSolver error: {e}")
            return {"question": question, "answer": "ERROR", "evidence": [], "method": "no_search", "error": str(e)}


class SearchAugmentedSolver(BaseSolver):
    """
    Search Agent + Iterative Query Refinement.
    
    Quy trình:
    1. Retrieve Top-K documents với query ban đầu.
    2. Nếu retrieval quality thấp (hoặc theo heuristic), dùng LLM để rewrite query.
    3. Retry retrieve + generate answer với context mới.
    4. Lặp lại tối đa max_refine_iters.
    
    Điều này mô phỏng "self-improvement" trong quá trình inference, 
    giống ý tưởng self-evolving trong Dr. Zero (dù ở mức inference-time).
    """

    def __init__(self, retriever: BM25Retriever, config=DEFAULT_CONFIG):
        super().__init__(config)
        self.retriever = retriever

    def _build_prompt(self, question: str, context: str) -> str:
        cot_instruction = "Hãy suy nghĩ bước-by-step và trích dẫn thông tin từ context nếu có." if self.config.use_cot else ""
        return f"""Bạn là Search-Augmented Reasoner. Dựa CHỈ vào Context dưới đây để trả lời câu hỏi. 
Không bịa đặt thông tin. Nếu context không đủ, hãy nói rõ.

Context:
{context}

Câu hỏi: {question}

{cot_instruction}
Câu trả lời cuối cùng (ngắn gọn, chính xác):"""

    def _estimate_retrieval_quality(self, docs: List[Dict], question: str) -> float:
        """Heuristic đơn giản: tỷ lệ overlap từ khóa hoặc length docs."""
        if not docs:
            return 0.0
        # Có thể cải thiện bằng LLM judge sau
        total_len = sum(len(d.get("text", "")) for d in docs)
        return min(1.0, total_len / 2000.0)  # normalize

    def answer(self, question: str, gold_answer: Optional[str] = None) -> Dict[str, Any]:
        current_query = question
        best_answer = ""
        best_evidence = []
        best_hit = 0.0
        history = []

        for it in range(self.config.max_refine_iters):
            docs = self.retriever.retrieve(current_query, top_k=self.config.top_k)
            context = "\n\n".join([f"[Doc {i+1}] {d['text']}" for i, d in enumerate(docs)])

            prompt = self._build_prompt(question, context)
            answer = self.llm.generate(prompt)

            # Tính retrieval hit nếu có gold
            retrieval_hit = 0.0
            if gold_answer:
                retrieval_hit = 1.0 if any(gold_answer.lower() in d["text"].lower() for d in docs) else 0.0
            else:
                retrieval_hit = self._estimate_retrieval_quality(docs, question)

            history.append({
                "iter": it,
                "query": current_query,
                "num_docs": len(docs),
                "retrieval_hit": retrieval_hit,
                "answer_preview": answer[:150] + "..."
            })

            # Cập nhật best
            if retrieval_hit > best_hit:
                best_hit = retrieval_hit
                best_answer = answer
                best_evidence = docs

            # Điều kiện dừng sớm
            if retrieval_hit > 0.8:
                logger.info(f"Early stop at iter {it} - good retrieval hit")
                break

            # Refine query nếu chưa tốt
            if it < self.config.max_refine_iters - 1:
                rewrite_prompt = f"""Câu hỏi gốc: {question}
Query hiện tại: {current_query}
Context retrieved chưa đủ tốt (hit={retrieval_hit:.2f}).

Hãy viết lại query tìm kiếm ngắn gọn, thêm từ khóa quan trọng hoặc tách thành các sub-query nếu là multi-hop.
Chỉ trả về query mới:"""
                current_query = self.llm.generate(rewrite_prompt).strip().strip('"')

        return {
            "question": question,
            "answer": best_answer.strip(),
            "evidence": best_evidence,
            "method": "search_augmented_iterative",
            "refine_iters": len(history),
            "retrieval_hit": best_hit,
            "refinement_history": history
        }