"""
proposer.py
Question Proposer cho Self-Evolving Search Agents.

Chức năng chính:
- generate_synthetic_batch: Sinh batch câu hỏi one-hop / multi-hop có kiểm soát difficulty.
- filter_curriculum: Chọn câu hỏi medium difficulty để "train" signal (mô phỏng Dr. Zero curriculum).

Vì là prototype, proposer dùng LLM prompt engineering thay vì model riêng.
"""

import json
import random
import logging
from typing import List, Dict
from src.llm import GroqClient
from src.config import DEFAULT_CONFIG

logger = logging.getLogger(__name__)

class QuestionProposer:
    def __init__(self, config=DEFAULT_CONFIG):
        self.llm = GroqClient(config)
        self.config = config

    def generate_synthetic_batch(self, n: int = 30, seed: int = 42) -> List[Dict]:
        """
        Sinh n câu hỏi synthetic.
        Prompt được thiết kế để tạo câu hỏi đa dạng về AI/LLM/RAG/Self-Evolving.
        """
        random.seed(seed)
        one_hop_n = int(n * self.config.one_hop_ratio)
        multi_hop_n = n - one_hop_n

        questions = []

        # One-hop examples
        prompt_one = f"""Sinh {one_hop_n} câu hỏi one-hop (chỉ cần 1 bước thông tin) về chủ đề Large Language Models, RAG, Search Agents, Transformer.
Mỗi câu hỏi nên có độ khó khác nhau (easy/medium/hard).
Định dạng JSON array: [{{"question": "...", "type": "one-hop", "topic": "..."}}]"""

        try:
            resp = self.llm.generate(prompt_one)
            parsed = json.loads(resp[resp.find("["):resp.rfind("]")+1])
            questions.extend(parsed[:one_hop_n])
        except Exception as e:
            logger.warning(f"Failed to parse one-hop synthetic: {e}. Using fallback.")
            questions.extend(self._fallback_questions(one_hop_n, "one-hop"))

        # Multi-hop
        prompt_multi = f"""Sinh {multi_hop_n} câu hỏi multi-hop (cần kết hợp 2+ facts) về cùng chủ đề.
Yêu cầu suy luận nhiều bước.
Định dạng JSON tương tự."""
        try:
            resp = self.llm.generate(prompt_multi)
            parsed = json.loads(resp[resp.find("["):resp.rfind("]")+1])
            questions.extend(parsed[:multi_hop_n])
        except:
            questions.extend(self._fallback_questions(multi_hop_n, "multi-hop"))

        # Gán difficulty ngẫu nhiên ban đầu (sẽ refine sau)
        for q in questions:
            q.setdefault("difficulty", random.choice(self.config.difficulties))
            q.setdefault("gold_answer", "TBD - cần generate sau nếu cần")

        logger.info(f"Generated {len(questions)} synthetic questions")
        return questions

    def _fallback_questions(self, n: int, qtype: str) -> List[Dict]:
        base = [
            {"question": "What is Retrieval-Augmented Generation?", "type": qtype},
            {"question": "Explain the difference between one-hop and multi-hop QA.", "type": qtype},
            {"question": "How does BM25 work in information retrieval?", "type": qtype},
        ]
        return (base * (n // len(base) + 1))[:n]

    def filter_curriculum(self, questions: List[Dict], solver_performance: Dict) -> List[Dict]:
        """
        Curriculum filtering: Giữ lại câu hỏi medium difficulty.
        Dùng LLM judge + solver performance để quyết định.
        Đây là phần then chốt mô phỏng self-evolving curriculum.
        """
        kept = []
        for q in questions:
            q_text = q["question"]
            success_rate = solver_performance.get(q_text, 0.5)  # default
            difficulty = self.llm.judge_difficulty(q_text, success_rate)
            q["difficulty"] = difficulty

            if difficulty == "medium":
                kept.append(q)
            elif difficulty == "easy" and random.random() < 0.3:  # giữ ít easy
                kept.append(q)

        # Giới hạn số lượng theo config
        max_keep = int(len(questions) * self.config.curriculum_keep_ratio)
        kept = kept[:max_keep]
        logger.info(f"Curriculum filter kept {len(kept)} / {len(questions)} questions (mostly medium)")
        return kept