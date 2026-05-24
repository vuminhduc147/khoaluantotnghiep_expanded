"""
self_evolving.py
Triển khai Proposed Self-Evolving Search Agent ở mức rút gọn.

Vòng lặp chính (mô phỏng Dr. Zero):
for round in evolution_rounds:
    1. Proposer sinh synthetic questions (có difficulty)
    2. Solver (SearchAugmented) giải chúng + iterative refinement
    3. Evaluator tính performance
    4. Curriculum filter: giữ medium difficulty questions
    5. Dùng performance để update few-shot examples hoặc prompt cho solver (pseudo-evolution)
    6. Log & lưu trajectory để phân tích

Kết quả cuối: solver "tốt hơn" qua các round (thể hiện qua retrieval_hit và avg_score cải thiện).
"""

import json
import logging
import pandas as pd
from typing import List, Dict
from src.proposer import QuestionProposer
from src.solver import SearchAugmentedSolver
from src.evaluator import evaluate_batch, save_results
from src.retriever import BM25Retriever
from src.config import DEFAULT_CONFIG

logger = logging.getLogger(__name__)

class SelfEvolvingManager:
    def __init__(self, retriever: BM25Retriever, config=DEFAULT_CONFIG):
        self.config = config
        self.proposer = QuestionProposer(config)
        self.solver = SearchAugmentedSolver(retriever, config)
        self.retriever = retriever

    def run_evolution(self, evolution_rounds: int = None) -> Dict:
        """
        Chạy toàn bộ self-evolving simulation.
        Trả về dict chứa history performance qua các round.
        """
        rounds = evolution_rounds or self.config.evolution_rounds
        history = []
        current_fewshot = ""  # Có thể enrich sau

        for r in range(rounds):
            logger.info(f"=== Self-Evolving Round {r+1}/{rounds} ===")

            # 1. Generate
            synthetic = self.proposer.generate_synthetic_batch(
                n=self.config.num_synthetic_per_round, seed=42 + r
            )

            # 2. Solve + evaluate (dùng gold TBD nên chỉ tính RH heuristic)
            results = []
            golds = []
            types = []
            perf_dict = {}  # question -> success proxy

            for q in synthetic:
                gold = q.get("gold_answer", "")
                res = self.solver.answer(q["question"], gold_answer=gold if gold != "TBD" else None)
                results.append(res)
                golds.append(gold)
                types.append(q.get("type", "unknown"))
                perf_dict[q["question"]] = res.get("retrieval_hit", 0.0)

            # 3. Curriculum filter
            kept = self.proposer.filter_curriculum(synthetic, perf_dict)

            # 4. (Pseudo) Evolution: enrich prompt solver với successful cases (đơn giản)
            successful = [q for q in kept if perf_dict.get(q["question"], 0) > 0.6]
            if successful:
                current_fewshot = self._build_fewshot(successful[:3])
                # Trong thực tế có thể update system prompt của solver.llm

            # 5. Metrics cho round này
            df, summary, by_type = evaluate_batch(results, golds, types)
            round_stats = {
                "round": r + 1,
                "num_synthetic": len(synthetic),
                "kept_curriculum": len(kept),
                "avg_retrieval_hit": summary["retrieval_hit"].mean() if not summary.empty else 0,
                "avg_exact_match": summary["exact_match"].mean() if not summary.empty else 0,
            }
            history.append(round_stats)
            logger.info(f"Round {r+1} stats: {round_stats}")

            # Lưu intermediate
            df.to_csv(f"{self.config.results_dir}/round_{r+1}_results.csv", index=False)

        return {"history": history, "final_fewshot": current_fewshot}

    def _build_fewshot(self, examples: List[Dict]) -> str:
        shots = []
        for ex in examples:
            shots.append(f"Q: {ex['question']}\nA: (successful trajectory)")
        return "\n\n".join(shots)