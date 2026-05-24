"""
evaluator.py
Tính toán các metrics chính của khóa luận:
- Exact Match (EM)
- Retrieval Hit (RH)
- Average Score
- Breakdown theo question type (one-hop / multi-hop)

Hỗ trợ xuất CSV và bảng cho thesis.
"""

import re
import pandas as pd
import logging
from typing import List, Dict, Any
from src.config import DEFAULT_CONFIG

logger = logging.getLogger(__name__)

def normalize_answer(s: str) -> str:
    """Lowercase + remove punctuation + strip."""
    s = s.lower().strip()
    s = re.sub(r'[^\w\s]', '', s)
    return s

def exact_match(pred: str, gold: str) -> int:
    return int(normalize_answer(pred) == normalize_answer(gold))

def retrieval_hit(evidence_texts: List[str], gold: str) -> float:
    gold_norm = normalize_answer(gold)
    for text in evidence_texts:
        if gold_norm in normalize_answer(text):
            return 1.0
    return 0.0

def compute_instance_metrics(result: Dict[str, Any], gold: str) -> Dict[str, float]:
    em = exact_match(result.get("answer", ""), gold)
    rh = result.get("retrieval_hit", 0.0)
    if rh == 0.0 and result.get("evidence"):
        rh = retrieval_hit([e["text"] for e in result["evidence"]], gold)
    avg = (em + rh) / 2.0
    return {"exact_match": em, "retrieval_hit": rh, "avg_score": avg}

def evaluate_batch(results: List[Dict], golds: List[str], question_types: List[str]) -> pd.DataFrame:
    """
    Trả về DataFrame chi tiết + summary.
    Dùng cho analyze_results.py để vẽ hình và xuất bảng thesis.
    """
    records = []
    for res, gold, qtype in zip(results, golds, question_types):
        m = compute_instance_metrics(res, gold)
        m.update({
            "question": res["question"],
            "method": res.get("method", "unknown"),
            "type": qtype,
            "refine_iters": res.get("refine_iters", 0)
        })
        records.append(m)

    df = pd.DataFrame(records)

    # Summary by method
    summary = df.groupby("method").agg({
        "exact_match": "mean",
        "retrieval_hit": "mean",
        "avg_score": "mean",
        "refine_iters": "mean"
    }).reset_index()

    # Breakdown by type
    by_type = df.groupby(["method", "type"]).agg({
        "exact_match": "mean",
        "retrieval_hit": "mean",
        "avg_score": "mean"
    }).reset_index()

    logger.info("Evaluation completed. Summary:\n" + str(summary))
    return df, summary, by_type

def save_results(df: pd.DataFrame, summary: pd.DataFrame, by_type: pd.DataFrame, out_dir: str):
    import os
    os.makedirs(out_dir, exist_ok=True)
    df.to_csv(f"{out_dir}/detailed_results.csv", index=False, encoding="utf-8-sig")
    summary.to_csv(f"{out_dir}/summary_by_method.csv", index=False, encoding="utf-8-sig")
    by_type.to_csv(f"{out_dir}/breakdown_by_type.csv", index=False, encoding="utf-8-sig")
    logger.info(f"Results saved to {out_dir}")