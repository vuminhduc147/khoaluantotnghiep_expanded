"""
config.py
Quản lý cấu hình hyperparameters cho toàn bộ hệ thống.
Dễ dàng thay đổi để chạy ablation studies hoặc reproduce kết quả khóa luận.
"""

from dataclasses import dataclass, field
from typing import List, Optional
import os
from dotenv import load_dotenv

load_dotenv()

@dataclass
class Config:
    # LLM
    groq_api_key: str = os.getenv("GROQ_API_KEY", "")
    model_name: str = "llama-3.3-70b-versatile"  # hoặc "llama-3.1-8b-instant" cho nhanh & rẻ
    temperature: float = 0.3
    max_tokens: int = 1024

    # Retriever
    corpus_path: str = "data/corpus.json"
    top_k: int = 5
    chunk_size: int = 512  # nếu sau này chunking lớn hơn

    # Solver
    max_refine_iters: int = 3          # Số vòng iterative query refinement
    use_cot: bool = True               # Chain-of-Thought prompting

    # Proposer & Synthetic
    num_synthetic_per_round: int = 40
    difficulties: List[str] = field(default_factory=lambda: ["easy", "medium", "hard"])
    one_hop_ratio: float = 0.6         # Tỷ lệ câu hỏi one-hop vs multi-hop

    # Self-Evolving
    evolution_rounds: int = 3
    curriculum_keep_ratio: float = 0.6 # Giữ lại % câu hỏi medium difficulty
    min_retrieval_for_medium: float = 0.4

    # Evaluation
    test_questions_path: str = "data/test_questions.json"
    results_dir: str = "results"
    seed: int = 42

    # Logging
    log_level: str = "INFO"
    log_file: str = "results/run.log"

    def validate(self):
        if not self.groq_api_key:
            raise ValueError("GROQ_API_KEY chưa được set trong .env hoặc environment!")
        os.makedirs(self.results_dir, exist_ok=True)

# Global config instance (có thể override bằng yaml sau này)
DEFAULT_CONFIG = Config()