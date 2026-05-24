"""
experiments/run_proposed.py
Chạy cấu hình Proposed Self-Evolving Search Agent.
Sử dụng SelfEvolvingManager để mô phỏng nhiều rounds.
"""

import sys
sys.path.append(".")
import argparse
import logging
from src.config import DEFAULT_CONFIG
from src.retriever import BM25Retriever
from src.self_evolving import SelfEvolvingManager
from src.evaluator import save_results
import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--evolution_rounds", type=int, default=3)
    parser.add_argument("--synthetic_per_round", type=int, default=30)
    args = parser.parse_args()

    config = DEFAULT_CONFIG
    config.evolution_rounds = args.evolution_rounds
    config.num_synthetic_per_round = args.synthetic_per_round
    config.validate()

    print("=== Running Proposed Self-Evolving Search Agent ===")
    retriever = BM25Retriever(config=config)
    manager = SelfEvolvingManager(retriever, config)

    result = manager.run_evolution()

    print("\n=== Evolution History ===")
    for h in result["history"]:
        print(h)

    print("\nDone! Check results/ folder for detailed CSVs and figures.")

if __name__ == "__main__":
    main()