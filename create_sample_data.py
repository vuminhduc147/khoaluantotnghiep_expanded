"""
create_sample_data.py
Tạo dữ liệu mẫu cho prototype nếu chưa có corpus và test questions.
Chạy 1 lần để có data/test_questions.json và data/corpus.json
"""

import json
import os
import random

os.makedirs("data", exist_ok=True)

# Sample corpus (có thể mở rộng sau bằng Wikipedia dump nhỏ)
corpus = [
    {"id": 1, "text": "Retrieval-Augmented Generation (RAG) combines information retrieval with text generation to reduce hallucinations in LLMs."},
    {"id": 2, "text": "BM25 is a probabilistic ranking function used in information retrieval, based on term frequency and inverse document frequency."},
    {"id": 3, "text": "Chain-of-Thought prompting encourages large language models to reason step by step before giving the final answer."},
    {"id": 4, "text": "Self-Evolving Search Agents like Dr. Zero allow models to improve their search and reasoning capabilities without human-labeled training data through a proposer-solver feedback loop."},
    {"id": 5, "text": "Multi-hop question answering requires combining information from multiple documents or facts, unlike one-hop questions that can be answered from a single source."},
    {"id": 6, "text": "Transformer architecture uses self-attention mechanisms to process sequences in parallel, forming the backbone of modern LLMs."},
    {"id": 7, "text": "Exact Match (EM) and Retrieval Hit are common metrics for evaluating QA systems with retrieval components."},
]

with open("data/corpus.json", "w", encoding="utf-8") as f:
    json.dump(corpus, f, ensure_ascii=False, indent=2)

# Sample test questions (mở rộng lên 200 trong thực tế)
test_questions = [
    {"id": 1, "question": "What is RAG?", "answer": "Retrieval-Augmented Generation combines retrieval with generation.", "type": "one-hop"},
    {"id": 2, "question": "What does BM25 stand for and what is it used for?", "answer": "BM25 is a ranking function used in information retrieval.", "type": "one-hop"},
    {"id": 3, "question": "Why is multi-hop QA harder than one-hop QA?", "answer": "It requires combining information from multiple sources.", "type": "multi-hop"},
    {"id": 4, "question": "What is the main idea of Dr. Zero paper?", "answer": "Self-evolving search agents without training data using proposer-solver loop.", "type": "one-hop"},
]

with open("data/test_questions.json", "w", encoding="utf-8") as f:
    json.dump(test_questions, f, ensure_ascii=False, indent=2)

print("Sample data created in data/ folder. Hãy mở rộng corpus và test_questions.json lên quy mô 200 câu hỏi cho khóa luận.")