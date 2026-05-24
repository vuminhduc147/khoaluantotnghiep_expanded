# khoaluantotnghiep - Enhancing Reasoning and Search Capabilities of Language Agents via Self-Evolving Search Agents

**Khóa luận tốt nghiệp Đại học - Trí tuệ Nhân tạo**  
**Sinh viên:** Vũ Minh Đức  
**Giảng viên hướng dẫn:** TS. Trần Hồng Việt  
**Năm:** 2026

## Mục tiêu
Xây dựng hệ thống thực nghiệm rút gọn để minh họa và đánh giá ý tưởng **Self-Evolving Search Agents** (lấy cảm hứng từ bài báo Dr. Zero: Self-Evolving Search Agents without Training Data) kết hợp với RAG và Search-Augmented Reasoning.

Hệ thống so sánh 3 cấu hình chính:
1. **No Search Agent** (baseline): LLM trả lời trực tiếp từ kiến thức nội tại.
2. **Search Agent**: Truy xuất tài liệu (BM25) trước khi sinh câu trả lời.
3. **Proposed Self-Evolving Search Agent**: Mô phỏng vòng lặp tự tiến hóa (proposer + solver + curriculum filtering + iterative query refinement).

Kết quả thực nghiệm trên ~200 câu hỏi (one-hop & multi-hop) cho thấy retrieval cải thiện rõ rệt Exact Match và Retrieval Hit; cơ chế self-evolving (iterative refinement + synthetic data curriculum) tiếp tục cải thiện chất lượng truy xuất.

## Kiến trúc tổng thể (Mapping to Thesis Chapter 3)

```
data/
├── corpus.json          # Kho tri thức (đoạn văn Wikipedia/AI domain)
└── test_questions.json  # 200 câu hỏi test (có gold answer + type)

src/
├── llm.py               # Wrapper Groq LLM (generate, rewrite_query, judge_difficulty, reflect)
├── retriever.py         # BM25Retriever (Top-K, với logging)
├── solver.py            # NoSearchSolver + SearchAugmentedSolver (có iterative_refine loop)
├── proposer.py          # QuestionProposer (sinh synthetic Q, phân loại difficulty)
├── evaluator.py         # compute_metrics (EM, RH, AvgScore, breakdown by type)
├── self_evolving.py     # SelfEvolvingManager (vòng lặp evolution rounds)
├── visualization.py     # Vẽ biểu đồ cho thesis (bar, grouped)
├── config.py            # Dataclass config
└── utils.py             # load/save, logging, helpers

experiments/
├── run_baseline.py
├── run_search.py
├── run_proposed.py      # Chạy Proposed Self-Evolving
└── analyze_results.py   # Thống kê, xuất bảng LaTeX/CSV cho khóa luận

results/
└── *.csv, *.png, *.json # Kết quả + hình cho slide bảo vệ
```

**Self-Evolving Loop (mô phỏng Dr. Zero ở mức đơn giản, không RL/HRPO):**
- **Proposer**: LLM sinh batch câu hỏi synthetic (one-hop/multi-hop, easy/medium/hard).
- **Solver**: Giải + iterative query refinement (nếu retrieval hit thấp → LLM rewrite query).
- **Difficulty Filter / Curriculum**: LLM judge hoặc heuristic chọn câu hỏi "vừa sức" (medium) để làm tín hiệu cải thiện.
- **Evolution signal**: Log success/failure trajectories → có thể dùng để few-shot update prompt solver ở vòng sau (hoặc phân tích).
- **Outcome**: Cải thiện khả năng truy xuất và reasoning mà không cần dữ liệu huấn luyện gán nhãn thủ công.

Điều này thể hiện rõ trong code: `self_evolving.py` + `proposer.py` + iterative trong `solver.py`.

## Setup & Run nhanh (5-10 phút)

1. **Clone & cài**
   ```bash
   git clone https://github.com/vuminhduc147/khoaluantotnghiep.git
   cd khoaluantotnghiep
   pip install -r requirements.txt
   ```

2. **Cấu hình API Key**
   Tạo `.env`:
   ```
   GROQ_API_KEY=gsk_...
   ```
   (Lấy miễn phí tại https://console.groq.com/keys - khuyến nghị model `llama-3.3-70b-versatile` hoặc `llama-3.1-8b-instant` cho nhanh)

3. **Tạo dữ liệu mẫu** (nếu chưa có)
   ```bash
   python create_sample_data.py
   ```
   (Tạo corpus.json ~30-50 đoạn + test_questions.json ~50-200 câu hỏi mẫu one-hop/multi-hop)

4. **Chạy thực nghiệm**
   ```bash
   # Baseline No Search
   python experiments/run_baseline.py

   # Search Agent
   python experiments/run_search.py

   # Proposed Self-Evolving (có iteration + curriculum)
   python experiments/run_proposed.py --evolution_rounds 3 --synthetic_per_round 30

   # Phân tích + vẽ hình (xuất results/ figures cho thesis)
   python experiments/analyze_results.py
   ```

5. **Kết quả**
   - `results/comparison_summary.csv`
   - `results/figures/` : exact_match_comparison.png, retrieval_hit_by_type.png, v.v. (giống Figure 4.1-4.6 trong khóa luận)
   - Log chi tiết + bảng metrics breakdown.

## Chi tiết Implementation (liên quan Chapter 3 & 4)

- **Retrieval**: BM25 (rank-bm25) trên corpus chunked. Top-k=5 mặc định. Có thể mở rộng rerank sau.
- **Solver Prompting**: Chain-of-Thought + "dựa trên context retrieved, không bịa đặt".
- **Iterative Query Refinement** (điểm mới trong Proposed): Nếu retrieval hit thấp sau round 1, LLM rewrite query (thêm từ khóa, tách multi-hop) → retry retrieve + answer. Max 3 iters.
- **Proposer & Synthetic Data**: Sinh câu hỏi có kiểm soát độ khó (prompt engineering + LLM judge). Phân loại one-hop vs multi-hop.
- **Evaluator**: Exact Match (chuẩn hóa), Retrieval Hit (gold answer xuất hiện trong retrieved docs), Average Score = (EM + RH)/2. Breakdown theo question type.
- **Self-Evolving Simulation**: 
  - Round 1: Generate + evaluate.
  - Filter medium difficulty (dựa trên solver performance + LLM difficulty score).
  - Dùng successful cases để enrich few-shot examples cho solver prompt ở round sau.
  - Kết quả: Retrieval Hit và Avg Score cải thiện dần qua rounds (thể hiện self-improvement).

**Lưu ý quan trọng (cho bảo vệ)**:
- Đây là **prototype rút gọn** (không huấn luyện LLM, không HRPO, không proposer/solver tối ưu như paper gốc). Mục tiêu là minh họa concept và đo lường tác động của retrieval + self-evolving simulation.
- Số liệu trong khóa luận dùng dataset 200 câu hỏi + seed cố định để reproducible.
- Code có logging chi tiết, type hints, error handling để dễ mở rộng sau này (thesis future work).

## Thư mục results & thesis_assets
- Chứa output CSV, PNG sẵn sàng chèn vào báo cáo/slide.
- `thesis_assets/latex_tables.py` có thể generate bảng LaTeX tự động từ CSV.

## Future Work (như trong Chapter 5)
- Thay BM25 bằng dense retriever (BGE, Contriever) hoặc hybrid.
- Thêm reranker (cross-encoder).
- Multi-step retrieval / ReAct agent style.
- Thực hiện proposer update thực sự (nếu có compute).
- Đánh giá trên HotpotQA / 2WikiMultihopQA thật.

## Liên hệ & Citation
Nếu dùng code này cho nghiên cứu, hãy trích dẫn khóa luận và paper Dr. Zero (arXiv:2601.07055).

**Cảm ơn** đã quan tâm đến đề tài! Code được thiết kế để vừa runnable nhanh, vừa có chiều sâu đủ để thuyết phục trong bảo vệ khóa luận tốt nghiệp.

---
*Last updated: 2026*