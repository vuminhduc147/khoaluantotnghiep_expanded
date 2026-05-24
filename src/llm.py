"""
llm.py
Wrapper cho Groq API.
Cung cấp các method chuyên biệt:
- generate: sinh text thông thường
- rewrite_query: cho iterative refinement
- judge_difficulty: cho curriculum filtering trong self-evolving
- reflect_on_failure: (optional) để proposer học từ lỗi

Giữ simple, có retry và logging.
"""

import os
import time
import logging
from groq import Groq
from src.config import DEFAULT_CONFIG

logger = logging.getLogger(__name__)

class GroqClient:
    def __init__(self, config=DEFAULT_CONFIG):
        if not config.groq_api_key:
            raise ValueError("Missing GROQ_API_KEY")
        self.client = Groq(api_key=config.groq_api_key)
        self.model = config.model_name
        self.temperature = config.temperature
        self.max_tokens = config.max_tokens
        self.config = config

    def generate(self, prompt: str, system: str = "Bạn là trợ lý AI chính xác và hữu ích.") -> str:
        """Generate text với retry đơn giản."""
        for attempt in range(3):
            try:
                chat_completion = self.client.chat.completions.create(
                    messages=[
                        {"role": "system", "content": system},
                        {"role": "user", "content": prompt}
                    ],
                    model=self.model,
                    temperature=self.temperature,
                    max_tokens=self.max_tokens,
                )
                return chat_completion.choices[0].message.content.strip()
            except Exception as e:
                logger.warning(f"Groq attempt {attempt+1} failed: {e}")
                time.sleep(1.5 * (attempt + 1))
        raise RuntimeError("Groq API failed after retries")

    def judge_difficulty(self, question: str, solver_success: float) -> str:
        """
        LLM-as-Judge để phân loại độ khó câu hỏi.
        Dùng cho curriculum learning trong Self-Evolving.
        Trả về: easy | medium | hard
        """
        prompt = f"""Phân loại độ khó của câu hỏi sau thành easy / medium / hard.
Câu hỏi: {question}
Tỷ lệ solver thành công gần nhất: {solver_success:.2f} (0=thất bại hoàn toàn, 1=thành công tốt)

Chỉ trả về một từ: easy, medium hoặc hard. Giải thích ngắn gọn sau đó."""
        resp = self.generate(prompt, system="Bạn là expert difficulty classifier cho QA tasks.")
        label = resp.lower().strip().split()[0]
        if label not in ["easy", "medium", "hard"]:
            label = "medium"
        return label

    def rewrite_query(self, question: str, previous_context: str = "") -> str:
        """Dùng trong iterative refinement."""
        prompt = f"""Viết lại câu truy vấn tìm kiếm cho câu hỏi sau để cải thiện retrieval.
Câu hỏi gốc: {question}
Context trước đó (nếu có): {previous_context[:300]}

Chỉ trả về query mới (ngắn gọn, giàu từ khóa):"""
        return self.generate(prompt)