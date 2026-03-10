import json

import httpx

from app.config.settings import settings
from app.prompts.evidence_prompt import EVIDENCE_RULES
from app.prompts.generation_prompt import GENERATION_RULES
from app.prompts.scope_prompt import KNOWLEDGE_SCOPE
from app.prompts.verification_prompt import VERIFICATION_RULES
from app.schemas.outputs import EvidenceOutput, ScopeOutput, VerificationOutput


class LLMClient:
    def __init__(
        self,
        base_url: str | None = None,
        api_key: str | None = None,
        model: str | None = None,
        timeout_seconds: float | None = None,
    ) -> None:
        self.base_url = (base_url or settings.llm_base_url).rstrip("/")
        self.api_key = api_key or settings.llm_api_key
        self.model = model or settings.llm_model
        self.timeout_seconds = timeout_seconds or settings.llm_timeout_seconds

    def classify_scope(self, query: str) -> ScopeOutput:
        prompt = f"""
你是知识库问答系统的范围分类器。

{KNOWLEDGE_SCOPE}

请判断用户问题属于下列哪一类：
- IN_SCOPE
- OUT_OF_SCOPE
- UNCERTAIN

只输出 JSON，结构如下：
{{
  "label": "IN_SCOPE",
  "reason": "简要说明"
}}

用户问题：{query}
""".strip()
        payload = self._chat_json(prompt)
        return ScopeOutput.model_validate(payload)

    def rewrite_query(self, query: str) -> str:
        prompt = f"""
你是企业知识库 RAG 的查询改写器。
请把用户问题改写成更适合检索的简短查询，保留原意，补足同义词，但不要回答问题。

只输出 JSON：
{{
  "rewritten_query": "改写后的检索语句"
}}

用户问题：{query}
""".strip()
        payload = self._chat_json(prompt)
        return str(payload["rewritten_query"]).strip()

    def judge_evidence(self, query: str, chunks: list[dict]) -> EvidenceOutput:
        prompt = f"""
你是 RAG 系统中的证据充分性判断器。

{EVIDENCE_RULES}

请基于用户问题和检索证据，判断证据是否足以回答问题。
只输出 JSON：
{{
  "label": "SUFFICIENT",
  "reason": "简要说明"
}}

用户问题：
{query}

检索证据：
{json.dumps(chunks, ensure_ascii=False)}
""".strip()
        payload = self._chat_json(prompt)
        return EvidenceOutput.model_validate(payload)

    def generate_answer(self, query: str, chunks: list[dict], evidence_label: str) -> dict:
        prompt = f"""
你是企业知识库问答助手。

{GENERATION_RULES}

要求：
1. 只能依据给定证据回答。
2. 如果证据只够部分回答，明确指出未涉及部分。
3. 不要引入证据外事实。
4. 引用只允许来自给定 chunk_id。

只输出 JSON：
{{
  "answer": "回答内容",
  "cited_chunk_ids": ["c1", "c2"]
}}

用户问题：
{query}

证据标签：{evidence_label}

检索证据：
{json.dumps(chunks, ensure_ascii=False)}
""".strip()
        payload = self._chat_json(prompt)
        return {
            "answer": str(payload["answer"]).strip(),
            "cited_chunk_ids": [str(item) for item in payload.get("cited_chunk_ids", [])],
        }

    def verify_answer(self, query: str, answer: str, chunks: list[dict]) -> VerificationOutput:
        prompt = f"""
你是 RAG 问答核查器。

{VERIFICATION_RULES}

请检查回答中的事实是否都能在证据中找到依据。
只输出 JSON：
{{
  "grounded": true,
  "unsupported_claims": [],
  "reason": "简要说明"
}}

用户问题：
{query}

回答：
{answer}

证据：
{json.dumps(chunks, ensure_ascii=False)}
""".strip()
        payload = self._chat_json(prompt)
        return VerificationOutput.model_validate(payload)

    def _chat_json(self, prompt: str) -> dict:
        response = httpx.post(
            f"{self.base_url}/chat/completions",
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            json={
                "model": self.model,
                "messages": [
                    {"role": "system", "content": "你是一个严格遵循 JSON 输出要求的助手。"},
                    {"role": "user", "content": prompt},
                ],
                "temperature": 0,
                "response_format": {"type": "json_object"},
            },
            timeout=self.timeout_seconds,
        )
        response.raise_for_status()
        data = response.json()
        content = data["choices"][0]["message"]["content"]
        if isinstance(content, list):
            content = "".join(part.get("text", "") for part in content if isinstance(part, dict))
        return json.loads(content)
