import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

from app.graph.workflow import build_graph
from app.main import app
from app.services.vector_store import SQLiteVectorStore


class WorkflowTests(unittest.TestCase):
    def setUp(self) -> None:
        self.chat_json_patch = patch("app.services.llm_client.LLMClient._chat_json", side_effect=self.fake_chat_json)
        self.chat_json_patch.start()

    def tearDown(self) -> None:
        self.chat_json_patch.stop()

    @staticmethod
    def fake_chat_json(prompt: str) -> dict:
        query_section = prompt.split("用户问题：")[-1]
        if "范围分类器" in prompt:
            if "天气" in query_section:
                return {"label": "OUT_OF_SCOPE", "reason": "超出知识库范围"}
            return {"label": "IN_SCOPE", "reason": "属于差旅报销主题"}
        if "查询改写器" in prompt:
            if "多久内" in query_section:
                return {"rewritten_query": "员工 国内 出差 报销 提交 时限 7个工作日"}
            if "家属" in query_section:
                return {"rewritten_query": "海外 出差 家属 陪同 报销 政策"}
            return {"rewritten_query": "北京 出差 住宿 报销 上限"}
        if "证据充分性判断器" in prompt:
            if "家属" in query_section:
                return {"label": "PARTIAL", "reason": "资料只说明未规定该政策"}
            return {"label": "SUFFICIENT", "reason": "证据足够"}
        if "企业知识库问答助手" in prompt:
            if "家属" in query_section:
                return {"answer": "海外差旅仅说明审批流程，当前资料未规定商务舱或家属陪同报销政策。当前资料未涉及其余部分，无法进一步确认。", "cited_chunk_ids": ["c6"]}
            if "多久内" in query_section:
                return {"answer": "员工国内出差结束后，应在7个工作日内提交报销申请。", "cited_chunk_ids": ["c1"]}
            return {"answer": "住宿报销标准按照城市等级执行，北京属于一线城市，上限为每天800元。", "cited_chunk_ids": ["c3"]}
        if "RAG 问答核查器" in prompt:
            return {"grounded": True, "unsupported_claims": [], "reason": "均有依据"}
        raise AssertionError(prompt)

    def test_sqlite_vector_store_returns_relevant_chunks(self) -> None:
        store = SQLiteVectorStore()
        results = store.search("北京出差住宿上限")
        self.assertTrue(results)
        self.assertEqual(results[0]["chunk_id"], "c3")

    def test_graph_answers_in_scope_question(self) -> None:
        graph = build_graph()
        result = graph.invoke({"user_query": "北京出差住宿最多报多少？"})
        self.assertEqual(result["final_status"], "ANSWERED")
        self.assertIn("800元", result["final_response"])

    def test_graph_handles_partial_question(self) -> None:
        graph = build_graph()
        result = graph.invoke({"user_query": "海外出差家属是否可以一同报销？"})
        self.assertEqual(result["final_status"], "PARTIAL_ANSWER")
        self.assertTrue("未涉及" in result["final_response"] or "未规定" in result["final_response"])

    def test_graph_rejects_out_of_scope_question(self) -> None:
        graph = build_graph()
        result = graph.invoke({"user_query": "今天天气怎么样？"})
        self.assertEqual(result["final_status"], "REJECTED_SCOPE")

    def test_api_endpoint(self) -> None:
        client = TestClient(app)
        response = client.post("/ask", json={"query": "国内出差后多久内要提交报销？"})
        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertEqual(payload["final_status"], "ANSWERED")
        self.assertIn("7个工作日", payload["final_response"])


if __name__ == "__main__":
    unittest.main()
