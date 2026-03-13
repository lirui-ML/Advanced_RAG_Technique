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
        query_section = prompt.split("用户问题：")[-1] if "用户问题：" in prompt else prompt
        # 提取用户问题部分（排除检索证据）
        user_query = ""
        if "用户问题：" in prompt:
            user_query_part = prompt.split("用户问题：")[-1]
            # 提取到"检索证据："之前的内容作为用户问题
            if "检索证据：" in user_query_part:
                user_query = user_query_part.split("检索证据：")[0].strip()
            elif "\n" in user_query_part:
                # 如果没有"检索证据："，则取到第一个空行之前
                lines = user_query_part.split("\n")
                for i, line in enumerate(lines):
                    if not line.strip():
                        user_query = "\n".join(lines[:i]).strip()
                        break
                if not user_query:
                    user_query = lines[0].strip()
            else:
                user_query = user_query_part.strip()

        if "范围分类器" in prompt:
            if any(w in query_section for w in ["案件", "侦破", "报案", "记录", "监控", "名单", "线索"]):
                return {"label": "OUT_OF_SCOPE", "reason": "超出知识库范围，属于案件查询或执法信息"}
            return {"label": "IN_SCOPE", "reason": "属于出入境管理政策咨询主题"}

        if "查询改写器" in prompt:
            if "护照" in query_section and "多久" in query_section:
                return {"rewritten_query": "普通护照 首次申请 换领 补领 办理 时限 7个工作日"}
            if "港澳" in query_section and ("逗留" in query_section or "停留" in query_section):
                return {"rewritten_query": "港澳 通行证 个人旅游 团队旅游 签注 逗留 时限 7天"}
            if "绿卡" in user_query or "永久居留" in user_query:
                return {"rewritten_query": "境外 永久 居留权 美国 绿卡 中国 公民 签证 签注 申请 流程"}
            return {"rewritten_query": "护照 办理 条件 材料 流程"}

        if "证据充分性判断器" in prompt:
            # 只检查用户问题中是否包含特定关键词，排除检索证据
            if "绿卡" in user_query or "永久居留" in user_query:
                return {"label": "PARTIAL", "reason": "资料说明了基本签注类型，但未明确持有境外永久居留权的特殊处理流程"}
            return {"label": "SUFFICIENT", "reason": "资料明确覆盖问题核心内容"}

        if "出入境管理政策问答助手" in prompt:
            if "绿卡" in user_query or "永久居留" in user_query:
                return {
                    "answer": "对于持有境外永久居留权（如美国绿卡、加拿大枫叶卡等）的中国公民申请签证或签注，当前资料未明确说明特殊处理流程。[citation:c8]",
                    "cited_chunk_ids": ["c8"]
                }
            if "护照" in query_section and "多久" in query_section:
                return {
                    "answer": "普通护照首次申请、换领、补领，申请人需向户籍所在地县级以上地方人民政府公安机关出入境管理机构申请，办理时限为7个工作日。[citation:c1]",
                    "cited_chunk_ids": ["c1"]
                }
            if "港澳" in query_section and ("逗留" in query_section or "停留" in query_section):
                return {
                    "answer": "港澳个人旅游签注每次逗留时限不超过7天，团队旅游签注每次逗留时限同样不超过7天。[citation:c4]",
                    "cited_chunk_ids": ["c4"]
                }
            return {
                "answer": "根据现有资料，普通护照办理时限为7个工作日。[citation:c1]",
                "cited_chunk_ids": ["c1"]
            }

        if "RAG 问答核查器" in prompt:
            return {"grounded": True, "unsupported_claims": [], "reason": "均有依据"}

        raise AssertionError(f"Unexpected prompt: {prompt[:200]}...")

    def test_sqlite_vector_store_returns_relevant_chunks(self) -> None:
        store = SQLiteVectorStore()
        results = store.search("护照办理需要多长时间")
        self.assertTrue(results)
        self.assertEqual(results[0]["chunk_id"], "c1")

    def test_graph_answers_in_scope_question(self) -> None:
        graph = build_graph()
        result = graph.invoke({"user_query": "护照办理需要多长时间？"})
        self.assertEqual(result["final_status"], "ANSWERED")
        self.assertIn("7个工作日", result["final_response"])

    def test_graph_handles_partial_question(self) -> None:
        """测试部分命中场景：持有境外绿卡的公民申请签证"""
        graph = build_graph()
        result = graph.invoke({"user_query": "我有美国绿卡，申请港澳签注有什么特殊要求？"})
        self.assertEqual(result["final_status"], "PARTIAL_ANSWER")
        self.assertTrue("未明确" in result["final_response"] or "未涉及" in result["final_response"])

    def test_graph_rejects_out_of_scope_question(self) -> None:
        """测试范围外问题：案件查询"""
        graph = build_graph()
        result = graph.invoke({"user_query": "帮我查一下我的出入境记录"})
        self.assertEqual(result["final_status"], "REJECTED_SCOPE")

    def test_graph_rejects_case_inquiry(self) -> None:
        """测试范围外问题：案件侦破进度"""
        graph = build_graph()
        result = graph.invoke({"user_query": "某某案件的侦破进展如何？"})
        self.assertEqual(result["final_status"], "REJECTED_SCOPE")

    def test_api_endpoint(self) -> None:
        client = TestClient(app)
        response = client.post("/ask", json={"query": "护照办理需要多长时间？"})
        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertEqual(payload["final_status"], "ANSWERED")
        self.assertIn("7个工作日", payload["final_response"])


if __name__ == "__main__":
    unittest.main()
