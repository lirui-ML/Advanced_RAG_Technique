from app.graph.state import RAGState
from app.services.llm_client import LLMClient

llm_client = LLMClient()


def evidence_judge(state: RAGState) -> RAGState:
    result = llm_client.judge_evidence(state["user_query"], state.get("retrieved_chunks", [])).model_dump()
    return {"evidence_result": result}
