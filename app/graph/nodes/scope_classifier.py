from app.graph.state import RAGState
from app.services.llm_client import LLMClient

llm_client = LLMClient()


def scope_classifier(state: RAGState) -> RAGState:
    scope_result = llm_client.classify_scope(state["user_query"]).model_dump()
    return {"scope_result": scope_result}
