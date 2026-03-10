from app.graph.state import RAGState
from app.services.llm_client import LLMClient

llm_client = LLMClient()


def query_rewriter(state: RAGState) -> RAGState:
    return {"rewritten_query": llm_client.rewrite_query(state["user_query"])}
