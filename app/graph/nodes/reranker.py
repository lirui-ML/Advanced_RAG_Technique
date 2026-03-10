from app.config.settings import settings
from app.graph.state import RAGState
from app.services.rerank_client import RerankClient

rerank_client = RerankClient()


def reranker(state: RAGState) -> RAGState:
    chunks = state.get("retrieved_chunks", [])
    reranked = rerank_client.rerank(state.get("rewritten_query", state["user_query"]), chunks)
    return {"retrieved_chunks": reranked[: settings.max_context_chunks]}
