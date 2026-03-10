from app.graph.state import RAGState
from app.services.llm_client import LLMClient

llm_client = LLMClient()


def answer_verifier(state: RAGState) -> RAGState:
    verification = llm_client.verify_answer(
        state["user_query"],
        state.get("answer", ""),
        state.get("retrieved_chunks", []),
    ).model_dump()
    return {"verification_result": verification}
