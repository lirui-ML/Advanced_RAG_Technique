from app.graph.state import RAGState
from app.services.llm_client import LLMClient

llm_client = LLMClient()


def constrained_generator(state: RAGState) -> RAGState:
    chunks = state.get("retrieved_chunks", [])
    evidence_label = state["evidence_result"]["label"]
    generated = llm_client.generate_answer(state["user_query"], chunks, evidence_label)
    chunk_map = {chunk["chunk_id"]: chunk for chunk in chunks}
    citations = [
        {"chunk_id": chunk_id, "source": chunk_map[chunk_id]["source"]}
        for chunk_id in generated["cited_chunk_ids"]
        if chunk_id in chunk_map
    ]

    return {"answer": generated["answer"], "citations": citations}
