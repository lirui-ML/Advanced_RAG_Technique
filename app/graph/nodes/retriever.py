from app.graph.state import RAGState
from app.services.vector_store import SQLiteVectorStore

vector_store = SQLiteVectorStore()


def retriever(state: RAGState) -> RAGState:
    query = state.get("rewritten_query", state["user_query"])
    return {"retrieved_chunks": vector_store.search(query)}
