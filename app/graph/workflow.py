from langgraph.graph import END, START, StateGraph

from app.graph.nodes.evidence_judge import evidence_judge
from app.graph.nodes.fallback import fallback_response
from app.graph.nodes.generator import constrained_generator
from app.graph.nodes.query_rewriter import query_rewriter
from app.graph.nodes.reranker import reranker
from app.graph.nodes.retriever import retriever
from app.graph.nodes.scope_classifier import scope_classifier
from app.graph.nodes.verifier import answer_verifier
from app.graph.state import RAGState


def after_scope(state: RAGState) -> str:
    if state["scope_result"]["label"] == "OUT_OF_SCOPE":
        return "fallback"
    return "rewrite"


def after_evidence(state: RAGState) -> str:
    if state["evidence_result"]["label"] == "IRRELEVANT":
        return "fallback"
    return "generate"


def after_verification(state: RAGState) -> str:
    if not state["verification_result"]["grounded"]:
        return "fallback"
    return "final"


def finalize_response(state: RAGState) -> RAGState:
    status = "PARTIAL_ANSWER" if state["evidence_result"]["label"] == "PARTIAL" else "ANSWERED"
    return {"final_status": status, "final_response": state["answer"]}


def build_graph():
    workflow = StateGraph(RAGState)
    workflow.add_node("scope", scope_classifier)
    workflow.add_node("rewrite", query_rewriter)
    workflow.add_node("retrieve", retriever)
    workflow.add_node("rerank", reranker)
    workflow.add_node("judge", evidence_judge)
    workflow.add_node("generate", constrained_generator)
    workflow.add_node("verify", answer_verifier)
    workflow.add_node("fallback", fallback_response)
    workflow.add_node("final", finalize_response)

    workflow.add_edge(START, "scope")
    workflow.add_conditional_edges("scope", after_scope, {"fallback": "fallback", "rewrite": "rewrite"})
    workflow.add_edge("rewrite", "retrieve")
    workflow.add_edge("retrieve", "rerank")
    workflow.add_edge("rerank", "judge")
    workflow.add_conditional_edges("judge", after_evidence, {"fallback": "fallback", "generate": "generate"})
    workflow.add_edge("generate", "verify")
    workflow.add_conditional_edges("verify", after_verification, {"fallback": "fallback", "final": "final"})
    workflow.add_edge("fallback", END)
    workflow.add_edge("final", END)

    return workflow.compile()
