from app.graph.state import RAGState


def fallback_response(state: RAGState) -> RAGState:
    scope_result = state.get("scope_result", {})
    evidence_result = state.get("evidence_result", {})

    if scope_result.get("label") == "OUT_OF_SCOPE":
        return {
            "final_status": "REJECTED_SCOPE",
            "final_response": "该问题不在当前知识库范围内。你可以改问差旅报销、发票要求、住宿标准或审批流程。",
        }

    if evidence_result.get("label") == "IRRELEVANT":
        return {
            "final_status": "REJECTED_NO_EVIDENCE",
            "final_response": "当前资料没有找到足以回答该问题的证据。可以补充出差类型、费用类别或审批环节后再试。",
        }

    return {
        "final_status": "REJECTED_UNGROUNDED",
        "final_response": "系统生成的回答未通过证据核查，因此已拦截输出。请改问更具体的报销制度问题。",
    }
