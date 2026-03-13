from app.graph.state import RAGState


def fallback_response(state: RAGState) -> RAGState:
    scope_result = state.get("scope_result", {})
    evidence_result = state.get("evidence_result", {})

    if scope_result.get("label") == "OUT_OF_SCOPE":
        return {
            "final_status": "REJECTED_SCOPE",
            "final_response": "该问题不在当前知识库范围内。出入境政策知识库覆盖护照办理、港澳通行证、台湾通行证、边检通关、外国人签证等政策咨询。具体案件查询、个人隐私信息、执法内部信息等不属于本服务范围，请通过官方渠道咨询。",
        }

    if evidence_result.get("label") == "IRRELEVANT":
        return {
            "final_status": "REJECTED_NO_EVIDENCE",
            "final_response": "当前资料没有找到足以回答该问题的证据。你可以尝试改问护照办理、通行证签注、通关须知或签证服务等相关政策问题。",
        }

    return {
        "final_status": "REJECTED_UNGROUNDED",
        "final_response": "系统生成的回答未通过证据核查，因此已拦截输出。请改问更具体的出入境政策问题。",
    }
