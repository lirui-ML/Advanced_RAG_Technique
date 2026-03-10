from typing import Literal

from pydantic import BaseModel

from app.schemas.outputs import Citation, EvidenceOutput, ScopeOutput, VerificationOutput


class AskResponse(BaseModel):
    user_query: str
    rewritten_query: str | None = None
    scope_result: ScopeOutput
    evidence_result: EvidenceOutput | None = None
    answer: str | None = None
    citations: list[Citation] = []
    verification_result: VerificationOutput | None = None
    final_status: Literal[
        "REJECTED_SCOPE",
        "REJECTED_NO_EVIDENCE",
        "PARTIAL_ANSWER",
        "ANSWERED",
        "REJECTED_UNGROUNDED",
    ]
    final_response: str
