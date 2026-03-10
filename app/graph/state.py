from typing import Literal, NotRequired, TypedDict


class RetrievedChunk(TypedDict):
    chunk_id: str
    doc_id: str
    content: str
    source: str
    score: float
    rerank_score: float | None


class ScopeResult(TypedDict):
    label: Literal["IN_SCOPE", "OUT_OF_SCOPE", "UNCERTAIN"]
    reason: str


class EvidenceResult(TypedDict):
    label: Literal["SUFFICIENT", "PARTIAL", "IRRELEVANT"]
    reason: str


class VerificationResult(TypedDict):
    grounded: bool
    unsupported_claims: list[str]
    reason: str


class CitationResult(TypedDict):
    chunk_id: str
    source: str


class RAGState(TypedDict):
    user_query: str
    rewritten_query: NotRequired[str]
    scope_result: NotRequired[ScopeResult]
    retrieved_chunks: NotRequired[list[RetrievedChunk]]
    evidence_result: NotRequired[EvidenceResult]
    answer: NotRequired[str]
    citations: NotRequired[list[CitationResult]]
    verification_result: NotRequired[VerificationResult]
    final_status: NotRequired[
        Literal[
            "REJECTED_SCOPE",
            "REJECTED_NO_EVIDENCE",
            "PARTIAL_ANSWER",
            "ANSWERED",
            "REJECTED_UNGROUNDED",
        ]
    ]
    final_response: NotRequired[str]
