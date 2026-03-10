from typing import Literal

from pydantic import BaseModel


class ScopeOutput(BaseModel):
    label: Literal["IN_SCOPE", "OUT_OF_SCOPE", "UNCERTAIN"]
    reason: str


class EvidenceOutput(BaseModel):
    label: Literal["SUFFICIENT", "PARTIAL", "IRRELEVANT"]
    reason: str


class VerificationOutput(BaseModel):
    grounded: bool
    unsupported_claims: list[str]
    reason: str


class Citation(BaseModel):
    chunk_id: str
    source: str
