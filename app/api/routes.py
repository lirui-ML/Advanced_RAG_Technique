from fastapi import APIRouter

from app.graph.workflow import build_graph
from app.schemas.request import AskRequest
from app.schemas.response import AskResponse

router = APIRouter()
graph = build_graph()


@router.get("/health")
def healthcheck() -> dict[str, str]:
    return {"status": "ok"}


@router.post("/ask", response_model=AskResponse)
def ask_question(request: AskRequest) -> AskResponse:
    result = graph.invoke({"user_query": request.query})
    return AskResponse.model_validate(result)
