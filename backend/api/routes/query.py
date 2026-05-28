from fastapi import APIRouter
from pydantic import BaseModel

from rag.generation.generator import generate_response

router = APIRouter()

class QueryRequest(BaseModel):
    session_id: str
    question: str

@router.post("/query")
async def query_rag(request: QueryRequest):
    question = request.question
    session_id: str
    answer = generate_response(question, request.session_id)
    return {
        "question": question,
        "answer": answer,
    }