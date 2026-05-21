from fastapi import APIRouter
from pydantic import BaseModel

from rag.generator import generate_response

router = APIRouter()

class QueryRequest(BaseModel):
    question: str

@router.post("/query")
async def query_rag(request: QueryRequest):
    question = request.question
    answer = generate_response(question)
    return {
        "question": question,
        "answer": answer,
    }