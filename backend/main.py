from fastapi import FastAPI
from api.routes.upload import router as upload_router
from api.routes.query import router as query_router

app = FastAPI(
    title="RAG Document API",
    version="1.0.0"
)

app.include_router(upload_router, prefix="/api")
app.include_router(query_router, prefix="/api")


@app.get("/")
def root():
    return {"message": "HS RAG Ready"}