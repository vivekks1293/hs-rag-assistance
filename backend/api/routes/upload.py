import os 
import shutil
from fastapi import APIRouter, UploadFile, File, HTTPException
from rag.ingestion.ingestion import ingest_document


router = APIRouter(
    prefix="/api",
    tags=["Upload"]
)

UPLOAD_DIR = "Data/uploaded_docs"
os.makedirs(UPLOAD_DIR, exist_ok=True)


@router.post("/upload")
async def upload_document(file:UploadFile = File(...)):
    try:
        allowed_extension = [".pdf", ".txt", ".docs", ".doc"]
        file_extension = os.path.splitext(file.filename)[1].lower()
        if file_extension not in allowed_extension:
            raise HTTPException(
                status = 400,
                details = "File type not allowed"
            )
        #save uploaded file
        file_path = os.path.join(UPLOAD_DIR, file.filename)
        file_path = os.path.join(UPLOAD_DIR, file.filename)
        with open(file_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)

        # ingest the file
        result = ingest_document(file_path)

        return {
            "FileName": file.filename,
            "Result": "Ingestion Successful"
        }
    
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=str(e)
        )