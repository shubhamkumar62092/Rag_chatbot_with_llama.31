"""
main.py - FastAPI backend for the local RAG chatbot.

Run with:
    uvicorn main:app --reload --port 8000
"""

import os
import shutil
import tempfile

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from rag_engine import RAGEngine

app = FastAPI(title="Local RAG Chatbot")

# Allow the frontend (served from anywhere/file:// or another port) to call this API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

engine = RAGEngine()


class ChatRequest(BaseModel):
    question: str
    top_k: int = 4


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/upload")
async def upload_pdf(file: UploadFile = File(...)):
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")

    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        shutil.copyfileobj(file.file, tmp)
        tmp_path = tmp.name

    try:
        result = engine.add_document(tmp_path, file.filename)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    finally:
        os.remove(tmp_path)

    return result


@app.get("/documents")
def get_documents():
    return engine.list_documents()


@app.delete("/documents/{doc_id}")
def delete_document(doc_id: str):
    engine.delete_document(doc_id)
    return {"deleted": doc_id}


@app.post("/chat")
def chat(req: ChatRequest):
    return engine.answer(req.question, top_k=req.top_k)


# Serve the frontend directly from FastAPI at http://localhost:8000/
frontend_dir = os.path.join(os.path.dirname(__file__), "frontend")
if os.path.isdir(frontend_dir):
    app.mount("/", StaticFiles(directory=frontend_dir, html=True), name="frontend")
