"""
rag_engine.py
Core logic for the RAG chatbot:
  - Extract text from PDFs
  - Chunk text
  - Embed chunks locally (sentence-transformers)
  - Store / query a persistent Chroma vector store
  - Call a local Ollama model to generate answers grounded in retrieved chunks
"""

import os
import uuid
import requests
import fitz  # PyMuPDF
import chromadb
from chromadb.utils import embedding_functions

# ---------------------------------------------------------------------------
# Config (override via environment variables if you like)
# ---------------------------------------------------------------------------
OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.1")           # `ollama pull llama3.1`
EMBEDDING_MODEL_NAME = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")
CHROMA_PATH = os.path.join(os.path.dirname(__file__), "storage", "chroma_db")
COLLECTION_NAME = "documents"

CHUNK_SIZE = 900        # characters per chunk
CHUNK_OVERLAP = 150     # characters overlapping between consecutive chunks
TOP_K = 4               # how many chunks to retrieve per question


class RAGEngine:
    def __init__(self):
        os.makedirs(CHROMA_PATH, exist_ok=True)

        # Local embedding function -> runs fully on your machine, no API calls
        self.embedding_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
            model_name=EMBEDDING_MODEL_NAME
        )

        self.client = chromadb.PersistentClient(path=CHROMA_PATH)
        self.collection = self.client.get_or_create_collection(
            name=COLLECTION_NAME,
            embedding_function=self.embedding_fn,
        )

    # ------------------------------------------------------------------
    # Ingestion
    # ------------------------------------------------------------------
    def extract_text_from_pdf(self, file_path: str) -> str:
        text_parts = []
        with fitz.open(file_path) as doc:
            for page in doc:
                text_parts.append(page.get_text())
        return "\n".join(text_parts)

    def chunk_text(self, text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP):
        text = " ".join(text.split())  # normalize whitespace
        chunks = []
        start = 0
        while start < len(text):
            end = start + chunk_size
            chunks.append(text[start:end])
            start += chunk_size - overlap
        return [c for c in chunks if c.strip()]

    def add_document(self, file_path: str, filename: str) -> dict:
        text = self.extract_text_from_pdf(file_path)
        if not text.strip():
            raise ValueError("No extractable text found in PDF (it may be a scanned image).")

        chunks = self.chunk_text(text)
        doc_id = str(uuid.uuid4())[:8]

        ids = [f"{doc_id}-{i}" for i in range(len(chunks))]
        metadatas = [{"source": filename, "doc_id": doc_id, "chunk_index": i} for i in range(len(chunks))]

        self.collection.add(documents=chunks, ids=ids, metadatas=metadatas)

        return {"doc_id": doc_id, "filename": filename, "chunks": len(chunks)}

    def list_documents(self) -> list:
        data = self.collection.get()
        seen = {}
        for meta in data.get("metadatas", []):
            doc_id = meta["doc_id"]
            if doc_id not in seen:
                seen[doc_id] = {"doc_id": doc_id, "filename": meta["source"], "chunks": 0}
            seen[doc_id]["chunks"] += 1
        return list(seen.values())

    def delete_document(self, doc_id: str):
        self.collection.delete(where={"doc_id": doc_id})

    # ------------------------------------------------------------------
    # Retrieval + generation
    # ------------------------------------------------------------------
    def retrieve(self, question: str, top_k: int = TOP_K):
        if self.collection.count() == 0:
            return []
        results = self.collection.query(query_texts=[question], n_results=top_k)
        hits = []
        for doc, meta, dist in zip(
            results["documents"][0], results["metadatas"][0], results["distances"][0]
        ):
            hits.append({"text": doc, "source": meta["source"], "score": 1 - dist})
        return hits

    def build_prompt(self, question: str, context_chunks: list) -> str:
        context_block = "\n\n".join(
            f"[{i+1}] (from {c['source']}): {c['text']}" for i, c in enumerate(context_chunks)
        )
        return (
            "You are a helpful assistant that answers questions using ONLY the "
            "context provided below. If the answer isn't in the context, say you "
            "don't know rather than guessing. Cite sources using [1], [2] etc. "
            "matching the context numbers.\n\n"
            f"Context:\n{context_block}\n\n"
            f"Question: {question}\n\n"
            "Answer:"
        )

    def call_ollama(self, prompt: str) -> str:
        try:
            response = requests.post(
                f"{OLLAMA_HOST}/api/generate",
                json={"model": OLLAMA_MODEL, "prompt": prompt, "stream": False},
                timeout=120,
            )
            response.raise_for_status()
            return response.json().get("response", "").strip()
        except requests.exceptions.ConnectionError:
            return (
                "⚠️ Couldn't reach Ollama. Make sure it's running (`ollama serve`) "
                f"and that the model is pulled (`ollama pull {OLLAMA_MODEL}`)."
            )
        except Exception as e:
            return f"⚠️ Error calling Ollama: {e}"

    def answer(self, question: str, top_k: int = TOP_K) -> dict:
        chunks = self.retrieve(question, top_k=top_k)
        if not chunks:
            return {
                "answer": "No documents have been uploaded yet, so I have nothing to search. Upload a PDF first.",
                "sources": [],
            }
        prompt = self.build_prompt(question, chunks)
        answer_text = self.call_ollama(prompt)
        return {
            "answer": answer_text,
            "sources": [{"source": c["source"], "score": round(c["score"], 3)} for c in chunks],
        }
