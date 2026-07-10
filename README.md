# Local RAG Chatbot (Ollama + FastAPI)

Fully local RAG chatbot: upload PDFs, ask questions, get answers grounded in
your documents with cited sources. No cloud API keys needed — embeddings and
generation both run on your machine.

## Architecture

```
PDF upload -> extract text (PyMuPDF) -> chunk -> embed (sentence-transformers)
   -> store in ChromaDB (local, persistent)

Question -> embed -> retrieve top-k similar chunks from ChromaDB
   -> build prompt with context -> send to Ollama (local LLM) -> answer + sources
```

## 1. Install Ollama and pull a model

Download Ollama from https://ollama.com (Windows/Mac/Linux installers available).

Then pull a model — `llama3.1` (8B) is a good general default; use something
smaller like `phi3` or `gemma2:2b` if your machine is low on RAM:

```bash
ollama pull llama3.1
```

Ollama runs a local server automatically after install (default:
`http://localhost:11434`). You can check it's alive with:

```bash
curl http://localhost:11434
```

## 2. Set up the backend

```bash
cd rag-chatbot/backend
python -m venv venv

# activate:
source venv/bin/activate        # Mac/Linux
venv\Scripts\activate           # Windows

pip install -r requirements.txt
```

The first run will download the `all-MiniLM-L6-v2` embedding model
(~90MB, one-time, cached locally after that).

## 3. Run it

```bash
uvicorn main:app --reload --port 8000
```

Open **http://localhost:8000** in your browser — the frontend is served
directly by the backend. Upload a PDF, wait for it to be indexed, then ask
questions about it.

## Config (optional, via environment variables)

| Variable | Default | Purpose |
|---|---|---|
| `OLLAMA_HOST` | `http://localhost:11434` | Where Ollama is running |
| `OLLAMA_MODEL` | `llama3.1` | Which pulled model to use for generation |
| `EMBEDDING_MODEL` | `all-MiniLM-L6-v2` | sentence-transformers model for embeddings |

Example: use a smaller model for a low-RAM laptop:

```bash
OLLAMA_MODEL=phi3 uvicorn main:app --reload --port 8000
```

## Project structure

```
rag-chatbot/
├── backend/
│   ├── main.py          # FastAPI app: /upload, /chat, /documents endpoints
│   ├── rag_engine.py     # PDF parsing, chunking, embeddings, retrieval, Ollama calls
│   ├── requirements.txt
│   └── storage/          # ChromaDB persistent data (auto-created)
├── frontend/
│   └── index.html        # Chat UI (vanilla HTML/CSS/JS, no build step)
└── README.md
```

## How the RAG loop works (for reference)

1. **Chunking**: text is split into ~900-character windows with 150-character
   overlap so context isn't lost at chunk boundaries.
2. **Embedding**: each chunk is turned into a vector locally with
   `sentence-transformers`. No text ever leaves your machine.
3. **Retrieval**: on a question, it's embedded the same way and compared
   against stored chunk vectors; the top 4 most similar chunks are pulled back.
4. **Generation**: those chunks are stuffed into a prompt template telling
   the model to answer *only* from the given context and cite sources
   ([1], [2]...), then sent to your local Ollama model.

## Common issues

- **"Couldn't reach Ollama"** → run `ollama serve` if it's not already
  running in the background, and confirm the model is pulled
  (`ollama list`).
- **Slow first upload** → the embedding model downloads once on first run.
- **"No extractable text found"** → the PDF is a scanned image with no text
  layer. You'd need OCR (e.g. `pytesseract`) first — ask if you want this added.
- **Answers are generic/wrong** → try a bigger Ollama model, increase
  `top_k` in the `/chat` request, or reduce `CHUNK_SIZE` in `rag_engine.py`
  for more granular retrieval.

## Extending this

- Swap ChromaDB for FAISS/Qdrant/Weaviate if you outgrow local persistence.
- Add streaming responses (Ollama supports `stream: true`) for a typing effect.
- Add DOCX/TXT/URL ingestion alongside PDFs.
- Add conversation history so follow-up questions have context.
"# Rag_chatbot_with_llama.31" 
