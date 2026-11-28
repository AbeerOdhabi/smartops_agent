# SmartOps AI Assistant

AI-powered Retrieval-Augmented Generation (RAG) system for answering company policy and meeting questions using local documents.

---

# Overview

SmartOps is a local AI assistant built with Retrieval-Augmented Generation (RAG).

Instead of relying only on a Large Language Model (LLM), SmartOps retrieves
relevant local documents using FAISS or a pure-NumPy vector backend before
generating an answer.

The system is designed to reduce hallucinations by combining:

- Semantic Search
- Embeddings
- Local Vector Database
- FLAN-T5 Large Language Model
- Similarity Guardrail
- FastAPI REST API

---

# Features

- Local RAG Pipeline
- FAISS or pure-NumPy vector search
- Sentence Transformer Embeddings
- Local FLAN-T5 Model
- FastAPI REST API
- Swagger Documentation
- Similarity Threshold Guardrail
- Request Monitoring
- CSV Logging
- Evaluation Script
- Latency Measurement
- Pure-NumPy vector backend for environments without FAISS native libraries

---

# Architecture

```text
                User
                  │
                  ▼
            FastAPI API
                  │
                  ▼
        Sentence Transformer
           (Embeddings)
                  │
                  ▼
       FAISS / NumPy Search
                  │
                  ▼
        Retrieved Documents
                  │
                  ▼
     Similarity Threshold Check
                  │
        ┌─────────┴─────────┐
        │                   │
Similarity Good       Similarity Poor
        │                   │
        ▼                   ▼
    FLAN-T5 LLM      I don't have enough
                           information
        │
        ▼
      Answer
        │
        ▼
 CSV Monitoring Logs
```

---

# Technologies

| Technology | Purpose |
|------------|----------|
| Python | Programming Language |
| FastAPI | REST API |
| FAISS | Vector Database |
| NumPy | Optional pure-Python vector search backend |
| Sentence Transformers | Embeddings |
| FLAN-T5 | Local LLM |
| Transformers | HuggingFace Models |
| Uvicorn | API Server |

---

# Project Structure

```
backend/

│

├── knowledge_base/

├── vector_store/

├── app.py

├── rag_core.py

├── rag_loader.py

├── retriever.py

├── rag_qa.py

├── evaluate.py

├── evaluation_questions.json

├── logs/

└── requests_log.csv
```

---

# API Example

POST

```
/analyze
```

Request

```json
{
    "text":"Can employees work remotely?"
}
```

Response

```json
{
    "question":"Can employees work remotely?",
    "answer":"Yes",
    "sources":[
        "Company_Policy.pdf"
    ],
    "latency_seconds":0.84,
    "similarity_distance":0.43
}
```

---

# Evaluation

The project includes an automatic evaluation script.

Metrics:

- Accuracy
- Latency
- Pass / Fail
- Ground Truth Comparison

Run from the repository root:

```bash
python -m backend.evaluate
```

The API requires a generated local `vector_store/` artifact. Generate the
FAISS artifacts from the checked-in PDFs with:

```bash
python backend/rag_loader.py
```

For environments without FAISS, set `SMARTOPS_VECTOR_BACKEND=numpy` and
provide the NumPy vector-store artifacts expected by `backend/numpy_backend.py`.

---

# Monitoring

Each request is automatically logged.

Stored information:

- Timestamp
- User Question
- Generated Answer
- Retrieved Sources
- Response Latency

Logs are stored inside:

```
logs/requests_log.csv
```

The committed application audit log contains only sanitized metadata. Generated
logs, vector stores, caches, and environment files are ignored by Git.

## Verification status

The current local verification passes **Ruff and 21 Pytest tests**. Tests cover
the FastAPI boundary, error handling, lazy resource caching, guardrails,
NumPy vector loading/search, and request logging. A full model-backed inference
run depends on the local embedding/FLAN-T5 model downloads and generated
vector-store artifacts; it was not claimed as part of the lightweight test run.

---

# Hallucination Prevention

The system reduces hallucinations using:

- Retrieval-Augmented Generation (RAG)
- Similarity Threshold Guardrail
- Context-only Prompting
- Local Knowledge Base

If similarity is below the threshold, SmartOps returns:

```
I don't have enough information.
```

---

# Future Improvements

- Cross Encoder Re-ranking
- Hybrid Search
- Conversation Memory
- Authentication
- Docker Deployment
- Cloud Deployment
- Admin Dashboard

---

# Maintainer

[Abeer Odhabi](https://github.com/AbeerOdhabi)

---
## Setup & Installation
```bash
# Clone the repository
git clone https://github.com/AbeerOdhabi/smartops_agent.git
cd smartops_agent

# Create a virtual environment
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# macOS / Linux:
source .venv/bin/activate

# Upgrade pip and install dependencies
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Configuration
Copy the example file and edit it only for local overrides:
```powershell
Copy-Item backend/.env.example backend/.env
```
The application loads `backend/.env` without overriding environment variables
already set by the shell. The only supported settings are
`SIMILARITY_THRESHOLD` and `SMARTOPS_VECTOR_BACKEND` (`faiss` or `numpy`).
Never commit `backend/.env` or paste credentials into source files, logs, or
issue reports.

## Running the Service
```bash
python -m uvicorn backend.app:app --reload
```
The API will be available at `http://127.0.0.1:8000` with Swagger UI at `/docs`.

## Testing
```bash
python -m pytest -q
```
All tests run with mocked heavy dependencies, so no large model downloads are required.

## Linting & Formatting
```bash
python -m ruff check .
python -m ruff format --check .
```

These are the same lint, formatting, and test commands used by GitHub Actions.
---
