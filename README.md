# SmartOps AI Assistant

AI-powered Retrieval-Augmented Generation (RAG) system for answering company policy and meeting questions using local documents.

---

# Overview

SmartOps is a local AI assistant built with Retrieval-Augmented Generation (RAG).

Instead of relying only on a Large Language Model (LLM), SmartOps retrieves relevant company documents using FAISS vector search before generating an answer.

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
- FAISS Vector Search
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
             FAISS Search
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
python backend/evaluate.py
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

# Author

Abeer Ahmed Odhabi

AI Engineer

GitHub

https://github.com/AbeerEngineer405

LinkedIn

https://www.linkedin.com/in/abeer-ahmed-17741a284/

---
## Setup & Installation
```bash
# Clone the repository (if not already cloned)
git clone <repo-url>
cd smartops_agent

# Create a virtual environment
python -m venv venv
venv\Scripts\activate   # on Windows PowerShell
# or: source venv/bin/activate  # on Unix

# Upgrade pip and install dependencies
python -m pip install --upgrade pip
pip install -r requirements.txt
# Optional dev tools for linting and testing
pip install pytest ruff black
```

## Configuration
Copy the example file and edit as needed:
```bash
cp backend/.env.example backend/.env
# Edit backend/.env to add any real tokens if you plan to use external services.
```
The example contains only safe placeholder values and will be ignored by Git because `.env` is listed in `.gitignore`.

## Running the Service
```bash
uvicorn backend.app:app --reload
```
The API will be available at `http://127.0.0.1:8000` with Swagger UI at `/docs`.

## Testing
```bash
pytest -q
```
All tests run with mocked heavy dependencies, so no large model downloads are required.

## Linting & Formatting
```bash
ruff .   # lint
black --check .   # formatting check
```
These commands are also executed by the GitHub Actions CI workflow.
---
