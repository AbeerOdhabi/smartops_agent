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

├── evaluation.py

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

Run

```bash
python evaluation.py
```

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
