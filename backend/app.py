# backend/app.py
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Dict

app = FastAPI(title="SmartOps API")

# ✅ السماح للـ Flutter بالاتصال (يحل مشكلة 405)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # يسمح لكل المصادر أثناء التطوير
    allow_credentials=True,
    allow_methods=["*"],  # يشمل OPTIONS
    allow_headers=["*"],  # يشمل Content-Type
)

# نموذج الطلب من Flutter
class AnalyzeRequest(BaseModel):
    text: str

# نموذج الرد
class AnalyzeResponse(BaseModel):
    sentiment: str
    score: float
    word_count: int
    summary: str
    provider: str
    model: str
    region: str

@app.get("/")
def home() -> Dict[str, str]:
    return {"message": "SmartOps API is running ✅"}

@app.post("/analyze", response_model=AnalyzeResponse)
def analyze(req: AnalyzeRequest):
    text = (req.text or "").strip()
    if not text:
        raise HTTPException(status_code=400, detail="text is required")

    # 🔹 منطق بسيط لتحليل المشاعر
    positives = ["good", "great", "excellent", "happy", "love", "awesome"]
    negatives = ["bad", "sad", "hate", "angry", "terrible", "awful"]

    tlow = text.lower()
    pos_hits = sum(w in tlow for w in positives)
    neg_hits = sum(w in tlow for w in negatives)

    if pos_hits > neg_hits:
        label, score = "POSITIVE", 0.9
    elif neg_hits > pos_hits:
        label, score = "NEGATIVE", 0.9
    else:
        label, score = "NEUTRAL", 0.5

    words = len(text.split())
    summary = f"This text contains {words} words and seems {label.lower()}."

    return AnalyzeResponse(
        sentiment=label,
        score=round(score, 4),
        word_count=words,
        summary=summary,
        provider="rule_based",
        model="simple-v1",
        region="local",
    )