# البحث داخل FAISS
import faiss

# تحميل النصوص المحفوظة
import pickle

# حساب وقت تنفيذ الطلب
import time

# حفظ السجلات في ملف CSV
import csv

# التعامل مع الملفات والمجلدات
import os

# تسجيل وقت الطلب
from datetime import datetime

# تحويل السؤال إلى Embedding
from sentence_transformers import SentenceTransformer

# تحميل موديل FLAN-T5
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM


# ==========================================
# إعداد ملفات الـ Monitoring
# ==========================================

LOG_FOLDER = "logs"

LOG_FILE = os.path.join(
    LOG_FOLDER,
    "requests_log.csv"
)

os.makedirs(
    LOG_FOLDER,
    exist_ok=True
)


# ==========================================
# تحميل قاعدة FAISS
# ==========================================

index = faiss.read_index(
    "vector_store/index.faiss"
)


# ==========================================
# تحميل النصوص الأصلية
# ==========================================

with open(
    "vector_store/documents.pkl",
    "rb"
) as f:
    documents = pickle.load(f)


# ==========================================
# تحميل موديل Embeddings
# ==========================================

embedding_model = SentenceTransformer(
    "all-MiniLM-L6-v2"
)


# ==========================================
# تحميل LLM
# ==========================================

model_name = "google/flan-t5-small"

tokenizer = AutoTokenizer.from_pretrained(
    model_name
)

llm_model = AutoModelForSeq2SeqLM.from_pretrained(
    model_name
)


# ==========================================
# دالة تسجيل الطلبات
# ==========================================

def log_request(question, answer, sources, latency_seconds):

    file_exists = os.path.isfile(
        LOG_FILE
    )

    with open(
        LOG_FILE,
        "a",
        newline="",
        encoding="utf-8"
    ) as f:

        writer = csv.writer(f)

        if not file_exists:
            writer.writerow([
                "timestamp",
                "question",
                "answer",
                "sources",
                "latency_seconds"
            ])

        writer.writerow([
            datetime.now().isoformat(),
            question,
            answer,
            ", ".join(sources),
            latency_seconds
        ])


# ==========================================
# دالة SmartOps الرئيسية
# ==========================================

def ask_smartops(question: str):

    # بداية حساب وقت الإجابة
    start_time = time.time()

    # تحويل السؤال إلى Embedding
    question_embedding = embedding_model.encode(
        [question]
    )

    # البحث داخل FAISS عن أفضل مقطعين
    distances, indices = index.search(
        question_embedding,
        k=2
    )

    # أقرب مسافة من FAISS
    # كلما كانت المسافة أصغر، كان التشابه أعلى
    best_distance = float(
        distances[0][0]
    )

    # جمع النصوص المسترجعة والمصادر
    context = ""
    sources = []

    for i in indices[0]:

        context += documents[i]["text"] + "\n"

        sources.append(
            documents[i]["source"]
        )

    # إزالة المصادر المكررة
    unique_sources = list(
        set(sources)
    )

    # ======================================
    # Similarity Threshold Guardrail
    # ======================================

    # إذا كانت المسافة كبيرة، فهذا يعني أن السؤال بعيد عن ملفاتنا
    # هذه القيمة مبدئية ويمكن تعديلها بعد التجارب
    SIMILARITY_THRESHOLD = 1.2

    if best_distance > SIMILARITY_THRESHOLD:

        answer = "I don't have enough information."

        latency_seconds = round(
            time.time() - start_time,
            3
        )

        log_request(
            question,
            answer,
            unique_sources,
            latency_seconds
        )

        return {
            "question": question,
            "answer": answer,
            "sources": unique_sources,
            "latency_seconds": latency_seconds,
            "similarity_distance": best_distance
        }

    # ======================================
    # بناء Prompt مع Guardrails
    # ======================================

    prompt = f"""
You are SmartOps Agent.

Rules:
1. Answer only using the provided context.
2. If the answer is not clearly found in the context, say exactly:
I don't have enough information.
3. Do not make assumptions.
4. Do not give advice outside company documents.

Context:
{context}

Question:
{question}

Answer:
"""

    # تحويل Prompt إلى Tokens
    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True
    )

    # توليد الإجابة
    outputs = llm_model.generate(
        **inputs,
        max_new_tokens=80
    )

    # تحويل الإجابة إلى نص
    answer = tokenizer.decode(
        outputs[0],
        skip_special_tokens=True
    )

    # حساب وقت التنفيذ
    latency_seconds = round(
        time.time() - start_time,
        3
    )

    # تسجيل الطلب في ملف logs/requests_log.csv
    log_request(
        question,
        answer,
        unique_sources,
        latency_seconds
    )

    # إرجاع النتيجة بدون context
    return {
        "question": question,
        "answer": answer,
        "sources": unique_sources,
        "latency_seconds": latency_seconds,
        "similarity_distance": best_distance
    }