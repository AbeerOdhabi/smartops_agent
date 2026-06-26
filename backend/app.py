# ==========================================
# استيراد المكتبات
# ==========================================

# FastAPI لإنشاء API
from fastapi import FastAPI

# CORS للسماح للواجهة الأمامية بالاتصال بالـ API
from fastapi.middleware.cors import CORSMiddleware

# BaseModel عشان نحدد شكل البيانات القادمة من المستخدم
from pydantic import BaseModel

# استيراد دالة RAG التي بنيناها في rag_core.py
from rag_core import ask_smartops


# ==========================================
# إنشاء تطبيق FastAPI
# ==========================================

app = FastAPI(
    title="SmartOps Local RAG API"
)


# ==========================================
# إعدادات CORS
# ==========================================

# تسمح لأي Frontend يتصل بالـ API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ==========================================
# تحديد شكل الطلب القادم
# ==========================================

# المستخدم سيرسل JSON بهذا الشكل:
# {
#   "text": "What is the company policy?"
# }

class QuestionRequest(BaseModel):

    # text هو السؤال القادم من المستخدم
    text: str


# ==========================================
# الصفحة الرئيسية
# ==========================================

@app.get("/")
def home():

    # هذا فقط اختبار أن السيرفر شغال
    return {
        "message": "SmartOps Local RAG API is running",
        "status": "ok"
    }


# ==========================================
# Endpoint تحليل السؤال
# ==========================================

@app.post("/analyze")
async def analyze_text(request: QuestionRequest):

    try:

        # أخذ السؤال من JSON
        question = request.text.strip()

        # إذا السؤال فاضي نرجع خطأ
        if not question:

            return {
                "error": "Text is empty."
            }

        # إرسال السؤال إلى نظام RAG
        result = ask_smartops(
            question
        )

        # إرجاع النتيجة للمستخدم
        return result

    except Exception as e:

        # إرجاع أي خطأ يظهر أثناء التشغيل
        return {
            "error": str(e)
        }