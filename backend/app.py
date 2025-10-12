from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import boto3
import json

# إنشاء تطبيق FastAPI
app = FastAPI(
    title="SmartOps Agent API",
    description="AI-powered automation agent for business operations",
    version="1.0"
)

# نموذج البيانات الذي نستقبله من المستخدم
class TextRequest(BaseModel):
    text: str

# واجهة بسيطة لفحص حالة السيرفر
@app.get("/health")
def health():
    return {"status": "ok"}

# واجهة تحليل نصوص بسيطة (محلية)
@app.post("/analyze")
def analyze_text(request: TextRequest):
    user_text = request.text
    word_count = len(user_text.split())
    response = {
        "original_text": user_text,
        "word_count": word_count,
        "analysis": "This text is positive and informative 😃✨"
    }
    return response


# --------- واجهة جديدة تستخدم AWS Bedrock -------------
@app.post("/analyze-ai")
def analyze_text_with_ai(task: TextRequest):
    text = task.text
    try:
        # إنشاء عميل لخدمة Bedrock
        bedrock = boto3.client(service_name="bedrock-runtime", region_name="us-east-1")

        # نستخدم نموذج Titan لتحليل النصوص
        prompt = f"Analyze the following text and describe its sentiment and meaning:\n\n{text}"

        response = bedrock.invoke_model(
            modelId="amazon.titan-text-lite-v1",
            contentType="application/json",
            accept="application/json",
            body=json.dumps({"inputText": prompt})
        )

        result = json.loads(response["body"].read())
        output_text = result["results"][0]["outputText"]

        return {"ai_analysis": output_text}

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))