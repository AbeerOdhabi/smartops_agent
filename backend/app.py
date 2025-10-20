# backend/app.py
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
import os
import json
import boto3

app = FastAPI(title="SmartOps Bedrock API")

# السماح للفرونت إند (Chrome/Flutter Web) بالاتصال بدون مشاكل CORS/OPTIONS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],        # لو تبين تقيّديه لاحقًا، حطي دومين ngrok فقط
    allow_credentials=True,
    allow_methods=["*"],        # يشمل OPTIONS علشان ما يطلع 405
    allow_headers=["*"],
)

@app.get("/")
def home():
    return {"message": "SmartOps Bedrock API is running", "status": "ok"}

@app.post("/analyze")
async def analyze_text(request: Request):
    try:
        body = await request.json()
        text = (body.get("text") or "").strip()
        if not text:
            return {"error": "Text is empty."}

        # قراءة الإعدادات من .env (تأكدي إنها موجودة)
        region = os.getenv("AWS_REGION", "us-east-1")
        aws_access_key_id = os.getenv("AWS_ACCESS_KEY_ID")
        aws_secret_access_key = os.getenv("AWS_SECRET_ACCESS_KEY")

        # عميل Bedrock Runtime
        bedrock = boto3.client(
            service_name="bedrock-runtime",
            region_name=region,
            aws_access_key_id=aws_access_key_id,
            aws_secret_access_key=aws_secret_access_key,
        )

        # طلب للنموذج Titan Lite
        model_id = "amazon.titan-text-lite-v1"
        payload = {"inputText": text}

        response = bedrock.invoke_model(
            modelId=model_id,
            body=json.dumps(payload),
        )

        data = json.loads(response["body"].read())

        # استخراج نص مختصر لو موجود
        pretty = None
        if isinstance(data, dict):
            if "results" in data and data["results"]:
                pretty = data["results"][0].get("outputText")
            else:
                # fallback لبعض الصيغ
                pretty = data.get("outputText") or data.get("completion") or None

        return {
            "input": text,
            "provider": "aws-bedrock",
            "model": model_id,
            "raw": data,         # النتيجة الخام من Bedrock
            "pretty": pretty,    # نص مختصر جاهز للعرض
        }

    except Exception as e:
        # إرجاع الخطأ للواجهة ليسهل التشخيص
        return {"error": str(e)}