# 🤖 SmartOps Agent

SmartOps Agent is an AI-powered assistant that analyzes user text (sentiment or intent) using **FastAPI** as a backend and **Flutter** as a frontend.  
The system connects locally via **ngrok** and is ready for deployment on **AWS Bedrock** for intelligent text analysis.

---

## ⚙️ Backend Setup (FastAPI)

### 1️⃣ Create and Activate Virtual Environment
```powershell
cd D:\SmartOps_Agent
python -m venv .venv
.\.venv\Scripts\Activate.ps1

2️⃣ Install Dependencies

pip install -r backend\requirements.txt

3️⃣ Add Environment Variables

Create a file named .env inside backend/ and add:

USE_BEDROCK=true
AWS_ACCESS_KEY_ID=YOUR_ACCESS_KEY_ID
AWS_SECRET_ACCESS_KEY=YOUR_SECRET_ACCESS_KEY
AWS_REGION=us-east-1
NGROK_URL=https://your-ngrok-url.ngrok-free.app

4️⃣ Run the Server

python -m uvicorn backend.app:app --host 0.0.0.0 --port 8000 --reload

Access API docs at 👉 http://127.0.0.1:8000/docs


---

💻 Frontend Setup (Flutter)

1️⃣ Configure API URL

In lib/main.dart, update:

static const String apiUrl = "https://your-ngrok-url.ngrok-free.app/analyze";

2️⃣ Run the Flutter App

flutter pub get
flutter run -d chrome


---

☁️ Future Deployment

SmartOps Agent will integrate with AWS Bedrock to analyze text using foundation models such as Titan Text Lite for semantic understanding.


---

🧠 Tech Stack

Frontend: Flutter (Web)

Backend: FastAPI (Python)

AI Model: AWS Bedrock (Titan Text)

Integration: ngrok / RESTful API



---

🛡️ Security Notes

.env file is excluded from GitHub.

AWS credentials are stored securely in environment variables.



---

👩‍💻 Author

Abeer Odhabi
Computer Scientist | AI Developer | Passionate about Applied AI
GitHub: AbeerEngineer405