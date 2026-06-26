# استيراد json لقراءة ملف الأسئلة
import json

# استيراد دالة RAG التي تجيب على السؤال
from rag_core import ask_smartops


# ==========================================
# تحميل أسئلة التقييم
# ==========================================

with open("evaluation_questions.json", "r", encoding="utf-8") as f:
    test_cases = json.load(f)


# ==========================================
# عدادات النتائج
# ==========================================

total = len(test_cases)
correct = 0


# ==========================================
# تشغيل الاختبار
# ==========================================

for test in test_cases:

    question = test["question"]
    expected = test["expected"]

    # إرسال السؤال للنظام
    result = ask_smartops(question)

    # استخراج الجواب
    answer = result["answer"]

    print("\n========================")
    print("Question:", question)
    print("Expected:", expected)
    print("Answer:", answer)

    # تقييم بسيط: هل الجواب يحتوي المتوقع؟
    if expected.lower() in answer.lower():
        print("Result: PASS ✅")
        correct += 1
    else:
        print("Result: FAIL ❌")


# ==========================================
# حساب النتيجة النهائية
# ==========================================

accuracy = correct / total * 100

print("\n========================")
print("EVALUATION SUMMARY")
print("========================")
print(f"Correct: {correct}/{total}")
print(f"Accuracy: {accuracy:.2f}%")