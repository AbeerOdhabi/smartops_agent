# البحث داخل FAISS
import faiss

# تحميل النصوص المحفوظة
import pickle

# تحويل السؤال إلى Embedding
from sentence_transformers import SentenceTransformer

# تحميل موديل FLAN-T5 بطريقة مباشرة
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM


# تحميل FAISS index
index = faiss.read_index("vector_store/index.faiss")

# تحميل النصوص الأصلية
with open("vector_store/documents.pkl", "rb") as f:
    documents = pickle.load(f)

# تحميل موديل Embeddings
embedding_model = SentenceTransformer("all-MiniLM-L6-v2")

# تحميل LLM محلي
model_name = "google/flan-t5-small"
tokenizer = AutoTokenizer.from_pretrained(model_name)
llm_model = AutoModelForSeq2SeqLM.from_pretrained(model_name)


# استقبال سؤال المستخدم
question = input("Ask a question: ")

# تحويل السؤال إلى Embedding
question_embedding = embedding_model.encode([question])

# البحث عن أفضل مقطعين
distances, indices = index.search(question_embedding, k=2)

# جمع النصوص المسترجعة
context = ""
for i in indices[0]:
    context += documents[i]["text"] + "\n"

# بناء Prompt واضح
prompt = f"""
Use the context to answer the question.

Context:
{context}

Question:
{question}

Answer:
"""

# تحويل النص إلى Tokens
inputs = tokenizer(prompt, return_tensors="pt", truncation=True)

# توليد الإجابة
outputs = llm_model.generate(
    **inputs,
    max_new_tokens=80
)

# تحويل النتيجة من Tokens إلى نص
answer = tokenizer.decode(outputs[0], skip_special_tokens=True)

print("\n========================")
print("FINAL ANSWER")
print("========================\n")
print(answer)