import pickle

import faiss
from sentence_transformers import SentenceTransformer

# تحميل قاعدة البيانات
index = faiss.read_index("vector_store/index.faiss")

with open("vector_store/documents.pkl", "rb") as f:
    documents = pickle.load(f)

# تحميل نموذج Embeddings
model = SentenceTransformer("all-MiniLM-L6-v2")

# سؤال المستخدم
query = input("Ask a question: ")

# تحويل السؤال إلى Embedding
query_embedding = model.encode([query])

# البحث عن أقرب Chunk
distances, indices = index.search(query_embedding, k=1)

# عرض النتيجة
best_doc = documents[indices[0][0]]

print("\nBest Match:")
print(best_doc["text"])
