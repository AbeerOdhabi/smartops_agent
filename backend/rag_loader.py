import os
import pickle

import faiss
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PDF_FOLDER = os.path.join(BASE_DIR, "knowledge_base")
VECTOR_FOLDER = os.path.join(os.path.dirname(BASE_DIR), "vector_store")

os.makedirs(VECTOR_FOLDER, exist_ok=True)


def read_pdf(file_path):
    reader = PdfReader(file_path)
    text = ""

    for page in reader.pages:
        text += page.extract_text() or ""

    return text


def split_text(text, chunk_size=500, overlap=100):
    chunks = []
    start = 0

    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        start = end - overlap

    return chunks


documents = []

for file_name in os.listdir(PDF_FOLDER):
    if file_name.endswith(".pdf"):
        file_path = os.path.join(PDF_FOLDER, file_name)
        text = read_pdf(file_path)
        chunks = split_text(text)

        for chunk in chunks:
            documents.append({"source": file_name, "text": chunk})


model = SentenceTransformer("all-MiniLM-L6-v2")

texts = [doc["text"] for doc in documents]
embeddings = model.encode(texts)

index = faiss.IndexFlatL2(embeddings.shape[1])
index.add(embeddings)

faiss.write_index(index, os.path.join(VECTOR_FOLDER, "index.faiss"))

with open(os.path.join(VECTOR_FOLDER, "documents.pkl"), "wb") as f:
    pickle.dump(documents, f)

print("RAG index created successfully!")
print(f"Number of chunks: {len(documents)}")
