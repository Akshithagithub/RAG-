import os
import numpy as np
from sentence_transformers import SentenceTransformer
from pypdf import PdfReader

# Reuse ingestion logic
def load_and_chunk_documents(folder_path, chunk_size=500, overlap=50):
    chunks = []

    for file in os.listdir(folder_path):
        file_path = os.path.join(folder_path, file)
        text = ""

        if file.lower().endswith(".pdf"):
            reader = PdfReader(file_path)
            for page in reader.pages:
                extracted = page.extract_text()
                if extracted:
                    text += extracted

        elif file.lower().endswith(".txt"):
            with open(file_path, "r", encoding="utf-8") as f:
                text = f.read()

        # clean
        text = text.replace("\n", " ")
        text = " ".join(text.split())

        # chunk
        start = 0
        while start < len(text):
            end = start + chunk_size
            chunks.append(text[start:end])
            start = end - overlap

    return chunks


if __name__ == "__main__":
    print("Loading documents and creating chunks...")
    chunks = load_and_chunk_documents("data/documents")
    print(f"Total chunks: {len(chunks)}")

    print("Loading embedding model (offline)...")
    model = SentenceTransformer("all-MiniLM-L6-v2")

    print("Generating embeddings...")
    embeddings = model.encode(chunks, show_progress_bar=True)

    embeddings = np.array(embeddings)

    os.makedirs("embeddings", exist_ok=True)
    np.save("embeddings/embeddings.npy", embeddings)
    np.save("embeddings/chunks.npy", np.array(chunks, dtype=object))

    print("Embeddings saved successfully.")
