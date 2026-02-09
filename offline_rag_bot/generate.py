import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
from gpt4all import GPT4All

if __name__ == "__main__":
    # Load FAISS index and chunks
    index = faiss.read_index("vectorstore/faiss.index")
    chunks = np.load("embeddings/chunks.npy", allow_pickle=True)

    # Load embedding model
    embed_model = SentenceTransformer("all-MiniLM-L6-v2")

    # Load offline LLM (Mistral)
    llm = GPT4All(
        model_name="mistral-7b-instruct-v0.1.Q4_0.gguf",
        model_path="models"
    )

    # Ask user question
    query = input("Ask a question: ")

    # Embed query
    query_embedding = embed_model.encode([query])

    # Retrieve top-k chunks
    k = 3
    _, indices = index.search(query_embedding, k)
    retrieved_chunks = [chunks[i] for i in indices[0]]

    # Build context
    context = "\n\n".join(retrieved_chunks)

    # Context-only prompt
    prompt = f"""
Use ONLY the context below to answer the question.
If the answer is not in the context, say "I don't know."

Context:
{context}

Question:
{query}

Answer:
"""

    # Generate answer
    response = llm.generate(prompt, max_tokens=200)

    print("\nAnswer:\n")
    print(response)
