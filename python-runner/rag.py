import faiss
import openai
import numpy as np

client = openai.Client(
    base_url="http://localhost:1234/v1",
    api_key="lm-studio"  # dummy
)

documents = [
    "RAG combines retrieval and generation.",
    "LLMs hallucinate because they predict text.",
    "Vector search finds semantically similar text."
]

def embed(texts):
    response = client.embeddings.create(
        model="text-embedding-bge-base-en-v1.5",
        input=texts
    )
    return np.array([d.embedding for d in response.data])

embeddings = embed(documents)
index = faiss.IndexFlatL2(len(embeddings[0]))
index.add(embeddings)

def retrieve(query, k=2):
    q_emb = embed([query])
    _, ids = index.search(q_emb, k)
    return [documents[i] for i in ids[0]]

def generate_answer(query):
    context = "\n".join(retrieve(query))
    prompt = f"""
Answer ONLY using the context below.
If the answer is missing, say "I don't know".

Context:
{context}

Question: {query}
"""
    response = client.chat.completions.create(
        model="openai/gpt-oss-20b",
        messages=[{"role": "user", "content": prompt}]
    )
    return response.choices[0].message.content
