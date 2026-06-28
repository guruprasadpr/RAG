from sentence_transformers import SentenceTransformer
import faiss
import sys
import numpy as np
from data import documents
from openai import OpenAI

# Create OpenAI client (API key from env variable)
client = OpenAI()

# Load embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")
index = faiss.read_index("docs.index")

def usage():
    print('Usage: python3 rag.py "How many casual leaves are available?"')

def get_question(args):
    if len(args) != 2:
      usage()
      sys.exit(1)
    return args[1]

def retrieve(query, top_k=4):
    query_embedding = model.encode([query]).astype("float32")
    distances, indices = index.search(query_embedding, top_k)
    return [documents[i] for i in indices[0]]

#If the answer is not present, say "I don't know".  --Was part of the below, after the 'Answer the question
def generate_answer(query, context):
    prompt = f"""
Answer the question using ONLY the context below.

Context:
{context}

Question:
{query}
"""

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "user", "content": prompt}
        ]
    )

    return response.choices[0].message.content

if __name__ == "__main__":
    #question = "Can an employee avail both paternity and maternity leave?"
    question = get_question(sys.argv)
    #print('Question : ', question)

    context_docs = retrieve(question)
    context = "\n".join(context_docs)
    print('Context ', context)

    answer = generate_answer(question, context)
    print("Answer:", answer)

