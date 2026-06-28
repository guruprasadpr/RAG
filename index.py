from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
from data import documents

# Load embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")

# Create embeddings
embeddings = model.encode(documents)

# Convert to numpy
embeddings = np.array(embeddings).astype("float32")
print(embeddings.shape[1])

# Create FAISS index
index = faiss.IndexFlatL2(embeddings.shape[1])
print(index)
index.add(embeddings)

# Save index
faiss.write_index(index, "docs.index")

print("Index created successfully!")
