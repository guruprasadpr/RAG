import faiss
import numpy as np

# Create 5 vectors (dimension = 4)
vectors = np.array([
    [1.0, 2.0, 3.0, 4.0],
    [1.1, 2.1, 3.1, 4.1],
    [9.0, 8.0, 7.0, 6.0],
    [8.9, 7.9, 6.9, 5.9],
    [0.1, 0.2, 0.3, 0.4]
]).astype('float32')

#print(vectors.shape)
dimension = 4

# Create FAISS index
index = faiss.IndexFlatL2(vectors.shape[1])

# Add vectors to index
index.add(vectors)

# Search similar vector
query = np.array([[1.0, 2.0, 3.0, 4.0]]).astype('float32')

distances, indices = index.search(query, k=2)

print(indices)
