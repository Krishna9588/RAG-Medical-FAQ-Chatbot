import pickle
import numpy as np

with open("data/embeddings/embeddings.pkl", 'rb') as f:
    embeddings = pickle.load(f)

print(f"✓ Loaded {len(embeddings)} embeddings")
first_embedding = list(embeddings.values())[0]
print(f"  Shape: {first_embedding.shape}")
print(f"  dtype: {first_embedding.dtype}")
print(f"  L2 norm: {np.linalg.norm(first_embedding):.2f}")
print(f"  Min value: {first_embedding.min():.4f}")
print(f"  Max value: {first_embedding.max():.4f}")

# python verify_embeddings.py