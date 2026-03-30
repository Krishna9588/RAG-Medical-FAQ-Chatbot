import sys
sys.path.insert(0, 'src')
import json
import pickle

from embedder import HuggingFaceEmbedder, EmbeddingPipeline

print("Loading chunks...")
with open("data/processed/chunks.json", 'r') as f:
    chunks = json.load(f)

print(f"Generating embeddings for {len(chunks)} chunks...")
print("(This may take 5-10 minutes for large datasets)")

# Initialize embedder
embedder = HuggingFaceEmbedder(model_name="sentence-transformers/all-MiniLM-L6-v2")

# Create pipeline
pipeline = EmbeddingPipeline(embedder, cache_dir="data/embeddings")

# Generate embeddings
embeddings = pipeline.embed_chunks(chunks)

# Save embeddings
pipeline.save_embeddings(embeddings, output_file="embeddings.pkl")

print(f"\n✓ Generated {len(embeddings)} embeddings")
print(f"  Embedding dimension: {list(embeddings.values())[0].shape[0]}")
print(f"  Storage: ~{len(embeddings) * 384 * 4 / (1024*1024):.1f} MB")

# python generate_embeddings.py
