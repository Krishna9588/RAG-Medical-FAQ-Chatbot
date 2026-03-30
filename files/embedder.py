# embedder.py - Generate embeddings for documents

import json
import numpy as np
from pathlib import Path
from typing import List, Dict, Union
import pickle
from tqdm import tqdm
import os

class EmbedderBase:
    """Base class for embeddings"""
    
    def __init__(self, model_name: str, dimension: int):
        self.model_name = model_name
        self.dimension = dimension
    
    def embed(self, text: str) -> np.ndarray:
        """Embed a single text"""
        raise NotImplementedError
    
    def embed_batch(self, texts: List[str], batch_size: int = 32) -> np.ndarray:
        """Embed multiple texts"""
        raise NotImplementedError


class OpenAIEmbedder(EmbedderBase):
    """OpenAI embedding model"""
    
    def __init__(self, api_key: str = None, model_name: str = "text-embedding-3-small"):
        super().__init__(model_name, dimension=1536)  # For text-embedding-3-small
        
        try:
            from openai import OpenAI
        except ImportError:
            raise ImportError("Please install openai: pip install openai")
        
        self.api_key = api_key or os.getenv("OPENAI_API_KEY")
        if not self.api_key:
            raise ValueError("OPENAI_API_KEY not found. Set it as environment variable.")
        
        self.client = OpenAI(api_key=self.api_key)
    
    def embed(self, text: str) -> np.ndarray:
        """Embed a single text"""
        response = self.client.embeddings.create(
            model=self.model_name,
            input=text
        )
        return np.array(response.data[0].embedding)
    
    def embed_batch(self, texts: List[str], batch_size: int = 32) -> np.ndarray:
        """Embed multiple texts in batches"""
        embeddings = []
        
        for i in tqdm(range(0, len(texts), batch_size), desc="Embedding"):
            batch = texts[i:i+batch_size]
            
            response = self.client.embeddings.create(
                model=self.model_name,
                input=batch
            )
            
            # Extract embeddings (already sorted by index)
            batch_embeddings = [item.embedding for item in response.data]
            embeddings.extend(batch_embeddings)
        
        return np.array(embeddings)


class HuggingFaceEmbedder(EmbedderBase):
    """Open-source embeddings from HuggingFace"""
    
    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        super().__init__(model_name, dimension=384)
        
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError:
            raise ImportError("Please install sentence-transformers: pip install sentence-transformers")
        
        print(f"Loading model: {model_name}...")
        self.model = SentenceTransformer(model_name)
    
    def embed(self, text: str) -> np.ndarray:
        """Embed a single text"""
        embedding = self.model.encode(text, convert_to_numpy=True)
        return embedding
    
    def embed_batch(self, texts: List[str], batch_size: int = 32) -> np.ndarray:
        """Embed multiple texts"""
        embeddings = self.model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=True,
            convert_to_numpy=True
        )
        return embeddings


class EmbeddingPipeline:
    """Manage embedding generation and storage"""
    
    def __init__(
        self,
        embedder: Union[OpenAIEmbedder, HuggingFaceEmbedder],
        cache_dir: str = "data/embeddings"
    ):
        self.embedder = embedder
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.embeddings_cache = {}
    
    def embed_chunks(self, chunks: List[Dict]) -> Dict[str, np.ndarray]:
        """
        Embed all chunks and return mapping of chunk_id -> embedding
        """
        chunk_ids = [chunk['chunk_id'] for chunk in chunks]
        texts = [chunk['text'] for chunk in chunks]
        
        print(f"\nEmbedding {len(chunks)} chunks...")
        embeddings = self.embedder.embed_batch(texts)
        
        # Create mapping
        embeddings_dict = {
            chunk_id: emb
            for chunk_id, emb in zip(chunk_ids, embeddings)
        }
        
        return embeddings_dict
    
    def save_embeddings(
        self,
        embeddings: Dict[str, np.ndarray],
        output_file: str = "embeddings.pkl"
    ):
        """Save embeddings to disk"""
        output_path = self.cache_dir / output_file
        
        with open(output_path, 'wb') as f:
            pickle.dump(embeddings, f)
        
        print(f"✓ Saved {len(embeddings)} embeddings to {output_path}")
    
    def load_embeddings(self, input_file: str = "embeddings.pkl") -> Dict[str, np.ndarray]:
        """Load embeddings from disk"""
        input_path = self.cache_dir / input_file
        
        if not input_path.exists():
            raise FileNotFoundError(f"Embeddings not found at {input_path}")
        
        with open(input_path, 'rb') as f:
            embeddings = pickle.load(f)
        
        print(f"✓ Loaded {len(embeddings)} embeddings")
        return embeddings
    
    def process_pipeline(
        self,
        chunks: List[Dict],
        save: bool = True
    ) -> Dict[str, np.ndarray]:
        """Complete embedding pipeline"""
        embeddings = self.embed_chunks(chunks)
        
        if save:
            self.save_embeddings(embeddings)
        
        return embeddings


# Usage example
if __name__ == "__main__":
    # Load chunks
    with open("data/processed/chunks.json", 'r') as f:
        chunks = json.load(f)
    
    print(f"Total chunks to embed: {len(chunks)}")
    print(f"Sample chunk: {chunks[0]}")
    
    # Option 1: Use OpenAI embeddings
    try:
        embedder = OpenAIEmbedder(model_name="text-embedding-3-small")
    except ValueError:
        print("OpenAI API key not found, using HuggingFace instead...")
        embedder = HuggingFaceEmbedder(model_name="sentence-transformers/all-MiniLM-L6-v2")
    
    # Option 2: Use HuggingFace embeddings (no API key needed)
    # embedder = HuggingFaceEmbedder(model_name="sentence-transformers/all-MiniLM-L6-v2")
    
    # Create pipeline and embed
    pipeline = EmbeddingPipeline(embedder)
    embeddings = pipeline.process_pipeline(chunks, save=True)
    
    print(f"\n✓ Embedding complete!")
    print(f"Embeddings shape: {next(iter(embeddings.values())).shape}")
