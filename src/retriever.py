# retriever.py - Vector-based document retrieval

import json
import numpy as np
from pathlib import Path
from typing import List, Dict, Tuple
import pickle
from dataclasses import dataclass
import faiss
import sys
import logging

# Fix imports - support both root and src execution
current_dir = Path(__file__).parent
root_dir = current_dir.parent

if str(current_dir) not in sys.path:
    sys.path.insert(0, str(current_dir))
if str(root_dir) not in sys.path:
    sys.path.insert(0, str(root_dir))

logger = logging.getLogger(__name__)


@dataclass
class RetrievalResult:
    """Result of a retrieval operation"""
    chunk_id: str
    text: str
    question: str
    source: str
    score: float
    rank: int


class FAISSRetriever:
    """
    Vector-based retriever using FAISS (Facebook AI Similarity Search)
    Fast and lightweight, great for local development
    """

    def __init__(
            self,
            embeddings: Dict[str, np.ndarray],
            chunks: List[Dict],
            index_type: str = "flat"
    ):
        """
        Args:
            embeddings: Dict mapping chunk_id -> embedding vector
            chunks: List of chunk dictionaries
            index_type: Type of FAISS index ("flat", "ivf", "hnsw")
        """
        self.chunks = {chunk['chunk_id']: chunk for chunk in chunks}
        self.index_type = index_type

        # Create ordered list of chunk IDs and embeddings
        self.chunk_ids = sorted(embeddings.keys())
        self.embeddings = np.array([embeddings[cid] for cid in self.chunk_ids]).astype('float32')

        print(f"Building FAISS index with {len(self.chunk_ids)} chunks...")
        self.index = self._build_index(index_type)

        print(f"✓ FAISS index built successfully")

    def _build_index(self, index_type: str) -> faiss.Index:
        """Build FAISS index based on type"""
        dimension = self.embeddings.shape[1]

        if index_type == "flat":
            # Simple flat index (brute force search)
            index = faiss.IndexFlatL2(dimension)
            index.add(self.embeddings)

        elif index_type == "ivf":
            # Inverted file index (faster for large datasets)
            n_clusters = max(int(np.sqrt(len(self.embeddings))), 10)
            quantizer = faiss.IndexFlatL2(dimension)
            index = faiss.IndexIVFFlat(quantizer, dimension, n_clusters)
            index.train(self.embeddings)
            index.add(self.embeddings)

        elif index_type == "hnsw":
            # Hierarchical Navigable Small World (very fast, good quality)
            index = faiss.IndexHNSWFlat(dimension, 32)
            index.add(self.embeddings)

        else:
            raise ValueError(f"Unknown index type: {index_type}")

        return index

    def retrieve(self, query_embedding: np.ndarray, top_k: int = 3) -> List[RetrievalResult]:
        """
        Retrieve top-k chunks most similar to query embedding

        Args:
            query_embedding: Query embedding vector
            top_k: Number of results to return

        Returns:
            List of RetrievalResult objects
        """
        query_embedding = np.array([query_embedding]).astype('float32')

        # Search in FAISS index
        distances, indices = self.index.search(query_embedding, top_k)

        results = []
        for rank, (distance, idx) in enumerate(zip(distances[0], indices[0])):
            chunk_id = self.chunk_ids[idx]
            chunk = self.chunks[chunk_id]

            # Convert L2 distance to similarity score (higher = more similar)
            # L2 distance ranges from 0 to infinity
            # Convert to 0-1 scale: similarity = 1 / (1 + distance)
            similarity_score = 1 / (1 + float(distance))

            result = RetrievalResult(
                chunk_id=chunk_id,
                text=chunk['text'],
                question=chunk['question'],
                source=chunk['source'],
                score=similarity_score,
                rank=rank + 1
            )
            results.append(result)

        return results

    def save_index(self, output_path: str = "data/embeddings/faiss_index.pkl"):
        """Save FAISS index to disk"""
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        data_to_save = {
            'index': self.index,
            'chunk_ids': self.chunk_ids,
            'chunks': self.chunks,
            'index_type': self.index_type
        }

        with open(output_path, 'wb') as f:
            pickle.dump(data_to_save, f)

        print(f"✓ FAISS index saved to {output_path}")

    @classmethod
    def load_index(cls, index_path: str = "data/embeddings/faiss_index.pkl"):
        """Load FAISS index from disk"""
        with open(index_path, 'rb') as f:
            data = pickle.load(f)

        # Create retriever instance and restore state
        retriever = cls.__new__(cls)
        retriever.index = data['index']
        retriever.chunk_ids = data['chunk_ids']
        retriever.chunks = data['chunks']
        retriever.index_type = data['index_type']
        retriever.embeddings = None  # Not needed after loading

        print(f"✓ FAISS index loaded from {index_path}")
        return retriever


class HybridRetriever:
    """
    Combine vector similarity with metadata filtering
    Useful for medical QA where source/category matters
    """

    def __init__(self, faiss_retriever: FAISSRetriever):
        self.faiss_retriever = faiss_retriever

    def retrieve_with_filter(
            self,
            query_embedding: np.ndarray,
            top_k: int = 3,
            source_filter: List[str] = None,
            min_score: float = 0.0
    ) -> List[RetrievalResult]:
        """
        Retrieve with metadata filtering

        Args:
            query_embedding: Query embedding
            top_k: Number of results
            source_filter: List of allowed sources (None = all)
            min_score: Minimum similarity score

        Returns:
            Filtered retrieval results
        """
        # Retrieve more than top_k to account for filtering
        raw_results = self.faiss_retriever.retrieve(query_embedding, top_k * 3)

        filtered_results = []
        for result in raw_results:
            # Apply source filter
            if source_filter and result.source not in source_filter:
                continue

            # Apply score threshold
            if result.score < min_score:
                continue

            filtered_results.append(result)

            if len(filtered_results) >= top_k:
                break

        # Re-rank to preserve original top_k positions
        for i, result in enumerate(filtered_results):
            result.rank = i + 1

        return filtered_results

    def retrieve_by_question_similarity(
            self,
            query_embedding: np.ndarray,
            question_keywords: List[str] = None,
            top_k: int = 3
    ) -> List[RetrievalResult]:
        """
        Retrieve focusing on question similarity for medical FAQ
        """
        # Get initial results
        results = self.faiss_retriever.retrieve(query_embedding, top_k)

        # If question keywords provided, boost relevance of matching questions
        if question_keywords:
            for result in results:
                question_lower = result.question.lower()
                keyword_matches = sum(1 for kw in question_keywords if kw.lower() in question_lower)

                # Boost score based on keyword matches
                boost = keyword_matches * 0.1
                result.score = min(1.0, result.score + boost)

        # Re-sort by score
        results.sort(key=lambda x: x.score, reverse=True)

        # Update ranks
        for i, result in enumerate(results):
            result.rank = i + 1

        return results


class RetrieverEvaluator:
    """Evaluate retrieval quality"""

    @staticmethod
    def calculate_mrr(results: List[RetrievalResult], relevant_chunk_ids: List[str]) -> float:
        """
        Mean Reciprocal Rank
        Measure of ranking quality - how early relevant docs appear
        """
        for result in results:
            if result.chunk_id in relevant_chunk_ids:
                return 1 / result.rank
        return 0.0

    @staticmethod
    def calculate_precision_at_k(
            results: List[RetrievalResult],
            relevant_chunk_ids: List[str],
            k: int = 3
    ) -> float:
        """Precision@k - proportion of retrieved docs that are relevant"""
        top_k_results = results[:k]
        relevant_count = sum(1 for r in top_k_results if r.chunk_id in relevant_chunk_ids)
        return relevant_count / k if k > 0 else 0.0

    @staticmethod
    def calculate_recall_at_k(
            results: List[RetrievalResult],
            relevant_chunk_ids: List[str],
            k: int = 3
    ) -> float:
        """Recall@k - proportion of relevant docs that are retrieved"""
        top_k_results = results[:k]
        relevant_count = sum(1 for r in top_k_results if r.chunk_id in relevant_chunk_ids)
        return relevant_count / len(relevant_chunk_ids) if relevant_chunk_ids else 0.0

    @staticmethod
    def calculate_ndcg(
            results: List[RetrievalResult],
            relevant_chunk_ids: List[str],
            k: int = 3
    ) -> float:
        """Normalized Discounted Cumulative Gain"""
        dcg = 0.0
        for result in results[:k]:
            if result.chunk_id in relevant_chunk_ids:
                dcg += 1 / np.log2(result.rank + 1)

        # Ideal DCG (all relevant docs at top)
        ideal_dcg = sum(1 / np.log2(i + 2) for i in range(min(k, len(relevant_chunk_ids))))

        return dcg / ideal_dcg if ideal_dcg > 0 else 0.0


# Usage example
if __name__ == "__main__":
    # Load chunks and embeddings
    with open("data/processed/chunks.json", 'r') as f:
        chunks = json.load(f)

    with open("data/embeddings/embeddings.pkl", 'rb') as f:
        embeddings = pickle.load(f)

    print(f"Loaded {len(chunks)} chunks and {len(embeddings)} embeddings")

    # Create retriever
    retriever = FAISSRetriever(embeddings, chunks, index_type="flat")

    # Save index
    retriever.save_index()

    # Test retrieval
    print("\n--- Testing Retrieval ---")
    test_query = "What are the symptoms of diabetes?"

    # For testing, embed query with same model as chunks
    # In practice, you'd use the embedder module
    from embedder import HuggingFaceEmbedder

    embedder = HuggingFaceEmbedder()
    query_emb = embedder.embed(test_query)

    results = retriever.retrieve(query_emb, top_k=3)

    print(f"\nQuery: {test_query}")
    print(f"\nTop-3 Results:")
    for result in results:
        print(f"\n  [{result.rank}] Score: {result.score:.4f}")
        print(f"      Q: {result.question[:80]}...")
        print(f"      A: {result.text[:100]}...")
        print(f"      Source: {result.source}")
