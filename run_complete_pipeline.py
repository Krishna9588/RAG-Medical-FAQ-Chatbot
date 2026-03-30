
"""
Complete Naive RAG Pipeline - End-to-End Execution
Orchestrates all steps: Data -> Chunking -> Embedding -> Indexing
"""

import sys
import json
from pathlib import Path
from dotenv import load_dotenv

# Setup paths
PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

# Load environment variables
load_dotenv(PROJECT_ROOT / ".env")

# Import pipeline components
from src.data_loader import MedQuADLoader
from src.chunker import DocumentChunker
from src.embedder import HuggingFaceEmbedder, EmbeddingPipeline
from src.retriever import FAISSRetriever
from src.rag_pipeline import RAGPipeline, LLMGenerator

import logging

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def run_pipeline():
    """Run complete RAG pipeline"""
    
    print("\n" + "="*80)
    print("🏥 MEDICAL FAQ RAG SYSTEM - COMPLETE PIPELINE")
    print("="*80 + "\n")
    
    # ========================================================================
    # PHASE 1: DATA PREPARATION
    # ========================================================================
    
    print("📥 PHASE 1: DATA PREPARATION")
    print("-" * 80)
    
    try:
        loader = MedQuADLoader()
        
        # Check if data already exists
        documents_path = PROJECT_ROOT / "data" / "processed" / "documents.json"
        
        if documents_path.exists() and documents_path.stat().st_size > 0:
            print("✓ Loading existing documents...")
            try:
                with open(documents_path, 'r', encoding='utf-8') as f:
                    documents = json.load(f)
                if documents and len(documents) > 0:
                    print(f"  Loaded {len(documents)} documents")
                else:
                    print("  File is empty, regenerating...")
                    raise ValueError("Empty documents list")
            except (json.JSONDecodeError, ValueError) as je:
                print(f"  Documents file corrupted ({str(je)[:50]}), regenerating...")
                print("Downloading MedQuAD dataset...")
                loader.download_medquad()
                
                print("Parsing MedQuAD files...")
                documents = loader.parse_medquad_files()
                
                print("Saving documents...")
                loader.save_processed_data(documents)
                print(f"  Saved {len(documents)} documents")
        else:
            print("Downloading MedQuAD dataset...")
            loader.download_medquad()
            
            print("Parsing MedQuAD files...")
            documents = loader.parse_medquad_files()
            
            print("Saving documents...")
            loader.save_processed_data(documents)
            print(f"  Saved {len(documents)} documents")
        
        print(f"✓ Data preparation complete: {len(documents)} Q&A pairs\n")
        
    except Exception as e:
        logger.error(f"Data preparation failed: {e}")
        return False
    
    # ========================================================================
    # PHASE 2: CHUNKING
    # ========================================================================
    
    print("✂️  PHASE 2: DOCUMENT CHUNKING")
    print("-" * 80)
    
    try:
        chunker = DocumentChunker(chunk_size=512, overlap=50)
        
        chunks_path = PROJECT_ROOT / "data" / "processed" / "chunks.json"
        
        if chunks_path.exists() and chunks_path.stat().st_size > 0:
            print("✓ Loading existing chunks...")
            try:
                chunks = chunker.load_chunks(str(chunks_path))
                if chunks and len(chunks) > 0:
                    print(f"  Loaded {len(chunks)} chunks")
                else:
                    print("  Chunks file empty, regenerating...")
                    raise ValueError("Empty chunks list")
            except (json.JSONDecodeError, ValueError) as je:
                print(f"  Chunks file corrupted ({str(je)[:50]}), regenerating...")
                print("Creating chunks...")
                chunks = chunker.chunk_documents(documents)
                
                print("Saving chunks...")
                chunker.save_chunks(chunks, str(chunks_path))
                print(f"  Saved {len(chunks)} chunks")
        else:
            print("Creating chunks...")
            chunks = chunker.chunk_documents(documents)
            
            print("Saving chunks...")
            chunker.save_chunks(chunks, str(chunks_path))
            print(f"  Saved {len(chunks)} chunks")
        
        print(f"✓ Chunking complete: {len(chunks)} chunks")
        print(f"  Avg chunks per Q&A: {len(chunks)/len(documents):.1f}\n")
        
    except Exception as e:
        logger.error(f"Chunking failed: {e}")
        return False
    
    # ========================================================================
    # PHASE 3: EMBEDDING GENERATION
    # ========================================================================
    
    print("🧠 PHASE 3: EMBEDDING GENERATION")
    print("-" * 80)
    
    try:
        embeddings_path = PROJECT_ROOT / "data" / "embeddings" / "embeddings.pkl"
        
        if embeddings_path.exists() and embeddings_path.stat().st_size > 1000:  # Should be > 1KB
            print("✓ Loading existing embeddings...")
            try:
                import pickle
                with open(embeddings_path, 'rb') as f:
                    embeddings = pickle.load(f)
                
                if embeddings and len(embeddings) > 0:
                    print(f"  Loaded {len(embeddings)} embeddings")
                else:
                    print("  Embeddings file empty, regenerating...")
                    raise ValueError("Empty embeddings dict")
            except (pickle.UnpicklingError, EOFError, ValueError) as pe:
                print(f"  Embeddings file corrupted ({str(pe)[:50]}), regenerating...")
                print("Initializing embedder (HuggingFace - free, no API key needed)...")
                embedder = HuggingFaceEmbedder(model_name="sentence-transformers/all-MiniLM-L6-v2")
                
                print("Creating embedding pipeline...")
                embedding_pipeline = EmbeddingPipeline(embedder, cache_dir=str(PROJECT_ROOT / "data" / "embeddings"))
                
                print("Generating embeddings (this may take 5-10 minutes)...")
                embeddings = embedding_pipeline.embed_chunks(chunks)
                
                print("Saving embeddings...")
                embedding_pipeline.save_embeddings(embeddings, output_file="embeddings.pkl")
                print(f"  Saved {len(embeddings)} embeddings")
        else:
            print("Initializing embedder (HuggingFace - free, no API key needed)...")
            embedder = HuggingFaceEmbedder(model_name="sentence-transformers/all-MiniLM-L6-v2")
            
            print("Creating embedding pipeline...")
            embedding_pipeline = EmbeddingPipeline(embedder, cache_dir=str(PROJECT_ROOT / "data" / "embeddings"))
            
            print("Generating embeddings (this may take 5-10 minutes)...")
            embeddings = embedding_pipeline.embed_chunks(chunks)
            
            print("Saving embeddings...")
            embedding_pipeline.save_embeddings(embeddings, output_file="embeddings.pkl")
            print(f"  Saved {len(embeddings)} embeddings")
        
        print(f"✓ Embedding complete: {len(embeddings)} embeddings")
        embedding_dim = next(iter(embeddings.values())).shape[0]
        print(f"  Embedding dimension: {embedding_dim}")
        print(f"  Storage size: ~{len(embeddings) * embedding_dim * 4 / (1024*1024):.1f} MB\n")
        
    except Exception as e:
        logger.error(f"Embedding generation failed: {e}")
        return False
    
    # ========================================================================
    # PHASE 4: VECTOR INDEX CREATION
    # ========================================================================
    
    print("🔍 PHASE 4: VECTOR INDEX CREATION")
    print("-" * 80)
    
    try:
        print("Building FAISS index...")
        retriever = FAISSRetriever(embeddings, chunks, index_type="flat")
        
        index_path = PROJECT_ROOT / "data" / "embeddings" / "faiss_index.pkl"
        print("Saving FAISS index...")
        retriever.save_index(str(index_path))
        
        print(f"✓ Vector index created: {len(retriever.chunk_ids)} chunks indexed\n")
        
    except Exception as e:
        logger.error(f"Index creation failed: {e}")
        return False
    
    # ========================================================================
    # PHASE 5: SYSTEM TEST
    # ========================================================================
    
    print("⚡ PHASE 5: SYSTEM TEST")
    print("-" * 80)
    
    try:
        print("Initializing RAG pipeline...")
        
        # Initialize embedder for query encoding
        query_embedder = HuggingFaceEmbedder(model_name="sentence-transformers/all-MiniLM-L6-v2")
        
        # Initialize generator (will use OpenAI if API key is set)
        try:
            generator = LLMGenerator(provider="openai", model="gpt-3.5-turbo")
            print("  Using OpenAI for generation")
        except Exception as e:
            print(f"  OpenAI not available ({str(e)[:50]}...)")
            print("  Install OpenAI API key to enable text generation")
            generator = None
        
        # Create pipeline
        pipeline = RAGPipeline(
            retriever=retriever,
            embedder=query_embedder,
            generator=generator
        )
        
        # Test retrieval
        test_query = "What are the symptoms of diabetes?"
        print(f"\nTest Query: '{test_query}'")
        print("-" * 80)
        
        retrieved_docs = pipeline.retrieve_documents(test_query, top_k=3)
        print(f"✓ Retrieved {len(retrieved_docs)} documents:")
        
        for i, doc in enumerate(retrieved_docs, 1):
            print(f"\n  [{i}] Source: {doc.source}")
            print(f"      Question: {doc.question}")
            print(f"      Score: {doc.score:.3f}")
            print(f"      Preview: {doc.text[:150]}...")
        
        print("\n✓ System test complete!\n")
        
    except Exception as e:
        logger.error(f"System test failed: {e}")
        return False
    
    # ========================================================================
    # SUMMARY
    # ========================================================================
    
    print("="*80)
    print("✅ PIPELINE EXECUTION COMPLETE!")
    print("="*80)
    print(f"\nPipeline Statistics:")
    print(f"  • Documents: {len(documents)}")
    print(f"  • Chunks: {len(chunks)}")
    print(f"  • Embeddings: {len(embeddings)}")
    print(f"  • Index Type: FAISS (flat)")
    print(f"\nNext Steps:")
    print(f"  1. Start Streamlit UI: streamlit run ui/streamlit_app.py")
    print(f"  2. Or use Python API directly")
    print(f"  3. Run evaluation: python evaluation/evaluator.py")
    print("\n" + "="*80 + "\n")
    
    return True


if __name__ == "__main__":
    success = run_pipeline()
    sys.exit(0 if success else 1)

