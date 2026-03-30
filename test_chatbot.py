"""
Test Chatbot - Simple Command-Line Testing
Test the RAG pipeline without Streamlit
"""

import sys
import json
import pickle
from pathlib import Path
from dotenv import load_dotenv

# Setup paths
PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

# Load environment variables
load_dotenv(PROJECT_ROOT / ".env")

# Import pipeline components
from src.rag_pipeline import RAGPipeline, LLMGenerator
from src.retriever import FAISSRetriever
from src.embedder import HuggingFaceEmbedder, OpenAIEmbedder

import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def load_pipeline():
    """Load RAG pipeline from saved artifacts"""
    
    # Load embeddings
    embeddings_path = PROJECT_ROOT / "data" / "embeddings" / "embeddings.pkl"
    if not embeddings_path.exists():
        print("❌ Error: Embeddings not found!")
        print("   Please run: python run_complete_pipeline.py")
        return None
    
    with open(embeddings_path, 'rb') as f:
        embeddings = pickle.load(f)
    print(f"✓ Loaded {len(embeddings)} embeddings")
    
    # Load chunks
    chunks_path = PROJECT_ROOT / "data" / "processed" / "chunks.json"
    if not chunks_path.exists():
        print("❌ Error: Chunks not found!")
        print("   Please run: python run_complete_pipeline.py")
        return None
    
    with open(chunks_path, 'r') as f:
        chunks = json.load(f)
    print(f"✓ Loaded {len(chunks)} chunks")
    
    # Initialize embedder
    print("✓ Initializing embedder...")
    embedder = HuggingFaceEmbedder(model_name="sentence-transformers/all-MiniLM-L6-v2")
    
    # Initialize retriever
    print("✓ Initializing retriever...")
    retriever = FAISSRetriever(embeddings, chunks, index_type="flat")
    
    # Initialize generator
    print("✓ Initializing generator...")
    try:
        generator = LLMGenerator(provider="openai", model="gpt-3.5-turbo")
        print("  (Using OpenAI)")
    except Exception as e:
        print(f"  ⚠️  OpenAI not configured: {str(e)[:50]}")
        print("   For text generation, set OPENAI_API_KEY in .env file")
        generator = None
    
    # Create pipeline
    pipeline = RAGPipeline(
        retriever=retriever,
        embedder=embedder,
        generator=generator
    )
    
    return pipeline


def test_chatbot():
    """Interactive chatbot testing"""
    
    print("\n" + "="*80)
    print("🏥 MEDICAL FAQ RAG CHATBOT - TEST MODE")
    print("="*80 + "\n")
    
    # Load pipeline
    print("Loading RAG pipeline...")
    pipeline = load_pipeline()
    
    if pipeline is None:
        return False
    
    print("\n" + "="*80)
    print("Ready! Type your questions below. Type 'exit' to quit.")
    print("="*80 + "\n")
    
    # Test queries
    test_queries = [
        "What are the symptoms of diabetes?",
        "How is high blood pressure treated?",
        "What causes heart disease?",
        "How can I prevent cancer?",
        "What is COVID-19?"
    ]
    
    # Interactive loop
    query_count = 0
    
    while True:
        print(f"\n{'='*80}")
        print(f"Query #{query_count + 1}")
        print(f"{'='*80}\n")
        
        # Get input
        user_input = input("Enter a medical question (or 'exit', 'example'): ").strip()
        
        if user_input.lower() == 'exit':
            print("\nGoodbye! 👋")
            break
        
        if user_input.lower() == 'example':
            import random
            user_input = random.choice(test_queries)
            print(f"Using example query: '{user_input}'")
        
        if not user_input:
            print("Please enter a question.")
            continue
        
        print("\n" + "-"*80)
        print("🔍 RETRIEVING DOCUMENTS...")
        print("-"*80)
        
        try:
            # Retrieve documents
            retrieved_docs = pipeline.retrieve_documents(user_input, top_k=3)
            
            print(f"\nFound {len(retrieved_docs)} relevant documents:\n")
            
            for i, doc in enumerate(retrieved_docs, 1):
                print(f"[{i}] Source: {doc.source} | Score: {doc.score:.3f}")
                print(f"    Question: {doc.question}")
                print(f"    Content: {doc.text[:200]}...")
                print()
            
            # Generate answer
            if pipeline.generator:
                print("-"*80)
                print("✍️  GENERATING ANSWER...")
                print("-"*80 + "\n")
                
                context = pipeline.format_context(retrieved_docs)
                user_prompt = pipeline.user_prompt_template.format(
                    context=context,
                    question=user_input
                )
                
                answer = pipeline.generator.generate(
                    system_prompt=pipeline.system_prompt,
                    user_message=user_prompt,
                    temperature=0.3,
                    max_tokens=500
                )
                
                print("📋 ANSWER:\n")
                print(answer)
                print("\n" + "-"*80)
                print("⚠️  MEDICAL DISCLAIMER:")
                print("This information is for educational purposes only.")
                print("Always consult with a healthcare professional for medical advice.")
                print("-"*80)
            else:
                print("\n⚠️  Generator not configured. Install OpenAI API key to generate answers.")
                print("You can still see the retrieved documents above.")
            
            query_count += 1
        
        except Exception as e:
            print(f"\n❌ Error: {str(e)}")
            logger.exception("Query processing failed")


if __name__ == "__main__":
    success = test_chatbot()
    sys.exit(0 if success is False else 0)

