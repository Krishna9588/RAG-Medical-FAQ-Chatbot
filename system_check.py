"""
System Health Check - Verify all components are ready
Run this before starting the pipeline
"""

import sys
from pathlib import Path
import importlib

PROJECT_ROOT = Path(__file__).resolve().parent

def check_python_version():
    """Check Python version"""
    print("\n📌 Python Version Check")
    print("-" * 60)
    version = sys.version
    major, minor = sys.version_info[:2]
    
    if major == 3 and minor >= 8:
        print(f"✓ Python {major}.{minor}: {version.split(' ')[0]}")
        return True
    else:
        print(f"✗ Python {major}.{minor} - Need Python 3.8+")
        return False


def check_dependencies():
    """Check all required packages are installed"""
    print("\n📦 Dependency Check")
    print("-" * 60)
    
    dependencies = [
        ('numpy', 'NumPy - Numerical computing'),
        ('pandas', 'Pandas - Data manipulation'),
        ('faiss', 'FAISS - Vector search'),
        ('streamlit', 'Streamlit - Web UI'),
        ('openai', 'OpenAI - LLM API'),
        ('sentence_transformers', 'Sentence Transformers - Embeddings'),
        ('transformers', 'HuggingFace Transformers'),
        ('torch', 'PyTorch - Deep learning'),
        ('langchain', 'LangChain - LLM framework'),
        ('dotenv', 'Python-dotenv - Environment'),
        ('yaml', 'PyYAML - Config'),
        ('tqdm', 'tqdm - Progress bars'),
        ('nltk', 'NLTK - NLP'),
    ]
    
    installed = 0
    missing = 0
    
    for module_name, description in dependencies:
        try:
            module = importlib.import_module(module_name)
            version = getattr(module, '__version__', 'unknown')
            print(f"✓ {module_name:25} {description}")
            installed += 1
        except ImportError:
            print(f"✗ {module_name:25} MISSING - {description}")
            missing += 1
    
    print(f"\nResult: {installed} installed, {missing} missing")
    return missing == 0


def check_environment():
    """Check environment variables"""
    print("\n🔑 Environment Configuration")
    print("-" * 60)
    
    import os
    from dotenv import load_dotenv
    
    # Try loading .env
    env_file = PROJECT_ROOT / ".env"
    if env_file.exists():
        load_dotenv(env_file)
        print(f"✓ .env file found and loaded")
    else:
        print(f"⚠ .env file not found (optional)")
    
    # Check API keys
    openai_key = os.getenv('OPENAI_API_KEY')
    if openai_key:
        masked = openai_key[:20] + "..." if len(openai_key) > 20 else "..."
        print(f"✓ OPENAI_API_KEY set ({masked})")
    else:
        print(f"⚠ OPENAI_API_KEY not set (optional - HuggingFace works without it)")
    
    anthropic_key = os.getenv('ANTHROPIC_API_KEY')
    if anthropic_key:
        print(f"✓ ANTHROPIC_API_KEY set")
    else:
        print(f"⚠ ANTHROPIC_API_KEY not set (optional)")


def check_directories():
    """Check required directories exist"""
    print("\n📁 Directory Structure")
    print("-" * 60)
    
    required_dirs = [
        'src',
        'data',
        'data/raw',
        'data/processed',
        'data/embeddings',
        'config',
        'ui',
        'evaluation',
        'tests',
    ]
    
    all_exist = True
    for dir_name in required_dirs:
        dir_path = PROJECT_ROOT / dir_name
        if dir_path.exists():
            print(f"✓ {dir_name}/")
        else:
            print(f"✗ {dir_name}/ - MISSING")
            all_exist = False
    
    return all_exist


def check_files():
    """Check critical files exist"""
    print("\n📄 Critical Files")
    print("-" * 60)
    
    critical_files = [
        'src/data_loader.py',
        'src/chunker.py',
        'src/embedder.py',
        'src/retriever.py',
        'src/rag_pipeline.py',
        'ui/streamlit_app.py',
        'run_complete_pipeline.py',
        'test_chatbot.py',
        'config/config.yaml',
        'requirements.txt',
        'README.md',
    ]
    
    all_exist = True
    for file_name in critical_files:
        file_path = PROJECT_ROOT / file_name
        if file_path.exists():
            print(f"✓ {file_name}")
        else:
            print(f"✗ {file_name} - MISSING")
            all_exist = False
    
    return all_exist


def check_data_artifacts():
    """Check if data artifacts (embeddings, chunks) exist"""
    print("\n💾 Data Artifacts (Optional - needed for running)")
    print("-" * 60)
    
    artifacts = [
        ('data/processed/documents.json', 'Parsed documents'),
        ('data/processed/chunks.json', 'Document chunks'),
        ('data/embeddings/embeddings.pkl', 'Embeddings'),
        ('data/embeddings/faiss_index.pkl', 'FAISS index'),
    ]
    
    ready = 0
    missing = 0
    
    for file_path, description in artifacts:
        full_path = PROJECT_ROOT / file_path
        if full_path.exists():
            size_mb = full_path.stat().st_size / (1024*1024)
            print(f"✓ {file_path:40} ({size_mb:.1f} MB) - {description}")
            ready += 1
        else:
            print(f"⚠ {file_path:40} MISSING - {description}")
            missing += 1
    
    print(f"\nData Status: {ready} ready, {missing} missing")
    print("(Missing files will be generated by: python run_complete_pipeline.py)")


def check_imports():
    """Verify critical module imports work"""
    print("\n🔗 Module Import Test")
    print("-" * 60)
    
    try:
        print("Attempting to import source modules...")
        
        sys.path.insert(0, str(PROJECT_ROOT / "src"))
        
        # Test imports
        from embedder import HuggingFaceEmbedder, OpenAIEmbedder, EmbeddingPipeline
        print("✓ embedder module")
        
        from retriever import FAISSRetriever, RetrievalResult
        print("✓ retriever module")
        
        from rag_pipeline import RAGPipeline, LLMGenerator
        print("✓ rag_pipeline module")
        
        from chunker import DocumentChunker
        print("✓ chunker module")
        
        from data_loader import MedQuADLoader
        print("✓ data_loader module")
        
        print("\n✓ All modules import successfully!")
        return True
    
    except Exception as e:
        print(f"\n✗ Import failed: {str(e)}")
        return False


def main():
    """Run all checks"""
    print("\n" + "="*60)
    print("🏥 MEDICAL FAQ RAG SYSTEM - HEALTH CHECK")
    print("="*60)
    
    results = {}
    
    # Run checks
    results['python'] = check_python_version()
    results['dependencies'] = check_dependencies()
    check_environment()
    results['directories'] = check_directories()
    results['files'] = check_files()
    check_data_artifacts()
    results['imports'] = check_imports()
    
    # Summary
    print("\n" + "="*60)
    print("📊 SUMMARY")
    print("="*60)
    
    checks = [
        ('Python Version', results['python']),
        ('Dependencies', results['dependencies']),
        ('Project Structure', results['directories'] and results['files']),
        ('Module Imports', results['imports']),
    ]
    
    passed = sum(1 for _, result in checks if result)
    total = len(checks)
    
    for check_name, passed_check in checks:
        status = "✓" if passed_check else "✗"
        print(f"{status} {check_name}")
    
    print(f"\nPassed: {passed}/{total}")
    
    # Recommendations
    print("\n" + "="*60)
    print("🚀 NEXT STEPS")
    print("="*60)
    
    if all(results.values()):
        print("\n✓ All systems ready!")
        print("\n1. Run the complete pipeline:")
        print("   python run_complete_pipeline.py")
        print("\n2. Start the Streamlit UI:")
        print("   streamlit run ui/streamlit_app.py")
    else:
        print("\n⚠ Some issues found. Steps to fix:")
        
        if not results['python']:
            print("  1. Upgrade Python to 3.8 or later")
        
        if not results['dependencies']:
            print("  2. Install missing dependencies: pip install -r requirements.txt")
        
        if not results['directories'] or not results['files']:
            print("  3. Verify project structure matches documentation")
        
        if not results['imports']:
            print("  4. Check error messages above and fix import issues")
    
    print("\n" + "="*60 + "\n")
    
    return all(results.values())


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)

