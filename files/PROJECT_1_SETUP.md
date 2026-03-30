# Project 1: Naive RAG - Medical FAQ Chatbot
## Complete Setup & Implementation Guide

### Project Structure
```
naive-rag-medical-faq/
├── data/
│   ├── raw/                    # Raw downloaded files
│   │   ├── medquad/           # MedQuAD dataset
│   │   └── faq.csv            # Raw FAQ data
│   ├── processed/             # Cleaned data
│   │   ├── documents.json     # Parsed documents
│   │   └── chunks.json        # Split chunks
│   └── embeddings/            # Cached embeddings
│       └── embeddings.pkl     # Serialized embeddings
├── src/
│   ├── __init__.py
│   ├── data_loader.py         # Load and parse documents
│   ├── chunker.py             # Split documents into chunks
│   ├── embedder.py            # Generate embeddings
│   ├── retriever.py           # Vector search
│   ├── generator.py           # LLM response generation
│   └── rag_pipeline.py        # Orchestrate entire pipeline
├── config/
│   ├── config.yaml            # Configuration file
│   └── prompts.py             # System prompts
├── evaluation/
│   ├── test_queries.json      # Test dataset (50 queries)
│   ├── evaluator.py           # Evaluation metrics
│   └── results.json           # Evaluation results
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_embedding_analysis.ipynb
│   └── 03_retrieval_testing.ipynb
├── ui/
│   └── streamlit_app.py       # Streamlit frontend
├── tests/
│   ├── test_embedder.py
│   ├── test_retriever.py
│   └── test_pipeline.py
├── requirements.txt
├── README.md
├── Dockerfile
└── docker-compose.yml
```

---

## Phase 1: Setup & Data Preparation (Week 1)

### Step 1: Environment Setup

```bash
# Create project directory
mkdir naive-rag-medical-faq
cd naive-rag-medical-faq

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Create directory structure
mkdir -p data/{raw,processed,embeddings}
mkdir -p src config evaluation notebooks ui tests
```

### Step 2: Install Dependencies

**requirements.txt:**
```
# Core dependencies
python-dotenv==1.0.0
pyyaml==6.0

# Data processing
pandas==2.0.0
numpy==1.24.0
scikit-learn==1.3.0

# Embeddings & Vector DB
openai==1.3.0
faiss-cpu==1.7.4
# If you have GPU: faiss-gpu==1.7.4

# LLM & RAG
langchain==0.0.350
llama-index==0.9.0

# Open source LLM (optional)
huggingface-hub==0.17.0
transformers==4.30.0
torch==2.0.0  # or torch-cpu

# UI
streamlit==1.28.0
streamlit-chat==0.1.1

# Testing & Evaluation
pytest==7.4.0
rouge-score==0.1.2
nltk==3.8.1

# Utilities
requests==2.31.0
tqdm==4.66.0
```

```bash
pip install -r requirements.txt

# Download NLTK data (for tokenization)
python -c "import nltk; nltk.download('punkt'); nltk.download('averaged_perceptron_tagger')"
```

### Step 3: Download Medical Dataset (MedQuAD)

**data_loader.py:**
```python
import os
import json
import pandas as pd
from pathlib import Path
from tqdm import tqdm
import requests
import zipfile

class MedQuADLoader:
    """Load and process MedQuAD dataset"""
    
    def __init__(self, data_dir="data"):
        self.data_dir = Path(data_dir)
        self.raw_dir = self.data_dir / "raw"
        self.processed_dir = self.data_dir / "processed"
        self.raw_dir.mkdir(parents=True, exist_ok=True)
        self.processed_dir.mkdir(parents=True, exist_ok=True)
    
    def download_medquad(self):
        """Download MedQuAD dataset from GitHub"""
        print("Downloading MedQuAD dataset...")
        
        # MedQuAD is available on GitHub
        url = "https://github.com/abachaa/MedQuAD/archive/master.zip"
        zip_path = self.raw_dir / "medquad.zip"
        
        response = requests.get(url, stream=True)
        total_size = int(response.headers.get('content-length', 0))
        
        with open(zip_path, 'wb') as f:
            with tqdm(total=total_size, unit='B', unit_scale=True) as pbar:
                for chunk in response.iter_content(chunk_size=8192):
                    f.write(chunk)
                    pbar.update(len(chunk))
        
        # Extract
        print("Extracting dataset...")
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall(self.raw_dir)
        
        print(f"✓ Dataset downloaded to {self.raw_dir}")
    
    def parse_medquad_files(self):
        """Parse MedQuAD XML/JSON files into structured format"""
        documents = []
        
        # MedQuAD structure: MedQuAD-master/1_open_sources/...
        medquad_path = self.raw_dir / "MedQuAD-master" / "1_open_sources"
        
        if not medquad_path.exists():
            raise FileNotFoundError(f"MedQuAD data not found at {medquad_path}")
        
        print(f"Parsing files from {medquad_path}...")
        
        # Walk through all source directories
        for source_dir in tqdm(medquad_path.iterdir()):
            if not source_dir.is_dir():
                continue
            
            for file_path in source_dir.glob("*.txt"):
                try:
                    with open(file_path, 'r', encoding='utf-8') as f:
                        content = f.read()
                    
                    # Parse Q&A pairs (format: Question\nAnswer\n\n)
                    parts = content.split('\n\n')
                    
                    question = None
                    answers = []
                    
                    for i, part in enumerate(parts):
                        if part.startswith('Q:'):
                            if question and answers:
                                documents.append({
                                    'source': source_dir.name,
                                    'file': file_path.stem,
                                    'question': question.replace('Q:', '').strip(),
                                    'answer': ' '.join(answers),
                                    'url': ''
                                })
                            question = part
                            answers = []
                        elif part.startswith('A:') and question:
                            answers.append(part.replace('A:', '').strip())
                    
                    # Add last Q&A
                    if question and answers:
                        documents.append({
                            'source': source_dir.name,
                            'file': file_path.stem,
                            'question': question.replace('Q:', '').strip(),
                            'answer': ' '.join(answers),
                            'url': ''
                        })
                
                except Exception as e:
                    print(f"Error processing {file_path}: {e}")
        
        print(f"✓ Parsed {len(documents)} Q&A pairs")
        return documents
    
    def save_processed_data(self, documents):
        """Save processed documents"""
        output_path = self.processed_dir / "documents.json"
        
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(documents, f, indent=2, ensure_ascii=False)
        
        print(f"✓ Saved {len(documents)} documents to {output_path}")
    
    def load_processed_data(self):
        """Load processed documents"""
        output_path = self.processed_dir / "documents.json"
        
        if not output_path.exists():
            raise FileNotFoundError(f"Processed data not found at {output_path}")
        
        with open(output_path, 'r', encoding='utf-8') as f:
            documents = json.load(f)
        
        return documents


# Usage
if __name__ == "__main__":
    loader = MedQuADLoader()
    
    # Step 1: Download
    loader.download_medquad()
    
    # Step 2: Parse
    documents = loader.parse_medquad_files()
    
    # Step 3: Save
    loader.save_processed_data(documents)
    
    print("\n✓ Data preparation complete!")
    print(f"Total documents: {len(documents)}")
    print(f"\nSample Q&A:")
    print(f"Q: {documents[0]['question'][:100]}...")
    print(f"A: {documents[0]['answer'][:100]}...")
```

### Step 4: Document Chunking

**chunker.py:**
```python
import json
from pathlib import Path
from typing import List, Dict
import tiktoken
from tqdm import tqdm

class DocumentChunker:
    """Split documents into chunks for embedding"""
    
    def __init__(self, chunk_size=512, overlap=50):
        """
        Args:
            chunk_size: Number of tokens per chunk
            overlap: Number of overlapping tokens between chunks
        """
        self.chunk_size = chunk_size
        self.overlap = overlap
        self.tokenizer = tiktoken.get_encoding("cl100k_base")  # GPT-3.5 tokenizer
    
    def count_tokens(self, text: str) -> int:
        """Count tokens in text"""
        return len(self.tokenizer.encode(text))
    
    def chunk_document(self, document: Dict) -> List[Dict]:
        """
        Split a document into chunks
        Returns list of chunks with metadata
        """
        text = document['answer']  # Focus on answer for medical QA
        question = document['question']
        
        # Tokenize
        tokens = self.tokenizer.encode(text)
        
        chunks = []
        start_idx = 0
        
        while start_idx < len(tokens):
            # Get chunk
            end_idx = min(start_idx + self.chunk_size, len(tokens))
            chunk_tokens = tokens[start_idx:end_idx]
            chunk_text = self.tokenizer.decode(chunk_tokens)
            
            # Create chunk object
            chunk = {
                'chunk_id': f"{document['file']}_{len(chunks)}",
                'question': question,
                'text': chunk_text,
                'source': document['source'],
                'file': document['file'],
                'start_token': start_idx,
                'end_token': end_idx,
                'token_count': len(chunk_tokens)
            }
            chunks.append(chunk)
            
            # Move to next chunk (with overlap)
            start_idx = end_idx - self.overlap
        
        return chunks
    
    def chunk_documents(self, documents: List[Dict]) -> List[Dict]:
        """Chunk all documents"""
        all_chunks = []
        
        print(f"Chunking {len(documents)} documents...")
        for doc in tqdm(documents):
            chunks = self.chunk_document(doc)
            all_chunks.extend(chunks)
        
        print(f"✓ Created {len(all_chunks)} chunks")
        return all_chunks
    
    def save_chunks(self, chunks: List[Dict], output_path="data/processed/chunks.json"):
        """Save chunks to file"""
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(chunks, f, indent=2, ensure_ascii=False)
        
        print(f"✓ Saved {len(chunks)} chunks to {output_path}")
    
    def load_chunks(self, input_path="data/processed/chunks.json"):
        """Load chunks from file"""
        with open(input_path, 'r', encoding='utf-8') as f:
            chunks = json.load(f)
        
        return chunks


# Usage
if __name__ == "__main__":
    # Load documents
    with open("data/processed/documents.json", 'r') as f:
        documents = json.load(f)
    
    # Chunk documents
    chunker = DocumentChunker(chunk_size=512, overlap=50)
    chunks = chunker.chunk_documents(documents)
    
    # Save chunks
    chunker.save_chunks(chunks)
    
    print(f"\nChunking statistics:")
    print(f"  Total documents: {len(documents)}")
    print(f"  Total chunks: {len(chunks)}")
    print(f"  Average chunks per doc: {len(chunks) / len(documents):.2f}")
```

---

## Step 5: Configuration File

**config/config.yaml:**
```yaml
# Project Configuration

# Data
data:
  raw_dir: "data/raw"
  processed_dir: "data/processed"
  embeddings_dir: "data/embeddings"
  chunk_size: 512
  chunk_overlap: 50

# Embeddings
embeddings:
  model: "text-embedding-3-small"  # OpenAI or "all-MiniLM-L6-v2" for open-source
  dimension: 1536  # For text-embedding-3-small, else 384 for MiniLM
  batch_size: 32

# Vector Database
vector_db:
  type: "faiss"  # Options: faiss, pinecone, weaviate
  index_type: "flat"  # Options: flat, ivf, hnsw
  faiss_path: "data/embeddings/faiss_index.pkl"

# Retrieval
retrieval:
  top_k: 3  # Number of documents to retrieve
  similarity_threshold: 0.5
  rerank: false

# LLM
llm:
  provider: "openai"  # Options: openai, anthropic, huggingface
  model: "gpt-3.5-turbo"
  temperature: 0.3
  max_tokens: 500

# API Keys (load from .env)
api_keys:
  openai_api_key: ${OPENAI_API_KEY}
  anthropic_api_key: ${ANTHROPIC_API_KEY}

# Evaluation
evaluation:
  test_size: 50
  metrics:
    - bleu
    - rouge
    - embedding_similarity
```

**config/prompts.py:**
```python
SYSTEM_PROMPT = """You are a helpful medical information assistant. You provide accurate, evidence-based medical information to patients and healthcare professionals.

IMPORTANT GUIDELINES:
1. Always base your answer on the provided medical context
2. Be clear and avoid medical jargon when possible
3. If information is insufficient, say "I don't have enough information"
4. Always include a disclaimer that this is for informational purposes only
5. Never provide personal medical advice - recommend consulting healthcare professionals

When answering questions:
- Use the provided medical documents as your primary source
- Cite the relevant medical sources when available
- Be accurate and avoid speculation
- If there's conflicting information, mention it"""

USER_PROMPT_TEMPLATE = """Based on the following medical information, please answer the question:

MEDICAL CONTEXT:
{context}

QUESTION: {question}

Please provide a clear, informative answer based on the provided context."""

DISCLAIMER = "\n\n⚠️ DISCLAIMER: This information is for educational purposes only. Always consult with qualified healthcare professionals for personal medical advice."
```

---

## Next Steps for Phase 1

**Checklist:**
- [ ] Create project directory structure
- [ ] Install dependencies from requirements.txt
- [ ] Create and activate virtual environment
- [ ] Run data_loader.py to download MedQuAD dataset
- [ ] Verify data is saved to data/processed/documents.json
- [ ] Run chunker.py to create chunks
- [ ] Verify chunks are saved to data/processed/chunks.json
- [ ] Create config.yaml file
- [ ] Create test set (next section)

---

## Creating Test Dataset

**evaluation/test_queries.json:**
```json
[
  {
    "id": 1,
    "query": "What are the symptoms of diabetes?",
    "expected_sources": ["Diabetes"],
    "expected_answer_keywords": ["blood sugar", "glucose", "thirst", "frequent urination"]
  },
  {
    "id": 2,
    "query": "How is high blood pressure treated?",
    "expected_sources": ["Hypertension"],
    "expected_answer_keywords": ["medication", "lifestyle", "sodium", "exercise"]
  },
  {
    "id": 3,
    "query": "What causes heart disease?",
    "expected_sources": ["Cardiovascular"],
    "expected_answer_keywords": ["cholesterol", "smoking", "hypertension", "risk factors"]
  }
  // ... add 47 more test queries
]
```

---

## Success Criteria for Phase 1

✅ Data successfully downloaded and parsed (1000+ Q&A pairs)  
✅ Documents chunked with appropriate token counts  
✅ Configuration loaded and validated  
✅ Test dataset created and verified  
✅ All data saved to appropriate directories  

Once Phase 1 is complete, we'll move to:
- **Phase 2:** Embeddings and vector store setup
- **Phase 3:** Retrieval pipeline development
- **Phase 4:** LLM integration and testing
