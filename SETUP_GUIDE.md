# 🚀 Quick Setup Guide - Medical FAQ RAG System

## ⚡ TL;DR - Get Running in 5 Minutes

```bash
# 1. Clone and navigate
cd naive-rag-medical-faq

# 2. Create virtual environment
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Setup environment (optional - for LLM generation)
cp .env.example .env
# Edit .env and add OPENAI_API_KEY if desired

# 5. Run complete pipeline
python run_complete_pipeline.py

# 6. Start Streamlit UI
streamlit run ui/streamlit_app.py
```

**Done!** Open http://localhost:8501 in your browser.

---

## 📋 Step-by-Step Setup

### Step 1: Prerequisites Check

```bash
# Check Python version (need 3.8+)
python --version

# Check pip
pip --version
```

### Step 2: Environment Setup

```bash
# Create virtual environment
python -m venv venv

# Activate it
# Linux/Mac:
source venv/bin/activate

# Windows:
venv\Scripts\activate

# Verify activation (should show (venv) prefix)
```

### Step 3: Install Dependencies

```bash
# Install all required packages
pip install -r requirements.txt

# Verify key imports
python -c "
import faiss
import streamlit
import torch
print('✓ All core dependencies installed')
"
```

### Step 4: Configure Environment

```bash
# Copy template
cp .env.example .env

# Edit .env file with your settings
# Optional: Add OPENAI_API_KEY for LLM generation
# OPENAI_API_KEY=sk-your-key-here
```

### Step 5: Run Data Pipeline

```bash
# This orchestrates all data preparation
python run_complete_pipeline.py

# Wait for completion... (~20-30 minutes for full dataset)
# You'll see:
# ✓ Data preparation complete
# ✓ Chunking complete
# ✓ Embedding complete
# ✓ Vector index created
```

### Step 6: Launch Web UI

```bash
# Start Streamlit server
streamlit run ui/streamlit_app.py

# Opens automatically or visit:
# http://localhost:8501
```

### Step 7: Test via CLI (Alternative)

```bash
# Instead of Streamlit UI, use command line
python test_chatbot.py

# Interactive Q&A mode
# Type: "What are symptoms of diabetes?"
# Type: "exit" to quit
```

---

## ✅ Verification Checklist

- [ ] Python 3.8+ installed
- [ ] Virtual environment created and activated
- [ ] Dependencies installed (`pip install -r requirements.txt`)
- [ ] `.env` file configured (optional but recommended)
- [ ] Pipeline completed (`python run_complete_pipeline.py`)
- [ ] Data files exist:
  - [ ] `data/processed/documents.json` (>1MB)
  - [ ] `data/processed/chunks.json` (>5MB)
  - [ ] `data/embeddings/embeddings.pkl` (>100MB)
- [ ] Streamlit runs without errors (`streamlit run ui/streamlit_app.py`)

---

## 🐛 Common Issues & Solutions

### Issue: "No module named 'faiss'"
```bash
# Solution: Install FAISS
pip install faiss-cpu  # CPU version
# or
pip install faiss-gpu  # GPU version (requires CUDA)
```

### Issue: "OpenAI API key not found"
```bash
# Solution: Either:
# 1. Add to .env file:
echo "OPENAI_API_KEY=sk-..." >> .env

# 2. Or set environment variable:
export OPENAI_API_KEY=sk-...

# Note: System works fine with HuggingFace embeddings only
```

### Issue: "Embeddings not found" error
```bash
# Solution: Run the data pipeline
python run_complete_pipeline.py

# This generates all required embeddings and indices
```

### Issue: Out of Memory during embedding
```bash
# Solution 1: Use smaller batch size
# Edit config/config.yaml:
embeddings:
  batch_size: 8  # Reduce from 32

# Solution 2: Process fewer documents temporarily
# Edit src/data_loader.py to limit documents

# Solution 3: Run on machine with more RAM
```

### Issue: Streamlit runs but shows "Embeddings not found"
```bash
# Solution: Run pipeline first
python run_complete_pipeline.py

# Then start Streamlit
streamlit run ui/streamlit_app.py
```

### Issue: Slow embedding generation
```bash
# This is normal - HuggingFace embeddings for 10K+ documents takes time
# Expected: 10-15 minutes on CPU
# Tips:
# 1. Use GPU (FAISS GPU version)
# 2. Reduce chunk count temporarily for testing
# 3. Use OpenAI embeddings (faster but costs $)
```

---

## 🎯 Recommended First Steps

### 1. Verify Everything Works
```bash
# Run quick test (doesn't need full data)
python -c "
from src.embedder import HuggingFaceEmbedder
embedder = HuggingFaceEmbedder()
embedding = embedder.embed('What is diabetes?')
print(f'✓ Embedding works! Shape: {embedding.shape}')
"
```

### 2. Prepare Data (first time)
```bash
# Full pipeline - download, parse, chunk, embed, index
python run_complete_pipeline.py
```

### 3. Try Web UI
```bash
streamlit run ui/streamlit_app.py
# Ask: "What are symptoms of diabetes?"
```

### 4. Try CLI Testing
```bash
python test_chatbot.py
# Type questions interactively
```

### 5. Customize Configuration
```bash
# Edit config/config.yaml to change:
# - Chunk size
# - Retrieval parameters (top_k, score threshold)
# - LLM settings (temperature, max_tokens)
# - Embedding model
```

---

## 📊 Expected Output

### Data Pipeline Completion
```
================================================================================
✓ PIPELINE EXECUTION COMPLETE!
================================================================================

Pipeline Statistics:
  • Documents: 5000+
  • Chunks: 10000+
  • Embeddings: 10000+
  • Index Type: FAISS (flat)

Next Steps:
  1. Start Streamlit UI: streamlit run ui/streamlit_app.py
  2. Or use Python API directly
  3. Run evaluation: python evaluation/evaluator.py
```

### Streamlit UI Success
```
🏥 Medical FAQ Chatbot
Powered by Naive RAG - Medical Knowledge Base

💬 Ask a Medical Question
[Input box for question]
🔍 Search & Generate Answer [Button]

⚙️ Configuration sidebar with settings
```

---

## 🔑 Configuration Quick Reference

### Retrieval Settings
```yaml
retrieval:
  top_k: 3              # How many documents to retrieve
  similarity_threshold: 0.5  # Minimum relevance score
```

### Embedding Settings
```yaml
embeddings:
  model: "all-MiniLM-L6-v2"  # HuggingFace model
  batch_size: 32             # Items per batch
```

### LLM Settings
```yaml
llm:
  provider: "openai"         # openai or anthropic
  model: "gpt-3.5-turbo"     # Model name
  temperature: 0.3           # 0=deterministic, 1=creative
  max_tokens: 500            # Max response length
```

---

## 📞 Getting Help

### Check Documentation
- `files/00_START_HERE.md` - Quick orientation
- `files/RAG_Learning_Roadmap.md` - Concepts explained
- `files/PROJECT_1_EXECUTION_GUIDE.md` - Detailed steps
- `files/PROJECT_1_SETUP.md` - Architecture

### Verify Installation
```bash
# Check all imports work
python << 'EOF'
imports = [
    ('faiss', 'Vector search'),
    ('streamlit', 'Web UI'),
    ('openai', 'OpenAI API'),
    ('sentence_transformers', 'HuggingFace'),
    ('langchain', 'LLM framework')
]

for module, description in imports:
    try:
        __import__(module)
        print(f'✓ {module:20} ({description})')
    except ImportError:
        print(f'✗ {module:20} (MISSING - {description})')
EOF
```

### Enable Debug Logging
```python
import logging
logging.basicConfig(level=logging.DEBUG)
```

---

## 🎓 Learning Path

1. **Understand RAG**: Read `files/RAG_Learning_Roadmap.md`
2. **Understand Architecture**: Read `files/PROJECT_1_SETUP.md`
3. **Follow Guide**: Read `files/PROJECT_1_EXECUTION_GUIDE.md`
4. **Run System**: Execute `python run_complete_pipeline.py`
5. **Experiment**: Modify `config/config.yaml` and test
6. **Evaluate**: Run `python evaluation/evaluator.py`

---

## ⏱️ Expected Times

| Step | Time | Notes |
|------|------|-------|
| Environment setup | 5 min | Virtual env + pip install |
| Data download | 5-10 min | Depends on internet speed |
| Data parsing | 2-3 min | ~47K documents |
| Document chunking | 1-2 min | Creating overlapping chunks |
| Embedding generation | 10-15 min | CPU processing |
| Index creation | < 1 min | FAISS indexing |
| **Total (first run)** | **25-35 min** | Can be skipped on 2nd run |
| **Subsequent runs** | **< 1 min** | Data already prepared |

---

## 🚀 Running in Production

See: `files/PROJECT_1_EXECUTION_GUIDE.md` for deployment to:
- Streamlit Cloud
- Docker containers
- Cloud platforms (AWS, GCP, Azure)

---

**Everything ready?** Start with: `python run_complete_pipeline.py`

Then: `streamlit run ui/streamlit_app.py`

Happy RAG building! 🎉

