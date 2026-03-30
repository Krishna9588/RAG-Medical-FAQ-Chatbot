# 🏥 Medical FAQ RAG System

A complete **Naive RAG (Retrieval-Augmented Generation)** implementation for medical Q&A, built with Python, LangChain, FAISS, and Streamlit.

## 📋 Overview

This project implements a simple but effective RAG pipeline that:
1. **Retrieves** relevant medical documents using semantic search (FAISS)
2. **Augments** the context with retrieved documents
3. **Generates** answers using an LLM (OpenAI or Claude)

Perfect for learning RAG fundamentals and building medical chatbots.

## ✨ Features

- ✅ **Semantic Search**: FAISS-based vector similarity for fast retrieval
- ✅ **Multiple Embedders**: OpenAI, HuggingFace (open-source)
- ✅ **Multiple LLMs**: OpenAI ChatGPT, Anthropic Claude
- ✅ **Streamlit UI**: Beautiful web interface for easy interaction
- ✅ **CLI Testing**: Simple command-line chatbot for testing
- ✅ **Evaluation Metrics**: BLEU, ROUGE, Embedding Similarity
- ✅ **Medical Data**: 47K+ Q&A pairs from MedQuAD dataset
- ✅ **Production Ready**: Comprehensive logging, error handling

## 🚀 Quick Start (5 minutes)

### Prerequisites
- Python 3.8+
- pip
- 4GB RAM recommended
- OpenAI API key (optional - HuggingFace embeddings work for free)

### Installation

```bash
# Clone/download the project
cd naive-rag-medical-faq

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Setup environment
cp .env.example .env
# Edit .env and add your OPENAI_API_KEY if you want LLM generation
```

### Run Complete Pipeline

```bash
# This runs all steps: data prep, chunking, embedding, indexing
python run_complete_pipeline.py
```

Expected output will show progress through all phases.

### Start Streamlit UI

```bash
streamlit run ui/streamlit_app.py
```

Then open: http://localhost:8501

### Or Use CLI Test Mode

```bash
python test_chatbot.py
```

## 📁 Project Structure

```
naive-rag-medical-faq/
├── src/                          # Core source code
│   ├── data_loader.py           # Download & parse MedQuAD
│   ├── chunker.py               # Document chunking
│   ├── embedder.py              # Embedding models
│   ├── retriever.py             # FAISS vector search
│   └── rag_pipeline.py          # Main RAG orchestration
├── ui/
│   └── streamlit_app.py         # Web UI
├── data/
│   ├── raw/                     # Raw MedQuAD dataset
│   ├── processed/               # Parsed documents & chunks
│   └── embeddings/              # Embedding vectors & FAISS index
├── evaluation/
│   ├── evaluator.py             # Evaluation metrics
│   └── test_queries.json        # Test questions
├── config/
│   ├── config.yaml              # Pipeline configuration
│   └── prompts.py               # LLM prompts
├── run_complete_pipeline.py     # Full pipeline orchestration
├── test_chatbot.py              # CLI testing
└── requirements.txt             # Python dependencies
```

## 🔧 Configuration

Edit `config/config.yaml` to customize behavior.

## 🎯 How It Works

### Pipeline Flow
```
User Query → Embedding → Retrieval (FAISS) → Context → LLM → Answer
```

1. **Embedding**: Convert user query to vector
2. **Retrieval**: Find most similar documents using FAISS
3. **Augmentation**: Format documents as context
4. **Generation**: Pass to LLM with system prompt
5. **Response**: Return answer with sources and confidence

## 🔑 API Keys (Optional)

### For OpenAI Embeddings & GPT
```bash
echo "OPENAI_API_KEY=sk-..." >> .env
```

### For Anthropic Claude
```bash
echo "ANTHROPIC_API_KEY=sk-ant-..." >> .env
```

**Note**: HuggingFace embeddings work WITHOUT any API key!

## 📈 Performance

| Component | Time | Size |
|-----------|------|------|
| Data Download | 5-10 min | 500MB |
| Chunking | 1-2 min | - |
| Embedding | 10-15 min | 200MB |
| Indexing | < 1 min | 100MB |
| Query Latency | < 1 sec | - |

## 📚 Data Source

- **MedQuAD**: 47,457 medical Q&A pairs
- **Sources**: NIH, Mayo Clinic, CDC, and others
- **Coverage**: Diseases, treatments, prevention

## 🧪 Testing

```bash
# Verify installation
python -c "import faiss, streamlit; print('✓ Ready')"

# Run interactive testing
python test_chatbot.py

# Run evaluation
python evaluation/evaluator.py
```

## ⚠️ Medical Disclaimer

**This system is for informational purposes only.**

- NOT a substitute for professional medical advice
- Always consult qualified healthcare providers
- Not intended for emergency situations
- Information may be outdated

## 🚀 Next Steps

1. **Setup**: `python run_complete_pipeline.py`
2. **Test**: `python test_chatbot.py` or `streamlit run ui/streamlit_app.py`
3. **Customize**: Edit `config/config.yaml`
4. **Evaluate**: `python evaluation/evaluator.py`
5. **Deploy**: See deployment guides in `files/`

## 📖 Documentation

For detailed learning and setup:
- `files/00_START_HERE.md` - Quick orientation
- `files/RAG_Learning_Roadmap.md` - Full learning path
- `files/PROJECT_1_EXECUTION_GUIDE.md` - Step-by-step guide
- `files/PROJECT_1_SETUP.md` - Architecture details

## 🛠️ Quick Reference

```bash
# Full pipeline execution
python run_complete_pipeline.py

# Start web UI
streamlit run ui/streamlit_app.py

# Interactive CLI chatbot
python test_chatbot.py

# Run tests
pytest tests/ -v

# System evaluation
python evaluation/evaluator.py
```

---

**Built with ❤️ for learning RAG fundamentals**

March 2026
