"""
Medical FAQ RAG Chatbot - Streamlit UI
Complete user interface for the Naive RAG system
"""

import streamlit as st
import sys
import os
from pathlib import Path
import json
import logging
from datetime import datetime

# Setup path
project_root = Path(__file__).parent.parent
src_path = project_root / "src"
if str(src_path) not in sys.path:
    sys.path.insert(0, str(src_path))
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

# Load environment variables
try:
    from dotenv import load_dotenv
    load_dotenv(project_root / ".env")
except:
    pass

# Import RAG components
from rag_pipeline import RAGPipeline, LLMGenerator
from retriever import FAISSRetriever
from embedder import HuggingFaceEmbedder, OpenAIEmbedder

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ============================================================================
# PAGE CONFIG
# ============================================================================

st.set_page_config(
    page_title="Medical FAQ RAG Chatbot",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ============================================================================
# CUSTOM STYLING
# ============================================================================

st.markdown("""
<style>
    .main-title {
        text-align: center;
        color: #1f77b4;
        padding: 20px 0;
    }
    .source-box {
        background-color: #f0f2f6;
        padding: 10px;
        border-radius: 5px;
        margin: 10px 0;
        border-left: 4px solid #1f77b4;
    }
    .answer-box {
        background-color: #e8f4f8;
        padding: 15px;
        border-radius: 5px;
        margin: 15px 0;
    }
    .disclaimer {
        background-color: #fff3cd;
        padding: 10px;
        border-radius: 5px;
        border-left: 4px solid #ff9800;
        margin: 10px 0;
    }
</style>
""", unsafe_allow_html=True)

# ============================================================================
# SESSION STATE MANAGEMENT
# ============================================================================

@st.cache_resource
def load_rag_pipeline():
    """Load and cache RAG pipeline"""
    try:
        # Load embeddings and chunks
        embeddings_path = project_root / "data" / "embeddings" / "embeddings.pkl"
        chunks_path = project_root / "data" / "processed" / "chunks.json"
        
        if not embeddings_path.exists():
            st.error("❌ Embeddings not found. Please run data preparation and embedding generation first.")
            st.stop()
        
        if not chunks_path.exists():
            st.error("❌ Chunks not found. Please run data preparation first.")
            st.stop()
        
        # Load embeddings
        import pickle
        with open(embeddings_path, 'rb') as f:
            embeddings = pickle.load(f)
        
        # Load chunks
        with open(chunks_path, 'r') as f:
            chunks = json.load(f)
        
        st.success(f"✓ Loaded {len(embeddings)} embeddings and {len(chunks)} chunks")
        
        # Initialize embedder
        embedder_choice = st.session_state.get('embedder_choice', 'huggingface')
        if embedder_choice == 'openai':
            try:
                embedder = OpenAIEmbedder(model_name="text-embedding-3-small")
            except ValueError:
                st.warning("OpenAI API key not found. Switching to HuggingFace...")
                embedder = HuggingFaceEmbedder(model_name="sentence-transformers/all-MiniLM-L6-v2")
        else:
            embedder = HuggingFaceEmbedder(model_name="sentence-transformers/all-MiniLM-L6-v2")
        
        # Initialize retriever
        retriever = FAISSRetriever(embeddings, chunks, index_type="flat")
        
        # Initialize LLM generator
        llm_provider = st.session_state.get('llm_provider', 'openai')
        generator = LLMGenerator(provider=llm_provider, model="gpt-3.5-turbo")
        
        # Create RAG pipeline
        pipeline = RAGPipeline(
            retriever=retriever,
            embedder=embedder,
            generator=generator
        )
        
        return pipeline
    
    except Exception as e:
        st.error(f"Error loading RAG pipeline: {str(e)}")
        logger.exception("Failed to load RAG pipeline")
        st.stop()


# ============================================================================
# MAIN UI
# ============================================================================

st.markdown("<h1 class='main-title'>🏥 Medical FAQ Chatbot</h1>", unsafe_allow_html=True)
st.markdown("<p style='text-align: center; color: gray;'>Powered by Naive RAG - Medical Knowledge Base</p>", 
            unsafe_allow_html=True)

# ============================================================================
# SIDEBAR CONFIGURATION
# ============================================================================

with st.sidebar:
    st.title("⚙️ Configuration")
    
    # Model selection
    st.subheader("Model Settings")
    embedder_option = st.radio(
        "Embedding Model",
        options=['huggingface', 'openai'],
        key='embedder_choice',
        help="HuggingFace (free, local) vs OpenAI (API key required)"
    )
    
    llm_option = st.radio(
        "LLM Provider",
        options=['openai', 'anthropic'],
        key='llm_provider',
        help="Choose your LLM provider"
    )
    
    # Retrieval settings
    st.subheader("Retrieval Settings")
    top_k = st.slider(
        "Number of documents to retrieve",
        min_value=1,
        max_value=10,
        value=3,
        key='top_k'
    )
    
    min_score = st.slider(
        "Minimum relevance score",
        min_value=0.0,
        max_value=1.0,
        value=0.5,
        key='min_score',
        step=0.05
    )
    
    # Generation settings
    st.subheader("Generation Settings")
    temperature = st.slider(
        "Temperature (creativity)",
        min_value=0.0,
        max_value=1.0,
        value=0.3,
        key='temperature',
        step=0.1
    )
    
    max_tokens = st.slider(
        "Max tokens",
        min_value=100,
        max_value=2000,
        value=500,
        key='max_tokens',
        step=100
    )
    
    st.divider()
    
    # Info
    st.subheader("ℹ️ About")
    st.info(
        "This is a Naive RAG system that retrieves relevant medical documents "
        "and uses an LLM to generate answers based on those documents."
    )

# ============================================================================
# MAIN CONTENT
# ============================================================================

# Try to load the pipeline
try:
    pipeline = load_rag_pipeline()
except Exception as e:
    st.error(f"Failed to initialize RAG pipeline: {str(e)}")
    st.stop()

# Query input
st.subheader("💬 Ask a Medical Question")
user_query = st.text_input(
    "Enter your question:",
    placeholder="e.g., What are the symptoms of diabetes?",
    key='user_query'
)

# Process query
if user_query and st.button("🔍 Search & Generate Answer", key='submit_btn'):
    
    with st.spinner("Processing your question..."):
        try:
            # Retrieve documents
            retrieved_docs = pipeline.retrieve_documents(
                query=user_query,
                top_k=st.session_state.top_k,
                min_score=st.session_state.min_score
            )
            
            if not retrieved_docs:
                st.warning("No relevant documents found. Try rephrasing your question.")
                st.stop()
            
            # Format context
            context = pipeline.format_context(retrieved_docs)
            
            # Generate answer
            user_prompt = pipeline.user_prompt_template.format(
                context=context,
                question=user_query
            )
            
            answer = pipeline.generator.generate(
                system_prompt=pipeline.system_prompt,
                user_message=user_prompt,
                temperature=st.session_state.temperature,
                max_tokens=st.session_state.max_tokens
            )
            
            # Display results
            st.success("✓ Answer generated successfully!")
            
            # Answer
            st.markdown("<div class='answer-box'>", unsafe_allow_html=True)
            st.subheader("📋 Answer")
            st.write(answer)
            st.markdown("</div>", unsafe_allow_html=True)
            
            # Sources
            st.subheader("📚 Sources & Retrieved Documents")
            for i, doc in enumerate(retrieved_docs, 1):
                with st.expander(f"Document {i} - {doc.source} (Score: {doc.score:.3f})"):
                    st.markdown(f"**Question:** {doc.question}")
                    st.markdown(f"**Relevance Score:** {doc.score:.3f}")
                    st.markdown(f"**Source:** {doc.source}")
                    st.markdown("**Content:**")
                    st.write(doc.text[:500] + "..." if len(doc.text) > 500 else doc.text)
            
            # Disclaimer
            st.markdown("<div class='disclaimer'>", unsafe_allow_html=True)
            st.markdown("""
            ⚠️ **Medical Disclaimer:** This information is for educational purposes only 
            and should not replace professional medical advice. Always consult with a 
            qualified healthcare provider for medical concerns.
            """)
            st.markdown("</div>", unsafe_allow_html=True)
            
            # Save interaction
            interaction_log = {
                "timestamp": datetime.now().isoformat(),
                "query": user_query,
                "answer": answer,
                "num_documents": len(retrieved_docs),
                "top_scores": [doc.score for doc in retrieved_docs]
            }
            
            # Log to file
            log_path = project_root / "evaluation" / "chat_history.json"
            log_path.parent.mkdir(parents=True, exist_ok=True)
            
            try:
                if log_path.exists():
                    with open(log_path, 'r') as f:
                        logs = json.load(f)
                else:
                    logs = []
                
                logs.append(interaction_log)
                
                with open(log_path, 'w') as f:
                    json.dump(logs, f, indent=2)
            except Exception as e:
                logger.warning(f"Could not save chat history: {e}")
        
        except Exception as e:
            st.error(f"Error processing query: {str(e)}")
            logger.exception("Error in query processing")

# ============================================================================
# FOOTER
# ============================================================================

st.divider()
st.markdown("""
<small style='text-align: center; color: gray;'>
Medical FAQ RAG System | Built with Streamlit | 2026
</small>
""", unsafe_allow_html=True)
