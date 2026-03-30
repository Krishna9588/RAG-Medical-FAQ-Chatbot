import json
from pathlib import Path
from typing import List, Dict
import tiktoken
from tqdm import tqdm
import logging

logger = logging.getLogger(__name__)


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
        try:
            # Get text from document with fallbacks
            text = document.get('answer', '')
            question = document.get('question', '')
            source = document.get('source', 'unknown')
            file_id = document.get('file', document.get('doc_id', 'unknown'))
            
            # Skip documents with empty text
            if not text or not text.strip():
                return []
            
            if not question or not question.strip():
                question = "Medical Information"

            # Tokenize
            tokens = self.tokenizer.encode(text)
            
            # Skip documents with very few tokens
            if len(tokens) < 10:
                return []

            chunks = []
            start_idx = 0
            chunk_count = 0

            while start_idx < len(tokens):
                # Get chunk
                end_idx = min(start_idx + self.chunk_size, len(tokens))
                chunk_tokens = tokens[start_idx:end_idx]
                chunk_text = self.tokenizer.decode(chunk_tokens)

                # Create chunk object
                chunk = {
                    'chunk_id': f"{file_id}_{chunk_count}",
                    'question': question,
                    'text': chunk_text,
                    'source': source,
                    'file': file_id,
                    'start_token': start_idx,
                    'end_token': end_idx,
                    'token_count': len(chunk_tokens)
                }
                chunks.append(chunk)
                chunk_count += 1

                # Move to next chunk (with overlap)
                start_idx = end_idx - self.overlap

            return chunks
        
        except Exception as e:
            logger.warning(f"Error chunking document {document.get('file', 'unknown')}: {e}")
            return []

    def chunk_documents(self, documents: List[Dict]) -> List[Dict]:
        """Chunk all documents"""
        all_chunks = []
        skipped = 0

        print(f"Chunking {len(documents)} documents...")
        for doc in tqdm(documents):
            try:
                chunks = self.chunk_document(doc)
                if chunks:
                    all_chunks.extend(chunks)
                else:
                    skipped += 1
            except Exception as e:
                logger.debug(f"Error processing document: {e}")
                skipped += 1

        print(f"✓ Created {len(all_chunks)} chunks from {len(documents) - skipped} documents")
        if skipped > 0:
            print(f"  (Skipped {skipped} documents due to empty content)")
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


# ...existing code...

