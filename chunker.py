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