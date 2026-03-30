import sys
sys.path.insert(0, 'src')

from data_loader import MedQuADLoader
from chunker import DocumentChunker

print("Step 1: Downloading MedQuAD dataset...")
loader = MedQuADLoader(data_dir="data")
loader.download_medquad()

print("\nStep 2: Parsing dataset...")
documents = loader.parse_medquad_files()
print(f"Parsed {len(documents)} Q&A pairs")

print("\nStep 3: Saving documents...")
loader.save_processed_data(documents)

print("\nStep 4: Chunking documents...")
chunker = DocumentChunker(chunk_size=512, overlap=50)
chunks = chunker.chunk_documents(documents)
print(f"Created {len(chunks)} chunks")

print("\nStep 5: Saving chunks...")
chunker.save_chunks(chunks)

print("\n✓ Data preparation complete!")
print(f"  Total Q&A pairs: {len(documents)}")
print(f"  Total chunks: {len(chunks)}")
print(f"  Avg chunks per Q&A: {len(chunks)/len(documents):.1f}")

# # ---

import sys
import os
from pathlib import Path

# Ensure the script is running from the project root
if Path.cwd().name != 'naive-rag-medical-faq':
    print("Please run this script from the root of the 'naive-rag-medical-faq' project directory.")
    print(f"Current working directory: {Path.cwd()}")
    sys.exit(1)

sys.path.insert(0, str(Path.cwd() / 'src'))


from data_loader import MedQuADLoader
from chunker import DocumentChunker

print("Step 1: Downloading MedQuAD dataset...")
loader = MedQuADLoader()
loader.download_medquad()

print("\nStep 2: Parsing dataset...")
documents = loader.parse_medquad_files()
print(f"Parsed {len(documents)} Q&A pairs")

print("\nStep 3: Saving documents...")
loader.save_processed_data(documents)

print("\nStep 4: Chunking documents...")
chunker = DocumentChunker(chunk_size=512, overlap=50)
chunks = chunker.chunk_documents(documents)
print(f"Created {len(chunks)} chunks")

print("\nStep 5: Saving chunks...")
chunker.save_chunks(chunks)

print("\n✓ Data preparation complete!")
if documents:
    print(f"  Total Q&A pairs: {len(documents)}")
    print(f"  Total chunks: {len(chunks)}")
    print(f"  Avg chunks per Q&A: {len(chunks)/len(documents):.1f}")

# Run data preparation
# python src/data_preparation.py