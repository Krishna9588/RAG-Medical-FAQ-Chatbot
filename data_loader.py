import os
import json
import pandas as pd
from pathlib import Path
from tqdm import tqdm
import requests
import zipfile


PROJECT_ROOT = Path(__file__).resolve().parent.parent


class MedQuADLoader:
    """Load and process MedQuAD dataset"""

    def __init__(self):
        self.data_dir = PROJECT_ROOT / "data"
        self.raw_dir = self.data_dir / "raw"
        self.processed_dir = self.data_dir / "processed"
        self.raw_dir.mkdir(parents=True, exist_ok=True)
        self.processed_dir.mkdir(parents=True, exist_ok=True)

    def download_medquad(self):
        """Download MedQuAD dataset from GitHub"""
        if (self.raw_dir / "MedQuAD-master").exists():
            print("✓ MedQuAD dataset already exists.")
            return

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
        
        os.remove(zip_path)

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
    if documents:
        print(f"\nSample Q&A:")
        print(f"Q: {documents[0]['question'][:100]}...")
        print(f"A: {documents[0]['answer'][:100]}...")