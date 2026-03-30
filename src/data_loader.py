import os
import json
import pandas as pd
from pathlib import Path
from tqdm import tqdm
import requests
import zipfile
import sys
import logging
import xml.etree.ElementTree as ET

logger = logging.getLogger(__name__)

# Determine project root
current_file = Path(__file__).resolve()
if 'src' in current_file.parts:
    PROJECT_ROOT = current_file.parent.parent
else:
    PROJECT_ROOT = current_file.parent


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
        """Parse MedQuAD XML files into structured format"""
        documents = []

        # MedQuAD structure: MedQuAD-master has numbered folders (1_CancerGov_QA, 2_GARD_QA, etc.)
        medquad_path = self.raw_dir / "MedQuAD-master"

        if not medquad_path.exists():
            raise FileNotFoundError(f"MedQuAD data not found at {medquad_path}")

        print(f"Parsing files from {medquad_path}...")

        # Walk through all numbered source directories (1_CancerGov_QA, 2_GARD_QA, etc.)
        for source_dir in tqdm(sorted(medquad_path.iterdir())):
            # Skip files, only process directories
            if not source_dir.is_dir():
                continue
            
            # Skip non-QA directories
            if not source_dir.name[0].isdigit():
                continue

            # Process .xml files in source directory
            xml_files = sorted(source_dir.glob("*.xml"))
            
            for file_path in xml_files:
                try:
                    tree = ET.parse(file_path)
                    root = tree.getroot()
                    
                    # Get document metadata
                    doc_id = root.get('id', '')
                    doc_source = root.get('source', source_dir.name)
                    doc_url = root.get('url', '')
                    focus = root.findtext('Focus', '')
                    
                    # Extract all Q&A pairs
                    qa_pairs = root.findall('.//QAPair')
                    
                    for qa_pair in qa_pairs:
                        try:
                            question_elem = qa_pair.find('Question')
                            answer_elem = qa_pair.find('Answer')
                            
                            if question_elem is not None and answer_elem is not None:
                                question_text = question_elem.text or ''
                                answer_text = answer_elem.text or ''
                                
                                # Clean up text
                                question_text = question_text.strip()
                                answer_text = answer_text.strip()
                                
                                # Skip empty Q&A pairs
                                if question_text and answer_text:
                                    documents.append({
                                        'doc_id': doc_id,
                                        'source': doc_source,
                                        'focus': focus,
                                        'file': file_path.stem,
                                        'question': question_text,
                                        'answer': answer_text,
                                        'url': doc_url
                                    })
                        except Exception as e:
                            logger.debug(f"Error parsing QA pair in {file_path}: {e}")
                            continue

                except ET.ParseError as e:
                    logger.warning(f"XML parsing error in {file_path}: {e}")
                except Exception as e:
                    logger.warning(f"Error processing {file_path}: {e}")

        print(f"✓ Parsed {len(documents)} Q&A pairs from {len(set(d['file'] for d in documents))} files")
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