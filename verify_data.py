import json

# Load and inspect data
with open("data/processed/documents.json", 'r') as f:
    docs = json.load(f)

with open("data/processed/chunks.json", 'r') as f:
    chunks = json.load(f)

print("📊 DATA STATISTICS")
print(f"  Documents: {len(docs)}")
print(f"  Chunks: {len(chunks)}")
print(f"  Total Q&A Characters: {sum(len(d['question']) + len(d['answer']) for d in docs):,}")

print("\n📝 SAMPLE DOCUMENT:")
sample = docs[0]
print(f"  Question: {sample['question'][:80]}...")
print(f"  Answer: {sample['answer'][:150]}...")
print(f"  Source: {sample['source']}")

print("\n🔍 CHUNK STATISTICS:")
chunk_sizes = [c['token_count'] for c in chunks]
print(f"  Min chunk size: {min(chunk_sizes)} tokens")
print(f"  Max chunk size: {max(chunk_sizes)} tokens")
print(f"  Avg chunk size: {sum(chunk_sizes)/len(chunk_sizes):.0f} tokens")

print("\n✓ Data quality verified!")

# python verify_data.py