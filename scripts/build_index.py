#!/usr/bin/env python3
import argparse
import json
from pathlib import Path
from typing import List

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
from tqdm import tqdm


def load_jsonl(path: Path) -> List[dict]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def chunk_text(text: str, chunk_size: int, overlap: int) -> List[str]:
    words = text.split()
    if not words:
        return []

    chunks = []
    start = 0
    step = max(1, chunk_size - overlap)
    while start < len(words):
        chunk = words[start : start + chunk_size]
        chunks.append(" ".join(chunk))
        start += step
    return chunks


def main() -> None:
    parser = argparse.ArgumentParser(description="Build FAISS index from corpus JSONL")
    parser.add_argument("--input", type=Path, default=Path("data/processed/corpus.jsonl"))
    parser.add_argument("--index-path", type=Path, default=Path("data/processed/index.faiss"))
    parser.add_argument("--chunks-path", type=Path, default=Path("data/processed/chunks.jsonl"))
    parser.add_argument("--embedding-model", default="sentence-transformers/all-MiniLM-L6-v2")
    parser.add_argument("--chunk-size", type=int, default=220)
    parser.add_argument("--chunk-overlap", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()

    rows = load_jsonl(args.input)
    if not rows:
        raise ValueError(f"No rows found in {args.input}")

    chunks = []
    for row in rows:
        row_chunks = chunk_text(row.get("text", ""), args.chunk_size, args.chunk_overlap)
        for i, chunk in enumerate(row_chunks):
            chunks.append(
                {
                    "id": f"{row['id']}::chunk::{i}",
                    "parent_id": row["id"],
                    "source": row.get("source", ""),
                    "type": row.get("type", "unknown"),
                    "text": chunk,
                }
            )

    if not chunks:
        raise ValueError("No chunks generated from corpus.")

    model = SentenceTransformer(args.embedding_model)
    all_text = [c["text"] for c in chunks]

    embeddings = []
    for i in tqdm(range(0, len(all_text), args.batch_size), desc="Embedding"):
        batch = all_text[i : i + args.batch_size]
        emb = model.encode(batch, show_progress_bar=False, convert_to_numpy=True)
        embeddings.append(emb)

    matrix = np.vstack(embeddings).astype("float32")
    faiss.normalize_L2(matrix)

    index = faiss.IndexFlatIP(matrix.shape[1])
    index.add(matrix)

    args.index_path.parent.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(args.index_path))

    with args.chunks_path.open("w", encoding="utf-8") as f:
        for row in chunks:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(f"Wrote {len(chunks)} chunks to {args.chunks_path}")
    print(f"Saved index to {args.index_path}")


if __name__ == "__main__":
    main()
