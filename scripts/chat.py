#!/usr/bin/env python3
import argparse
import json
from pathlib import Path
from typing import List

import faiss
import numpy as np
import torch
from peft import PeftModel
from sentence_transformers import SentenceTransformer
from transformers import AutoModelForCausalLM, AutoTokenizer


def load_jsonl(path: Path) -> List[dict]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def retrieve(
    query: str,
    embedder: SentenceTransformer,
    index: faiss.Index,
    chunks: List[dict],
    top_k: int,
) -> List[dict]:
    vec = embedder.encode([query], convert_to_numpy=True).astype("float32")
    faiss.normalize_L2(vec)
    scores, indices = index.search(vec, top_k)

    results = []
    for score, idx in zip(scores[0], indices[0]):
        if idx < 0:
            continue
        row = chunks[idx].copy()
        row["score"] = float(score)
        results.append(row)
    return results


def build_prompt(question: str, contexts: List[dict]) -> str:
    context_text = "\n\n".join(
        f"[{i+1}] Source: {c['source']}\n{c['text']}" for i, c in enumerate(contexts)
    )
    return (
        "You are an assistant that answers using only the provided context. "
        "If the answer is not in context, say you do not know.\n\n"
        f"CONTEXT:\n{context_text}\n\n"
        f"QUESTION: {question}\n"
        "ANSWER:"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="RAG chat over your docs/emails")
    parser.add_argument("--model-name", default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--adapter-path", type=Path, default=Path("models/lora-adapter"))
    parser.add_argument("--embedding-model", default="sentence-transformers/all-MiniLM-L6-v2")
    parser.add_argument("--index-path", type=Path, default=Path("data/processed/index.faiss"))
    parser.add_argument("--chunks-path", type=Path, default=Path("data/processed/chunks.jsonl"))
    parser.add_argument("--top-k", type=int, default=4)
    parser.add_argument("--max-new-tokens", type=int, default=220)
    args = parser.parse_args()

    if not args.index_path.exists() or not args.chunks_path.exists():
        raise FileNotFoundError("Index files not found. Run build_index.py first.")

    index = faiss.read_index(str(args.index_path))
    chunks = load_jsonl(args.chunks_path)
    embedder = SentenceTransformer(args.embedding_model)

    tokenizer = AutoTokenizer.from_pretrained(args.model_name, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    base_model = AutoModelForCausalLM.from_pretrained(
        args.model_name,
        torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
        device_map="auto",
    )

    model = base_model
    if args.adapter_path.exists():
        model = PeftModel.from_pretrained(base_model, str(args.adapter_path))

    print("Type 'exit' to quit.")
    while True:
        q = input("\nYou> ").strip()
        if not q:
            continue
        if q.lower() in {"exit", "quit"}:
            break

        contexts = retrieve(q, embedder, index, chunks, args.top_k)
        prompt = build_prompt(q, contexts)

        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
        with torch.no_grad():
            out = model.generate(
                **inputs,
                max_new_tokens=args.max_new_tokens,
                do_sample=True,
                temperature=0.2,
                top_p=0.9,
                pad_token_id=tokenizer.eos_token_id,
            )
        answer = tokenizer.decode(out[0], skip_special_tokens=True)
        answer = answer.split("ANSWER:")[-1].strip()

        print("\nAssistant>", answer)
        if contexts:
            print("\nSources:")
            for i, c in enumerate(contexts, start=1):
                print(f"[{i}] {c['source']} (score={c['score']:.3f})")


if __name__ == "__main__":
    main()
