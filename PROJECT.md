# PROJECT.md — lmmmodel

> Private LLM assistant for documents + emails using RAG + LoRA fine-tuning.

## Goals

- Build a fully local, privacy-preserving LLM assistant
- Ingest personal documents and emails into a searchable knowledge base
- Fine-tune a small open-weight model (Qwen2.5-1.5B-Instruct) with LoRA for domain/style adaptation
- Combine retrieval-augmented generation (RAG) with LoRA for grounded, personalized answers

## In Progress

- [ ] End-to-end pipeline validation with real user data
- [ ] Collecting sufficient SFT training examples

## To Do

### High Priority
- [ ] **Add evaluation script** — no metrics exist (BLEU, ROUGE, or human eval). Need `scripts/evaluate.py` to measure answer quality on a held-out QA set.
- [ ] **Add conversation history** — `chat.py` is stateless; each turn is independent. Need a sliding window of past turns in the prompt.
- [ ] **Add top-k / temperature CLI flags** — `chat.py` hardcodes temperature=0.2 and max_new_tokens=220. These should be CLI arguments.
- [ ] **Mask prompt tokens in loss** — `train_lora.py` copies `input_ids` to `labels` without masking the user prompt portion. Only assistant responses should contribute to loss. This is a significant training quality issue.

### Medium Priority
- [ ] **Semantic chunking** — current word-based splitter (`chunk_text`) breaks mid-sentence. Use sentence-aware chunking (e.g., `textsplitter` or NLTK sentence tokenizer).
- [ ] **Hybrid retrieval** — add BM25/keyword search alongside dense embeddings for better recall on exact-match queries.
- [ ] **Reranker** — add a cross-encoder reranker (e.g., `cross-encoder/ms-marco-MiniLM-L-6-v2`) after initial FAISS retrieval.
- [ ] **Logging / experiment tracking** — `report_to="none"` in TrainingArguments. Add W&B or MLflow integration.
- [ ] **Validation split** — no eval set. Need train/val split for early stopping.
- [ ] **Add `src/lmmmodel/` modules** — the `__init__.py` is empty. Extract shared utilities (JSONL loading, text cleaning, retrieval) into reusable modules.

### Low Priority
- [ ] **Dockerfile** — containerize the pipeline for reproducibility.
- [ ] **Web UI** — Gradio or Streamlit interface for non-CLI users.
- [ ] **Streaming generation** — stream tokens in `chat.py` for better UX.
- [ ] **Support quantized models** — add bitsandbytes/GPTQ for lower VRAM usage.
- [ ] **Ingest more formats** — add support for .csv, .xlsx, .html, .rst.

## Done

- [x] Document ingestion pipeline (`ingest_data.py`) — supports PDF, DOCX, TXT, MD, EML, MBOX
- [x] FAISS index builder (`build_index.py`) — word-based chunking + sentence-transformers embeddings
- [x] LoRA fine-tuning script (`train_lora.py`) — PEFT on Qwen2.5-1.5B with configurable hyperparams
- [x] RAG chat interface (`chat.py`) — retrieval + generation with optional LoRA adapter
- [x] Sample SFT data format (`data/training/sft.sample.jsonl`)
- [x] Git initialized, pushed to GitHub

## Blocked

- None currently

## Releases

### v0.1.0 (current)
- Initial working pipeline: ingest → index → train → chat
- Qwen2.5-1.5B-Instruct as base model
- all-MiniLM-L6-v2 for embeddings
- FAISS flat inner-product index

## Notes

### Deep Code Analysis

#### Architecture Overview

The project is a 4-stage pipeline:

```
[Raw Docs/Emails] → ingest_data.py → [corpus.jsonl]
                                      → build_index.py → [index.faiss + chunks.jsonl]
                                      → train_lora.py  → [LoRA adapter weights]
                                      → chat.py        → [Interactive RAG chat]
```

#### Model Architecture
- **Base LLM**: Qwen2.5-1.5B-Instruct (1.5B params, Apache 2.0)
- **Fine-tuning**: LoRA via PEFT library
  - r=16, alpha=32, dropout=0.05
  - Target modules: q_proj, k_proj, v_proj, o_proj, up_proj, down_proj, gate_proj
  - Covers all attention + MLP projection layers (good coverage)
- **Embeddings**: sentence-transformers/all-MiniLM-L6-v2 (384-dim, fast, English-focused)
- **Retrieval**: FAISS IndexFlatIP (inner product on L2-normalized vectors = cosine similarity)

#### Critical Issues Found

1. **No label masking (train_lora.py:90)** — `tok["labels"] = tok["input_ids"].copy()` trains on the entire sequence including the prompt/instruction. For SFT, only assistant tokens should have non-(-100) labels. This wastes compute training on user prompt tokens and can degrade quality.

2. **No eval/validation** — Training runs blind with no validation loss. No way to detect overfitting.

3. **Fixed generation parameters** — `chat.py` hardcodes temperature=0.2, top_p=0.9, max_new_tokens=220. Not configurable via CLI.

4. **Stateless chat** — Each question is independent. Multi-turn conversations are not supported.

5. **Word-based chunking** — `build_index.py:chunk_text` splits on whitespace boundaries, potentially mid-sentence. Sentence-aware chunking would improve retrieval quality.

6. **No error handling for email parsing** — `parse_email_bytes` can crash on malformed emails. Need try/except.

7. **Embedding model mismatch risk** — The embedding model is hardcoded in both `build_index.py` and `chat.py` but there's no validation that the same model was used at index time vs query time. A mismatch would silently produce garbage results.

#### Positive Observations

- Clean, well-structured code with good CLI argument handling
- Proper use of modern tooling (PEFT, sentence-transformers, HuggingFace datasets)
- Good default choices: Qwen2.5-1.5B is a strong small model, all-MiniLM-L6-v2 is fast and capable
- The LoRA config targets all relevant projection layers
- JSONL format throughout is practical and inspectable
- Privacy-first design with all-local processing

#### Recommended Experiments

1. **Ablate LoRA rank**: Try r=8, 16, 32, 64 to find the sweet spot for your data size
2. **Chunk size sweep**: Test 100, 220, 400 word chunks; measure retrieval recall@k
3. **Embedding model comparison**: Try `bge-small-en-v1.5`, `e5-small-v2`, or `gte-base` vs MiniLM
4. **Larger base model**: Qwen2.5-7B-Instruct if VRAM allows (needs ~16GB with LoRA in bf16)
5. **Data augmentation**: Generate synthetic QA pairs from your corpus using a larger LLM
6. **RAG vs pure fine-tune**: Compare RAG-only, LoRA-only, and RAG+LoRA to measure contribution of each

#### Deployment Options

1. **CLI (current)** — works, good for power users
2. **Gradio app** — `pip install gradio`, add `scripts/app.py` with a simple chat UI (~30 lines)
3. **FastAPI server** — REST endpoint for integration with other tools
4. **Ollama** — export to GGUF, serve via Ollama for easy local deployment
5. **Docker** — containerize for reproducible builds across machines
