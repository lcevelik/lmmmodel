# Local LLM for Documents + Emails (Train on Your Own Data)

This project gives you a practical pipeline to build a private assistant that:

- reads your documents and emails,
- learns your style/domain with LoRA fine-tuning,
- answers with retrieval (RAG) so responses stay grounded in your real data.

## What You Get

- `scripts/ingest_data.py`: parses docs/emails into one corpus
- `scripts/build_index.py`: chunks + embeds data + builds FAISS index
- `scripts/train_lora.py`: LoRA fine-tune on your supervised QA/chat data
- `scripts/chat.py`: interactive chat with retrieval and optional LoRA adapter

## 1) Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install -r requirements.txt
```

## 2) Add Your Data

Put files here:

- `data/raw/docs/` for `.txt`, `.md`, `.pdf`, `.docx`
- `data/raw/emails/` for `.eml`, `.mbox`, `.txt`, `.md`

Examples:

```bash
cp ~/my_docs/* data/raw/docs/
cp ~/mail_exports/* data/raw/emails/
```

## 3) Build the Knowledge Base

```bash
python scripts/ingest_data.py
python scripts/build_index.py
```

Outputs:

- `data/processed/corpus.jsonl`
- `data/processed/chunks.jsonl`
- `data/processed/index.faiss`

## 4) (Optional but Recommended) Fine-Tune with LoRA

Create `data/training/sft.jsonl` using this format (see sample in `data/training/sft.sample.jsonl`):

```json
{"messages": [{"role": "user", "content": "question"}, {"role": "assistant", "content": "answer"}]}
```

Train:

```bash
python scripts/train_lora.py \
  --model-name Qwen/Qwen2.5-1.5B-Instruct \
  --train-file data/training/sft.jsonl \
  --output-dir models/lora-adapter
```

## 5) Chat with Your Data

```bash
python scripts/chat.py \
  --model-name Qwen/Qwen2.5-1.5B-Instruct \
  --adapter-path models/lora-adapter \
  --top-k 4
```

If you do not train yet, you can still run chat by pointing `--adapter-path` to a non-existing folder.

## Notes for Best Accuracy

- Keep your training answers short, factual, and consistent.
- Add many examples of your real tasks (policy Q/A, email summaries, decisions).
- Retrieval quality matters a lot: clean text and better chunking improves answers.
- Start with `Qwen/Qwen2.5-1.5B-Instruct`; if you have strong GPU, move to a larger model.

## Typical Workflow

1. Add/refresh docs and email exports
2. Re-run ingest + index build
3. Append high-quality Q/A examples to `data/training/sft.jsonl`
4. Re-train LoRA adapter
5. Chat and validate with real questions

## Privacy

All processing happens locally on your machine unless you intentionally switch to hosted models/services.
