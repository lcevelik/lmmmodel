#!/usr/bin/env python3
import argparse
import json
import mailbox
import re
from email import policy
from email.parser import BytesParser
from pathlib import Path
from typing import Iterable

from bs4 import BeautifulSoup
from docx import Document
from pypdf import PdfReader
from tqdm import tqdm


SUPPORTED_DOC_EXTENSIONS = {".txt", ".md", ".pdf", ".docx"}
SUPPORTED_EMAIL_EXTENSIONS = {".eml", ".txt", ".md", ".mbox"}


def clean_text(text: str) -> str:
    text = text.replace("\x00", " ")
    text = re.sub(r"\s+", " ", text).strip()
    return text


def read_text_file(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="ignore")


def read_pdf_file(path: Path) -> str:
    reader = PdfReader(str(path))
    pages = [(page.extract_text() or "") for page in reader.pages]
    return "\n".join(pages)


def read_docx_file(path: Path) -> str:
    doc = Document(str(path))
    return "\n".join(p.text for p in doc.paragraphs)


def read_doc(path: Path) -> str:
    if path.suffix.lower() in {".txt", ".md"}:
        return read_text_file(path)
    if path.suffix.lower() == ".pdf":
        return read_pdf_file(path)
    if path.suffix.lower() == ".docx":
        return read_docx_file(path)
    return ""


def parse_email_bytes(raw: bytes) -> str:
    msg = BytesParser(policy=policy.default).parsebytes(raw)

    parts = []
    subject = msg.get("subject", "")
    sender = msg.get("from", "")
    to = msg.get("to", "")
    date = msg.get("date", "")

    if subject:
        parts.append(f"Subject: {subject}")
    if sender:
        parts.append(f"From: {sender}")
    if to:
        parts.append(f"To: {to}")
    if date:
        parts.append(f"Date: {date}")

    body_segments = []

    if msg.is_multipart():
        for part in msg.walk():
            ctype = part.get_content_type()
            if ctype in {"text/plain", "text/html"}:
                payload = part.get_payload(decode=True)
                if not payload:
                    continue
                text = payload.decode(part.get_content_charset() or "utf-8", errors="ignore")
                if ctype == "text/html":
                    text = BeautifulSoup(text, "html.parser").get_text(" ")
                body_segments.append(text)
    else:
        payload = msg.get_payload(decode=True)
        if payload:
            text = payload.decode(msg.get_content_charset() or "utf-8", errors="ignore")
            if msg.get_content_type() == "text/html":
                text = BeautifulSoup(text, "html.parser").get_text(" ")
            body_segments.append(text)

    if body_segments:
        parts.append("Body: " + "\n".join(body_segments))

    return "\n".join(parts)


def read_email(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix == ".eml":
        return parse_email_bytes(path.read_bytes())
    if suffix in {".txt", ".md"}:
        return read_text_file(path)
    return ""


def iter_mbox_messages(path: Path) -> Iterable[dict]:
    mbox = mailbox.mbox(str(path))
    for i, message in enumerate(mbox):
        data = message.as_bytes()
        text = parse_email_bytes(data)
        yield {
            "id": f"mbox::{path.stem}::{i}",
            "source": str(path),
            "type": "email",
            "text": clean_text(text),
        }


def ingest_docs(docs_dir: Path) -> Iterable[dict]:
    files = [p for p in docs_dir.rglob("*") if p.is_file() and p.suffix.lower() in SUPPORTED_DOC_EXTENSIONS]
    for path in tqdm(files, desc="Docs"):
        text = clean_text(read_doc(path))
        if not text:
            continue
        yield {
            "id": f"doc::{path.stem}",
            "source": str(path),
            "type": "doc",
            "text": text,
        }


def ingest_emails(emails_dir: Path) -> Iterable[dict]:
    files = [p for p in emails_dir.rglob("*") if p.is_file() and p.suffix.lower() in SUPPORTED_EMAIL_EXTENSIONS]
    for path in tqdm(files, desc="Emails"):
        if path.suffix.lower() == ".mbox":
            yield from iter_mbox_messages(path)
            continue

        text = clean_text(read_email(path))
        if not text:
            continue
        yield {
            "id": f"email::{path.stem}",
            "source": str(path),
            "type": "email",
            "text": text,
        }


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest documents and emails into one corpus JSONL.")
    parser.add_argument("--docs-dir", type=Path, default=Path("data/raw/docs"))
    parser.add_argument("--emails-dir", type=Path, default=Path("data/raw/emails"))
    parser.add_argument("--output", type=Path, default=Path("data/processed/corpus.jsonl"))
    args = parser.parse_args()

    rows = []
    if args.docs_dir.exists():
        rows.extend(list(ingest_docs(args.docs_dir)))
    if args.emails_dir.exists():
        rows.extend(list(ingest_emails(args.emails_dir)))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(f"Wrote {len(rows)} rows to {args.output}")


if __name__ == "__main__":
    main()
