---
title: Pakistan Privatisation Ordinance RAG Assistant
emoji: ⚖️
colorFrom: blue
colorTo: green
sdk: gradio
sdk_version: 5.49.1
app_file: app.py
python_version: 3.10
pinned: false
---

# Pakistan Privatisation Commission Ordinance, 2000 — RAG Assistant

A document-grounded conversational assistant that answers questions about the **Pakistan Privatisation Commission Ordinance, 2000**, using only the four supplied sample files.

## Features

- Dedicated loaders for PDF, DOCX, TXT, and CSV.
- Page/row and source-filename metadata retained with each record.
- Approximately 700-character chunks with 100-character overlap.
- `sentence-transformers/all-MiniLM-L6-v2` embeddings.
- ChromaDB vector storage and similarity-based retrieval.
- Groq-powered conversational query rewriting and grounded answers.
- Source filename and page/row citations in retrieved context and answers.
- Banned-word checks for both questions and generated answers.
- Gradio chat, knowledge-base inventory, ingestion/refresh control, and retrieved-chunk panel.

## Topic scope and supplied files

The knowledge base is limited to the Privatisation Commission Ordinance, 2000. The four bundled files are in `knowledge_base/`.

**CSV note:** `sample_data.csv` contains five legal documents, only one of which is the Privatisation Commission Ordinance. The loader intentionally indexes only the CSV row that contains the Privatisation Commission Ordinance and ignores the four unrelated Acts so that the assistant stays within its selected topic.

## Deploy on Hugging Face Spaces

1. Create a new Space and choose **Gradio** as the SDK.
2. Upload all files and the complete `knowledge_base/` folder from this repository.
3. Open **Settings → Secrets** and add `GROQ_API_KEY` with your Groq API key. Do not put the key in source code.
4. Optionally add a `GROQ_MODEL` Space variable if you want to change the default model (`openai/gpt-oss-120b`).
5. The Space installs packages from `requirements.txt` and launches `app.py`.

The app automatically indexes the bundled documents on startup. The **Ingest / Refresh supplied documents** button can re-index them; stable IDs and ChromaDB upserts prevent duplicate records on repeated ingestion.

## Local run

```bash
pip install -r requirements.txt
export GROQ_API_KEY="your_key_here"  # PowerShell: $env:GROQ_API_KEY="your_key_here"
python app.py
```

## Important limitations

- There is no visitor file-upload feature; only the four bundled sample files are indexed.
- Answers are informational summaries of the supplied text, not legal advice.
- The embedding model is downloaded from Hugging Face on first startup. The first build may take longer.
- The ChromaDB index is built locally in the Space at startup. If you require storage to persist independently across Space restarts, configure persistent storage for the Space or allow startup ingestion to rebuild it from the bundled source files.
- Add any instructor-specified restricted terms to `banned_words.txt`, one per line. The starter file is intentionally empty apart from comments because no banned-word list was supplied.
