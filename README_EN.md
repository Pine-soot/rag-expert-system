# RAG Expert System

[中文](./README.md)

> A private document Q&A system built with LangChain and Alibaba Cloud's Qwen models. Supports incremental ingestion of multiple PDFs and multi-turn conversation with context memory.

[![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)](https://www.python.org/)
[![LangChain](https://img.shields.io/badge/LangChain-0.3-green.svg)](https://python.langchain.com/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.x-red.svg)](https://streamlit.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

---

## Features

- **Incremental knowledge base** — Upload multiple PDFs; documents accumulate in the vector store, each deletable individually
- **Context-aware multi-turn chat** — Follow-up questions using pronouns still retrieve the right content, thanks to query rewriting via `create_history_aware_retriever`
- **LaTeX formula rendering** — System prompt constrains the model to emit `$...$` / `$$...$$` syntax so the frontend renders math correctly
- **Reliable PDF parsing** — `PyMuPDF` handles Chinese text, dense layouts, and academic papers without garbling
- **Native DashScope Embedding** — Calls `text-embedding-v3` through the DashScope SDK directly, avoiding a format bug in the OpenAI-compatible layer

---

## Stack

| Layer | Technology |
|---|---|
| Frontend | `Streamlit` |
| RAG framework | `LangChain` + `langchain-classic` |
| LLM | Alibaba Bailian `qwen-plus` (OpenAI-compatible endpoint) |
| Embedding | Alibaba Bailian `text-embedding-v3` (native DashScope SDK) |
| Vector store | `ChromaDB` (local persistence) |
| PDF parsing | `PyMuPDF` |

---

## Getting Started

### 1. Clone the repo

```bash
git clone <your-repo-url>
cd rag-expert-system
```

### 2. Create a virtual environment

```bash
python -m venv venv

# Windows (PowerShell)
.\venv\Scripts\activate

# macOS / Linux
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Set the API key

Create a `.env` file in the project root (already listed in `.gitignore`):

```env
ALIYUN_API_KEY=sk-xxxxxxxxxxxxxxxxxxxxxxxx
```

Get an API key from the [Alibaba Bailian console](https://bailian.console.aliyun.com/).

### 5. Run

```bash
streamlit run app.py
```

Open `http://localhost:8501` in your browser.

---

## Project Layout

```
rag-expert-system/
├── app.py              # Streamlit frontend
├── core.py             # RAG engine: model setup, vector store, retrieval chain
├── requirements.txt
├── .env                # API key (local only, not committed)
├── .gitignore
└── README.md
```

---

## License

MIT
