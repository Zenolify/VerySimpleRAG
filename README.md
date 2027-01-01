# VerySimpleRAG

A small retrieval-augmented generation (RAG) script that answers questions about
Lilian Weng's article [LLM Powered Autonomous Agents](https://lilianweng.github.io/posts/2023-06-23-agent/),
using models that run locally through [Ollama](https://ollama.com).

## New: chat with your own documents

The original article demo (`hi.py`) is still available below. This second
iteration adds a local browser interface for uploading PDFs, Word documents,
UTF-8 text files and Markdown, then asking repeated questions about them.

### Quick start (Windows PowerShell)

Install [Python 3.12](https://www.python.org/downloads/) and
[Ollama](https://ollama.com/) on your own computer. From the repository directory:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-documents.txt
ollama pull qwen3:4b
ollama pull qwen3-embedding:0.6b
.\.venv\Scripts\python.exe -m streamlit run app.py
```

On macOS/Linux, use `.venv/bin/python` instead of
`.\.venv\Scripts\python.exe`. Make sure Ollama is running (open the Ollama
application or run `ollama serve` if it is not already running).
Open **http://127.0.0.1:8501** (Streamlit also prints the local URL).

1. Choose one or more documents in the sidebar.
2. Select **Index documents** and wait for the local embedding process.
3. Ask a question in the chat box. Answers include references such as `[S1]`.
4. Expand **Retrieved passages** to see the filename, PDF page (when available),
   chunk number, exact evidence and cosine similarity score.
5. Ask another question, adjust **k**, or clear the workspace to start again.

### How the new pipeline works

| Component | Document chat |
|---|---|
| Generation | `qwen3:4b` through local Ollama |
| Embeddings | `qwen3-embedding:0.6b` through local Ollama |
| Pipeline | LangChain |
| Vector storage | LangChain `InMemoryVectorStore` (exact cosine similarity) |
| Chunking | Recursive text splitting, 1,200 characters with 200-character overlap |
| Retrieval | Top k chunks, 5 by default, adjustable from 1 to 10 |
| Interface | Streamlit, bound to loopback by default |

The original `hi.py` instead uses Chroma with its default distance metric
(squared Euclidean) and token-based chunks. The document app uses an independent
in-memory vector store so each browser session owns its data, rather than
creating a shared persistent Chroma database. Both use the same Qwen model pair.

### Local data and supported files

- Up to 8 files per selection, 10 MiB each, 30 MiB combined.
- Text PDFs: up to 200 pages per file; scanned/image-only PDFs need OCR first.
  Pages without extractable text are reported. Password-protected PDFs are rejected.
- Standard DOCX: document body and table paragraphs. No embedded files, macros,
  external links, page layout, headers or footers are processed. The ZIP package
  is checked before parsing, including entry-count and expansion-size limits.
- TXT/MD: UTF-8 (including BOM); binary/invalid text is rejected.
- At most 400,000 extracted characters per file, 750,000 total, and 1,000 chunks.
  Files are validated before embedding and a bad file prevents indexing the batch.
- Changing the selected files invalidates the old index and conversation, even
  when the filename stays the same. Clear workspace resets the selection and
  index. Documents, vectors and the last 12 turns are held in session memory;
  there is no document database or disk upload in the app. Server restart loses
  the session. Keep this app on your own computer; it has no multi-user login or
  public-hosting hardening.
- Ollama requests use `127.0.0.1:11434` and the two local model tags. App calls
  disable LangSmith tracing; Streamlit usage statistics are disabled. The app
  doesn't send uploaded documents to cloud services. Install packages and
  download models before working offline.
- The prompt requires evidence-only answers and source IDs, with a refusal when
  evidence is insufficient. Invalid/missing reference IDs are rejected. This is
  not a guarantee that every claim is supported: check the exact excerpts.
  Answers do not execute Markdown links or images. Each question is independent
  (the history is displayed, not fed to the model).

### Tests

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Tests use generated sample PDFs, DOCX, text and Markdown, deterministic
embeddings/chat responses, a local stub of the Ollama API, and Streamlit's
widget test harness. No model downloads or private documents are needed for
these tests. To check actual answer quality, start Ollama, index a disposable
document with known facts, ask a known question, and inspect the references.
Also ask an unrelated question and confirm the model abstains. Repeat with a
changed upload and a second browser session.

---

## How it works

1. Downloads the article and extracts its text.
2. Splits the text into overlapping chunks.
3. Embeds the chunks and stores them in an in-memory Chroma database.
4. Retrieves the chunks most similar to your question.
5. Asks the chat model to answer using only those chunks.

## Setup

You need Python 3, Ollama (installed and running) and an internet connection to fetch the article.

```bash
ollama pull qwen3:4b
ollama pull qwen3-embedding:0.6b
pip install requests beautifulsoup4 tiktoken langchain-core langchain-text-splitters langchain-chroma langchain-ollama
```

## Usage

```bash
python hi.py
```

Type a question when prompted, for example `What are the types of memory?`.
The script prints the retrieved chunks, then the answer.

## Settings

Change these near the top of `hi.py`.

| Setting | Default | What it does |
|---|---|---|
| `TEMPERATURE` | `0` | Higher values give more varied answers |
| `CHUNK_SIZE` | `300` | Maximum chunk size in tokens |
| `CHUNK_OVERLAP` | `50` | Maximum tokens repeated between neighbouring chunks |
| `TOP_K` | `5` | Number of chunks retrieved for each question |
