# VerySimpleRAG

A small retrieval-augmented generation (RAG) project that answers questions about
your documents or Lilian Weng's article [LLM Powered Autonomous Agents](https://lilianweng.github.io/posts/2023-06-23-agent/),
using models that run locally through [Ollama](https://ollama.com).

Version 2 adds a simple browser interface for uploading documents and asking
questions about them. The original article demo (Version 1) is still available.

## How it works

1. Reads the uploaded documents and extracts their text.
2. Splits the text into overlapping chunks.
3. Embeds the chunks and stores them in an in-memory vector store.
4. Retrieves the chunks most similar to your question.
5. Asks the chat model to answer using only those chunks and include source references.

Both versions use LangChain, `qwen3:4b` as the chat model and
`qwen3-embedding:0.6b` as the embedding model. Version 2 uses LangChain's
`InMemoryVectorStore` with cosine similarity. Version 1 downloads the article
and uses an in-memory Chroma database with squared Euclidean distance.

## Setup

You need Python (3.12 recommended), Ollama (installed and running) and an internet
connection to download the models and packages.

```bash
ollama pull qwen3:4b
ollama pull qwen3-embedding:0.6b
```

### Version 2 (documents)

From the repository directory, run these commands in Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-documents.txt
```

On macOS/Linux, use `.venv/bin/python` instead of `.\.venv\Scripts\python.exe`.

### Version 1 (article)

```bash
pip install requests beautifulsoup4 tiktoken langchain-core langchain-text-splitters langchain-chroma langchain-ollama
```

Version 1 also needs an internet connection to fetch the article.

## Usage

### Version 2 (documents)

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Open [http://127.0.0.1:8501](http://127.0.0.1:8501).

1. Upload one or more PDF, DOCX, TXT or Markdown files.
2. Click **Index documents**.
3. Ask a question about your documents.

The browser and terminal show progress as each file is read, each batch of
chunks is embedded and Qwen generates the answer. The terminal shows counts
and stages, not your filenames, questions or document text. The app checks
source references before displaying the answer.

The app shows the answer with references such as `[S1]`. Expand **Retrieved
passages** to see the original text, filename, chunk, PDF page (if available)
and cosine similarity. Check these passages to verify the answer.

Upload up to 8 files, 10 MiB each and 30 MiB in total. PDFs must contain
extractable text (scanned PDFs need OCR first) and have no more than 200 pages.
Password-protected PDFs are not supported. DOCX files use body and table text;
TXT and Markdown files must be UTF-8. The app limits extraction to 400,000
characters per file, 750,000 in total and 1,000 chunks.

Documents and vectors stay in your local browser session's server memory.
Changing the uploads or clicking **Clear workspace** clears the previous index
and chat. Each question retrieves its own evidence independently of chat history.
The app is intended for local use and has no login for public hosting.

### Version 1 (article)

```bash
python hi.py
```

Type a question when prompted, for example `What are the types of memory?`.
The script prints the retrieved chunks, then the answer.

## Settings

For Version 2, change these near the top of `document_rag.py`. Adjust k in the
sidebar (1–10).

| Setting | Default | What it does |
|---|---|---|
| `CHUNK_SIZE` | `1200` | Maximum chunk size in characters |
| `CHUNK_OVERLAP` | `200` | Maximum characters repeated between neighbouring chunks |
| `DEFAULT_K` | `5` | Number of chunks retrieved for each question |

For Version 1, change these near the top of `hi.py`.

| Setting | Default | What it does |
|---|---|---|
| `TEMPERATURE` | `0` | Higher values give more varied answers |
| `CHUNK_SIZE` | `300` | Maximum chunk size in tokens |
| `CHUNK_OVERLAP` | `50` | Maximum tokens repeated between neighbouring chunks |
| `TOP_K` | `5` | Number of chunks retrieved for each question |

## Testing

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

The tests use sample documents and simulated local model responses. To test
answer quality, index a document with known facts, ask a question and check
the retrieved passages. Ask a question unrelated to the documents to check
whether the model says it doesn't have enough information.
