# VerySimpleRAG

A small retrieval-augmented generation (RAG) script that answers questions about
Lilian Weng's article [LLM Powered Autonomous Agents](https://lilianweng.github.io/posts/2023-06-23-agent/),
using models that run locally through [Ollama](https://ollama.com).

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
