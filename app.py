"""Run with: python -m streamlit run app.py"""

import streamlit as st

from document_rag import (
    CHAT_MODEL, DEFAULT_K, EMBEDDING_MODEL, MAX_FILES, MAX_FILE_BYTES,
    MAX_K, MAX_QUESTION_CHARS, MAX_TOTAL_BYTES, SUPPORTED_TYPES,
    Answer, Upload, UploadError, Workspace, selection_key,
)

st.set_page_config(page_title="VerySimpleRAG | Document chat", page_icon="📚", layout="wide")


def live_progress():
    # Never send filenames, prompts, passages or answers to the shared console.
    line = st.empty()

    def report(message):
        print(f"[VerySimpleRAG] {message}", flush=True)
        line.text(message)

    return report


def clear_workspace():
    st.session_state.workspace = Workspace()
    st.session_state.upload_generation += 1


def show_answer(answer: Answer):
    # Plain text for untrusted model and document output: no active HTML,
    # Markdown image loads, or links constructed from document contents.
    st.text(answer.text)
    if answer.sources:
        with st.expander(f"Retrieved passages ({len(answer.sources)})"):
            st.caption("Higher cosine similarity means a closer vector match, not proven correctness.")
            for source in answer.sources:
                st.text(f"[{source.id}] {source.filename} · {source.location}")
                st.caption(f"Cosine similarity: {source.similarity:.3f}")
                st.text(source.text)
                st.divider()


if "workspace" not in st.session_state:
    st.session_state.workspace = Workspace()
    st.session_state.upload_generation = 0
workspace: Workspace = st.session_state.workspace

st.title("VerySimpleRAG")
st.caption("Document chat · Local Qwen · Source-grounded answers")

with st.sidebar:
    st.header("Your documents")
    st.caption("PDF, DOCX, TXT or Markdown · up to 8 files, 10 MiB each, 30 MiB total.")
    files = st.file_uploader(
        "Select documents", type=list(SUPPORTED_TYPES), accept_multiple_files=True,
        key=f"uploads_{st.session_state.upload_generation}",
    )
    uploads = []
    error = None
    key = None
    if files:
        try:
            # Enforce count and byte ceilings before copying file contents.
            if len(files) > MAX_FILES:
                raise UploadError(f"Select at most {MAX_FILES} files.")
            if any(file.size > MAX_FILE_BYTES for file in files):
                raise UploadError("Each file must be at most 10 MiB.")
            if sum(file.size for file in files) > MAX_TOTAL_BYTES:
                raise UploadError("The combined upload limit is 30 MiB.")
            uploads = [Upload(file.name, file.getvalue()) for file in files]
            key = selection_key(uploads)
        except UploadError as exc:
            error = str(exc)
    workspace.select(key)
    if error:
        st.error(error)
    if st.button("Index documents", type="primary", disabled=key is None, width="stretch"):
        report = live_progress()
        try:
            workspace.rebuild(uploads, progress=report)
        except UploadError as exc:
            report("Indexing stopped.")
            st.error(str(exc))
        except Exception:
            report("Indexing failed.")
            st.error(
                f"Indexing failed. Make sure Ollama is running locally and "
                f"'{EMBEDDING_MODEL}' is installed. Retry indexing."
            )
    if workspace.index is not None:
        st.success(f"{workspace.index.file_count} documents · {workspace.index.chunk_count} chunks")
        for notice in workspace.index.notices:
            st.text(notice)
    elif key is not None:
        st.info("Index this selection before asking questions.")
    st.button("Clear workspace", on_click=clear_workspace, width="stretch")
    st.divider()
    st.subheader("Retrieval settings")
    k = st.slider("Retrieved chunks (k)", min_value=1, max_value=MAX_K, value=DEFAULT_K)
    st.caption(f"Answer model: {CHAT_MODEL}")
    st.caption(f"Embedding model: {EMBEDDING_MODEL}")
    st.caption("Vector store: session-local memory (cosine similarity)")
    st.divider()
    st.caption("Uploads and conversation are held in this session; they are not saved to a database.")

if workspace.index is None:
    st.info("Upload one or more documents and select Index documents to begin.")
    st.markdown("**Try asking:** What is the main argument? What evidence supports it? Explain a concept in these notes.")
else:
    st.markdown("**Ask a question about your documents.** Each question searches the indexed text independently.")
    for question, answer in workspace.history:
        with st.chat_message("user"):
            st.text(question)
        with st.chat_message("assistant"):
            show_answer(answer)

question = st.chat_input(
    "Ask about your documents", disabled=workspace.index is None,
    max_chars=MAX_QUESTION_CHARS,
)
if question and workspace.index is not None:
    with st.chat_message("user"):
        st.text(question)
    with st.chat_message("assistant"):
        report = live_progress()
        try:
            answer = workspace.ask(question, k=k, progress=report)
            report("Finished checking the answer.")
            show_answer(answer)
        except ValueError as exc:
            report("Question stopped.")
            st.error(str(exc))
        except Exception:
            report("Question failed.")
            st.error(
                f"Question failed. Check that Ollama and '{CHAT_MODEL}' are available locally, "
                "then try again."
            )
