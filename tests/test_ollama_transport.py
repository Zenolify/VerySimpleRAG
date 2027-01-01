"""Verify the real LangChain Ollama adapters against a disposable loopback stub."""

import json
import os
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest.mock import patch

import document_rag as rag
from test_document_rag import KeywordEmbeddings


class OllamaTransportTests(unittest.TestCase):
    def test_local_embedding_and_chat_requests(self):
        calls = []

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                data = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                calls.append((self.path, data))
                if self.path == "/api/embed":
                    response = {
                        "model": data["model"],
                        "embeddings": [KeywordEmbeddings.vector(text) for text in data["input"]],
                    }
                elif self.path == "/api/chat":
                    response = {
                        "model": data["model"], "done": True, "done_reason": "stop",
                        "message": {"role": "assistant", "content": "It is blue. [S1]"},
                    }
                else:
                    self.send_error(404)
                    return
                body = (json.dumps(response) + "\n").encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/x-ndjson" if data.get("stream") else "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
            worker = threading.Thread(target=server.serve_forever, daemon=True)
            worker.start()
            try:
                # ollama imports a default client that reads proxy settings.
                # Keep this test local rather than inheriting CI proxy settings.
                with patch.dict(os.environ, {
                    "ALL_PROXY": "", "all_proxy": "", "HTTP_PROXY": "", "http_proxy": "",
                    "HTTPS_PROXY": "", "https_proxy": "", "LANGSMITH_TRACING": "false",
                    "LANGCHAIN_TRACING_V2": "false",
                }), patch.object(rag, "OLLAMA_URL", f"http://127.0.0.1:{server.server_port}"):
                    index = rag.build_index([rag.Upload("fixture.txt", b"The cyclamen is blue.")])
                    answer = rag.ask_question(index, "What colour is the cyclamen?")
            finally:
                server.shutdown()
                worker.join(timeout=5)

        self.assertEqual(answer.text, "It is blue. [S1]")
        self.assertEqual([path for path, _ in calls], ["/api/embed", "/api/embed", "/api/chat"])
        self.assertEqual(calls[0][1]["model"], rag.EMBEDDING_MODEL)
        self.assertEqual(calls[1][1]["model"], rag.EMBEDDING_MODEL)
        self.assertEqual(calls[2][1]["model"], rag.CHAT_MODEL)
        self.assertEqual(calls[0][1]["input"], ["The cyclamen is blue."])
        self.assertEqual(
            json.loads(calls[2][1]["messages"][-1]["content"])["evidence"][0]["text"],
            "The cyclamen is blue.",
        )


if __name__ == "__main__":
    unittest.main()
