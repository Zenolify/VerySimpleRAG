"""Exercise the upload, question and clear flow with Streamlit's AppTest."""

from pathlib import Path
import unittest
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

import document_rag as rag
from test_document_rag import KeywordEmbeddings, RecordingChat

APP = str(Path(__file__).resolve().parents[1] / "app.py")


class AppTests(unittest.TestCase):
    def test_upload_ask_replace_and_clear(self):
        with patch.object(rag, "local_embeddings", return_value=KeywordEmbeddings()), patch.object(
            rag, "local_chat", return_value=RecordingChat("Blue. [S1]")
        ):
            app = AppTest.from_file(APP, default_timeout=10).run()
            self.assertFalse(app.exception)
            self.assertTrue(app.chat_input[0].disabled)
            app.file_uploader[0].set_value([("notes.txt", b"The cyclamen is blue.", "text/plain")]).run()
            self.assertTrue(app.chat_input[0].disabled)
            app.button[0].click().run()
            self.assertFalse(app.exception)
            self.assertFalse(app.chat_input[0].disabled)
            app.chat_input[0].set_value("What colour is the cyclamen?").run()
            self.assertFalse(app.exception)
            self.assertEqual(len(app.session_state.workspace.history), 1)
            self.assertIn("Blue. [S1]", [item.value for item in app.text])
            self.assertIn("[S1] notes.txt", " ".join(item.value for item in app.text))
            app.file_uploader[0].set_value([("notes.txt", b"The marigold is orange.", "text/plain")]).run()
            self.assertTrue(app.chat_input[0].disabled)
            self.assertFalse(app.session_state.workspace.history)
            app.button[0].click().run()
            self.assertFalse(app.chat_input[0].disabled)
            app.button[1].click().run()
            self.assertTrue(app.chat_input[0].disabled)
            self.assertFalse(app.session_state.workspace.history)
            self.assertIsNone(app.session_state.workspace.index)
            self.assertFalse(app.file_uploader[0].value)

    def test_two_browser_sessions_have_independent_documents(self):
        with patch.object(rag, "local_embeddings", return_value=KeywordEmbeddings()), patch.object(
            rag, "local_chat", return_value=RecordingChat("A cited answer. [S1]")
        ):
            first = AppTest.from_file(APP, default_timeout=10).run()
            second = AppTest.from_file(APP, default_timeout=10).run()
            first.file_uploader[0].set_value([("first.txt", b"Cyclamen fact.", "text/plain")]).run()
            second.file_uploader[0].set_value([("second.txt", b"Marigold fact.", "text/plain")]).run()
            first.button[0].click().run()
            second.button[0].click().run()
            first.chat_input[0].set_value("What about marigold?").run()
            second.chat_input[0].set_value("What about cyclamen?").run()
            self.assertFalse(first.exception)
            self.assertFalse(second.exception)
            self.assertEqual(first.session_state.workspace.history[0][1].sources[0].filename, "first.txt")
            self.assertEqual(second.session_state.workspace.history[0][1].sources[0].filename, "second.txt")
            first.button[1].click().run()
            self.assertIsNone(first.session_state.workspace.index)
            self.assertIsNotNone(second.session_state.workspace.index)

    def test_index_failure_does_not_enable_chat(self):
        with patch.object(rag, "local_embeddings", side_effect=ConnectionError("offline")):
            app = AppTest.from_file(APP, default_timeout=10).run()
            app.file_uploader[0].set_value([("notes.txt", b"Test text", "text/plain")]).run()
            app.button[0].click().run()
            self.assertFalse(app.exception)
            self.assertTrue(app.chat_input[0].disabled)
            self.assertIsNone(app.session_state.workspace.index)
            self.assertTrue(any("Indexing failed" in item.value for item in app.error))


if __name__ == "__main__":
    unittest.main()
