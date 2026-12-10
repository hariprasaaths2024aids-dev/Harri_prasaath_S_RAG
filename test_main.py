import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import faiss
import numpy as np
from streamlit.testing.v1 import AppTest

from main import KnowledgeIndex, build_index, chunk_text, retrieve


class RagAppTests(unittest.TestCase):
    def test_chunk_text_handles_empty_and_overlapping_content(self):
        self.assertEqual(chunk_text(" \n "), [])

        words = [f"word{number}" for number in range(500)]
        chunks = chunk_text(" ".join(words))

        self.assertEqual(len(chunks), 3)
        self.assertEqual(chunks[0].split()[-40:], chunks[1].split()[:40])

    @patch("main.embed_texts")
    def test_build_index_uses_faiss_and_preserves_source_name(self, embed_texts):
        embed_texts.return_value = np.asarray([[1, 0]], dtype=np.float32)

        knowledge = build_index(Mock(), "notes.txt", "A useful local text file.")

        self.assertEqual(knowledge.filename, "notes.txt")
        self.assertEqual(knowledge.chunks, ["A useful local text file."])
        self.assertEqual(knowledge.vectors.ntotal, 1)

    @patch("main.embed_texts")
    def test_retrieve_returns_faiss_selected_chunks(self, embed_texts):
        embed_texts.side_effect = [
            np.asarray([[1, 0]], dtype=np.float32),
        ]
        knowledge = KnowledgeIndex(
            filename="notes.txt",
            chunks=["First source fact.", "Second unrelated fact."],
            vectors=faiss.IndexFlatIP(2),
        )
        vectors = np.asarray([[1, 0], [0, 1]], dtype=np.float32)
        knowledge.vectors.add(vectors)

        results = retrieve(Mock(), knowledge, "first fact")

        self.assertEqual(results[0], "First source fact.")

    def test_empty_question_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "Enter a question"):
            retrieve(Mock(), KnowledgeIndex("empty", [], faiss.IndexFlatIP(2)), "  ")

    def test_app_does_not_render_a_text_file_uploader(self):
        index = faiss.IndexFlatIP(2)
        index.add(np.asarray([[1, 0]], dtype=np.float32))
        app = AppTest.from_file(str(Path(__file__).with_name("main.py")))
        app.session_state["knowledge_index"] = KnowledgeIndex(
            "hari-profile.txt",
            ["A sample text chunk."],
            index,
        )

        app.run(timeout=30)

        self.assertEqual(app.exception, [])
        self.assertEqual(app.file_uploader, [])


if __name__ == "__main__":
    unittest.main()
