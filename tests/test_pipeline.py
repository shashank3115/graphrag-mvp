import tempfile
import unittest
from pathlib import Path

from graphrag_project.config import GraphRAGConfig
from graphrag_project.pipeline import GraphRAGPipeline
from graphrag_project.storage import load_index, save_index


class PipelineTests(unittest.TestCase):
    def test_index_and_answer_offline(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            corpus_dir = Path(temp_dir) / "corpus"
            corpus_dir.mkdir()
            (corpus_dir / "doc1.txt").write_text(
                "OpenAI Research met the European Commission to discuss AI governance.",
                encoding="utf-8",
            )
            (corpus_dir / "doc2.txt").write_text(
                "Mercy General Hospital worked with MedVision Analytics on clinical workflows.",
                encoding="utf-8",
            )

            pipeline = GraphRAGPipeline(config=GraphRAGConfig(), llm_client=None)
            index = pipeline.index_directory(str(corpus_dir))

            self.assertGreaterEqual(len(index.documents), 2)
            self.assertGreater(len(index.nodes), 0)
            self.assertGreater(len(index.communities), 0)

            output_path = Path(temp_dir) / "index.json"
            save_index(index, str(output_path))
            loaded = load_index(str(output_path))
            answer = pipeline.answer(loaded, "What themes appear across the documents?")

            self.assertTrue(answer)
            self.assertIn("Answering:", answer)


if __name__ == "__main__":
    unittest.main()
