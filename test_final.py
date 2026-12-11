import unittest
import sys
import types
from unittest.mock import patch
from test_upgrade import FakeSplitter, FakeIndex, FakeEmbedder, FakeClient
from rag_qa import TranscriptQA, NOT_FOUND

class FinalTests(unittest.TestCase):
    def engine(self, outputs):
        return TranscriptQA("Mirror forms a real image.|Image is enlarged.|Sound is a wave.",
                            embedder=FakeEmbedder(),client=FakeClient(outputs))

    def test_answer_review_corrects_draft(self):
        deps={"langchain_text_splitters":types.SimpleNamespace(RecursiveCharacterTextSplitter=FakeSplitter),
              "faiss":types.SimpleNamespace(IndexFlatIP=FakeIndex)}
        with patch.dict(sys.modules,deps):
            qa=self.engine(["Diminished [2].","Enlarged [2]."])
            answer,evidence=qa.answer("Mirror image size?")
            self.assertEqual(answer,"Enlarged [2].")
            self.assertIn("Image is enlarged",qa.client.calls[1]["messages"][1]["content"])

    def test_invalid_citation_abstains(self):
        deps={"langchain_text_splitters":types.SimpleNamespace(RecursiveCharacterTextSplitter=FakeSplitter),
              "faiss":types.SimpleNamespace(IndexFlatIP=FakeIndex)}
        with patch.dict(sys.modules,deps):
            qa=self.engine(["A fact [1].","A fact [99]."])
            self.assertEqual(qa.answer("Mirror?")[0],NOT_FOUND)
