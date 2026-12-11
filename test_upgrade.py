"""Offline smoke tests: actual image filtering; fake RAG dependencies/API.
Run: python -m unittest -v test_upgrade
"""
import ast
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch
import cv2
import numpy as np
from filter_frames import diagram_quality, dedupe_images
from extract_diagrams import extract_diagrams_from_video
from rag_qa import TranscriptQA

def slide_image():
    img = np.full((480,640,3),245,np.uint8)
    for x,y in [(40,50),(230,50),(420,50),(40,240),(230,240),(420,240)]:
        cv2.rectangle(img,(x,y),(x+165,y+145),(25,25,25),2)
        cv2.putText(img,"Ray diagram",(x+5,y+23),cv2.FONT_HERSHEY_SIMPLEX,.5,(0,0,0),1)
        cv2.line(img,(x+10,y+45),(x+150,y+120),(0,0,0),2)
        cv2.line(img,(x+10,y+120),(x+150,y+45),(0,0,0),2)
        cv2.line(img,(x+80,y+35),(x+80,y+135),(0,0,0),2)
    return img

class FakeSplitter:
    def __init__(self, **kwargs):
        self.options = kwargs
    def split_text(self, text):
        return text.split("|")

class FakeIndex:
    def __init__(self, dimension):
        self.dimension = dimension
    def add(self, vectors):
        self.vectors = vectors
    def search(self, query, k):
        scores = query @ self.vectors.T
        ids = np.argsort(-scores, axis=1)[:, :k]
        return np.take_along_axis(scores, ids, axis=1), ids

class FakeEmbedder:
    def encode(self, texts, **kwargs):
        return np.array([[1,0] if "mirror" in t.lower() else [0,1] for t in texts],
                        dtype=np.float32)

class FakeClient:
    def __init__(self, outputs):
        self.outputs = iter(outputs)
        self.calls = []
        self.chat = types.SimpleNamespace(completions=types.SimpleNamespace(create=self.create))
    def create(self, **kwargs):
        self.calls.append(kwargs)
        return types.SimpleNamespace(choices=[types.SimpleNamespace(
            message=types.SimpleNamespace(content=next(self.outputs)))])

class UpgradeTests(unittest.TestCase):
    def test_python_syntax(self):
        for f in Path(__file__).parent.glob("*.py"):
            ast.parse(f.read_text(encoding="utf-8"))

    def test_blank_transcript(self):
        with self.assertRaises(ValueError):
            TranscriptQA("   ")

    def test_rag_retrieval_and_followup(self):
        dependencies = {
            "langchain_text_splitters": types.SimpleNamespace(RecursiveCharacterTextSplitter=FakeSplitter),
            "faiss": types.SimpleNamespace(IndexFlatIP=FakeIndex),
        }
        client = FakeClient(["Real image [1].", "Real image [1].", "What is the mirror image size?", "Same size [1].", "Same size [1]."])
        with patch.dict(sys.modules, dependencies):
            engine = TranscriptQA("Mirror forms a real image of the same size.|Sound is a wave.",
                                  embedder=FakeEmbedder(), client=client)
            self.assertEqual(engine.retrieve("mirror", top_k=1)[0]["id"], 1)
            answer, evidence = engine.answer("What image does the mirror form?")
            self.assertIn("[1]", answer)
            self.assertIn("Mirror forms", client.calls[0]["messages"][1]["content"])
            self.assertEqual(evidence[0]["id"], 1)
            reply, _ = engine.answer("And its size?", [
                {"role":"user","content":"What image does the mirror form?"},
                {"role":"assistant","content":answer}])
            self.assertEqual(reply, "Same size [1].")
            self.assertIn("standalone search query", client.calls[2]["messages"][0]["content"])
            self.assertIn("What is the mirror image size?", client.calls[3]["messages"][1]["content"])

    def test_visual_filter(self):
        slide = slide_image()
        occluded = slide.copy()
        cv2.rectangle(occluded,(260,300),(380,479),(110,110,110),-1)
        other = 255-slide
        blank = np.full_like(slide,120)
        self.assertGreater(diagram_quality(slide),0)
        self.assertEqual(diagram_quality(blank),0)
        with tempfile.TemporaryDirectory() as directory:
            paths = []
            for i, img in enumerate([slide,slide,occluded,other,blank]):
                p = str(Path(directory)/f"frame_{i}.jpg")
                self.assertTrue(cv2.imwrite(p,img))
                paths.append(p)
            self.assertEqual(dedupe_images(paths),[paths[0],paths[3]])

    def test_video_extraction(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            file = str(base/"synthetic.avi")
            writer = cv2.VideoWriter(file,cv2.VideoWriter_fourcc(*"MJPG"),2,(640,480))
            if not writer.isOpened():
                self.skipTest("MJPG video encoder unavailable")
            for frame in [slide_image()]*4:
                writer.write(frame)
            writer.release()
            paths = extract_diagrams_from_video(file,str(base/"raw"),str(base/"final"),0.5)
            self.assertGreater(len(paths),0)
            self.assertTrue(all(Path(p).is_file() for p in paths))

if __name__ == "__main__":
    unittest.main()
