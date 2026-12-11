import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import cv2
from test_upgrade import slide_image
from visual_selector import select_visuals

class MockVision:
    def __init__(self, responses):
        self.responses=iter(responses)
        self.chat=SimpleNamespace(completions=SimpleNamespace(create=self.create))
    def create(self, **kwargs):
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(
            content=json.dumps({"items":next(self.responses)})))])

def item(i,key,quality=80,duplicate=None):
    return {"id":i,"key":key,"box":[30,40,970,960],"quality":quality,"duplicate_of":duplicate}

class VisionTests(unittest.TestCase):
    def test_semantic_rejection_and_replacement(self):
        with tempfile.TemporaryDirectory() as d:
            paths=[]
            for i in range(10):
                p=str(Path(d)/f"frame_{i}.jpg")
                img=slide_image()
                cv2.putText(img,str(i),(20,450),cv2.FONT_HERSHEY_SIMPLEX,2,(0,0,0),3)
                cv2.imwrite(p,img)
                paths.append(p)
            client=MockVision([[item(0,"flowchart A"),item(2,"flowchart B"),item(3,"clothes",10)],
                               [], [item(2,"flowchart A",95),item(3,"flowchart C")],
                               [{"id":1}], []])
            result=select_visuals(paths,str(Path(d)/"out"),client)
            self.assertEqual(len(result),3)
            self.assertTrue(any("frame_8_visual" in p for p in result))
            self.assertFalse(any("frame_0_visual" in p for p in result))
            self.assertTrue(all(Path(p).is_file() for p in result))

    def test_no_visuals(self):
        with tempfile.TemporaryDirectory() as d:
            p=str(Path(d)/"frame_0.jpg")
            cv2.imwrite(p,slide_image())
            self.assertEqual(select_visuals([p],str(Path(d)/"out"),MockVision([[]])),[])

    def test_api_failure_falls_back(self):
        import os
        from extract_diagrams import extract_diagrams_from_video
        with tempfile.TemporaryDirectory() as d:
            base=Path(d)
            video=str(base/"test.avi")
            writer=cv2.VideoWriter(video,cv2.VideoWriter_fourcc(*"MJPG"),2,(640,480))
            if not writer.isOpened():
                self.skipTest("MJPG unavailable")
            for _ in range(4):
                writer.write(slide_image())
            writer.release()
            with patch.dict(os.environ,{"OPENAI_API_KEY":"test","DIAGRAM_VISION":"1"}):
                with patch("extract_diagrams.select_visuals",side_effect=RuntimeError("mock failure")):
                    with self.assertWarns(RuntimeWarning):
                        result=extract_diagrams_from_video(video,str(base/"raw"),str(base/"out"),.5)
            self.assertEqual(len(result),1)
            self.assertTrue(Path(result[0]).is_file())
