"""Regression tests for independent Curadoria Web editing without legacy data."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from curadoria_web.anatomy_workspace import AnatomyWorkspace
from src.segmentation.experiments import g10_independent as g

class WorkspaceTests(unittest.TestCase):
    def test_draft_review_revision_and_invalidation(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            key="anat_demo"
            r=dict(id=key,image_sha256="example",width=30,height=30)
            w=AnatomyWorkspace(root)
            with patch.object(w,"record",return_value=r),patch.object(w,"image",return_value=None):
                data=w.item(key)
                v=data["annotation"]
                v["reviewer"]="researcher"
                v["rim"]=[[[2,2],[25,2],[25,25],[2,25]]]
                v["regions"]["bertin"]=[[[4,4],[7,4],[7,7],[4,7]]]
                v["orientations"]=[[[9,9],[12,12]]]
                body=dict(annotation=v,revision=data["revision"],approve=False)
                saved=w.save(key,body)
                self.assertEqual(saved["annotation"]["status"],"draft")
                self.assertFalse((root/"reviews"/(key+".json")).exists())
                with self.assertRaises(ValueError):
                    w.save(key,body)
                body.update(revision=saved["revision"],approve=True,confirmed=False)
                with self.assertRaises(ValueError):
                    w.save(key,body)
                body["confirmed"]=True
                reviewed=w.save(key,body)
                self.assertEqual(reviewed["annotation"]["status"],"reviewed_for_research")
                self.assertTrue((root/"reviews"/(key+".json")).is_file())
                body.update(revision=reviewed["revision"],approve=False)
                w.save(key,body)
                self.assertFalse((root/"reviews"/(key+".json")).exists())
                self.assertTrue(list((root/"history"/key).glob("*.json")))

    def test_abstention_and_overlaps_not_approved(self):
        with tempfile.TemporaryDirectory() as folder:
            w=AnatomyWorkspace(folder)
            key="anat_demo"
            r=dict(id=key,image_sha256="example",width=30,height=30)
            with patch.object(w,"record",return_value=r),patch.object(w,"image",return_value=None):
                data=w.item(key)
                v=data["annotation"]
                v["reviewer"]="researcher"
                body=dict(annotation=v,revision=data["revision"],approve=True,confirmed=True)
                with self.assertRaises(ValueError):
                    w.save(key,body)
                v["rim"]=[[[2,2],[25,2],[25,25],[2,25]]]
                p=[[[4,4],[7,4],[7,7],[4,7]]]
                v["regions"]["bertin"]=p
                v["regions"]["pyramids"]=p
                with self.assertRaises(ValueError):
                    w.save(key,body)
                self.assertFalse((Path(folder)/"reviews"/(key+".json")).exists())

if __name__=="__main__":
    unittest.main()
