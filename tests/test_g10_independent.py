import unittest
import numpy as np
from src.segmentation.experiments.g10_independent import VERSION, CLASSES, LANDMARKS, validate_review

class IndependentAnnotationTests(unittest.TestCase):
    def fixture(self):
        record=dict(id="case",image_sha256="example",height=20,width=20)
        review=dict(version=VERSION,id="case",image_sha256="example",status="reviewed_for_research",
                    reviewer="researcher",source="ai_assisted_independent",legacy_reference_used=False,
                    rim=[[[2,2],[17,2],[17,17],[2,17]]],
                    regions={name:[] for name in CLASSES},landmarks={name:None for name in LANDMARKS})
        review["regions"]["cortex_peripheral"]=[[[3,3],[6,3],[6,6],[3,6]]]
        review["regions"]["bertin"]=[[[8,3],[9,3],[9,7],[8,7]]]
        review["regions"]["parenchyma_unresolved"]=[[[11,11],[13,11],[13,13],[11,13]]]
        return record,review

    def test_unknown_preserved_and_cortex_union(self):
        r,v=self.fixture()
        rim,y,allowed=validate_review(r,v)
        self.assertEqual(y[0,0],0)
        self.assertEqual(allowed[0,0],1)
        self.assertEqual(y[10,10],255)
        self.assertEqual(allowed[10,10],0)
        self.assertEqual(allowed[4,4],2)
        self.assertEqual(allowed[4,8],2)
        self.assertEqual(allowed[12,12],6)
        self.assertTrue(rim[10,10])

    def test_reject_unapproved_legacy_or_overlap(self):
        r,v=self.fixture()
        v["status"]="proposal"
        with self.assertRaises(ValueError): validate_review(r,v)
        r,v=self.fixture()
        v["legacy_reference_used"]=True
        with self.assertRaises(ValueError): validate_review(r,v)
        r,v=self.fixture()
        v["regions"]["pyramids"]=v["regions"]["bertin"]
        with self.assertRaises(ValueError): validate_review(r,v)
        r,v=self.fixture()
        v["regions"]["cec"]=[[[0,0],[1,0],[1,1],[0,1]]]
        with self.assertRaises(ValueError): validate_review(r,v)

if __name__=="__main__":
    unittest.main()
