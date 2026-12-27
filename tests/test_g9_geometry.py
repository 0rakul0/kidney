"""Synthetic tests: geometry, anatomical complement, and missing evidence."""
import unittest
import numpy as np
from src.segmentation.experiments.g9_geometry import (
    MARGINS,expanded_support,overlap_counts,complement,independent_complement,
    conservative_cortex,capsule_audit)

class G9GeometryTests(unittest.TestCase):
    def test_margin_monotonic_and_empty(self):
        k=np.zeros((60,80),bool)
        k[20:40,20:60]=True
        old=k
        for margin in MARGINS:
            new,radius=expanded_support(k,margin)
            self.assertFalse((old&~new).any())
            self.assertEqual(radius,int(np.ceil(20*margin/100)))
            old=new
        self.assertFalse(expanded_support(np.zeros_like(k),15)[0].any())

    def test_complement_is_not_known_cortex(self):
        k=np.ones((1,5),bool)
        y=np.array([[1,2,3,0,0]],np.uint8)
        residual=complement(k,y==2,y==3)
        np.testing.assert_array_equal(residual,[[1,2,3,1,1]])
        counts=overlap_counts(residual==1,y==1)
        self.assertEqual(counts["fp"],2)
        known=y>0
        counts=overlap_counts(residual==1,y==1,known)
        self.assertEqual(counts["fp"],0)
        self.assertEqual(int(((residual==1)&~known).sum()),2)

    def test_independent_and_selective(self):
        k=np.array([[1,1,1,1,0]],bool)
        p=np.array([[[.9,.9,.1,.1,.9]],[[.1,.8,.8,.1,.9]],
                    [[.1,.8,.1,.1,.9]],[[.1,.1,.1,.1,.1]]],np.float32)
        y=independent_complement(k,p)
        np.testing.assert_array_equal(y,[[1,3,2,1,0]])
        direct=np.array([[1,1,2,1,0]],np.uint8)
        np.testing.assert_array_equal(conservative_cortex(k,direct,y,p),[[1,0,0,0,0]])

    def test_coverage(self):
        k=np.array([[1,0,0,0,0]],bool)
        support=np.array([[1,1,1,0,0]],bool)
        cap=np.array([[1,1,0,1,0]],bool)
        y=np.array([[1,1,0,2,0]],np.uint8)
        a=capsule_audit(k,support,y,cap)
        self.assertEqual(a["class_1_recovered"],1)
        self.assertEqual(a["class_1_recall_ceiling"],1.)
        self.assertEqual(a["class_2_recall_ceiling"],0.)
        self.assertIsNone(a["class_3_recall_ceiling"])
        self.assertEqual(a["added_outside_manual"],1)

if __name__=="__main__":
    unittest.main()
