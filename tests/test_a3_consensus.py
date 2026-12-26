"""Regression tests for conservative A1/A2 initialization."""
import unittest
import numpy as np
from src.segmentation.experiments.a3_consensus import converge, unresolved, panel

class ConsensusTests(unittest.TestCase):
    def test_agreement_and_disagreement(self):
        a=np.array([[0,1,2,3,0],[0,1,2,3,1]],dtype=np.uint8)
        b=np.array([[0,1,3,3,0],[0,1,2,3,0]],dtype=np.uint8)
        ca=a>0
        cb=b>0
        labels,cap,disputed,paired=converge(a,ca,b,cb)
        self.assertTrue(paired)
        np.testing.assert_array_equal(labels,[[0,1,0,3,0],[0,1,2,3,0]])
        self.assertEqual(int(disputed.sum()),2)
        self.assertEqual(int(unresolved(labels,cap,disputed).sum()),2)
        labels[0,2]=2
        cap[1,4]=False
        self.assertFalse(unresolved(labels,cap,disputed).any())
        self.assertEqual(panel(a*40,a,b,labels,disputed,True).shape,(38,15,3))

    def test_missing_reader_is_not_consensus(self):
        a=np.array([[1,2,3]],dtype=np.uint8)
        b=np.array([[1,0,0]],dtype=np.uint8)
        labels,cap,disputed,paired=converge(a,a>0,b,b>0)
        self.assertFalse(paired)
        np.testing.assert_array_equal(labels,a)
        self.assertFalse(disputed.any())

    def test_invalid_geometry(self):
        a=np.array([[1,2,3]],dtype=np.uint8)
        with self.assertRaises(ValueError):
            converge(a,a>0,a[:,:2],a[:,:2]>0)
        with self.assertRaises(ValueError):
            converge(a,a==0,a,a>0)

if __name__=="__main__":
    unittest.main()
