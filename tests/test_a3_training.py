"""A3 agreement must never label uncertainty as background."""
import unittest
import numpy as np
from src.segmentation.experiments.a3_training import training_target,IGNORE

class A3TrainingTests(unittest.TestCase):
    def test_agreement_and_unknown(self):
        a=np.array([[0,1,2,3,0,1,0]],np.uint8)
        b=np.array([[0,1,3,3,0,1,2]],np.uint8)
        ca=np.array([[0,1,1,1,1,1,0]],bool)
        cb=np.array([[0,1,1,1,1,1,1]],bool)
        kidney=np.array([[1,1,1,1,1,0,1]],bool)
        y,audit=training_target(a,ca,b,cb,kidney,np.s_[:,:])
        np.testing.assert_array_equal(y,[[0,1,IGNORE,3,IGNORE,IGNORE,IGNORE]])
        self.assertEqual(audit["paired"],1)
        self.assertEqual(audit["ignored_roi_pixels"],4)
        self.assertEqual(audit["missed_known_foreground"],1)

    def test_single_reader_fallback(self):
        a=np.array([[1,2,3,0,0]],np.uint8)
        b=np.array([[1,0,0,0,0]],np.uint8)
        ca=np.array([[1,1,1,1,0]],bool)
        y,audit=training_target(a,ca,b,b>0,np.ones_like(ca),np.s_[:,:])
        self.assertEqual(audit["reference"],"A1_fallback")
        np.testing.assert_array_equal(y,[[1,2,3,IGNORE,0]])

if __name__=="__main__":
    unittest.main()
