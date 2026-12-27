import unittest
import numpy as np
import torch
from src.segmentation.experiments.g10_partial_anatomy import (
    partial_targets, partial_nll, review_override,
    BACKGROUND,CORTEX,MEDULLA,CEC,PARENCHYMA,UNKNOWN)

class G10Tests(unittest.TestCase):
    def test_shared_bias_is_not_fixed_by_consensus(self):
        a=np.array([[0,1,2,3,1,2,0,2,0]],np.uint8)
        b=np.array([[0,1,2,3,2,3,0,0,0]],np.uint8)
        ca=np.array([[0,1,1,1,1,1,1,1,0]],bool)
        cb=np.array([[0,1,1,1,1,1,1,0,1]],bool)
        y=partial_targets(a,ca,b,cb,True)
        np.testing.assert_array_equal(y,[[BACKGROUND,CORTEX,PARENCHYMA,CEC,PARENCHYMA,UNKNOWN,UNKNOWN,UNKNOWN,UNKNOWN]])
        legacy=partial_targets(a,ca,b,cb,True,legacy_medulla_ambiguous=False)
        self.assertEqual(legacy[0,2],MEDULLA)
        self.assertEqual(legacy[0,4],PARENCHYMA)

    def test_unpaired_and_review(self):
        a=np.array([[0,1,2,3,0]],np.uint8)
        k=np.array([[0,1,1,1,1]],bool)
        y=partial_targets(a,k,np.zeros_like(a),np.zeros_like(k),False)
        np.testing.assert_array_equal(y,[[BACKGROUND,CORTEX,PARENCHYMA,CEC,UNKNOWN]])
        r=np.array([[0,0,2,0,0]],np.uint8)
        self.assertEqual(review_override(y,r)[0,2],MEDULLA)
        r[0,3]=1
        with self.assertRaises(ValueError):
            review_override(y,r)

    def check_loss(self,device):
        p=torch.tensor([[[[.1,.1,.1]],[[.2,.6,.2]],[[.6,.2,.6]],[[.1,.1,.1]]]],device=device)
        z=p.log().requires_grad_()
        allowed=torch.tensor([[[PARENCHYMA,PARENCHYMA,UNKNOWN]]],device=device)
        loss=partial_nll(z,allowed)
        torch.testing.assert_close(loss,-torch.tensor(.8,device=device).log())
        loss.backward()
        self.assertTrue(torch.isfinite(z.grad).all())
        self.assertEqual(z.grad[...,2].count_nonzero().item(),0)
        swapped=z.detach()[:,[0,2,1,3]]
        torch.testing.assert_close(partial_nll(swapped,allowed),loss.detach())
        all_unknown=torch.zeros_like(allowed)
        self.assertEqual(partial_nll(z,all_unknown).item(),0.)

    def test_loss_cpu(self):
        self.check_loss("cpu")

    @unittest.skipUnless(torch.cuda.is_available(),"CUDA unavailable")
    def test_loss_cuda(self):
        self.check_loss("cuda")

if __name__=="__main__":
    unittest.main()
