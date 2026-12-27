"""Synthetic regression tests for confidence-weighted supervision."""
import unittest
import numpy as np
import torch
from src.segmentation.experiments.g8_supervision import targets, weighted_losses

class G8Tests(unittest.TestCase):
    def test_consensus_and_disagreement(self):
        a=np.array([[0,1,2,3,0,1,0,1]],np.uint8)
        b=np.array([[0,1,3,3,0,1,2,0]],np.uint8)
        ca=np.array([[0,1,1,1,1,1,0,1]],bool)
        cb=np.array([[0,1,1,1,1,1,1,1]],bool)
        k=np.array([[1,1,1,1,1,0,1,1]],bool)
        (left,right,w),stats=targets(a,ca,b,cb,k,np.s_[:,:])
        np.testing.assert_array_equal(left,[[0,1,2,3,0,0,0,0]])
        np.testing.assert_array_equal(right,[[0,1,3,3,0,0,0,0]])
        np.testing.assert_array_equal(w,[[1,1,.5,1,0,0,0,0]])
        self.assertEqual(stats["soft_foreground"],1)
        self.assertEqual(stats["effective_class_2"],.25)
        self.assertEqual(stats["effective_class_3"],1.25)

    def test_incomplete_second_reader(self):
        a=np.array([[1,2,3,0,0]],np.uint8)
        b=np.array([[1,0,0,0,0]],np.uint8)
        ca=np.array([[1,1,1,1,0]],bool)
        (left,right,w),stats=targets(a,ca,b,b>0,np.ones_like(ca),np.s_[:,:])
        np.testing.assert_array_equal(left,right)
        np.testing.assert_array_equal(w,[[1,1,1,0,1]])
        self.assertEqual(stats["reference"],"A1_fallback")

    def check_losses(self,device):
        a=torch.tensor([[[1,2,3,0],[1,2,3,0],[1,2,3,0]]],device=device)
        b=a.clone()
        b[0,1,0]=2
        confidence=torch.ones(a.shape,device=device)
        confidence[0,1,0]=.5
        confidence[0,1,1]=0
        valid=torch.ones_like(a,dtype=torch.bool)
        valid[0,0,3]=False
        z=torch.randn(1,4,3,4,device=device,requires_grad=True)
        logits=torch.randn_like(z,requires_grad=True)
        aux={"binary":logits}
        seg,expert=weighted_losses(z,aux,a,b,confidence,valid,1.)
        swap=weighted_losses(z,aux,b,a,confidence,valid,1.)
        torch.testing.assert_close(seg,swap[0])
        torch.testing.assert_close(expert,swap[1])
        loss=seg+.1*expert
        loss.backward()
        self.assertTrue(torch.isfinite(z.grad).all())
        self.assertTrue(torch.isfinite(logits.grad).all())
        ignored=(confidence==0)|~valid
        self.assertEqual((z.grad*ignored[:,None]).count_nonzero().item(),0)
        self.assertEqual((logits.grad*ignored[:,None]).count_nonzero().item(),0)
        zero=weighted_losses(z,aux,a,b,torch.zeros_like(confidence),valid,2.)
        self.assertEqual(float(zero[0]),0.)
        self.assertEqual(float(zero[1]),0.)
        balanced=weighted_losses(z,aux,a,b,confidence,valid,2.)
        self.assertTrue(all(torch.isfinite(v) for v in balanced))

    def test_losses_cpu(self):
        self.check_losses("cpu")

    @unittest.skipUnless(torch.cuda.is_available(),"CUDA unavailable")
    def test_losses_cuda(self):
        self.check_losses("cuda")

if __name__=="__main__":
    unittest.main()
