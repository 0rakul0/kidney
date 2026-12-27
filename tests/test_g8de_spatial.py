"""Spatial heads preserve the original grid and never correct outside the ROI."""
import unittest
import numpy as np
import torch
from src.segmentation.experiments.g8_spatial_model import SpatialRefinement
from src.segmentation.experiments.g8_oracle import coverage

class SpatialTests(unittest.TestCase):
    def test_coverage_ceiling(self):
        y=np.array([[1,1,2,3,0]],np.uint8)
        k=np.array([[1,0,1,0,1]],bool)
        self.assertEqual(coverage(k,y),dict(class_1_recall_ceiling=.5,class_2_recall_ceiling=1.,class_3_recall_ceiling=0.))

    def check_spatial(self,device):
        x=torch.rand(1,3,29,37,device=device)
        x[:,2]=0
        x[:,2,3:25,4:32]=1
        z=torch.randn(1,4,29,37,device=device)
        aux=dict(binary=torch.randn_like(z),gates=torch.rand(1,4,4,5,device=device).softmax(1))
        g=torch.rand(1,7,29,37,device=device)
        counts=[]
        for stride in (8,4,2,1):
            module=SpatialRefinement(stride).to(device)
            counts.append(sum(p.numel() for p in module.parameters()))
            correction,binary=module(x,z,aux,g,[(29,37)])
            self.assertEqual(correction.shape,z.shape)
            self.assertEqual(binary.shape,z.shape)
            self.assertEqual(correction.count_nonzero().item(),0)
            self.assertEqual(binary.count_nonzero().item(),0)
            (correction.mean()+binary.mean()).backward()
            self.assertTrue(any(p.grad is not None and p.grad.abs().sum()>0 for p in module.heads.parameters()))
            with torch.no_grad():
                for head in module.heads:
                    head.bias.fill_(.5)
                correction,binary=module(x,z,aux,g,[(29,37)])
            for v in (correction,binary):
                self.assertTrue(torch.isfinite(v).all())
                self.assertEqual((v*(1-x[:,2:3])).count_nonzero().item(),0)
        self.assertEqual(len(set(counts)),1)

    def test_spatial_cpu(self):
        self.check_spatial("cpu")

    @unittest.skipUnless(torch.cuda.is_available(),"CUDA unavailable")
    def test_spatial_cuda(self):
        self.check_spatial("cuda")

if __name__=="__main__":
    unittest.main()
