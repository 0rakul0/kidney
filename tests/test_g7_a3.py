"""CPU regression tests for the isolated G7 adapter and A3 storage."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
from torch import nn
from src.segmentation.experiments.g7_perception import perception_maps
from src.segmentation.experiments.g7_model import G7Family
from src.segmentation.experiments.a3_review import save_review, load_review


def inputs():
    x=torch.rand(1,3,32,40)
    x[:,2]=0
    x[:,2,4:28,5:35]=1
    return x


class G7Tests(unittest.TestCase):
    def test_maps(self):
        x=inputs()
        p=perception_maps(x)
        self.assertEqual(tuple(p.shape),(1,9,32,40))
        self.assertTrue(torch.isfinite(p).all())
        self.assertTrue((p[:,:,0]==0).all())
        y=x.clone()
        y[:,0][x[:,2]==0]=123
        torch.testing.assert_close(p,perception_maps(y),rtol=0,atol=0)
        x[:,2]=0
        self.assertEqual(perception_maps(x).count_nonzero().item(),0)

    def test_adapter(self):
        torch.manual_seed(42)
        x=inputs()
        guide=torch.rand(1,7,32,40)
        for width in (32,64):
            base=nn.Conv2d(3,4,1)
            net=G7Family(base,width)
            z=torch.randn(1,4,32,40)
            f=torch.randn(1,128,4,5)
            e=torch.randn(1,4,5,4,5)
            gates=torch.randn(1,4,4,5).softmax(1)
            with patch("src.segmentation.experiments.g7_model.capture",return_value=(z,f,e,gates)):
                actual,aux=net(x,guide=guide,return_aux=True)
                torch.testing.assert_close(actual,z,rtol=0,atol=0)
                self.assertEqual(tuple(aux["binary"].shape),(1,4,32,40))
                actual.square().mean().backward()
                self.assertTrue(any(p.grad is not None and p.grad.abs().sum()>0 for p in net.heads.parameters()))
                self.assertTrue(all(p.grad is None for p in base.parameters()))
                with torch.no_grad():
                    net.heads[0].bias.fill_(1)
                actual,aux=net(x,guide=guide,return_aux=True)
                self.assertTrue((aux["delta"]*(1-x[:,2:3])==0).all())

    def test_review_storage(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            image=np.zeros((8,9),np.uint8)
            a=image.copy()
            y=a.copy(); y[1:4,2:5]=1
            save_review(root,"sample.png",image,a,y,"A3")
            np.testing.assert_array_equal(load_review(root,"sample.png",image,a),y)
            y[0,0]=2
            save_review(root,"sample.png",image,a,y,"A3")
            self.assertEqual(len(list((root/"history"/"sample.png").glob("*.npz"))),1)
            with self.assertRaises(ValueError):
                load_review(root,"sample.png",image+1,a)
            with self.assertRaises(ValueError):
                save_review(root,"../bad.png",image,a,y,"A3")


if __name__=="__main__":
    unittest.main()
