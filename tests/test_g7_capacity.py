"""Regression coverage for nested perception and wide cooperative experts."""
import unittest
from unittest.mock import patch
import torch
from torch import nn
from src.segmentation.experiments.g7_model import G7Family
from src.segmentation.experiments.g7_wide_model import G7WideFamily
from src.segmentation.experiments.g7_perception_extended import perception_maps

def sample(device="cpu"):
    x=torch.rand(1,3,32,40,device=device)
    x[:,2]=0
    x[:,2,3:29,4:36]=1
    return x

class CapacityTests(unittest.TestCase):
    def check_maps(self,device):
        x=sample(device)
        nine=perception_maps(x,9)
        sixteen=perception_maps(x,16)
        self.assertEqual(sixteen.shape,(1,16,32,40))
        self.assertEqual(sixteen.device,x.device)
        torch.testing.assert_close(nine,sixteen[:,:9],rtol=0,atol=0)
        self.assertTrue(torch.isfinite(sixteen).all())
        self.assertTrue(((sixteen>=0)&(sixteen<=1)).all())
        self.assertEqual((sixteen*(1-x[:,2:3])).count_nonzero().item(),0)
        x[:,2]=0
        self.assertEqual(perception_maps(x,16).count_nonzero().item(),0)

    def test_maps_cpu(self):
        self.check_maps("cpu")

    @unittest.skipUnless(torch.cuda.is_available(),"CUDA unavailable")
    def test_maps_cuda(self):
        self.check_maps("cuda")

    def check_model(self,device):
        x=sample(device)
        guide=torch.rand(1,7,32,40,device=device)
        z=torch.randn(1,4,32,40,device=device)
        f=torch.randn(1,128,4,5,device=device)
        e=torch.randn(1,4,5,4,5,device=device)
        gates=torch.randn(1,4,4,5,device=device).softmax(1)
        captured=(z,f,e,gates)
        for width,channels in ((64,9),(96,9),(64,16),(96,16),(128,16)):
            base=nn.Conv2d(3,4,1).to(device)
            net=G7WideFamily(base,width,channels).to(device)
            with patch("src.segmentation.experiments.g7_wide_model.capture",return_value=captured):
                out,aux=net(x,guide=guide,return_aux=True)
                torch.testing.assert_close(out,z,rtol=0,atol=0)
                self.assertEqual(aux["binary"].shape,(1,4,32,40))
                self.assertTrue(torch.isfinite(aux["peer_local"]).all())
                out.square().mean().backward()
                self.assertTrue(any(p.grad is not None and p.grad.abs().sum()>0 for p in net.heads.parameters()))
                self.assertTrue(all(p.grad is None for p in base.parameters()))
                with torch.no_grad():
                    net.heads[0].bias.fill_(1)
                _,aux=net(x,guide=guide,return_aux=True)
                self.assertEqual((aux["delta"]*(1-x[:,2:3])).count_nonzero().item(),0)
        legacy=G7Family(nn.Conv2d(3,4,1),64,True).to(device).eval()
        wide=G7WideFamily(nn.Conv2d(3,4,1),64,9).to(device).eval()
        wide.load_state_dict(legacy.state_dict(),strict=True)
        with torch.no_grad(), patch("src.segmentation.experiments.g7_model.capture",return_value=captured), patch("src.segmentation.experiments.g7_wide_model.capture",return_value=captured):
            legacy.heads[0].bias.fill_(.3)
            wide.load_state_dict(legacy.state_dict(),strict=True)
            torch.testing.assert_close(legacy(x,guide=guide),wide(x,guide=guide),rtol=0,atol=0)

    def test_models_cpu(self):
        self.check_model("cpu")

    @unittest.skipUnless(torch.cuda.is_available(),"CUDA unavailable")
    def test_models_cuda(self):
        self.check_model("cuda")

if __name__=="__main__":
    unittest.main()
