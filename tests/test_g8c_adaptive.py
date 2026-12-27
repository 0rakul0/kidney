"""Regression coverage: real graph capture, selective unfreezing and checkpoint state."""
import unittest
import torch
from torch import nn
import torch.nn.functional as F
from src.segmentation.experiments.g8_adaptive_model import G8AdaptiveFamily, ARMS

class TinyEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem=nn.Conv2d(3,128,1)
        self.views=nn.ModuleList([nn.Module() for _ in range(2)])
        for view in self.views:
            view.stages=nn.Sequential(*(nn.Conv2d(128,128,1) for _ in range(4)))
        self.swin=nn.Module()
        self.swin.layers=nn.Sequential(*(nn.Conv2d(128,128,1) for _ in range(4)))
        self.router=nn.Conv2d(128,4,1)
        self.experts=nn.ModuleList(nn.Conv2d(128,5,1) for _ in range(4))
        self.decode=nn.Conv2d(128,4,1)

class TinyGuided(nn.Module):
    def __init__(self):
        super().__init__()
        self.base=nn.Module()
        self.base.encoder=TinyEncoder()

    def forward(self,x,sizes=None,return_aux=False,*,guide):
        enc=self.base.encoder
        stem=enc.stem(F.avg_pool2d(x,8))
        fused=stem+sum(v.stages(stem) for v in enc.views)+enc.swin.layers(stem)
        gates=enc.router(fused).softmax(1)
        experts=torch.stack([branch(fused) for branch in enc.experts],1)
        z=enc.decode(fused)+(gates[:,:,None]*experts[:,:,:4]).sum(1)
        z=F.interpolate(z,size=x.shape[-2:],mode="bilinear",align_corners=False)
        return (z,{"gates":gates}) if return_aux else z

class AdaptiveTests(unittest.TestCase):
    def check_arm(self,base,arm,device):
        torch.manual_seed(42)
        net=G8AdaptiveFamily(base,arm).to(device)
        x=torch.rand(1,3,32,40,device=device)
        x[:,2]=1
        guide=torch.rand(1,7,32,40,device=device)
        net.eval()
        with torch.no_grad():
            z=net(x,guide=guide)
            reference=net.base(x,guide=guide)
            torch.testing.assert_close(z,reference,rtol=0,atol=0)
        old=net.trainable_state()
        groups=net.optimizer_groups()
        self.assertEqual([g["name"] for g in groups],["adapter",*ARMS[arm]])
        self.assertEqual(groups[0]["lr"],3e-4)
        self.assertTrue(all(g["lr"]==3e-5 for g in groups[1:]))
        net.train()
        self.assertFalse(net.base.training)
        self.assertTrue(net.heads.training)
        opt=torch.optim.AdamW(groups)
        opt.zero_grad(set_to_none=True)
        z,aux=net(x,guide=guide,return_aux=True)
        (z.square().mean()+.1*aux["binary"].square().mean()).backward()
        for group in groups:
            self.assertTrue(any(p.grad is not None and p.grad.abs().sum()>0 for p in group["params"]),group["name"])
        self.assertTrue(all(p.grad is None for p in net.parameters() if not p.requires_grad))
        opt.step()
        new=net.trainable_state()
        self.assertEqual(set(new),net.checkpoint_keys())
        for name in ARMS[arm]:
            prefix="base.base.encoder."+name+"."
            self.assertTrue(any(not torch.equal(old[k],v) for k,v in new.items() if k.startswith(prefix)),name)
        net.restore_trainable(old)
        for key,v in net.trainable_state().items():
            torch.testing.assert_close(v,old[key],rtol=0,atol=0)
        net.eval()
        with torch.no_grad():
            torch.testing.assert_close(net(x,guide=guide),reference,rtol=0,atol=0)

    def test_all_arms_cpu(self):
        for arm in ARMS:
            with self.subTest(arm=arm):
                self.check_arm(TinyGuided(),arm,"cpu")

    @unittest.skipUnless(torch.cuda.is_available(),"CUDA unavailable")
    def test_real_g3b_cuda(self):
        from src.segmentation.experiments.family_f import FamilyF
        from src.segmentation.experiments.anatomical_fusion import GuidedFamily
        self.check_arm(GuidedFamily(FamilyF(8),"G3b",.5),"G8c4","cuda")

if __name__=="__main__":
    unittest.main()
