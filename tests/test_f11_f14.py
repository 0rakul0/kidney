import unittest
from importlib.util import find_spec
import torch


@unittest.skipUnless(find_spec("timm"),"Requires family F environment")
class CortexTests(unittest.TestCase):
    def test_distance(self):
        from src.segmentation.experiments.cortex_trials import distance_map
        x=torch.zeros(4,9,9,dtype=torch.uint8)
        x[2,1:8,1:8]=255
        x[3,1:8,1:8]=1
        x[3,4,4]=2
        b=x[3].clone()
        b[4,2]=2
        ref=distance_map(x,b)
        self.assertAlmostEqual(ref[0,4,2].item(),4/7)
        self.assertEqual(ref[1,4,2].item(),.5)
        self.assertEqual(ref[1,4,4].item(),0)
        flipped=distance_map(x.flip(2),b.flip(1))
        torch.testing.assert_close(ref.flip(2),flipped)

    def test_padding(self):
        from src.segmentation.experiments.cortex_trials import cortex_losses
        a=torch.ones(1,8,8,dtype=torch.long)
        valid=a==1
        valid[:,:,5:]=False
        aux={key:torch.zeros_like(a,dtype=torch.float) for key in ("cortical_edge","distance")}
        dist=torch.ones(1,2,8,8)
        first=cortex_losses(aux,a,a,valid,dist)
        for v in aux.values():
            v[:,:,5:]=20.
        a[:,:,5:]=2
        changed=cortex_losses(aux,a,a,valid,dist)
        for key in first:
            torch.testing.assert_close(first[key],changed[key])

    def test_variants(self):
        from src.segmentation.experiments.family_f import FamilyF
        from src.segmentation.experiments.cortex_trials import cortex_losses
        from src.segmentation.experiments.family_hybrid import specialist_losses
        torch.set_num_threads(3)
        torch.manual_seed(42)
        for arm in (5,8,11,12,13,14):
            with self.subTest(arm=arm):
                net=FamilyF(arm)
                x=torch.rand(2,3,81,107)
                a=torch.randint(0,4,(2,81,107))
                valid=a>=0
                valid[1,75:]=False
                z,aux=net(x,[(81,107),(75,107)],True)
                self.assertEqual(z.shape,(2,4,81,107))
                self.assertEqual("distance" in aux,arm in (13,14))
                self.assertEqual("cortical_edge" in aux,arm in (12,14))
                self.assertEqual("gates" in aux,arm!=5)
                b=a.flip(2)
                terms=specialist_losses(aux,z,a,b,valid,x[:,2]>.5,arm)
                loss=z.square().mean()+terms["train_experts"]+terms.get("train_router_ce",0)
                loss+=sum(cortex_losses(aux,a,b,valid,torch.rand(2,2,81,107)).values())
                loss.backward()
                for name,p in net.named_parameters():
                    if "cortical." in name or "experts.0" in name:
                        self.assertIsNotNone(p.grad)
                        self.assertTrue(torch.isfinite(p.grad).all() and p.grad.abs().max()>0)
                print(arm,sum(p.numel() for p in net.parameters()),flush=True)
                del net,z,aux,terms,loss
