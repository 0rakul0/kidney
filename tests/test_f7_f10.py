import unittest
from importlib.util import find_spec
import torch


@unittest.skipUnless(find_spec("timm"),"Requires family F environment")
class Tests(unittest.TestCase):
    def test_stopping(self):
        from src.segmentation.experiments.train_family_f import EarlyStop
        es=EarlyStop()
        self.assertEqual([es.update(v) for v in [.5,.5007,.5011,.5,.49,.5,.5012,.5013]],
                         [False]*7+[True])

    def test_router(self):
        from src.segmentation.experiments.family_hybrid import routing_losses
        valid=torch.ones(1,7,9,dtype=torch.bool)
        valid[:,:,8]=False
        ref=torch.zeros(1,4,7,9)
        ref[:,:2]=.5
        gates=torch.full((1,4,1,2),.25)
        gates[:,:,:,1]=0
        terms=routing_losses(gates,ref,valid,valid)
        self.assertAlmostEqual(float(terms["train_balance"]),0)
        self.assertAlmostEqual(float(terms["train_router_ce"]),float(torch.log(torch.tensor(4.))))
        gates[:,:,:,0]=torch.tensor([.5,.5,0.,0.]).view(1,4,1)
        terms=routing_losses(gates,ref,valid,valid)
        self.assertAlmostEqual(float(terms["train_router_ce"]),float(torch.log(torch.tensor(2.))))
        self.assertAlmostEqual(float(terms["train_balance"]),1.)
        self.assertTrue(all(v==0 for v in routing_losses(gates,ref,valid,~valid).values()))

    def test_native_gradients(self):
        from src.segmentation.experiments.family_f import FamilyF
        from src.segmentation.experiments.family_hybrid import specialist_losses
        torch.set_num_threads(3)
        torch.manual_seed(42)
        for arm in range(7,11):
            with self.subTest(arm=arm):
                net=FamilyF(arm)
                x=torch.rand(2,3,89,103)
                a=torch.randint(0,4,(2,89,103))
                valid=a>=0
                valid[1,81:]=False
                z,aux=net(x,[(89,103),(81,103)],True)
                self.assertEqual(z.shape,(2,4,89,103))
                loss=specialist_losses(aux,z,a,a.flip(1),valid,x[:,2]>.5,arm)
                obj=z.square().mean()+.1*loss["train_experts"]
                if arm in (7,10):
                    obj=obj+.05*loss["train_balance"]
                if arm in (8,10):
                    obj=obj+.1*loss["train_router_ce"]
                obj.backward()
                for part in (net.encoder.router,net.encoder.detail,*net.encoder.experts):
                    self.assertTrue(any(p.grad is not None and p.grad.abs().max()>0 for p in part.parameters()))
                self.assertTrue(all(torch.isfinite(p.grad).all() for p in net.parameters() if p.grad is not None))
                print(arm,sum(p.numel() for p in net.parameters()),flush=True)
                del net,loss,z,aux,obj
