import unittest
from importlib.util import find_spec
import torch
from src.segmentation.experiments.family_f import FamilyF


@unittest.skipUnless(find_spec("timm") and find_spec("transformers"), "Requires the family F experiment environment")
class FamilyTests(unittest.TestCase):
    def test_shapes_and_gradients(self):
        from src.segmentation.experiments.family_hybrid import specialist_losses
        torch.set_num_threads(3)
        torch.manual_seed(42)
        for arm in range(7):
            with self.subTest(arm=arm):
                net=FamilyF(arm)
                self.assertFalse(any("unet" in type(m).__name__.lower() for m in net.modules()))
                x=torch.rand(2,3,81,113)
                x[:,2]=(x[:,2]>.4).float()
                if arm>=4:
                    net.encoder.inspect=True
                z,aux=net(x,[(81,113),(65,87)],return_aux=True)
                self.assertEqual(tuple(z.shape),(2,4,81,113))
                loss=z.square().mean()
                if arm>=4:
                    enc=net.encoder
                    torch.testing.assert_close(enc.scale_weights.sum(1),torch.ones_like(enc.scale_weights[:,0]))
                    self.assertNotEqual(enc.views[0].stem[0].weight.data_ptr(),enc.views[1].stem[0].weight.data_ptr())
                if arm>=5:
                    torch.testing.assert_close(enc.route_weights.sum(1),torch.ones_like(enc.route_weights[:,0]))
                    valid=torch.ones_like(x[:,0],dtype=torch.bool)
                    a=torch.randint(0,4,valid.shape)
                    terms=specialist_losses(aux,z,a,a.flip(1),valid,x[:,2]>0,arm)
                    loss=loss+terms["train_experts"]+terms.get("train_anatomy",0)
                loss.backward()
                self.assertTrue(all(torch.isfinite(p.grad).all() for p in net.parameters() if p.grad is not None))
                if arm>=3:
                    for branch in [*net.encoder.views,net.encoder.swin,net.encoder.detail]:
                        self.assertTrue(any(p.grad is not None and p.grad.abs().max()>0 for p in branch.parameters()))
                print(arm,sum(p.numel() for p in net.parameters()),flush=True)
                del net,loss,z,aux

    def test_ignore_padding(self):
        from src.segmentation.experiments.family_hybrid import specialist_losses
        a=torch.zeros(1,8,8,dtype=torch.long)
        valid=a==0
        valid[:,:,6:]=False
        logits=torch.zeros(1,4,8,8)
        original=specialist_losses({"binary":logits},logits,a,a,valid,valid,6)
        logits[:,:,:,6:]=80
        a[:,:,6:]=3
        changed=specialist_losses({"binary":logits},logits,a,a,valid,valid,6)
        for key in original:
            torch.testing.assert_close(original[key],changed[key])

    def test_stabilized_convnext(self):
        torch.set_num_threads(3)
        with self.assertRaises(ValueError):
            FamilyF(1,stabilize=True)
        net=FamilyF(2,stabilize=True).eval()
        with torch.inference_mode():
            z=net(torch.rand(1,3,91,117))
        self.assertEqual(tuple(z.shape),(1,4,91,117))
        self.assertTrue(torch.isfinite(z).all())


if __name__=="__main__":
    unittest.main()
