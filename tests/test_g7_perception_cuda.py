"""Device-native perceptual maps: CPU reference and optional real CUDA checks."""
import unittest
import torch
from src.segmentation.experiments.g7_perception_cuda import perception_maps, euclidean_depth

class PerceptionTests(unittest.TestCase):
    def check_device(self,device):
        x=torch.zeros(2,3,27,35,device=device)
        x[0,0]=torch.linspace(0,1,27*35,device=device).reshape(27,35)
        x[0,2,3:24,4:31]=1
        p=perception_maps(x)
        self.assertEqual(p.device,x.device)
        self.assertEqual(p.shape,(2,9,27,35))
        self.assertTrue(torch.isfinite(p).all())
        self.assertTrue(((p>=0)&(p<=1)).all())
        self.assertEqual(p[1].count_nonzero().item(),0)
        self.assertEqual((p*(1-x[:,2:3])).count_nonzero().item(),0)
        changed=x.clone()
        changed[:,0][x[:,2]==0]=100
        torch.testing.assert_close(p,perception_maps(changed),atol=0,rtol=0)
        torch.testing.assert_close(p[:,2],x[:,2])
        # Exact distance on a known 3x3 square, including the padded boundary.
        k=torch.ones(3,3,dtype=torch.bool,device=device)
        expected=torch.tensor([[.5,.5,.5],[.5,1,.5],[.5,.5,.5]],device=device)
        torch.testing.assert_close(euclidean_depth(k),expected)
        tiny=torch.ones(1,3,1,1,device=device)
        self.assertTrue(torch.isfinite(perception_maps(tiny)).all())

    def test_cpu(self):
        self.check_device("cpu")

    @unittest.skipUnless(torch.cuda.is_available(),"CUDA unavailable")
    def test_cuda(self):
        self.check_device("cuda")
        x=torch.rand(1,3,31,37)
        x[:,2]=(x[:,2]>.4).float()
        torch.testing.assert_close(perception_maps(x),perception_maps(x.cuda()).cpu(),atol=2e-4,rtol=2e-4)

if __name__=="__main__":
    unittest.main()
