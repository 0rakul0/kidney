import unittest
import numpy as np
from unittest.mock import patch


class ManualTests(unittest.TestCase):
    def test_half_vote(self):
        from src.segmentation.experiments.g0_measurements import measures
        p=np.array([1,1,0,0],bool)
        val=measures(p,np.array([1,.5,.5,0]))
        self.assertEqual(val["dice"],.75)
        self.assertEqual(val["iou"],.6)
        self.assertEqual(val["fn"],.5)

    def test_native_input(self):
        from src.segmentation.experiments.g0_manual import inputs_for,o
        g=np.arange(97*141,dtype=np.uint8).reshape(97,141)
        a=np.zeros_like(g,dtype=bool)
        a[11:81,20:110]=True
        b=np.roll(a,5,axis=1)
        votes=(a.astype("float32")+b)*.5
        with patch.object(o,"DEVICE","cpu"):
            x,crop,h,w=inputs_for(g,a|b,votes)
            self.assertEqual((h,w),g[crop].shape)
            np.testing.assert_array_equal(x[0,2,:h,:w].numpy(),votes[crop])
            np.testing.assert_array_equal(x[0,1].numpy(),(x[0,2]*x[0,0]).numpy())
            hard=inputs_for(g,a)[0]
            duplicate=inputs_for(g,a,a.astype("float32"))[0]
            np.testing.assert_array_equal(hard.numpy(),duplicate.numpy())

    def test_cross(self):
        from src.segmentation.experiments.g0_report import cross,METRICS
        import pandas as pd
        rows=[]
        for ref in ("A1","A2"):
            for mode in ("pred","A1","A2"):
                rows.append(dict(case="x",exam="e",paired=1,identical=0,structure="cortex",
                            model="F5",seed=42,mode=mode,reference=ref,
                            **dict.fromkeys(METRICS,1 if ref==mode else .2)))
        table=cross(pd.DataFrame(rows)).set_index("mode")
        self.assertEqual(table.loc["cross","iou"],.2)
        self.assertEqual(table.loc["same","iou"],1)
