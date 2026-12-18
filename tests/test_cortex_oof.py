import numpy as np
import torch

from src.segmentation.experiments import train_oof_resolutions as experiment
from src.segmentation.experiments.crossfit_capsule import folds
from src.segmentation.experiments.train_inner_deeplab import multiclass_dice_loss


def test_folds_hold_whole_exams_out():
    rows = [{"exam_id": n} for n in range(20) for _ in range(3)]
    ids = folds(rows)
    assert np.array_equal(ids, folds(rows))
    for fold in range(3):
        excluded = {r["exam_id"] for r, k in zip(rows, ids) if k == fold}
        included = {r["exam_id"] for r, k in zip(rows, ids) if k != fold}
        assert excluded and included and excluded.isdisjoint(included)


def test_native_padding_preserves_pixels(monkeypatch):
    monkeypatch.setattr(experiment, "DEVICE", "cpu")
    first = torch.randint(0, 255, (4, 23, 32), dtype=torch.uint8)
    second = torch.zeros(4, 35, 11, dtype=torch.uint8)
    x,y,valid = experiment.collate([first, second])
    assert x.shape == (2,3,48,32)
    assert torch.equal(y[0,:23],first[3])
    assert valid.sum().item() == 23*32 + 35*11
    assert torch.allclose(x[0,:,:23],first[:3]/255)


def test_masked_dice_excludes_padding():
    z = torch.randn(1,4,5,8,requires_grad=True)
    y = torch.randint(0,4,(1,5,8))
    valid = torch.zeros_like(y,dtype=torch.bool)
    valid[:,:4,:6] = True
    result = experiment.masked_dice(z,y,valid)
    assert torch.allclose(result,multiclass_dice_loss(z[:,:,:4,:6],y[:,:4,:6],4))
    result.backward()
    assert not z.grad[:,:,4:].any()
    assert not z.grad[:,:,:,6:].any()


def test_native_preprocess_does_not_scale_or_use_labels_as_mask():
    img = np.full((65,85),127,np.uint8)
    cap = np.zeros_like(img,bool)
    cap[25:45,20:60] = True
    truth = np.ones_like(img)
    crop,shape = experiment.dimensions(cap)
    case = ({},img,cap,truth,crop)
    native = experiment.preprocess(case,0)
    assert native.shape[1:] == shape
    assert np.array_equal(native[2].numpy()>0,cap[crop])
    assert (truth==1).all()
    for n in [256,384,512]:
        assert experiment.preprocess(case,n).shape == (4,n,n)


def test_paired_deltas_keep_repeated_exams_together():
    from src.segmentation.experiments.report_inner_iou import paired
    rows = [{"filename":k,"mean_foreground_iou":v} for k,v in zip("abc",[.8,.6,.1])]
    result = paired(rows,dict.fromkeys("abc",.5),dict(a=1,b=1,c=2),np.array([[2,0],[0,2],[1,1]]))
    assert abs(result["delta_iou"]) < 1e-8
    assert result["images_improved"] == 2
    assert result["p025"] < -.3
    assert .15 < result["p975"] < .21


def test_review_ignores_missing_pair_and_escapes_filename(tmp_path):
    from src.segmentation.experiments.cortex_gallery import write_gallery
    rows = [dict(rank=1,split="train",both=0,dice="",outside=.02,filename="a<b.png")]
    write_gallery(tmp_path,rows)
    text = (tmp_path/"revisao.html").read_text(encoding="utf-8")
    assert "a&lt;b.png" in text and "sem segundo contorno" in text
    assert 'data-alert="1"' in text
    assert "review_reason" not in rows[0]
