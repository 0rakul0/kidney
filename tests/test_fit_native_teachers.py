import json

import pytest
import torch

from src.segmentation.experiments import fit_native_teachers as fit
from src.segmentation.experiments import distill_native_inner as native


def test_logical_batch_split_preserves_all_original_indices():
    inputs = [torch.zeros(4,h,w) for h,w in [(51,64),(75,86),(901,820),(99,75)]]
    groups = list(fit.microgroups([1,0,2,3],inputs,20000))
    assert groups == [[1,0],[2],[3]]
    assert [i for g in groups for i in g] == [1,0,2,3]


@pytest.mark.parametrize("auxiliary",[False,True])
def test_native_teacher_loss_ignores_padding(auxiliary):
    torch.manual_seed(2)
    y = torch.randint(0,4,(2,23,29))
    valid = torch.zeros_like(y,dtype=torch.bool)
    valid[:,:15,:21] = True
    main = torch.randn(2,4,23,29,requires_grad=True)
    aux = torch.randn_like(main,requires_grad=True)
    output = dict(out=main,aux=aux) if auxiliary else main
    costs = fit.objective(output,y,valid)
    assert torch.isfinite(costs).all()
    assert torch.isclose(costs[-1],costs[0]+costs[1]+.4*costs[2])
    costs[-1].backward()
    for tensor in [main,aux] if auxiliary else [main]:
        assert tensor.grad[:,:,:15,:21].abs().sum()>0
        assert not tensor.grad[:,:,15:,:].any()
        assert not tensor.grad[:,:,:,21:].any()


def test_teacher_selection_requires_native_pair_with_matching_hashes(tmp_path):
    assert native.teacher_paths() == (native.DEFAULT_UNET_TEACHER,native.DEFAULT_DEEPLAB_TEACHER)
    for name in ("unet","deeplab"):
        path=tmp_path/name/(name+".pth")
        path.parent.mkdir()
        path.write_bytes(name.encode())
        meta={"validation":{"sha256":native.digest(path)},"config":{"resolution":"native"}}
        path.with_suffix(".meta.json").write_text(json.dumps(meta))
    assert native.teacher_paths(tmp_path)[0].name=="unet.pth"
    path.write_bytes(b"unexpected")
    with pytest.raises(ValueError):
        native.teacher_paths(tmp_path)
