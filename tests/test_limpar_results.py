import json
import subprocess
import sys
from pathlib import Path

import pytest

from scripts import limpar_results as clean


def put(path, data=b"artifact"):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


def meta(path, data):
    return put(path, json.dumps(data).encode())


def g6(root):
    run = root / "family_g_04" / "both_s42"
    protocol = {"stage": "both", "seed": 42}
    meta(run / "protocol.json", protocol)
    meta(run / "recovery_protocol.json", protocol)
    best = put(run / "recovery_best.pth")
    metrics = put(run / "metrics.csv")
    meta(run / "recovery_summary.json", {"sha256": clean.digest(best), "epoch": 1, "epochs_run": 2})
    meta(run / "complete.json", {"metrics_sha256": clean.digest(metrics)})
    put(run / "recovery_history.csv", b"epoch\n1\n2\n")
    put(run / "recovery.csv")
    put(run / "resume.pth")
    put(run / "previews" / "a.png")
    put(run / "masks" / "a.png")
    return run


def g6b(root):
    run = root / "family_g_05" / "s42"
    protocol = meta(run / "protocol.json", {"seed": 42, "fold_ids": [0, 1], "epochs": 2})
    meta(run / "complete.json", {"sha256": {name: clean.digest(put(run / name)) for name in clean.G6B_FILES}})
    for fold in (0, 1):
        folder = run / f"fold_{fold}"
        meta(folder / "protocol.json", {"parent_sha256": clean.digest(protocol), "seed": 42, "fold": fold, "epochs": 2})
        final = put(folder / "final.pth")
        meta(folder / "summary.json", {"epochs": 2, "sha256": clean.digest(final)})
        put(folder / "history.csv", b"epoch\n1\n2\n")
        put(folder / "resume.pth")
    return run


def old_run(root):
    run = root / "family_f_01" / "F5"
    best = put(run / "best.pth")
    meta(run / "summary.json", {"epoch": 1, "sha256": clean.digest(best)})
    meta(run / "protocol.json", {})
    put(run / "history.csv", b"epoch\n0\n1\n")
    put(run / "val_1.csv")
    put(run / "epoch_0.pth", b"weights0")
    put(run / "epoch_1.pth", b"weights1")
    return run


def paths(actions):
    return {a.path for a in actions}


def test_default_only_verified_resume(tmp_path):
    root = tmp_path / "results"
    run, newer, older = g6(root), g6b(root), old_run(root)
    cache = put(root / "family_g_03" / "guides_k3_deform" / "guides.npz")
    actions, notes = clean.plan(root)
    assert not notes
    assert paths(actions) == {run / "resume.pth", *(newer / f"fold_{k}" / "resume.pth" for k in (0, 1))}
    assert cache.exists() and (older / "epoch_0.pth").exists()
    assert all(a.path.exists() for a in actions)


def test_incomplete_and_corrupt_preserved(tmp_path):
    root = tmp_path / "results"
    run, newer = g6(root), g6b(root)
    (run / "complete.json").unlink()
    put(newer / "fold_1" / "final.pth", b"corrupt")
    actions, notes = clean.plan(root, visuals=True)
    assert not actions and len(notes) == 2
    assert (run / "resume.pth").exists()
    assert (newer / "fold_0" / "resume.pth").exists()


def test_visuals_do_not_include_masks(tmp_path):
    root = tmp_path / "results"
    run = g6(root)
    actions, _ = clean.plan(root, visuals=True)
    assert paths(actions) == {run / "resume.pth", run / "previews" / "a.png"}
    clean.apply(root, actions, None)
    assert (run / "masks" / "a.png").exists()
    assert (run / "recovery_best.pth").exists()
    assert (run / "metrics.csv").exists()
    assert not (run / "previews" / "a.png").exists()


def test_archive_verified_and_best_preserved(tmp_path):
    root = tmp_path / "results"
    run = old_run(root)
    dest = tmp_path / "archive"
    dest.mkdir()
    actions, notes = clean.plan(root, archive=True)
    assert not notes
    assert paths(actions) == {run / "epoch_0.pth", run / "epoch_1.pth"}
    hashes = {a.path: clean.digest(a.path) for a in actions}
    clean.apply(root, actions, dest)
    for src, sha in hashes.items():
        assert not src.exists()
        assert clean.digest(dest / src.relative_to(root)) == sha
    assert (run / "best.pth").exists() and (run / "val_1.csv").exists()


def test_archive_refuses_conflicting_backup(tmp_path):
    root = tmp_path / "results"
    run = old_run(root)
    dest = tmp_path / "archive"
    actions, _ = clean.plan(root, archive=True)
    action = actions[0]
    conflict = put(dest / action.path.relative_to(root), b"different")
    with pytest.raises(ValueError):
        clean.apply(root, actions, dest)
    assert conflict.read_bytes() == b"different" and action.path.exists()
    assert (run / "best.pth").exists()


def test_changed_file_refuses_apply(tmp_path):
    root = tmp_path / "results"
    run = g6(root)
    actions, _ = clean.plan(root)
    put(run / "resume.pth", b"changed after planning")
    with pytest.raises(ValueError):
        clean.apply(root, actions, None)
    assert (run / "resume.pth").exists()


def test_symlink_preserved(tmp_path):
    root = tmp_path / "results"
    run = g6(root)
    outside = put(tmp_path / "outside.png")
    try:
        (run / "previews" / "link.png").symlink_to(outside)
    except OSError:
        pytest.skip("Symlink creation unavailable")
    actions, _ = clean.plan(root, visuals=True)
    assert (run / "previews" / "link.png") not in paths(actions)
    clean.apply(root, actions, None)
    assert outside.exists()


def test_cli_simulates_and_requires_confirmation(tmp_path):
    root = tmp_path / "results"
    run = g6(root)
    script = Path(clean.__file__)
    cmd = [sys.executable, str(script), "--results", str(root), "--visuais"]
    result = subprocess.run(cmd, capture_output=True, text=True, check=True)
    assert "Simulacao" in result.stdout and (run / "resume.pth").exists()
    result = subprocess.run(cmd + ["--aplicar"], input="NAO\n", capture_output=True, text=True, check=True)
    assert "Cancelado" in result.stdout and (run / "resume.pth").exists()
    subprocess.run(cmd + ["--aplicar"], input="LIMPAR\n", capture_output=True, text=True, check=True)
    assert not (run / "resume.pth").exists() and (run / "masks" / "a.png").exists()
