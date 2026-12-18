"""Create a paired validation report from refine_inner_iou outputs."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from .refine_inner_iou import ROOT, NAMES, write_csv

LABELS = {
    "baseline": "Aluna original",
    "manual_roi": "Contorno manual",
    "flip": "Espelhamento na inferência",
    "inference512": "Inferência a 512 px",
    "dice": "Dice Loss",
    "focal": "Focal Loss",
    "boundary": "Boundary Loss",
    "combined": "Soma das três perdas",
}


def read_csv(path):
    with path.open(encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def paired(rows, base, exams, weights):
    """Cluster bootstrap: sample exams jointly, keep the original image weighting."""
    by_exam = {e: i for i, e in enumerate(sorted(set(exams.values())))}
    ids = [by_exam[exams[r["filename"]]] for r in rows]
    assert len(rows) == len(exams) and {r["filename"] for r in rows} == set(exams)
    delta = np.array([float(r["mean_foreground_iou"]) - base[r["filename"]] for r in rows])
    sums = np.bincount(ids, weights=delta)
    counts = np.bincount(ids)
    samples = (weights @ sums) / (weights @ counts)
    return {"delta_iou": float(delta.mean()), "p025": float(np.quantile(samples, .025)),
            "p975": float(np.quantile(samples, .975)), "images_improved": int((delta > 0).sum())}


def fmt(x):
    return f"{x:.4f}".replace(".", ",")


def report(src, dest):
    results = {r["model"]: r for r in json.loads((src / "validation.json").read_text())}
    assert set(results) == set(LABELS)
    manifest = read_csv(ROOT / "manifest.csv")
    exams = {r["filename"]: r["exam_id"] for r in manifest if r["split"] == "val"}
    n = len(set(exams.values()))
    weights = np.random.default_rng(42).multinomial(n, np.ones(n)/n, size=10000)
    base = {r["filename"]: float(r["mean_foreground_iou"]) for r in read_csv(src / "baseline_val.csv")}
    dest.mkdir(parents=True, exist_ok=True)
    summary, epochs = [], []
    for name, r in results.items():
        rows = read_csv(src / f"{name}_val.csv")
        diff = paired(rows, base, exams, weights)
        assert abs(r["mean_foreground_iou"] - results["baseline"]["mean_foreground_iou"] - diff["delta_iou"]) < 1e-8
        summary.append({**r, **diff})
        if name in NAMES:
            history = read_csv(src / f"{name}_history.csv")
            assert r["epoch"] == int(max(history, key=lambda h: float(h["val_mean_foreground_iou"]))["epoch"])
            epochs.extend({"model": name, **row} for row in history)
    write_csv(dest / "metricas.csv", summary)
    write_csv(dest / "epocas.csv", epochs)
    protocol = json.loads((src / "protocol.json").read_text())
    (dest / "metricas.json").write_text(json.dumps({"protocol": protocol, "validation": summary,
                                                    "history": epochs}, indent=2), encoding="utf-8")
    print([(r["model"], fmt(r["mean_foreground_iou"]), fmt(r["delta_iou"])) for r in summary])
    lines = ["# Segmentação intrarrenal com a U-Net destilada", "",
             "## Comparação das funções de perda", "",
             "A seleção de época usa a maior IoU média na validação. A diferença é o resultado da variante menos o da aluna original. Os intervalos são exploratórios.", "",
             "| Ajuste | Época | Dice médio | IoU média | Diferença de IoU | Intervalo de 95% | Imagens com melhora |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for r in summary:
        if r["model"] not in ("baseline", *NAMES):
            continue
        lines.append(f'| {LABELS[r["model"]]} | {r["epoch"] or "–"} | {fmt(r["mean_foreground_dice"])} | {fmt(r["mean_foreground_iou"])} | {fmt(r["delta_iou"])} | {fmt(r["p025"])} a {fmt(r["p975"])} | {r["images_improved"]}/{len(exams)} |')
    lines += ["", "## Resultados por estrutura", "",
              "| Condição | Dice do córtex | IoU do córtex | Dice da medula | IoU da medula | Dice do CEC | IoU do CEC | IoU média |",
              "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for r in summary:
        fields = [f"{c}_{m}" for c in ("cortex", "medulla", "central_echo_complex") for m in ("dice", "iou")]
        lines.append("| " + LABELS[r["model"]] + " | " + " | ".join(fmt(r[k]) for k in fields + ["mean_foreground_iou"]) + " |")
    lines += ["", "## Valores das perdas na validação", "",
              "Todos os modelos receberam as mesmas três avaliações de perda, inclusive quando o ajuste usou apenas uma delas. As escalas diferem. Um valor menor de Boundary Loss que de Dice Loss não indica superioridade.", "",
              "| Ajuste | Dice Loss | Focal Loss | Boundary Loss | Soma |", "|---|---:|---:|---:|---:|"]
    for r in summary:
        if r["model"] in ("baseline", *NAMES):
            lines.append("| " + LABELS[r["model"]] + " | " + " | ".join(fmt(r[k]) for k in NAMES) + " |")
    (dest / "tabelas.md").write_text("\n".join(lines)+"\n", encoding="utf-8")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("src", type=Path)
    cli.add_argument("dest", type=Path)
    args = cli.parse_args()
    report(args.src, args.dest)
