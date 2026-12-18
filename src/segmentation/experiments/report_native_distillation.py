"""Summarize native distillation using matched exams and no patient identifiers."""
import argparse
import json
import shutil
from pathlib import Path

import numpy as np

from .distill_native_inner import DEFAULT_STUDENT, digest
from .refine_inner_iou import write_csv
from .report_inner_iou import fmt, paired, read_csv


def report(old, run, dest):
    dest.mkdir(exist_ok=True, parents=True)
    protocol = json.loads((run/"protocol.json").read_text())
    student = json.loads((run/"summary.json").read_text())
    prior = json.loads((old/"native/summary.json").read_text())
    assert digest(DEFAULT_STUDENT)==protocol["sha256"][DEFAULT_STUDENT.name]
    assert digest(run/"best.pth")==student["sha256"]
    assert digest(old/"folds.csv")==protocol["sha256"]["folds.csv"]
    assert len(read_csv(run/"geometry.csv"))==284
    epochs = read_csv(run/"history.csv")
    assert len(epochs)==6 and int(max(epochs[1:],key=lambda r:float(r["mean_foreground_iou"]))["epoch"])==student["epoch"]
    exams = {r["filename"]:r["exam_id"] for r in read_csv(old/"folds.csv") if r["split"]=="val"}
    index = {r["filename"]:r["rank"] for r in read_csv(old/"fila_cortex.csv")}
    assert len(exams)==50 and len(set(exams.values()))==40
    targets = {
        "U-Net professora": run/"unet_val.csv",
        "DeepLabV3 professora": run/"deeplab_val.csv",
        "Consenso dos professores": run/"ensemble_val.csv",
        "Filha inicial": run/"val_0.csv",
        "Filha com Dice": old/"native"/f"val_{prior['epoch']}.csv",
        "Filha com Dice e destilação": run/f"val_{student['epoch']}.csv",
    }
    raw = {name:read_csv(path) for name,path in targets.items()}
    initial = {r["filename"]:float(r["mean_foreground_iou"]) for r in read_csv(old/"native/val_0.csv")}
    assert all(abs(initial[r["filename"]]-float(r["mean_foreground_iou"])) < 1e-6 for r in raw["Filha inicial"])
    summary, per_case = [], []
    for label,rows in raw.items():
        assert len(rows)==50 and set(r["filename"] for r in rows)==set(exams)
        result = {"model":label}
        for key in raw["U-Net professora"][0]:
            if key!="filename":
                result[key] = float(np.mean([float(r[key]) for r in rows]))
        summary.append(result)
    for label, path in list(targets.items())[:3]+[(f"student_{i}",run/f"val_{i}.csv") for i in range(6)]+[
            (f"control_{i}",old/"native"/f"val_{i}.csv") for i in range(6)]:
        for r in read_csv(path):
            per_case.append(dict(model=label,case=index[r["filename"]],
                                 **{k:r[k] for k in summary[0] if k!="model"}))
    groups = len(set(exams.values()))
    weights = np.random.default_rng(42).multinomial(groups,np.ones(groups)/groups,size=10000)
    comparisons = []
    for label,base in list(raw.items())[:-1]:
        for key in ("mean_foreground_iou","cortex_iou","medulla_iou","central_echo_complex_iou"):
            reference = {r["filename"]:float(r[key]) for r in base}
            rows = [dict(filename=r["filename"],mean_foreground_iou=float(r[key])) for r in list(raw.values())[-1]]
            comparisons.append(dict(reference=label,metric=key,**paired(rows,reference,exams,weights)))
    write_csv(dest/"comparacao.csv",summary)
    write_csv(dest/"diferencas.csv",comparisons)
    write_csv(dest/"por_imagem.csv",per_case)
    shutil.copyfile(run/"history.csv",dest/"epocas.csv")
    shutil.copyfile(old/"native/history.csv",dest/"controle_epocas.csv")
    result = dict(protocol=protocol,student=student,control=prior,summary=summary,paired=comparisons)
    (dest/"metricas.json").write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf8")
    lines = ["# Destilação intrarrenal em resolução nativa","",
        "Resultados de validação nas mesmas 50 imagens de 40 exames, com a cápsula prevista fora da amostra. A referência para a comparação principal é a filha com Dice, ajustada sem professores.", "",
        "| Modelo | Dice médio | IoU média | IoU do córtex | IoU da medula | IoU do CEC |",
        "|---|---:|---:|---:|---:|---:|"]
    for row in summary:
        lines.append("| "+row["model"]+" | "+" | ".join(fmt(row[k]) for k in
                     ("mean_foreground_dice","mean_foreground_iou","cortex_iou","medulla_iou","central_echo_complex_iou"))+" |")
    lines += ["","## Diferença da filha destilada contra cada referência","",
              "Os intervalos de 95% usam 10.000 reamostragens pareadas por exame. Valores positivos favorecem a filha destilada.","",
              "| Referência | Diferença na IoU média | Intervalo de 95% | Imagens com melhora |",
              "|---|---:|---:|---:|"]
    for row in comparisons:
        if row["metric"]=="mean_foreground_iou":
            lines.append(f'| {row["reference"]} | {fmt(row["delta_iou"])} | {fmt(row["p025"])} a {fmt(row["p975"])} | {row["images_improved"]}/50 |')
    (dest/"tabelas.md").write_text("\n".join(lines)+"\n",encoding="utf8")


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source",type=Path,default=Path("results/cortex_full_oof"))
    parser.add_argument("--run",type=Path,required=True)
    parser.add_argument("--dest",type=Path,required=True)
    args=parser.parse_args()
    report(args.source,args.run,args.dest)
