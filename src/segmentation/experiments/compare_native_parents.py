"""Compare native fine tuning and distillation with the previous supervised controls."""
import argparse
import json
from pathlib import Path
import shutil

import numpy as np

from .distill_native_inner import digest, DEFAULT_STUDENT, DEFAULT_UNET_TEACHER, DEFAULT_DEEPLAB_TEACHER
from .refine_inner_iou import write_csv
from .report_inner_iou import fmt, paired, read_csv


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def as_float(row, field):
    return float(row[field]) if row.get(field) else None


def compare(crops, old, parents, new, dest):
    dest.mkdir(exist_ok=True, parents=True)
    protocol = read(new/"protocol.json")
    prior = read(old/"protocol.json")
    for checkpoint in (DEFAULT_UNET_TEACHER, DEFAULT_DEEPLAB_TEACHER, DEFAULT_STUDENT):
        assert digest(checkpoint)==prior["sha256"][checkpoint.name]
    assert digest(DEFAULT_STUDENT)==protocol["sha256"][DEFAULT_STUDENT.name]
    for root in (new,old,parents):
        assert digest(root/"geometry.csv")==prior["sha256"]["geometry.csv"]
    ids = {r["filename"]:r["rank"] for r in read_csv(crops/"fila_cortex.csv")}
    exams = {r["filename"]:r["exam_id"] for r in read_csv(crops/"folds.csv") if r["split"]=="val"}
    assert len(exams)==50 and len(set(exams.values()))==40
    runs = {"unet":parents/"unet","deeplab":parents/"deeplab","student_old":old,
            "student_new":new,"dice_only":crops/"native"}
    history, per_case, perf = [], [], []
    keys = ["mean_foreground_iou","mean_foreground_dice","cortex_iou","cortex_dice",
            "medulla_iou","medulla_dice","central_echo_complex_iou","central_echo_complex_dice"]
    results = {}
    for model, folder in runs.items():
        stats = read(folder/"summary.json")
        saved = folder/(model+".pth" if model in ("unet","deeplab") else "best.pth")
        if model in ("unet","deeplab"):
            assert digest(saved)==protocol["sha256"][saved.name]==stats["sha256"]
            shutil.copyfile(folder/"history.csv",dest/(model+"_epocas.csv"))
        if model=="student_new":
            assert stats["sha256"]==digest(saved)
        curve = read_csv(folder/"history.csv")
        assert len(curve)==6
        assert stats["epoch"]==int(max(curve[1:],key=lambda r:float(r["mean_foreground_iou"]))["epoch"])
        for row in curve:
            i = int(row["epoch"])
            data = read_csv(folder/f"val_{i}.csv")
            assert len(data)==50 and {a["filename"] for a in data}==set(exams)
            for k in keys:
                assert abs(np.mean([float(a[k]) for a in data])-float(row[k]))<1e-7
            if i==stats["epoch"]:
                results[model] = data
            if i==0:
                results[model+"_initial"] = data
            history.append({"model":model,"epoch":i,**{k:as_float(row,k) for k in keys+
                ["train_seconds","peak_mib","train_ce","train_dice","train_dice_loss","train_aux",
                 "train_loss","train_objective","train_kl","skipped_steps","dice","focal","boundary","combined"]}})
            for entry in data:
                per_case.append(dict(model=model,epoch=i,case=ids[entry["filename"]],
                                     **{k:float(entry[k]) for k in keys}))
        perf.append(dict(model=model,epoch=stats["epoch"],sha256=digest(saved),bytes=saved.stat().st_size,
                         parameters=stats.get("parameters",7766084),
                         **{k:stats[k] for k in ["total_train_seconds","peak_mib","median_ms","p90_ms"]}))
    for root,tag in [(old,"old"),(new,"new")]:
        for teacher in ("unet","deeplab","ensemble"):
            data = read_csv(root/f"{teacher}_val.csv")
            assert len(data)==50 and {a["filename"] for a in data}==set(exams)
            if teacher=="ensemble":
                results["ensemble_"+tag] = data
                for entry in data:
                    per_case.append(dict(model="ensemble_"+tag,epoch="",case=ids[entry["filename"]],
                                         **{k:float(entry[k]) for k in keys}))
            else:
                source = results[teacher+("_initial" if tag=="old" else "")]
                check = {r["filename"]:r for r in source}
                assert all(abs(float(e[k])-float(check[e["filename"]][k]))<1e-4 for e in data for k in keys)
    for model in ("student_old","dice_only"):
        baseline = {r["filename"]:r for r in results[model+"_initial"]}
        assert all(abs(float(r[k])-float(baseline[r["filename"]][k]))<1e-6
                   for r in results["student_new_initial"] for k in keys)
    metrics = {model:{k:float(np.mean([float(r[k]) for r in data])) for k in keys}
               for model,data in results.items()}
    comparisons = [
        ("unet","unet_initial","U-Net professora"),
        ("deeplab","deeplab_initial","DeepLabV3 professora"),
        ("ensemble_new","ensemble_old","Média dos professores"),
        ("student_new","student_old","Filha com destilação"),
        ("student_new","dice_only","Filha contra ajuste só com Dice"),
        ("student_new","student_new_initial","Filha contra ponto de partida"),
        ("student_new","ensemble_new","Filha contra consenso atual"),
    ]
    weights = np.random.default_rng(42).multinomial(40,np.ones(40)/40,size=10000)
    diffs = []
    for model,ref,label in comparisons:
        for k in keys:
            rows = [dict(filename=r["filename"],mean_foreground_iou=float(r[k])) for r in results[model]]
            b = {r["filename"]:float(r[k]) for r in results[ref]}
            stats = paired(rows,b,exams,weights)
            diffs.append(dict(label=label,current=model,reference=ref,metric=k,before=metrics[ref][k],
                              after=metrics[model][k],difference=stats["delta_iou"],p025=stats["p025"],
                              p975=stats["p975"],improved=stats["images_improved"]))
    comparison = [dict(model=k,**v) for k,v in metrics.items() if k not in ("student_old_initial","dice_only_initial")]
    for filename,rows in [("antes_depois",diffs),("todos_modelos",comparison),("custo",perf),
                          ("todas_epocas",history),("todos_casos",per_case)]:
        write_csv(dest/(filename+".csv"),rows)
    report = dict(protocol=protocol,models=comparison,differences=diffs,performance=perf,history=history)
    (dest/"comparacao_rodadas.json").write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding="utf-8")
    lines = ["# Efeito do ajuste nativo dos professores", "",
             "A validação reúne 50 imagens de 40 exames. As duas rodadas de destilação usam os mesmos recortes nativos e os mesmos pesos iniciais da filha. A diferença é o ajuste dos professores antes da segunda rodada.", ""]
    for k,title in (("mean_foreground_iou","IoU média"),("mean_foreground_dice","Dice médio"),
                    ("cortex_iou","IoU do córtex"),("medulla_iou","IoU da medula"),
                    ("central_echo_complex_iou","IoU do CEC")):
        lines += ["## "+title,"","| Comparação | Referência | Atual | Diferença | Intervalo de 95% | Melhoras |",
                  "|---|---:|---:|---:|---:|---:|"]
        for r in diffs:
            if r["metric"]==k:
                lines.append(f'| {r["label"]} | {fmt(r["before"])} | {fmt(r["after"])} | {fmt(r["difference"])} | {fmt(r["p025"])} a {fmt(r["p975"])} | {r["improved"]}/50 |')
        lines.append("")
    lines.append("As primeiras quatro linhas comparam as duas rodadas. As demais usam como referência, respectivamente, a filha com ajuste supervisionado, a filha antes de qualquer ajuste nativo e o consenso atual. Os intervalos são exploratórios e as diferenças usam valores sem arredondamento.")
    (dest/"rodadas.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    print("\n".join(lines[:14]))


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--crops",type=Path,default=Path("results/cortex_full_oof"))
    cli.add_argument("--old",type=Path,default=Path("results/distill_native_01"))
    cli.add_argument("--parents",type=Path,default=Path("results/native_parents_01"))
    cli.add_argument("--new",type=Path,default=Path("results/distill_native_02"))
    cli.add_argument("--dest",type=Path,default=Path("docs/experimentos/pais_nativos"))
    args=cli.parse_args()
    compare(args.crops,args.old,args.parents,args.new,args.dest)
