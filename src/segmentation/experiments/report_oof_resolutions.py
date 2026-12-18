"""Export paired, exam-clustered comparisons without image identifiers in the public files."""
import argparse
import hashlib
import json

from pathlib import Path

import numpy as np

from .refine_inner_iou import write_csv, pipe
from .report_inner_iou import read_csv, paired, fmt


def mean(rows, key):
    return float(np.mean([float(r[key]) for r in rows]))


def number(x, digits=2):
    return f"{x:.{digits}f}".replace(".", ",")


def describe(src, dest):
    dest.mkdir(parents=True,exist_ok=True)
    manifest = read_csv(src/"folds.csv")
    stats = read_csv(src/"sizes.csv")
    capsule = read_csv(src/"capsule.csv")
    review = read_csv(src/"cortex_review.csv")
    for data in [manifest,stats,capsule,review]:
        assert len(data)==284 and {r["filename"] for r in data} == {r["filename"] for r in manifest}
    exams = {r["filename"]:r["exam_id"] for r in manifest if r["split"]=="val"}
    n = len(set(exams.values()))
    assert n==40 and len(exams)==50
    weights = np.random.default_rng(42).multinomial(n,np.ones(n)/n,size=10000)
    protocol = json.loads((src/"protocol.json").read_text())
    for f in [pipe.DEFAULT_INNER,src/"folds.csv",Path(__file__).with_name("train_oof_resolutions.py"),
              Path(__file__).with_name("crossfit_capsule.py")]:
        assert hashlib.sha256(f.read_bytes()).hexdigest()==protocol["sha256"][f.name]
    description = []
    for split in ["train","val"]:
        subset = [r for r in review if r["split"]==split]
        pairs = [r for r in subset if int(r["both"])]
        masks = [r for r in capsule if r["split"]==split]
        sizes = [r for r in stats if r["split"]==split]
        biggest = max(sizes,key=lambda r:int(r["height"])*int(r["width"]))
        description.append(dict(split=split,images=len(subset),exams=len({r["exam"] for r in subset}),
            capsule_dice=mean(masks,"dice"),capsule_iou=mean(masks,"iou"),empty_capsules=sum(int(r["empty"]) for r in masks),
            largest_width=biggest["width"],largest_height=biggest["height"],
            paired_cortex=len(pairs),inter_dice=mean(pairs,"dice"),inter_iou=mean(pairs,"iou"),
            low_agreement=sum(float(r["dice"])<.5 for r in pairs),outside_capsule=mean(sizes,"missed_cortex"),
            missed_half=sum(float(r["missed_cortex"])>=.5 for r in sizes),
            missed_all=sum(float(r["missed_cortex"])==1 for r in sizes)))
    write_csv(dest/"recortes.csv",description)
    per_fold = []
    mapping = {r["filename"]:int(r["rank"]) for r in read_csv(src/"fila_cortex.csv")}
    by_case = {r["filename"]:dict(case=mapping[r["filename"]],split=r["split"],
                                  held_out_fold=r["held_out_fold"]) for r in manifest}
    for table in [stats,capsule,review]:
        for r in table:
            case = by_case[r["filename"]]
            prefix = "capsule_" if table is capsule else "annotation_" if table is review else ""
            case.update({prefix+k:v for k,v in r.items()
                         if k not in ("filename","exam","rank","fold","split")})
    write_csv(dest/"auditoria_por_imagem.csv", sorted(by_case.values(), key=lambda v:v["case"]))
    for k in range(3):
        source = [r for r in manifest if r["split"]=="train" and int(r["held_out_fold"])!=k]
        excluded = [r for r in manifest if int(r["held_out_fold"])==k]
        assert set(r["exam_id"] for r in source).isdisjoint(r["exam_id"] for r in excluded)
        assert set(r["full_sha256"] for r in source).isdisjoint(r["full_sha256"] for r in excluded)
        for split in ["train","val"]:
            group = [r for r in capsule if int(r["fold"])==k and r["split"]==split]
            assert {r["filename"] for r in group} == {r["filename"] for r in excluded if r["split"]==split}
            per_fold.append(dict(fold=k,fit_images=len(source),fit_exams=len({r["exam_id"] for r in source}),
                                 predicted_split=split,predicted_images=len(group),mean_dice=mean(group,"dice"),
                                 mean_iou=mean(group,"iou")))
    write_csv(dest/"particoes_capsula.csv",per_fold)
    write_csv(dest/"treinos_capsula.csv",[{"fold":fold,**row} for fold in range(3)
                                         for row in read_csv(src/f"fold_{fold}_history.csv")])
    validation = {r["filename"]:r for r in stats if r["split"]=="val"}
    scores = {r["filename"]:float(r["dice"]) for r in review if r["split"]=="val"}
    variants = ["256","384","512","native"]
    def metrics(tag,epoch):
        return read_csv(src/tag/f"val_{epoch}.csv")
    def reference(rows):
        return {r["filename"]:float(r["mean_foreground_iou"]) for r in rows}
    baseline = reference(metrics("256",0))
    histories,summary,groups,per_case = [],[],[],[]
    private = {r["filename"]:r for r in read_csv(src/"fila_cortex.csv")}
    for tag in variants:
        chosen = json.loads((src/tag/"summary.json").read_text())
        hist = read_csv(src/tag/"history.csv")
        assert len(hist)==6 and int(max(hist[1:], key=lambda r:float(r["mean_foreground_iou"]))["epoch"])==chosen["epoch"]
        histories.extend(hist)
        for epoch in range(6):
            values = metrics(tag,epoch)
            assert len(values)==50 and {r["filename"] for r in values}==set(exams)
            assert abs(mean(values,"mean_foreground_iou")-float(hist[epoch]["mean_foreground_iou"]))<1e-8
            for r in values:
                per_case.append({"resolution":tag,"epoch":epoch,"case":private[r["filename"]]["rank"],
                                 **{k:v for k,v in r.items() if k!="filename"}})
        best = metrics(tag,chosen["epoch"])
        if tag=="256":
            best256 = reference(best)
        for key,ref in [("vs_original256",baseline),("vs_best256",best256),("vs_own_initial",reference(metrics(tag,0)))]:
            delta = paired(best,ref,exams,weights)
            chosen.update({key+"_"+k:v for k,v in delta.items()})
        chosen["sha256"] = hashlib.sha256((src/tag/"best.pth").read_bytes()).hexdigest()
        summary.append(chosen)
        for row in best:
            p = private[row["filename"]]
            p[f"iou_cortex_{tag}"] = row["cortex_iou"]
            p["missed_cortex"] = validation[row["filename"]]["missed_cortex"]
        for variable in ["inter_dice","missed_cortex"]:
            for low in (True,False):
                part = [r for r in best if ((scores[r["filename"]] if variable=="inter_dice"
                        else float(validation[r["filename"]]["missed_cortex"])) < .5) == low]
                groups.append(dict(resolution=tag,measure=variable,group="<0.50" if low else ">=0.50",
                                   images=len(part),cortex_iou=mean(part,"cortex_iou"),
                                   mean_iou=mean(part,"mean_foreground_iou")))
    cortical = []
    for entry in summary:
        name = entry["resolution"]
        rows = metrics(name,entry["epoch"])
        cortex = [dict(filename=r["filename"], mean_foreground_iou=r["cortex_iou"]) for r in rows]
        if name == "256":
            cortex_base = reference(cortex)
        delta = paired(cortex,cortex_base,exams,weights)
        cortical.append(dict(resolution=name,delta_cortex_iou_vs_256=delta["delta_iou"],
                             p025=delta["p025"],p975=delta["p975"],images_improved=delta["images_improved"]))
    write_csv(dest/"comparacao_cortex.csv",cortical)
    write_csv(src/"revisao_com_metricas.csv",[
        r for r in private.values() if r["split"]=="val"])
    write_csv(dest/"comparacao.csv",summary)
    write_csv(dest/"epocas.csv",histories)
    write_csv(dest/"por_imagem.csv",per_case)
    write_csv(dest/"subgrupos.csv",groups)
    (dest/"metricas.json").write_text(json.dumps(dict(protocol=protocol,summary=summary,
        crops=description,subgroups=groups,history=histories),indent=2))
    lines = ["# Resolução e segmentação intrarrenal", "",
        "A comparação usa 50 imagens de validação de 40 exames. A época zero representa a aluna antes do ajuste na resolução indicada. A escolha entre as épocas 1 e 5 usa a maior IoU média.", "",
        "| Resolução | Época | IoU inicial | IoU ajustada | Dice médio | IoU córtex | IoU medula | IoU CEC |",
        "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for r in summary:
        name = r["resolution"].replace("native","Nativa")
        lines.append(f'| {name} | {r["epoch"]} | '+ " | ".join(fmt(r[k]) for k in
            ["initial_iou","mean_foreground_iou","mean_foreground_dice","cortex_iou","medulla_iou","central_echo_complex_iou"])+" |")
    lines += ["","## Diferença de IoU em relação ao ajuste a 256 pixels","",
        "| Resolução | Diferença | Intervalo de 95% | Imagens com melhora | Treino (s) | Pico de VRAM (MiB) | Inferência mediana (ms) | P90 (ms) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for r in summary:
        name = r["resolution"].replace("native","Nativa")
        diff = f'{fmt(r["vs_best256_delta_iou"])} | {fmt(r["vs_best256_p025"])} a {fmt(r["vs_best256_p975"])} | {r["vs_best256_images_improved"]}/50' if name!="256" else "Referência | – | –"
        lines.append(f'| {name} | {diff} | '+ " | ".join(number(r[k]) for k in
            ["total_train_seconds","peak_mib","median_ms","p90_ms"])+" |")
    lines += ["","## Perdas de validação na época selecionada","",
              "| Resolução | Dice Loss | Focal Loss | Boundary Loss | Soma |","|---|---:|---:|---:|---:|"]
    for r in summary:
        lines.append("| "+r["resolution"].replace("native","Nativa")+" | "+" | ".join(number(r[k],6) for k in ["dice","focal","boundary","combined"])+" |")
    lines += ["","Apenas a Dice Loss orientou o ajuste de pesos. Os demais valores são avaliações auxiliares na mesma previsão. Resoluções diferentes alteram a discretização das máscaras. A comparação principal é a IoU na imagem completa."]
    (dest/"tabelas.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    print("\n".join(lines))


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("src",type=Path)
    cli.add_argument("dest",type=Path)
    args = cli.parse_args()
    describe(args.src,args.dest)



