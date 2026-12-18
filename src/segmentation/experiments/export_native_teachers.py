"""Export native teacher consensus for local inspection. Never overwrite a reference."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from . import distill_native_inner as native
from . import train_oof_resolutions as oof


def preview(case, prediction, rank, score):
    _, image, _, ref, crop = case
    pane = cv2.cvtColor(image[crop], cv2.COLOR_GRAY2BGR)
    for labels, color in ((ref, (0,220,255)), (prediction, (255,210,0))):
        contours, _ = cv2.findContours((labels[crop]==1).astype(np.uint8),
                                        cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(pane, contours, -1, color, 2)
    canvas = np.zeros((pane.shape[0]+32,max(430,pane.shape[1]),3),np.uint8)
    canvas[32:,:pane.shape[1]] = pane
    cv2.putText(canvas,f"{rank:03}  Dice cortex = {score:.4f}",(6,23),
                cv2.FONT_HERSHEY_SIMPLEX,.6,(255,255,255),1,cv2.LINE_AA)
    return canvas


@torch.no_grad()
def export(source, run):
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    cases, inputs, geom = native.read_native(source)
    protocol = json.loads((run/"protocol.json").read_text())
    parent_dir = protocol.get("parents")
    for p in (*native.teacher_paths(parent_dir),run/"geometry.csv"):
        assert native.digest(p)==protocol["sha256"][p.name]
    assert [r["input_hash"] for r in geom]==[r["input_hash"] for r in oof.read_csv(run/"geometry.csv")]
    out = run/"pseudomasks"
    for folder in ("labels","cortex","probabilities","review"):
        (out/folder).mkdir(exist_ok=False,parents=True)
    unet,deeplab = native.teachers(parent_dir)
    rows = []
    for i,case in enumerate(cases):
        row,img,kidney,ref,crop = case
        if row["split"]!="train":
            continue
        name = row["filename"]
        x,_,_ = oof.collate([inputs[i]])
        h,w = inputs[i].shape[-2:]
        p = unet(x)[0,:,:h,:w].softmax(0)
        q = deeplab(x)["out"][0,:,:h,:w].softmax(0)
        fused = native.hard_mask((p+q)/2,x[0,2,:h,:w]>0).half()
        labels = native.full_labels(fused,case)
        agree = oof.pipe.metrics(native.full_labels(p,case),native.full_labels(q,case))
        target = oof.pipe.metrics(labels,ref)
        assert labels.shape==img.shape and not labels[~kidney].any()
        if not cv2.imwrite(str(out/"labels"/name),labels):
            raise OSError(name)
        if not cv2.imwrite(str(out/"cortex"/name),255*(labels==1).astype(np.uint8)):
            raise OSError(name)
        np.save(out/"probabilities"/Path(name).with_suffix(".npy"),fused.cpu().numpy())
        rows.append(dict(filename=name,split="train",status="pending_review",
                         top=crop[0].start,left=crop[1].start,height=h,width=w,
                         cortex_pixels=int((labels==1).sum()),
                         **{"teachers_"+k:v for k,v in agree.items()},
                         **{"manual_"+k:v for k,v in target.items()}))
    assert len(rows)==234
    rows.sort(key=lambda r:r["manual_cortex_dice"])
    by_name = {c[0]["filename"]:c for c in cases}
    for i,r in enumerate(rows,1):
        r["rank"]=i
        name=r["filename"]
        img = oof.pipe.read_gray(out/"labels"/name)
        view = preview(by_name[name],img,i,r["manual_cortex_dice"])
        if not cv2.imwrite(str(out/"review"/f"{i:03}.png"),view):
            raise OSError(name)
    oof.write_csv(out/"review.csv",rows)
    summary = dict(count=len(rows),empty_cortex=sum(not r["cortex_pixels"] for r in rows),
                   below_half=sum(r["manual_cortex_dice"]<.5 for r in rows),
                   mean_teacher_cortex_dice=float(np.mean([r["teachers_cortex_dice"] for r in rows])),
                   mean_manual_cortex_dice=float(np.mean([r["manual_cortex_dice"] for r in rows])))
    (out/"summary.json").write_text(json.dumps(summary,indent=2))
    text = """<!doctype html><html lang="pt-BR"><meta charset="utf-8">
    <title>Pseudomáscaras do córtex</title><style>
    body{max-width:1240px;margin:30px auto;font:17px system-ui;color:#143448;padding:0 20px}
    main{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,380px),1fr));gap:18px}
    figure{margin:0;padding-bottom:18px}img{width:100%;max-height:400px;object-fit:contain;background:black}
    a{color:#006b62}select{padding:6px;font:inherit}header{background:white;position:sticky;top:0;padding:12px 0}
    </style><h1>Revisão das pseudomáscaras do córtex</h1>
    <p>As 234 imagens pertencem ao treino. As sugestões aguardam revisão. A ordem começa pela menor concordância com a referência manual. <a href="review.csv">Abrir métricas</a></p>
    <header>Amarelo indica a referência manual. Azul-claro indica a sugestão dos professores.
    <select onchange="for(const f of document.querySelectorAll('figure'))f.hidden=Number(f.dataset.score)>=Number(this.value)">
    <option value="2">Todos</option><option value="0.5">Dice abaixo de 0,50</option></select></header><main>"""
    for r in rows:
        import html
        name = html.escape(r["filename"],quote=True)
        rank = r["rank"]
        text += (f'<figure data-score="{r["manual_cortex_dice"]}"><a href="review/{rank:03}.png">'
                 f'<img loading="lazy" alt="Caso {rank}" src="review/{rank:03}.png"></a>'
                 f'<figcaption>Caso {rank} · Dice entre professores {r["teachers_cortex_dice"]:.3f}<br>'
                 f'<a href="cortex/{name}">Córtex</a> · <a href="labels/{name}">Classes</a></figcaption></figure>')
    (out/"index.html").write_text(text+"</main></html>",encoding="utf-8")
    print(summary)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source",type=Path,default=Path("results/cortex_full_oof"))
    parser.add_argument("--run",type=Path,required=True)
    args=parser.parse_args()
    export(args.source,args.run)
