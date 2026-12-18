"""Overlay the predicted capsule and missed cortical pixels for technical review."""
import csv
from pathlib import Path
import argparse
import cv2
import numpy as np


def make_grid(folder):
    with (folder/"fila_cortex.csv").open(encoding="utf-8-sig") as handle:
        ranks = {r["filename"]:int(r["rank"]) for r in csv.DictReader(handle)}
    with (folder/"sizes.csv").open() as handle:
        cases = sorted([r for r in csv.DictReader(handle) if float(r["missed_cortex"])>=.50],
                       key=lambda r:-float(r["missed_cortex"]))
    root = Path("dataset_aumentado/dataset_intrarrenal/intermediario/kidneyus_regions")
    with (folder/"fila_cortex.csv").open(encoding="utf-8-sig") as handle:
        flags = {r["filename"]:r["review_reason"] for r in csv.DictReader(handle)}
    with (folder/"cobertura_critica.csv").open("w",encoding="utf-8-sig",newline="") as handle:
        writer = csv.DictWriter(handle,fieldnames=["rank","split","filename","missed_cortex","review_reason"])
        writer.writeheader()
        for r in cases:
            name = r["filename"]
            writer.writerow(dict(rank=ranks[name],split=r["split"],filename=name,
                                 missed_cortex=r["missed_cortex"],review_reason=flags[name]))
    for split in ("train","val"):
        panels = []
        for r in cases:
            if r["split"]!=split:
                continue
            name = r["filename"]
            frame = cv2.imread(str(root/"images"/name),0)
            area = root/"full_masks/annotator_1"
            def mask(path):
                return cv2.imread(str(path/name),0)>0
            cap = mask(area/"capsule")
            cortex = mask(area/"cortex") & cap & ~mask(area/"medulla") & ~mask(area/"central_echo_complex")
            pred = mask(folder/split)
            assert abs(float(r["missed_cortex"])-(cortex & ~pred).sum()/cortex.sum())<1e-8
            y,x = np.where(cap|pred)
            bounds = np.s_[max(y.min()-15,0):y.max()+16,max(x.min()-15,0):x.max()+16]
            img = cv2.cvtColor(frame[bounds],cv2.COLOR_GRAY2BGR)
            for selected,color in ((cortex&pred,[80,220,110]),(cortex&~pred,[30,80,255])):
                region = selected[bounds]
                img[region] = img[region]*.32+np.array(color)*.68
            for m,color in ((cap,(0,225,255)),(pred,(255,203,0))):
                contours,_ = cv2.findContours(m[bounds].astype(np.uint8),cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)
                cv2.drawContours(img,contours,-1,color,2)
            h,w = img.shape[:2]
            scale = min(500/w,260/h)
            patch = cv2.resize(img,(round(w*scale),round(h*scale)))
            out = np.zeros((300,510,3),np.uint8)
            out[32:32+len(patch),:patch.shape[1]]=patch
            cv2.putText(out,f"{ranks[name]:03}  {float(r['missed_cortex']):.1%} fora da mascara prevista",
                        (4,22),cv2.FONT_HERSHEY_SIMPLEX,.57,(245,245,245),1,cv2.LINE_AA)
            panels.append(out)
        if not panels:
            continue
        for start in range(0,len(panels),8):
            tiles = panels[start:start+8]
            if len(tiles)%2:
                tiles.append(np.zeros_like(tiles[0]))
            grid = np.vstack([np.hstack(tiles[i:i+2]) for i in range(0,len(tiles),2)])
            assert cv2.imwrite(str(folder/f"capsule_{split}_{start//8}.png"),grid)


    page = folder/"revisao.html"
    marker = '<section id="coverage">'
    body = page.read_text(encoding="utf-8").split(marker)[0].replace("</html>","")
    link = '<p><a href="#coverage">Ver a cobertura do córtex pela cápsula prevista</a></p>'
    if link not in body:
        body = body.replace("</h1>", "</h1>"+link)
    section = marker + """<h2>Cobertura do córtex pela cápsula prevista</h2>
    <p>O amarelo marca a cápsula manual e o azul-claro, a prevista. A área cortical de referência aparece em verde dentro da previsão e em vermelho fora dela. Cada percentual mede a fração do córtex manual que a máscara prevista excluiu.</p>
    <p>Estes são os casos com pelo menos metade da área cortical fora da previsão. Esta seleção é independente da fila de discordâncias entre anotadores. <a href="cobertura_critica.csv">Abrir CSV</a></p>"""
    for name,title in (("val","Validação"),("train","Treino")):
        section += f"<h2>{title}</h2>"
        for path in sorted(folder.glob(f"capsule_{name}_*.png")):
            section += f'<a href="#topo">Voltar à fila</a><img loading="lazy" src="{path.name}" alt="{title}">'
    page.write_text(body+section+"</section></html>",encoding="utf-8")


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("folder",type=Path)
    make_grid(cli.parse_args().folder)

