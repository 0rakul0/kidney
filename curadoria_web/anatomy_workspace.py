"""Independent anatomy workspace for the existing Curadoria Web server.

Only the explicitly prepared training session is exposed. No legacy inference,
annotations, automatic approval or external API calls are performed here.
"""
import copy
import csv
import hashlib
import json
import sys
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlparse, unquote, parse_qs

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.segmentation.experiments import g10_independent as g

class AnatomyWorkspace:
    def __init__(self,root):
        self.root=Path(root).resolve()
        self.lock=threading.RLock()

    def records(self):
        path=self.root/"manifest.json"
        if not path.is_file():
            raise ValueError("Prepare a sessão independente antes de abrir este módulo: "+str(self.root))
        m=json.loads(path.read_text(encoding="utf-8"))
        if m.get("version")!=g.VERSION or any(m.get(k) is not False for k in ("legacy_labels_used","legacy_predictions_used","test_access")):
            raise ValueError("Sessão não independente")
        folds=Path(__file__).resolve().parents[1]/g.FOLDS
        if m["folds_sha256"]!=g.sha(folds):
            raise ValueError("Manifesto de partição alterado")
        with folds.open(encoding="utf-8-sig",newline="") as f:
            original={r["filename"]:r for r in csv.DictReader(f)}
        records={}
        for r in m["records"]:
            row=original.get(r["filename"],{})
            expected="anat_"+hashlib.sha256(r["filename"].encode()).hexdigest()[:20]
            if r["id"]!=expected or r["id"] in records or r["split"]!="train" or row.get("split")!="train" or row.get("exam_id")!=r["exam"] or row.get("full_sha256")!=r["image_sha256"] or int(row["held_out_fold"])!=r["fold"]:
                raise ValueError("Caso fora da sessão de treino")
            records[r["id"]]=r
        return records

    def record(self,key):
        r=self.records().get(key)
        if r is None:
            raise ValueError("Caso inexistente")
        return r

    def image(self,r):
        path=self.root/"images"/(r["id"]+".png")
        x=cv2.imread(str(path),cv2.IMREAD_GRAYSCALE)
        if x is None or x.shape!=(r["height"],r["width"]) or g.digest(x)!=r["image_sha256"] or g.sha(path)!=r["png_sha256"]:
            raise ValueError("Imagem original alterada")
        return x

    def empty(self,r):
        return dict(version=g.VERSION,id=r["id"],image_sha256=r["image_sha256"],status="proposal",
            source="human_independent",legacy_reference_used=False,rim=[],regions={n:[] for n in g.CLASSES},
            landmarks={n:None for n in g.LANDMARKS},notes="",reviewer="",orientations=[])

    def proposal(self,r):
        p=self.root/"proposals"/(r["id"]+".json")
        if not p.is_file():
            return self.empty(r)
        v=json.loads(p.read_text(encoding="utf-8"))
        if v.get("version")!=g.VERSION or v.get("id")!=r["id"] or v.get("image_sha256")!=r["image_sha256"] or v.get("status")!="proposal":
            raise ValueError("Proposta sem proveniência compatível")
        if v.get("legacy_reference_used") is True or (v.get("source")=="ai_assisted_independent" and v.get("legacy_reference_used") is not False):
            raise ValueError("Proposta usa referência legada")
        self.geometry(r,v)
        v["source"]="ai_assisted_independent" if v.get("source")=="ai_assisted_independent" or any(v.get("regions",{}).values()) or v.get("rim") else "human_independent"
        v["legacy_reference_used"]=False
        v.setdefault("orientations",[])
        return v

    def point(self,r,p):
        x=np.asarray(p,dtype=float)
        if x.shape!=(2,) or not np.isfinite(x).all() or (x<0).any() or x[0]>r["width"]-1 or x[1]>r["height"]-1:
            raise ValueError("Ponto fora da imagem")
        return x.tolist()

    def geometry(self,r,v):
        shape=(r["height"],r["width"])
        if set(v.get("regions",{}))!=set(g.CLASSES) or set(v.get("landmarks",{}))!=set(g.LANDMARKS):
            raise ValueError("Classes ou marcos incompatíveis")
        g.rasterize(v["rim"],shape)
        for polygons in v["regions"].values():
            g.rasterize(polygons,shape)
        for p in v["landmarks"].values():
            if p is not None:
                self.point(r,p)
        vectors=v.get("orientations",[])
        if not isinstance(vectors,list) or len(vectors)>100:
            raise ValueError("Orientações inválidas")
        for pair in vectors:
            if not isinstance(pair,list) or len(pair)!=2:
                raise ValueError("Orientação exige base e ápice")
            self.point(r,pair[0]);self.point(r,pair[1])

    def revision(self,key):
        # Draft takes precedence, but approved snapshot remains visible in status.
        for folder in ("drafts","reviews"):
            p=self.root/folder/(key+".json")
            if p.is_file():
                return g.sha(p)
        p=self.root/"proposals"/(key+".json")
        return g.sha(p) if p.is_file() else ""

    def item(self,key):
        r=self.record(key)
        self.image(r)
        v=None
        for folder in ("drafts","reviews"):
            p=self.root/folder/(key+".json")
            if p.is_file():
                v=json.loads(p.read_text(encoding="utf-8"))
                self.geometry(r,v)
                if v.get("id")!=key or v.get("version")!=g.VERSION or v.get("image_sha256")!=r["image_sha256"]:
                    raise ValueError("Revisão incompatível")
                break
        if v is None:
            v=self.proposal(r)
        return dict(record=r,annotation=v,revision=self.revision(key))

    def listing(self):
        return [dict(**r,status=("draft" if (self.root/"drafts"/(k+".json")).is_file() else
            "reviewed_for_research" if (self.root/"reviews"/(k+".json")).is_file() else "proposal"))
            for k,r in self.records().items()]

    def atomic(self,path,v):
        path.parent.mkdir(parents=True,exist_ok=True)
        temp=path.with_name(path.name+"."+uuid.uuid4().hex+".tmp")
        g.write_json(temp,v)
        temp.replace(path)

    def save(self,key,payload):
        with self.lock:
            r=self.record(key)
            self.image(r)
            if payload.get("revision")!=self.revision(key):
                raise ValueError("Revisão mudou em outra janela. Reabra o caso.")
            v=copy.deepcopy(payload["annotation"])
            self.geometry(r,v)
            approve=payload.get("approve") is True
            reviewer=str(v.get("reviewer","")).strip()
            if not reviewer:
                raise ValueError("Informe o revisor")
            if approve and payload.get("confirmed") is not True:
                raise ValueError("Confirme a revisão de pesquisa")
            previous=self.item(key)["annotation"]
            source=previous.get("source","human_independent")
            if source not in ("human_independent","ai_assisted_independent"):
                source="ai_assisted_independent"
            v.update(version=g.VERSION,id=key,image_sha256=r["image_sha256"],source=source,
                legacy_reference_used=False,reviewer=reviewer,status="reviewed_for_research" if approve else "draft",
                reviewed_at=datetime.now(timezone.utc).isoformat(),clinical_validation=False)
            if approve:
                g.validate_review(r,v)
            draft=self.root/"drafts"/(key+".json")
            approved=self.root/"reviews"/(key+".json")
            for existing in (draft,approved):
                if existing.is_file():
                    old=json.loads(existing.read_text(encoding="utf-8"))
                    self.atomic(self.root/"history"/key/(uuid.uuid4().hex+".json"),old)
            target=approved if approve else draft
            self.atomic(target,v)
            # A new draft invalidates prior approval; do not silently export stale labels.
            other=draft if approve else approved
            if other.is_file():
                other.unlink()
            return self.item(key)

    def media(self,key,view):
        r=self.record(key)
        img=self.image(r)
        if view=="clahe":
            img=cv2.createCLAHE(clipLimit=2.,tileGridSize=(8,8)).apply(img)
        elif view=="edges":
            # Local image gradients only, NOT verified anatomical interfaces.
            dx=cv2.Sobel(img,cv2.CV_32F,1,0,ksize=3)
            dy=cv2.Sobel(img,cv2.CV_32F,0,1,ksize=3)
            mag=cv2.magnitude(dx,dy)
            img=cv2.normalize(mag,None,0,255,cv2.NORM_MINMAX).astype(np.uint8)
        elif view!="original":
            raise ValueError("Visualização inválida")
        ok,data=cv2.imencode(".png",img)
        if not ok:
            raise ValueError("Falha ao codificar imagem")
        return data.tobytes()

    def get(self,handler,path,query):
        if path=="/api/anatomy/items":
            handler.send_json({"items":self.listing()})
            return
        parts=path.split("/")
        if len(parts)==5 and parts[3]=="item":
            handler.send_json(self.item(unquote(parts[4])))
            return
        if len(parts)==5 and parts[3]=="media":
            body=self.media(unquote(parts[4]),query.get("view",["original"])[0])
            handler.send_response(200)
            handler.send_header("Content-Type","image/png")
            handler.send_header("Content-Length",str(len(body)))
            handler.send_header("Cache-Control","no-store")
            handler.end_headers()
            handler.wfile.write(body)
            return
        raise ValueError("Rota anatômica inválida")

    def post(self,handler,path):
        if path!="/api/anatomy/save":
            raise ValueError("Rota anatômica inválida")
        # Prevent arbitrary cross-origin form posts to the local editor.
        origin=handler.headers.get("Origin")
        host=handler.headers.get("Host")
        if origin and urlparse(origin).netloc!=host:
            raise ValueError("Origem não autorizada")
        if handler.headers.get("Content-Type","").split(";")[0]!="application/json":
            raise ValueError("Esperado JSON")
        length=int(handler.headers.get("Content-Length","0"))
        if not 0<length<=4_000_000:
            raise ValueError("Tamanho de revisão inválido")
        payload=json.loads(handler.rfile.read(length))
        handler.send_json(self.save(str(payload["id"]),payload))
