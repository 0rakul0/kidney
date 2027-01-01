"""Independent anatomy workspace for the existing Curadoria Web server.

Only the explicitly prepared training session is exposed. No legacy inference,
annotations, automatic approval or external API calls are performed here.
"""
import base64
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
from src.segmentation.spectral import wiener_preview, parameters_from_query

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

    def media(self,key,view,query=None):
        r=self.record(key)
        img=self.image(r)
        if view=="clahe":
            img=cv2.createCLAHE(clipLimit=2.,tileGridSize=(8,8)).apply(img)
        elif view=="wiener":
            img=wiener_preview(img,*parameters_from_query(query or {}))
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


    def atlas_info(self):
        meta_path=self.root/"atlas"/"manifest.json"
        if not meta_path.is_file():
            return {"available":False}
        meta=json.loads(meta_path.read_text(encoding="utf-8"))
        name=meta.get("source_file")
        if not isinstance(name,str):
            raise ValueError("Arquivo de atlas inválido")
        suffix="png" if name.endswith(".png") else "jpg" if name.endswith(".jpg") else ""
        source_sha=str(meta.get("source_sha256",""))
        display_name=meta.get("display_file")
        expected="source-"+source_sha[:16]+"."+suffix
        expected_display="display-"+source_sha[:16]+".png"
        if not suffix or len(source_sha)!=64 or name!=expected or display_name!=expected_display or len(str(meta.get("display_sha256","")))!=64:
            raise ValueError("Arquivo de atlas inválido")
        path=meta_path.parent/name
        display_path=meta_path.parent/display_name
        if not path.is_file() or g.sha(path)!=source_sha or not display_path.is_file() or g.sha(display_path)!=meta.get("display_sha256"):
            raise ValueError("Fonte ou prévia do atlas alterada")
        return {"available":True,**meta}

    def atlas_media(self):
        meta=self.atlas_info()
        if not meta.get("available"):
            raise ValueError("Importe uma referência anatômica primeiro")
        path=self.root/"atlas"/meta["display_file"]
        return path.read_bytes(),"image/png"

    def import_atlas(self,payload):
        title=str(payload.get("title","")).strip()
        source=str(payload.get("source","")).strip()
        version=str(payload.get("version","")).strip()
        license_name=str(payload.get("license","")).strip()
        if not all((title,source,version,license_name)):
            raise ValueError("Informe título, origem, versão e licença")
        if any(len(v)>500 for v in (title,source,version,license_name)):
            raise ValueError("Metadado do atlas excede 500 caracteres")
        encoded=payload.get("image_base64","")
        if not isinstance(encoded,str) or len(encoded)>11_200_000:
            raise ValueError("Imagem do atlas excede 8 MB")
        try:
            raw=base64.b64decode(encoded,validate=True)
        except Exception as exc:
            raise ValueError("Imagem base64 inválida") from exc
        if not raw or len(raw)>8_000_000:
            raise ValueError("Imagem do atlas excede 8 MB")
        if raw.startswith(b"\x89PNG\r\n\x1a\n"):
            suffix="png"
        elif raw.startswith(b"\xff\xd8\xff"):
            suffix="jpg"
        else:
            raise ValueError("Use uma imagem PNG ou JPEG")
        flags=cv2.IMREAD_UNCHANGED if suffix=="png" else cv2.IMREAD_COLOR
        image=cv2.imdecode(np.frombuffer(raw,dtype=np.uint8),flags)
        if image is None or image.ndim not in (2,3) or image.shape[0]<32 or image.shape[1]<32 or image.shape[0]>8192 or image.shape[1]>8192:
            raise ValueError("Dimensões inválidas para a imagem de atlas")
        if image.ndim==3 and image.shape[2] not in (3,4):
            raise ValueError("Imagem de atlas deve ter 1, 3 ou 4 canais")
        display_ok,display_data=cv2.imencode(".png",image)
        if not display_ok:
            raise ValueError("Falha ao normalizar a referência do atlas")
        display_raw=display_data.tobytes()
        with self.lock:
            atlas_dir=self.root/"atlas"
            meta_path=atlas_dir/"manifest.json"
            if meta_path.exists() and payload.get("replace") is not True:
                raise ValueError("Já existe um atlas. Confirme a substituição para importar outro.")
            atlas_dir.mkdir(parents=True,exist_ok=True)
            source_sha256=hashlib.sha256(raw).hexdigest()
            source_file="source-"+source_sha256[:16]+"."+suffix
            display_file="display-"+source_sha256[:16]+".png"
            (atlas_dir/source_file).write_bytes(raw)
            (atlas_dir/display_file).write_bytes(display_raw)
            meta={"title":title,"source":source,"version":version,"license":license_name,
                "source_file":source_file,"source_sha256":source_sha256,
                "display_file":display_file,"display_sha256":hashlib.sha256(display_raw).hexdigest(),
                "width":int(image.shape[1]),"height":int(image.shape[0]),
                "imported_at":datetime.now(timezone.utc).isoformat(),"role":"visual_reference_only"}
            self.atomic(meta_path,meta)
            return {"available":True,**meta}

    def registration_path(self,key):
        return self.root/"atlas"/"registrations"/(key+".json")

    def atlas_registration(self,key):
        r=self.record(key)
        path=self.registration_path(key)
        if not path.is_file():
            return None
        value=json.loads(path.read_text(encoding="utf-8"))
        atlas=self.atlas_info()
        if value.get("image_sha256")!=r["image_sha256"] or value.get("atlas_sha256")!=atlas.get("source_sha256"):
            raise ValueError("Registro de atlas incompatível com as fontes atuais")
        return value

    def save_atlas_registration(self,key,payload):
        with self.lock:
            r=self.record(key)
            self.image(r)
            atlas=self.atlas_info()
            if not atlas.get("available"):
                raise ValueError("Importe uma referência anatômica primeiro")
            raw_points=payload.get("points")
            roles={"contour","pole_1","pole_2","hilum_cec"}
            if not isinstance(raw_points,dict) or not 3<=len(raw_points)<=4 or not set(raw_points).issubset(roles):
                raise ValueError("Registre três ou quatro correspondências anatômicas distintas")
            src=[];dst=[]
            for role,pair in raw_points.items():
                if not isinstance(pair,dict):
                    raise ValueError("Correspondência inválida: "+role)
                a=np.asarray(pair.get("source"),dtype=float)
                b=np.asarray(pair.get("target"),dtype=float)
                if a.shape!=(2,) or not np.isfinite(a).all() or (a<0).any() or a[0]>=atlas["width"] or a[1]>=atlas["height"]:
                    raise ValueError("Ponto de atlas fora da imagem: "+role)
                dst.append(self.point(r,pair.get("target")))
                src.append(a.tolist())
            src=np.asarray(src,dtype=np.float64)
            dst=np.asarray(dst,dtype=np.float64)
            design=np.column_stack([src,np.ones(len(src),dtype=np.float64)])
            if np.linalg.matrix_rank(design,tol=1e-7)<3:
                raise ValueError("Correspondências colineares ou muito próximas")
            coefficients,_,_,_=np.linalg.lstsq(design,dst,rcond=None)
            base=coefficients.T
            linear=base[:,:2]
            if not np.isfinite(base).all() or abs(float(np.linalg.det(linear)))<1e-6 or np.linalg.cond(linear)>1000:
                raise ValueError("Registro afim degenerado")
            transform=payload.get("transform",{})
            if not isinstance(transform,dict):
                raise ValueError("Ajuste do atlas inválido")
            vals=[float(transform.get(k,d)) for k,d in (("scale",1),("rotation",0),("dx",0),("dy",0),("opacity",.28))]
            scale,rotation,dx,dy,opacity=vals
            if not np.isfinite(vals).all() or not .5<=scale<=2 or not -180<=rotation<=180 or abs(dx)>r["width"] or abs(dy)>r["height"] or not 0<=opacity<=.7:
                raise ValueError("Ajuste do atlas fora dos limites permitidos")
            theta=np.deg2rad(rotation);co=np.cos(theta)*scale;si=np.sin(theta)*scale
            cx=(r["width"]-1)/2;cy=(r["height"]-1)/2
            correction=np.array([[co,-si,cx+dx-co*cx+si*cy],[si,co,cy+dy-si*cx-co*cy],[0,0,1]],dtype=float)
            base3=np.vstack([base,[0,0,1]])
            matrix=(correction@base3)[:2]
            predicted=design@base.T
            rmse=float(np.sqrt(np.mean(np.sum((predicted-dst)**2,axis=1))))
            value={"version":1,"id":key,"image_sha256":r["image_sha256"],
                "atlas_sha256":atlas["source_sha256"],"points":raw_points,
                "base_matrix":base.tolist(),"matrix":matrix.tolist(),"registration_rmse_px":rmse,
                "transform":{"scale":scale,"rotation":rotation,"dx":dx,"dy":dy,"opacity":opacity},
                "registration":"manual_affine","visual_reference_only":True,
                "saved_at":datetime.now(timezone.utc).isoformat()}
            self.atomic(self.registration_path(key),value)
            return value

    def get(self,handler,path,query):
        if path=="/api/anatomy/items":
            handler.send_json({"items":self.listing()})
            return
        if path=="/api/anatomy/atlas":
            handler.send_json(self.atlas_info())
            return
        if path=="/api/anatomy/atlas/source":
            body,mime=self.atlas_media()
            handler.send_response(200)
            handler.send_header("Content-Type",mime)
            handler.send_header("Content-Length",str(len(body)))
            handler.send_header("Cache-Control","no-store")
            handler.end_headers()
            handler.wfile.write(body)
            return
        parts=path.split("/")
        if len(parts)==6 and parts[3]=="atlas" and parts[4]=="registration":
            handler.send_json({"registration":self.atlas_registration(unquote(parts[5]))})
            return
        if len(parts)==5 and parts[3]=="item":
            handler.send_json(self.item(unquote(parts[4])))
            return
        if len(parts)==5 and parts[3]=="media":
            body=self.media(unquote(parts[4]),query.get("view",["original"])[0],query)
            handler.send_response(200)
            handler.send_header("Content-Type","image/png")
            handler.send_header("Content-Length",str(len(body)))
            handler.send_header("Cache-Control","no-store")
            handler.end_headers()
            handler.wfile.write(body)
            return
        raise ValueError("Rota anatômica inválida")

    def post(self,handler,path):
        allowed=path in ("/api/anatomy/save","/api/anatomy/atlas/import","/api/anatomy/atlas/registration")
        if not allowed:
            raise ValueError("Rota anatômica inválida")
        origin=handler.headers.get("Origin")
        host=handler.headers.get("Host")
        if origin and urlparse(origin).netloc!=host:
            raise ValueError("Origem não autorizada")
        if handler.headers.get("Content-Type","").split(";")[0]!="application/json":
            raise ValueError("Esperado JSON")
        limit=12_000_000 if path.endswith("/import") else 4_000_000
        length=int(handler.headers.get("Content-Length","0"))
        if not 0<length<=limit:
            raise ValueError("Tamanho da solicitação inválido")
        payload=json.loads(handler.rfile.read(length))
        if path=="/api/anatomy/atlas/import":
            handler.send_json({"atlas":self.import_atlas(payload)})
        elif path=="/api/anatomy/atlas/registration":
            handler.send_json({"registration":self.save_atlas_registration(str(payload["id"]),payload)})
        else:
            handler.send_json(self.save(str(payload["id"]),payload))
