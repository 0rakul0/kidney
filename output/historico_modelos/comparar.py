import csv,json,hashlib,torch,cv2,numpy as np
from pathlib import Path
from src.segmentation.experiments.train_inner_unet import build_model,IntrarenalMulticlassDataset,metrics_from_logits
from src.segmentation.experiments.train_inner_deeplab import roi_bounds
from src.segmentation.experiments.review_cortex_oof import labels,FULL
def read(p):return list(csv.DictReader(p.open(encoding="utf-8-sig")))
def gray(p):return cv2.imread(str(p),0)
def digest(x):return hashlib.sha256(x.tobytes()).hexdigest()
g=Path('results/family_g_16')
ref={x['filename']:x for x in json.loads((g/'control_s42/protocol.json').read_text())['reader_hashes'] if x['split']=='val'}
p=Path('dataset_aumentado/dataset_intrarrenal/supervisionado/regions_multiclass_annotator_1')
for split in ['train','val','test']:
 print(split,len(set(x['filename'] for x in read(p/split/'manifest.csv'))&ref.keys()))
ds=IntrarenalMulticlassDataset(p/'val')
dev='cuda' if torch.cuda.is_available() else 'cpu'
model=build_model();model.load_state_dict(torch.load('models/intrarenal_unet_multiclass_annotator1.pth',map_location='cpu',weights_only=True));model.to(dev).eval()
def dice(a,b):return 2*(a&b).sum()/(a.sum()+b.sum())
def infer(x):
 with torch.no_grad():return model(x.to(dev)).cpu()
xs,ys=zip(*[ds[i] for i in range(len(ds))])
logits=torch.cat([infer(x) for x in torch.stack(xs).split(8)])
truth=torch.stack(ys)
print('val global',metrics_from_logits(logits,truth,4)['cortex_dice'])
pred=logits.argmax(1).numpy()==1
scores=[dice(a,b) for a,b in zip(pred,truth.numpy()==1)]
print('val image',np.mean(scores))
gs=[]
for seed in [42,123,2026]:
 d=g/f'control_s{seed}';ep=json.loads((d/'summary.json').read_text())['epoch']
 gs.append({r['filename']:float(r['cortex_dice']) for r in read(d/f'val_{ep}.csv') if r['reference']=='A1_50'})
out=[]
for i,n in enumerate(ds.names):
 if n not in ref:continue
 t,k,_=labels(n);im=gray(FULL/'images'/n)
 assert digest(t)==ref[n]['sha256_a']
 def native(mask):
  x,y,r,b=roi_bounds(mask);sl=np.s_[y:b,x:r]
  u=cv2.resize(im[sl],(256,256));u=cv2.createCLAHE(clipLimit=2.,tileGridSize=(8,8)).apply(u).astype('float32')/255.
  v=cv2.resize(mask[sl].astype('uint8'),(256,256),interpolation=cv2.INTER_NEAREST).astype('float32')
  z=infer(torch.from_numpy(np.stack([u,u*v,v]))[None])[0]
  pr=np.zeros_like(t)
  pr[sl]=cv2.resize(z.argmax(0).numpy().astype('uint8'),(r-x,b-y),interpolation=cv2.INTER_NEAREST)
  return dice((pr==1)&mask,t==1)
 cap=gray(Path('results/native_capsule_04/val')/n)>0
 out.append([n,ref[n]['exam'],scores[i],native(k),native(cap),np.mean([a[n] for a in gs]),*[a[n] for a in gs]])
v=np.array([r[2:] for r in out])
print(len(out),len(set(r[1] for r in out)),v.mean(0),sum(v[:,3]>v[:,2]))
with open('output/historico_modelos/comparacao_validacao.csv','w',newline='',encoding='utf-8-sig') as f:
 w=csv.writer(f,delimiter=';');w.writerow(['Imagem','Exame','UNet_256_manual','UNet_nativa_manual','UNet_nativa_prevista','G7_controle_media','G7_42','G7_123','G7_2026']);w.writerows(out)

