from pathlib import Path
import csv,collections,re,statistics as st,math,html
import json,datetime as dt
def read(f):return list(csv.DictReader(f.open(encoding="utf-8-sig")))
def show(f):
 a=read(f);print(f,len(a),str(a[0])[:500])
def date(f):return dt.datetime.fromtimestamp(f.stat().st_mtime).strftime('%m%d %H:%M')
def js(f):return json.loads(f.read_text(encoding="utf-8-sig"))
R=Path('results')
D=Path('docs/experimentos')
S=R/'segmentation_experiments'

O=Path('output/historico_modelos');O.mkdir(exist_ok=True,parents=True)
rows=[]
def stamp(f):return dt.datetime.fromtimestamp(f.stat().st_mtime)
def avg(v):return st.mean(map(float,v))
K=['mean_foreground_dice','mean_foreground_iou','cortex_dice','medulla_dice','central_echo_complex_dice']
def metrics(a):return [avg(r[k] for r in a) if k in a[0] else None for k in K]
def add(f,g,name,scope,v,sec=None,typ='',files=None,seeds='',ep='',note=''):
 files=list(dict.fromkeys((files or [])+[f]))
 times=[stamp(x) for x in files]
 begin=min(times);end=max(times)
 if typ=='Total' and sec:begin=end-dt.timedelta(seconds=sec)
 rows.append([g,name,scope,begin,end,round((end-begin).total_seconds()) if begin!=end else None,round(sec,2) if sec else None,typ,seeds,ep,*(list(v)+[None]*5)[:5],note,' | '.join(x.as_posix() for x in files)])
def hist(files):
 a=[x for f in files for x in read(f)]
 if not a:return None
 for key in ['train_seconds','seconds']:
  if all(x.get(key) for x in a):return sum(float(x[key]) for x in a)
def group(a,key):
 d=collections.defaultdict(list)
 for r in a:d[key(r)].append(r)
 return d
for f in list(S.glob('*summary.json'))+list(S.rglob('*distill*summary.json'))+list(R.glob('intrarenal*/*/summary.json'))+list(R.glob('capsule_distillation*/*/*summary.json')):
 a=js(f);name=f.name[:-13] if f.name!='summary.json' else f.parent.name
 if 'smoke' in name:continue
 note='';n=a.get('test_samples') or a.get('dataset_sizes',{}).get('test') or ''
 scope='Teste'
 if 'student_metrics' in a:
  g='Destilação · cápsula';m=a['student_metrics']['test'];v=[m['dice'],m['iou']];n=a['samples']['test']
  if not a.get('independent_test'):note='Sem teste independente'
 elif 'predicted_roi' in a:
  for k in ['oracle_roi','predicted_roi']:
   add(f,'Duas etapas',f.parent.parent.name+' / '+k,'Teste · '+str(a['samples']),metrics([a[k]]),note='ROI de referência' if k=='oracle_roi' else 'Dice da cápsula %.4f'%a['capsule_dice_mean'])
  continue
 elif isinstance(a.get('test'),dict) and K[0] in a['test']:
  g='Intrarrenal' if 'student' not in name else 'Destilação · interna';v=metrics([a['test']]);n=n or ('51' if 'grouped' in name else '50')
 elif 'test_dice' in a:
  g='Medula' if 'medulla' in name else 'Córtex' if 'cortex' in name else 'Cápsula'
  if 'fold_' in name:scope='Fold';g='Cápsula · CV'
  if 'dataset_geral' in name:note='Acervo misto com pseudomáscaras'
  if 'dedup_' in name:note='Resumo de treino. Ver também benchmark padronizado.'
  v=[a['test_dice'],a.get('test_iou')]
 else:continue
 add(f,g,name,scope+' · '+str(n),v,a.get('elapsed_seconds'),'Total',ep=a.get('best_epoch',''),note=note)
f=S/'kidneyus_capsule_deduplicated_benchmark/benchmark_results.csv'
for r in read(f):
 t=S/(Path(r['checkpoint']).stem+'_summary.json');a=js(t)
 add(f,'Benchmark · cápsula',r['model'],'Teste · 70',[float(r['dice']),float(r['iou'])],files=[t],note='KidneyUS deduplicado • %.2f FPS'%float(r['fps']))
f=next(S.glob('kidneyus_nnunet_runs/*/summary.json'));a=js(f)['metrics_summary']
add(f,'Cápsula','nnU-Net 2D mixed','Teste · 102',[a['dice_mean'],a['iou_mean']])
for f in R.glob('iou_refino_01/**/validation.csv'):
 for x in read(f):add(f,'Refino IoU',x['model'],'Validação',metrics([x]),ep=x['epoch'])
for f in R.glob('native_capsule_*/capsule.csv'):
 a=[x for x in read(f) if x['split']=='val'];h=list(f.parent.glob('*history.csv'))
 add(f,'Cápsula nativa',f.parent.name,'Validação · 50',[avg(x[k] for x in a) for k in ['dice','iou']],hist(h),'Épocas' if hist(h) else '',h)
for d,g in [('cortex_full_oof','Córtex OOF'),('native_parents_01','Pais nativos'),('distill_native_*','Destilação nativa'),('native_experts_01','Especialistas'),('family_f_01','Família F'),('f7_f10_01','Família F'),('f11_f14_01','Família F'),('family_g_01','G3'),('family_g_03','G3b / G4'),('family_g_11','G6h1'),('family_g_16','G7'),('family_g_17','G8')]:
 fs=[x for y in R.glob(d) for x in y.rglob('history.csv') if (x.parent/'summary.json').exists() and 'interrompido' not in str(x)]
 for nm,h in group(fs,lambda x:re.sub(r'_s\d+$','',x.parent.name)+(' CUDA v2' if 'cuda_v2' in str(x) else '')).items():
  h.sort(key=lambda x:int(x.parent.name.split('_s')[-1]) if re.search('_s[0-9]+$',x.parent.name) else 0)
  a=[];files=[];epochs=[];notes=''
  for t in h:
   p=t.parent;f=p/'summary.json';r=js(f);ep=r['epoch'];epochs.append(str(ep));files.extend([x for x in [p/'protocol.json',t,f] if x.exists()])
   if g in ['G7','G8','G6h1']:
    val=p/('metrics.csv' if g=='G6h1' else 'val_%s.csv'%ep);files.append(val)
    vals=[x for x in read(val) if x['reference']=='A1_50'];assert len(vals)==50
    q=dict(zip(K,metrics(vals)))
    if abs(q[K[1]]-r[K[1]])>1e-5:print('diff',p,q[K[1]],r[K[1]])
    a.append(q)
   else:a.append(r)
  if g=='Família F' and nm=='F5':nm+=' · '+('20 épocas' if len(h)>1 else '5 épocas')
  if len(h)>1:notes='Média das sementes 42 / 123 / 2026'
  if g in ['G7','G8','G6h1'] and '0' in epochs:notes+=' • Época 0 selecionada em '+str(epochs.count('0'))+' execução(ões)'
  sec=hist(h)
  add(f,g,nm,'Validação · A1 50' if g in ['G7','G8','G6h1','G3b / G4','G3','Família F'] else 'Validação',metrics(a),sec,'Épocas' if sec else '',files,len(h),'/'.join(epochs),notes)

f=R/'iou_refino_01/dice_15/summary.json';a=js(f);h=[f.parent/'dice_history.csv']
add(f,'Refino IoU','Dice · 15 épocas','Validação',metrics([a]),hist(h),'Épocas',h,ep=a['epoch'])
for f in [D/'g0_manual/metricas.csv',*R.glob('family_g_0[12]/*/summary.csv')]:
 for (name,mode),a in group([x for x in read(f) if x['reference']=='A1'],lambda x:(x['model'],x.get('mode',''))).items():
  if not name.startswith('G') and not mode:continue
  if 'G2b' in str(f) and name.startswith('G1'):continue
  vals=[avg(x[k] for x in a) for k in ['dice','iou']]+[avg(x['dice'] for x in a if x.get('structure',x.get('region'))==s) for s in ['cortex','medulla','cec']]
  add(f,'G0 · controle' if mode else 'G1 / G2',name+' '+mode,'Validação · A1 50',vals,seeds=3 if mode else '',note='Média das três estruturas. '+('Modo de cápsula '+mode if mode else 'Atlas e fusão'))
for i,g in [(4,'G5 / G6'),(5,'G6b'),(8,'G6f'),(9,'G6f2'),(10,'G6g'),(12,'G6h2b'),(17,'G8 · oráculo'),(18,'G9b')]:
 d=R/f'family_g_{i:02}'
 fs=list(d.glob('*s*/metrics.csv')) if i<10 else list(d.glob('report*2026/metrics.csv')) if i==10 else [d/{12:'metrics.csv',17:'oracle/metrics.csv',18:'G9b/prediction_metrics.csv'}[i]]
 assert fs
 for (name,margin),a in group([x for f in fs for x in read(f) if x['reference']=='A1_50'],lambda x:(x['model'],x.get('margin_pct',''))).items():
  if name=='G3b' or (i==12 and name=='G6g_individual'):continue
  h=list(d.glob(name+'_s*/history.csv')) if i==10 else list(d.glob('s*/fold_*/history.csv')) if i==5 and name=='G6b' else []
  v=metrics(a) if i!=12 else [avg(x['value'] for x in a if x['metric']==k) for k in K]
  assert len(a)==(1200 if i==12 else 150),(i,name,len(a))
  add(fs[0],g,name+(' · margem '+margin+'%' if margin else ''),'Validação · A1 50',v,hist(h),'Épocas' if hist(h) else '',fs+h,3,note='Média por imagem e semente. '+('Diagnóstico de geometria' if i==18 else 'Comparação com cápsula de referência' if i==17 else ''))
f=R/'family_g_18/G9a/coverage.csv'
for margin,a in group([x for x in read(f) if x['reference']=='A1' and x['split']=='val'],lambda r:r['margin_pct']).items():
 add(f,'G9a','ROI · margem '+margin+'%','Validação · A1 50',[None,avg(x['capsule_iou'] for x in a)],note='IoU da cápsula • teto de recall cortical %.4f'%avg(x['class_1_recall_ceiling'] for x in a))
f=R/'family_g_14/regional_overlap.csv'
for name,a in group([x for x in read(f) if x['reader']=='A1'],lambda r:r['model']).items():
 z=group(a,lambda r:(r['seed'],r['filename']))
 assert len(z)==150
 def cd(b):return 2*sum(float(x['hit_px']) for x in b)/sum(float(x['reference_px'])+float(x['predicted_px']) for x in b)
 add(f,'G6h3b',name,'Validação · A1 50',[None,None,avg(cd(b) for b in z.values())],seeds=3,note='Dice cortical recalculado pela soma dos quatro setores de cada imagem')
for i in [3,4]:
 f=R/f'family_r_{i:02}/summary.json';a=js(f)['results']
 for shift,b in (a if i==4 else {'0':a}).items():
  for name,r in b.items():add(f,'TRUSTED · R'+str(i),name+' · plano '+shift,'Validação · 12 rins',[r['mean_dice'],r['mean_iou']],note='Reconstrução 3D com orientação conhecida • 7 pacientes')
f=R/'renal_classifier/metrics.json';a=js(f)
add(f,'Classificação','Classificador renal','Teste · 6',[],note='Acurácia %.4f • F1 %.4f • ROC AUC %.4f'%(a['accuracy'],a['f1'],a['roc_auc']))
rows.sort(key=lambda x:(x[3],x[1]))

for x in rows:
 if x[1] in ['native_capsule_02','native_capsule_03','native_capsule_04']:
  x[6]=None;x[7]='';x[15]='Históricos idênticos à cápsula 01. Duração própria indisponível.'
 if x[0]=='Córtex OOF':x[1]='Resolução '+x[1]
 if x[0]=='G7' and x[1]=='control':x[1]='G7 · controle'
 if x[0]=='G6h3b':x[15]=x[15].replace('dos quatro setores','dos setores')
 if x[0]=='G8 · oráculo' and 'manual' in x[1]:x[15]='Usa máscara manual A1 como entrada. Limite experimental.'
 if x[0]=='G0 · controle':x[15]+=' • comparação exploratória'
 assert all(v is None or 0<=v<=1 for v in x[10:15])
import subprocess
log=subprocess.check_output(['git','log','--format=DATE%as %h','--name-only','HEAD','--','src/segmentation/experiments'],encoding='utf8',errors='replace')
gitrows=[]
for g,pat in [('U-Net e variantes','train_unet'),('DeepLab','train_deeplab'),('SegFormer','train_segformer'),('Intrarrenal','train_inner'),('Destilação','train_distill|distill_native'),('Especialistas','native_experts|scale_experts'),('Família F','family_f|run_f'),('G0','^g0'),('G1–G2','^g1[b_]'),('G3–G4','^g3'),('G5–G6','^g[56]|capsule_propagation|capsule_spatial'),('G7','^g7'),('G8','^g8'),('G9','^g9'),('G10','^g10'),('H · perfis','^cortical_')]:
 commits=set()
 for line in log.splitlines():
  if line.startswith('DATE'):c=line[4:]
  elif line and re.search(pat,Path(line).name):commits.add(c)
 if commits:
  a,b=min(commits),max(commits);days=(dt.date.fromisoformat(b[:10])-dt.date.fromisoformat(a[:10])).days
  gitrows.append([g,a[:10],b[:10],str(days)+' d' if days else 'Uma data',str(len(commits)),pat])
def dur(s):
 if s is None:return '—'
 h,z=divmod(round(s),3600);m,s=divmod(z,60);return f'{h:02}:{m:02}:{s:02}'
def fmt(v):return '—' if v==None else f'{v:.4f}'.replace('.',',')
def esc(v):return html.escape(str(v))
def frozen(x):
 g,n,sc,b,e,w,s,t,l,ep,*_=x
 return [g,n,sc,b.strftime('%d/%m/%Y %H:%M:%S') if w else '',e.strftime('%d/%m/%Y %H:%M:%S'),dur(w),dur(s),t,l,ep,*map(fmt,x[10:15]),x[15],x[16]]
head=['Geração','Modelo ou condição','Avaliação','Início documentado ou estimado','Último registro','Intervalo','Tempo registrado','Tipo de tempo','Execuções agrupadas','Época selecionada','Dice','IoU','Dice córtex','Dice medula','Dice CEC','Observação','Fontes']
with (O/'resultados.csv').open('w',encoding='utf-8-sig',newline='') as out:
 w=csv.writer(out,delimiter=';');w.writerow(head+['Tempo registrado (s)','Intervalo (s)'])
 for x in rows:
  a=frozen(x);a[9]=str(a[9]).replace('/',' • ');w.writerow(a+[str(x[6]).replace('.',',') if x[6] else '',x[5]])

doc="""<!doctype html><html lang=pt-BR><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1"><title>Histórico dos modelos renais</title>
<style>*{box-sizing:border-box}body{margin:0;background:#f2f6f7;color:#173448;font:15px/1.5 Segoe UI,Arial,sans-serif}main{margin:auto;max-width:1700px;padding:2vw}header{background:#11334a;color:white;padding:24px 3vw}h1{font-size:30px;margin:2px 0}header small{color:#7ae0cb;letter-spacing:2px}p{max-width:1100px;margin:8px 0}summary{font-weight:bold;cursor:pointer}details{margin:14px 0}select,input,button,.link{padding:9px 12px;background:white;border:1px solid #b7cbd1;color:#14364c;border-radius:6px;font:inherit}button,.link{cursor:pointer}a{color:#006e69}nav{display:flex;gap:8px;flex-wrap:wrap;align-items:center;margin:14px 0}#count{margin-left:auto;font-weight:bold}.wrap{max-height:66vh;overflow:auto;border:1px solid #cadada;border-radius:8px;background:white}table{border-collapse:separate;border-spacing:0;font-size:13px;font-variant-numeric:tabular-nums;width:100%}th,td{padding:9px 11px;text-align:left;border-bottom:1px solid #deeaed;white-space:nowrap}th{position:sticky;top:0;background:#17455c;color:white;z-index:2}#grid th{cursor:pointer}#grid td:first-child,#grid th:first-child{position:sticky;left:0;max-width:255px;white-space:normal;min-width:170px;overflow-wrap:anywhere;font-weight:600;background:#e7f2f3}#grid th:first-child{background:#17455c;z-index:3}td:nth-child(6),td:nth-child(7){font-weight:bold;color:#006559}td.memo{white-space:normal;min-width:250px}tr:hover td{background:#e0f8f1}small{color:#526f79}footer{margin-top:12px}#git{background:white}</style>
<header><small>AC-MOE RENAL　 /　 2026</small><h1>Histórico dos modelos renais</h1>Experimentos, duração e resultados até 27 de dezembro</header><main>
<p><b>Como ler a tabela</b>　Cada linha representa uma avaliação, variante ou controle. Um mesmo modelo pode aparecer em vários protocolos. Compare apenas a mesma tarefa, divisão, referência e tipo de entrada.</p>
<p>Na G8, o Dice cortical passou de <b>0,6143</b> com a cápsula prevista para <b>0,6921</b> com a cápsula manual A1. A segunda condição usa informação privilegiada. Ambas foram avaliadas nas mesmas 50 imagens de validação.</p>
<details><summary>Como foram calculados os tempos e as métricas</summary>
<p>O intervalo vai do primeiro ao último arquivo associado à rodada, pelas datas locais de modificação. Pode incluir pausas, outras execuções e cópias. Quando há somente um registro sem duração, mostro apenas a data final. Não há registro confiável da retirada de uso de cada modelo.</p>
<p><b>Total</b> usa elapsed_seconds do resumo, com início estimado por subtração. <b>Épocas</b> soma train_seconds ou seconds de todas as épocas registradas, inclusive nas diferentes sementes ou partições. Pode excluir preparação e validação. Históricos podem ser gravados só ao final. Por isso o intervalo pode ser menor que a soma das épocas. O traço indica ausência de dado ou métrica inaplicável.</p>
<p>Dice e IoU são da estrutura avaliada nas tarefas binárias e médias das três estruturas na segmentação interna. CEC significa complexo ecogênico central. Nas avaliações G com arquivos individuais, usei médias por imagem e semente na referência A1, que podem diferir das médias balanceadas por exame. A ordem das épocas é 42, 123, 2026 quando há três sementes. Época 0 representa o estado inicial. Os recortes e as referências variam entre protocolos históricos.</p>
<p>Entram os resumos e históricos locais identificáveis. Foram excluídas execuções abortadas, testes rápidos, previsões sem referência e análises de descritores da família H. G9 é diagnóstico. G10 ainda não tem um novo modelo treinado no acervo verificado. Os caminhos das fontes são relativos à raiz do projeto.</p></details>
<details><summary>Tempo de desenvolvimento no Git por família</summary><p>Da primeira à última alteração nos módulos selecionados em src/segmentation/experiments até 68dfb21c. O filtro usa expressões regulares sobre nomes de arquivos. Renomeações e código anterior em outras pastas podem encurtar a janela.</p><div class=wrap><table id=git><tr><th>Família<th>Primeiro commit<th>Último commit<th>Intervalo<th>Commits<th>Filtro</tr>"""
doc+=''.join('<tr>'+''.join('<td>'+esc(v)+'</td>' for v in row)+'</tr>' for row in gitrows)

doc+='''</table></div></details><nav><input id=q placeholder="Buscar modelo ou termo" aria-label="Buscar"><select id=fam aria-label="Geração"><option value="">Todas as gerações</option>'''+''.join('<option>'+esc(x)+'</option>' for x in sorted(set(r[0] for r in rows)))+'''</select><select id=split aria-label="Avaliação"><option value="">Todas as avaliações</option><option>Teste</option><option>Validação</option><option>Fold</option></select><button id=clear>Limpar</button><a class=link href="resultados.csv" download>Baixar CSV</a><span id=count></span></nav><div class=wrap><table id=grid><thead><tr>'''
order=[1,0,2,4,6,10,12,11,13,14,5,3,7,8,9,15,16]
for k in order:doc+='<th>'+{6:'Tempo registrado',4:'Último registro',3:'Início',8:'Execuções',9:'Época',12:'Dice córtex'}.get(k,head[k])+' ↕</th>'
doc+='</tr></thead><tbody>'
for x in rows:
 a=frozen(x);doc+='<tr>'
 for k in order:
  v=a[k];sort=x[k] if k in [3,4,5,6,10,11,12,13,14] else v
  if k==3 and not v:sort=None
  s=esc(v or '—')
  if k==16:s='<details><summary>Arquivos</summary>'+''.join('<a href="../../'+esc(p)+'">'+esc(p)+'</a><br>' for p in v.split(' | '))+'</details>'
  doc+='<td class="'+('memo' if k==15 else '')+'" data-key="'+esc(sort if sort!=None else '')+'">'+s+'</td>'
 doc+='</tr>'
doc+='''</tbody></table></div><footer>Tempo em horas, minutos e segundos. Clique nos títulos para ordenar e role para a direita para ver as fontes. O CSV contém todas as linhas.</footer></main>
<script>const el=id=>document.getElementById(id),body=el('grid').tBodies[0],rows=Array.from(body.rows),q=el('q'),family=el('fam'),split=el('split');
function filter(){let n=0;for(const r of rows){r.hidden=!(r.textContent.toLowerCase().includes(q.value.toLowerCase())&&(!family.value||r.cells[1].textContent===family.value)&&r.cells[2].textContent.startsWith(split.value));if(!r.hidden)n++}el('count').textContent=n+' de '+rows.length+' registros'}
for(const e of [q,family,split])e.oninput=filter;el('clear').onclick=()=>{q.value=family.value=split.value='';filter()};filter();
let last=-1,sign=1;Array.from(el('grid').tHead.rows[0].cells).forEach((h,i)=>h.onclick=()=>{sign=last===i?-sign:(i>=4&&i<=10?-1:1);last=i;rows.sort((a,b)=>{let x=a.cells[i].dataset.key,y=b.cells[i].dataset.key;if(!x||!y)return Number(!x)-Number(!y);return sign*(!isNaN(x)&&!isNaN(y)?Number(x)-Number(y):x.localeCompare(y,'pt',{numeric:true}))});body.append(...rows)})</script></html>'''
(O/'index.html').write_text(doc,encoding='utf8')
print(len(rows),sum(bool(x[6]) for x in rows),len(gitrows),len(doc))
print(gitrows[-6:])


