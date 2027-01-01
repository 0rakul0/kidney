"use strict";
const $=id=>document.getElementById(id);
const layers={
 rim:["Contorno renal","#ef4444"],cortex_peripheral:["Córtex periférico","#22d3ee"],
 bertin:["Colunas de Bertin","#2563eb"],pyramids:["Pirâmides medulares","#eab308"],
 cec:["CEC","#f97316"],parenchyma_unresolved:["Parênquima não resolvido","#a855f7"],
 cortex_unspecified:["Córtex sem subtipo","#16a34a"]};
const views=["original","clahe","edges","wiener","detail"];
let items=[],index=-1,rec=null,ann=null,revision="",images={},dirty=false,mode="draw",points=[],editing=null,drag=null,orientation=[],center=[0,0],cursor=[0,0],loadToken=0,busy=false;
let atlasMeta=null,atlasImage=null,atlasRegistration=null,atlasPoints={},atlasPick=null,atlasDirty=false,atlasPreviewBounds=null;
const atlasRoles={contour:"Contorno renal",pole_1:"Polo 1",pole_2:"Polo 2",hilum_cec:"Hilo / CEC"};
const reviewerKey="independent_anatomy_reviewer";
$("reviewer").value=localStorage.getItem(reviewerKey)||"";
function msg(s,error=false){$("message").textContent=s;$("message").classList.toggle("error",error);}
async function api(url,opts){const r=await fetch(url,opts);const j=await r.json();if(!r.ok||j.error)throw new Error(j.error||r.statusText);return j;}
function polyList(){return $("layer").value==="rim"?ann.rim:ann.regions[$("layer").value];}
function changed(){dirty=true;$("status").textContent="Alterações não salvas";}
function finishEdit(){points=[];editing=null;orientation=[];drag=null;}
function refreshPolygons(){const el=$("polygons");el.replaceChildren();if(!ann)return;polyList().forEach((p,i)=>{const o=document.createElement("option");o.value=i;o.textContent=(i+1)+" · "+p.length+" vértices";el.append(o);});}
function setMode(m){mode=m;$("move-mode").classList.toggle("active",m==="move");$("draw-mode").classList.toggle("active",m==="draw");}
function drawQueue(){const q=$("queue");q.replaceChildren();$("progress").textContent=items.filter(r=>r.status==="reviewed_for_research").length+" / "+items.length+" revisados";
 items.forEach((r,i)=>{const b=document.createElement("button");b.textContent=r.exam+" · "+({proposal:"proposta",draft:"rascunho",reviewed_for_research:"revisado"}[r.status]||r.status);b.classList.toggle("active",i===index);b.onclick=()=>openCase(i);q.append(b);});}
function fit(id){const c=$(id),w=c.width,h=c.height;let s=Math.min(w/rec.width,h/rec.height)*Number($("zoom").value),p=center;
 if(id==="detail"){s=Math.min(w/rec.width,h/rec.height)*4;p=cursor;}
 return {s,x:w/2-p[0]*s,y:h/2-p[1]*s};}
function localPoint(c,e){const r=c.getBoundingClientRect(),f=fit(c.id);return [(e.clientX-r.left)*c.width/r.width-f.x,(e.clientY-r.top)*c.height/r.height-f.y].map(v=>v/f.s);}
function clip(p){return [Math.max(0,Math.min(rec.width-1,p[0])),Math.max(0,Math.min(rec.height-1,p[1]))];}
function path(ctx,p,f,closed=true){if(!p.length)return;ctx.beginPath();p.forEach((v,i)=>i?ctx.lineTo(f.x+v[0]*f.s,f.y+v[1]*f.s):ctx.moveTo(f.x+v[0]*f.s,f.y+v[1]*f.s));if(closed)ctx.closePath();}
function draw(){
 if(!rec||!ann)return;
 for(const id of views){const c=$(id),w=Math.max(1,Math.round(c.clientWidth*devicePixelRatio)),h=Math.max(1,Math.round(c.clientHeight*devicePixelRatio));if(c.width!==w||c.height!==h){c.width=w;c.height=h;}
 const ctx=c.getContext("2d"),f=fit(id),im=images[id==="detail"?"original":id];ctx.clearRect(0,0,w,h);if(im)ctx.drawImage(im,f.x,f.y,rec.width*f.s,rec.height*f.s);
 if(atlasImage&&id!=="detail"){drawAtlas(ctx,f);drawAtlasCorrespondences(ctx,f);}
 if($("show-labels").checked){
  for(const [key,[name,color]] of Object.entries(layers)){const list=key==="rim"?ann.rim:ann.regions[key];list.forEach((p,i)=>{if(editing&&editing.layer===key&&editing.index===i)return;path(ctx,p,f);ctx.fillStyle=color;ctx.globalAlpha=key==="rim"?0:Number($("opacity").value)/100;ctx.fill();ctx.globalAlpha=1;ctx.strokeStyle=color;ctx.lineWidth=1.5*devicePixelRatio;ctx.stroke();});}
  for(const [name,p] of Object.entries(ann.landmarks)){if(!p)continue;ctx.fillStyle="#fff";ctx.beginPath();ctx.arc(f.x+p[0]*f.s,f.y+p[1]*f.s,4*devicePixelRatio,0,2*Math.PI);ctx.fill();ctx.font=12*devicePixelRatio+"px sans-serif";ctx.fillText(name,f.x+p[0]*f.s+5,f.y+p[1]*f.s-4);}
  for(const p of ann.orientations||[]){path(ctx,p,f,false);ctx.strokeStyle="#fff";ctx.lineWidth=2*devicePixelRatio;ctx.stroke();const a=p[0],b=p[1],angle=Math.atan2(b[1]-a[1],b[0]-a[0]),x=f.x+b[0]*f.s,y=f.y+b[1]*f.s;ctx.beginPath();ctx.moveTo(x,y);ctx.lineTo(x-10*devicePixelRatio*Math.cos(angle-.5),y-10*devicePixelRatio*Math.sin(angle-.5));ctx.moveTo(x,y);ctx.lineTo(x-10*devicePixelRatio*Math.cos(angle+.5),y-10*devicePixelRatio*Math.sin(angle+.5));ctx.stroke();}
 }
 if(points.length){path(ctx,points,f,false);ctx.strokeStyle=layers[$("layer").value][1];ctx.lineWidth=2*devicePixelRatio;ctx.stroke();for(const p of points){ctx.beginPath();ctx.arc(f.x+p[0]*f.s,f.y+p[1]*f.s,4*devicePixelRatio,0,2*Math.PI);ctx.fillStyle="#fff";ctx.fill();}}
 if(orientation.length){const p=orientation[0];ctx.fillStyle="#fff";ctx.fillRect(f.x+p[0]*f.s-3,f.y+p[1]*f.s-3,6,6);}
 }
}

function atlasLayout(){
 const c=$("atlas-preview"),w=Math.max(1,Math.round(c.clientWidth*devicePixelRatio)),h=Math.max(1,Math.round(c.clientHeight*devicePixelRatio));
 if(c.width!==w||c.height!==h){c.width=w;c.height=h;}
 if(!atlasImage)return null;
 const s=Math.min(w/atlasImage.naturalWidth,h/atlasImage.naturalHeight);
 return {x:(w-atlasImage.naturalWidth*s)/2,y:(h-atlasImage.naturalHeight*s)/2,s,w,h};
}
function drawAtlasPreview(){
 const c=$("atlas-preview");if(!c)return;
 const ctx=c.getContext("2d"),w=Math.max(1,Math.round(c.clientWidth*devicePixelRatio)),h=Math.max(1,Math.round(c.clientHeight*devicePixelRatio));
 if(c.width!==w||c.height!==h){c.width=w;c.height=h;}
 ctx.clearRect(0,0,w,h);atlasPreviewBounds=atlasLayout();if(!atlasPreviewBounds||!atlasImage)return;
 const b=atlasPreviewBounds;ctx.drawImage(atlasImage,b.x,b.y,atlasImage.naturalWidth*b.s,atlasImage.naturalHeight*b.s);
 for(const [role,pair] of Object.entries(atlasPoints)){if(!pair?.source)continue;const x=b.x+pair.source[0]*b.s,y=b.y+pair.source[1]*b.s;ctx.beginPath();ctx.arc(x,y,6*devicePixelRatio,0,Math.PI*2);ctx.fillStyle="#f43f5e";ctx.fill();ctx.fillStyle="#fff";ctx.font=String(12*devicePixelRatio)+"px sans-serif";ctx.fillText(atlasRoles[role]||role,x+8*devicePixelRatio,y);}
}
function previewPoint(e){
 if(!atlasImage)return null;const c=$("atlas-preview"),rect=c.getBoundingClientRect(),b=atlasLayout();if(!b)return null;
 const x=(e.clientX-rect.left)*c.width/rect.width,y=(e.clientY-rect.top)*c.height/rect.height;
 return [(x-b.x)/b.s,(y-b.y)/b.s].map((v,i)=>Math.max(0,Math.min((i?atlasImage.naturalHeight:atlasImage.naturalWidth)-1,v)));
}
function solve3(a,b){
 const m=a.map((row,i)=>[...row,b[i]]);
 for(let col=0;col<3;col++){let pivot=col;for(let r=col+1;r<3;r++)if(Math.abs(m[r][col])>Math.abs(m[pivot][col]))pivot=r;if(Math.abs(m[pivot][col])<1e-10)return null;[m[col],m[pivot]]=[m[pivot],m[col]];const d=m[col][col];for(let j=col;j<4;j++)m[col][j]/=d;for(let r=0;r<3;r++){if(r===col)continue;const f=m[r][col];for(let j=col;j<4;j++)m[r][j]-=f*m[col][j];}}
 return [m[0][3],m[1][3],m[2][3]];
}
function fitAffine(pointsObj){
 const pairs=Object.entries(pointsObj).filter(([,p])=>p?.source&&p?.target);if(pairs.length<3)return null;
 const mx=pairs.reduce((s,[,p])=>s+p.source[0],0)/pairs.length,my=pairs.reduce((s,[,p])=>s+p.source[1],0)/pairs.length;
 const sx=Math.sqrt(pairs.reduce((s,[,p])=>s+(p.source[0]-mx)**2,0)/pairs.length),sy=Math.sqrt(pairs.reduce((s,[,p])=>s+(p.source[1]-my)**2,0)/pairs.length);if(sx<1e-8||sy<1e-8)return null;
 const design=pairs.map(([,p])=>[(p.source[0]-mx)/sx,(p.source[1]-my)/sy,1]),normal=Array.from({length:3},(_,i)=>Array.from({length:3},(_,j)=>design.reduce((s,row)=>s+row[i]*row[j],0)));
 const coeff=[];for(let axis=0;axis<2;axis++){const rhs=Array.from({length:3},(_,i)=>design.reduce((s,row,k)=>s+row[i]*pairs[k][1].target[axis],0));const result=solve3(normal,rhs);if(!result)return null;coeff.push([result[0]/sx,result[1]/sy,result[2]-result[0]*mx/sx-result[1]*my/sy]);}
 return coeff;
}
function atlasMatrix(){
 const base=fitAffine(atlasPoints)||atlasRegistration?.base_matrix;if(!base||!rec)return null;
 const scale=Number($("atlas-scale").value)||1,rot=(Number($("atlas-rotation").value)||0)*Math.PI/180,dx=Number($("atlas-dx").value)||0,dy=Number($("atlas-dy").value)||0;
 const co=Math.cos(rot)*scale,si=Math.sin(rot)*scale,cx=(rec.width-1)/2,cy=(rec.height-1)/2;
 const c=[[co,-si,cx+dx-co*cx+si*cy],[si,co,cy+dy-si*cx-co*cy],[0,0,1]];
 return [[c[0][0]*base[0][0]+c[0][1]*base[1][0],c[0][0]*base[0][1]+c[0][1]*base[1][1],c[0][0]*base[0][2]+c[0][1]*base[1][2]+c[0][2]],[c[1][0]*base[0][0]+c[1][1]*base[1][0],c[1][0]*base[0][1]+c[1][1]*base[1][1],c[1][0]*base[0][2]+c[1][1]*base[1][2]+c[1][2]]];
}
function drawAtlas(ctx,f){
 const m=atlasMatrix();if(!m)return;const opacity=Number($("atlas-opacity").value)/100;ctx.save();ctx.globalAlpha=opacity;
 ctx.setTransform(f.s*m[0][0],f.s*m[1][0],f.s*m[0][1],f.s*m[1][1],f.x+f.s*m[0][2],f.y+f.s*m[1][2]);ctx.drawImage(atlasImage,0,0);ctx.restore();
}
function drawAtlasCorrespondences(ctx,f){
 for(const [role,pair] of Object.entries(atlasPoints)){if(!pair?.target)continue;const x=f.x+pair.target[0]*f.s,y=f.y+pair.target[1]*f.s;ctx.save();ctx.strokeStyle="#fff";ctx.lineWidth=2*devicePixelRatio;ctx.beginPath();ctx.arc(x,y,6*devicePixelRatio,0,Math.PI*2);ctx.moveTo(x-9*devicePixelRatio,y);ctx.lineTo(x+9*devicePixelRatio,y);ctx.moveTo(x,y-9*devicePixelRatio);ctx.lineTo(x,y+9*devicePixelRatio);ctx.stroke();ctx.fillStyle="#fff";ctx.font=String(11*devicePixelRatio)+"px sans-serif";ctx.fillText(atlasRoles[role]||role,x+8*devicePixelRatio,y-8*devicePixelRatio);ctx.restore();}
}
function setAtlasTransform(t){
 $("atlas-scale").value=t.scale??1;$("atlas-rotation").value=t.rotation??0;$("atlas-dx").value=t.dx??0;$("atlas-dy").value=t.dy??0;$("atlas-opacity").value=Math.round((t.opacity??.28)*100);
}
function refreshAtlasPoints(){
 const count=Object.values(atlasPoints).filter(p=>p?.source&&p?.target).length;
 $("atlas-points").textContent=count+" / 4 correspondências completas. São necessárias pelo menos 3.";
 $("atlas-info").textContent=atlasMeta?.available?atlasMeta.title+" · "+atlasMeta.source+" · "+atlasMeta.version+" · SHA-256 "+atlasMeta.source_sha256:"Nenhum atlas importado";
 drawAtlasPreview();draw();
}
async function loadAtlas(){
 atlasMeta=await api("/api/anatomy/atlas");
 if(atlasMeta.available){atlasImage=await loadImage("/api/anatomy/atlas/source?sha="+encodeURIComponent(atlasMeta.source_sha256));}
 refreshAtlasPoints();
}
$("atlas-preview").addEventListener("click",e=>{
 if(atlasPick?.kind!=="source")return;const p=previewPoint(e);if(!p)return;
 atlasPoints[atlasPick.role]=atlasPoints[atlasPick.role]||{};atlasPoints[atlasPick.role].source=p;atlasPick=null;atlasDirty=true;refreshAtlasPoints();msg("Ponto de referência marcado no atlas.");
});
$("atlas-import").onclick=async()=>{
 const file=$("atlas-file").files[0];if(!file){msg("Selecione uma imagem PNG ou JPEG.",true);return;}
 if(file.size>8_000_000){msg("A imagem deve ter até 8 MB.",true);return;}
 if(atlasMeta?.available&&!confirm("Substituir o atlas atual? Registros antigos serão mantidos, mas deixarão de ser compatíveis."))return;
 const fields=["atlas-title","atlas-source","atlas-version","atlas-license"].map(id=>$(id).value.trim());
 if(fields.some(v=>!v)){msg("Preencha título, origem, versão e licença declarada.",true);return;}
 const reader=new FileReader();reader.onload=async()=>{
  try{const b64=String(reader.result).split(",")[1];const d=await api("/api/anatomy/atlas/import",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({title:fields[0],source:fields[1],version:fields[2],license:fields[3],image_base64:b64,replace:!!atlasMeta?.available})});
   atlasMeta=d.atlas;atlasRegistration=null;atlasPoints={};atlasDirty=false;atlasImage=await loadImage("/api/anatomy/atlas/source?sha="+encodeURIComponent(atlasMeta.source_sha256));setAtlasTransform({});refreshAtlasPoints();msg("Referência importada com proveniência declarada. Ela não é rótulo.");
  }catch(err){msg(err.message,true);}
 };reader.onerror=()=>msg("Falha ao ler a imagem.",true);reader.readAsDataURL(file);
};
$("atlas-pick-source").onclick=()=>{if(!atlasMeta?.available){msg("Importe o atlas antes de marcar pontos.",true);return;}atlasPick={kind:"source",role:$("atlas-role").value};msg("Clique no ponto correspondente na prévia do atlas.");};
$("atlas-pick-target").onclick=()=>{if(!atlasMeta?.available||!rec){msg("Importe o atlas e abra um caso.",true);return;}atlasPick={kind:"target",role:$("atlas-role").value};msg("Clique no ponto correspondente na imagem de ultrassom.");};
$("atlas-clear-point").onclick=()=>{delete atlasPoints[$("atlas-role").value];atlasDirty=true;refreshAtlasPoints();};
$("atlas-save").onclick=async()=>{
 if(!rec||!atlasMeta?.available){msg("Importe o atlas e abra um caso.",true);return;}
 if(Object.values(atlasPoints).filter(p=>p?.source&&p?.target).length<3){msg("Marque três correspondências completas e distintas.",true);return;}
 const transform={scale:Number($("atlas-scale").value),rotation:Number($("atlas-rotation").value),dx:Number($("atlas-dx").value),dy:Number($("atlas-dy").value),opacity:Number($("atlas-opacity").value)/100};
 if(busy)return;busy=true;
 try{const d=await api("/api/anatomy/atlas/registration",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({id:rec.id,points:atlasPoints,transform})});atlasRegistration=d.registration;atlasDirty=false;refreshAtlasPoints();msg("Registro afim salvo como guia visual independente das máscaras. Erro médio dos marcos: "+atlasRegistration.registration_rmse_px.toFixed(2)+" px.");}
 catch(err){msg(err.message,true);}finally{busy=false;}
};
$("atlas-reset").onclick=()=>{setAtlasTransform({});atlasDirty=true;draw();};
for(const id of ["atlas-scale","atlas-rotation","atlas-dx","atlas-dy","atlas-opacity"]){$(id).addEventListener("input",()=>{atlasDirty=true;draw();});}

let spectralToken=0;
const spectral=bindSpectralControls((p,request)=>{
  ++spectralToken;
  if(!rec)return;
  images.wiener=images.original;draw();
  if(!request){spectral.status("Ajustando…");return;}
  refreshSpectral(p);
});
async function refreshSpectral(p=spectral.read()){
  const token=++spectralToken;
  if(!rec)return;
  const key=rec.id;
  if(!p.enabled||p.strength===0){
    images.wiener=images.original;draw();spectral.status("Original · sem restauração.");return;
  }
  spectral.status("Processando Wiener…");
  try{
    const im=await loadImage("/api/anatomy/media/"+encodeURIComponent(key)+"?"+spectralParams(p));
    if(token!==spectralToken||rec?.id!==key)return;
    images.wiener=im;draw();
    spectral.status("Experimental · confirme no original. Não usar para ecogenicidade.");
  }catch(e){
    if(token!==spectralToken||rec?.id!==key)return;
    images.wiener=images.original;draw();spectral.status("Falha no Wiener; exibindo original.");
  }
}
function loadImage(url){return new Promise((resolve,reject)=>{const im=new Image();im.onload=()=>resolve(im);im.onerror=()=>reject(new Error("Falha ao carregar imagem"));im.src=url;});}
async function openCase(i){
 if(busy||i<0||i>=items.length)return;
 if((dirty||atlasDirty||points.length||orientation.length)&&!confirm("Descartar alterações não salvas?"))return;
 const token=++loadToken;busy=true;msg("Carregando caso…");
 try{const key=encodeURIComponent(items[i].id),data=await api("/api/anatomy/item/"+key);
 const loaded=await Promise.all(["original","clahe","edges"].map(v=>loadImage("/api/anatomy/media/"+key+"?view="+v)));
 const regData=atlasMeta?.available?await api("/api/anatomy/atlas/registration/"+key):{registration:null};
 if(token!==loadToken)return;
 index=i;rec=data.record;ann=data.annotation;ann.orientations=ann.orientations||[];revision=data.revision;images={original:loaded[0],clahe:loaded[1],edges:loaded[2],wiener:loaded[0]};
 atlasRegistration=regData.registration;atlasPoints=atlasRegistration?JSON.parse(JSON.stringify(atlasRegistration.points)):{};atlasDirty=false;setAtlasTransform(atlasRegistration?.transform||{});refreshAtlasPoints();
 center=[rec.width/2,rec.height/2];cursor=center.slice();$("zoom").value=1;$("notes").value=ann.notes||"";$("reviewer").value=ann.reviewer||localStorage.getItem(reviewerKey)||$("reviewer").value;$("case-name").textContent=rec.filename;$("status").textContent=ann.status;dirty=false;finishEdit();refreshPolygons();drawQueue();draw();refreshSpectral();msg("Caso carregado. Propostas não são referências clínicas.");
 }catch(e){msg(e.message,true);}finally{busy=false;}
}
async function save(approve){
 if(!ann||busy)return;if(points.length||orientation.length){msg("Conclua ou cancele o traçado antes de salvar.",true);return;}
 if(!$("reviewer").value.trim()){msg("Informe o revisor.",true);return;}
 if(approve&&!confirm("Confirmar revisão para pesquisa? Verifique o contorno, as regiões incertas e a ausência de sobreposições. Isto não constitui validação clínica."))return;
 busy=true;ann.notes=$("notes").value;ann.reviewer=$("reviewer").value.trim();localStorage.setItem(reviewerKey,ann.reviewer);
 try{const d=await api("/api/anatomy/save",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({id:rec.id,revision,annotation:ann,approve,confirmed:approve})});ann=d.annotation;revision=d.revision;dirty=false;items[index].status=ann.status;$("status").textContent=ann.status;drawQueue();msg(approve?"Revisão de pesquisa registrada.":"Rascunho salvo.");}
 catch(e){msg(e.message,true);}finally{busy=false;}
}
for(const [key,[name,color]] of Object.entries(layers)){const o=document.createElement("option");o.value=key;o.textContent=name;$("layer").append(o);const row=document.createElement("div");row.className="anatomy-legend";const sw=document.createElement("span");sw.className="anatomy-swatch";sw.style.background=color;row.append(sw,document.createTextNode(name));$("legend").append(row);}
for(const id of views){
 const c=$(id);
 c.addEventListener("pointerdown",e=>{if(!ann||busy||id==="detail")return;const p=clip(localPoint(c,e));c.setPointerCapture(e.pointerId);if(atlasPick?.kind==="target"){atlasPoints[atlasPick.role]=atlasPoints[atlasPick.role]||{};atlasPoints[atlasPick.role].target=p;atlasPick=null;atlasDirty=true;refreshAtlasPoints();draw();return;}
 if(mode==="move"){drag={type:"move",x:e.clientX,y:e.clientY,center:center.slice(),s:fit(id).s*c.getBoundingClientRect().width/c.width};return;}
 if(mode==="mark"){ann.landmarks[$("landmark").value]=p;changed();setMode("draw");draw();return;}
 if(mode==="orientation"){orientation.push(p);if(orientation.length===2){ann.orientations.push(orientation.slice());orientation=[];changed();setMode("draw");}draw();return;}
 if(editing){const f=fit(id);let nearest=-1,dist=Infinity;points.forEach((v,i)=>{const d=Math.hypot(v[0]-p[0],v[1]-p[1])*f.s/devicePixelRatio;if(d<dist){dist=d;nearest=i;}});if(dist<15)drag={type:"vertex",index:nearest};}
 else points.push(p);draw();});
 c.addEventListener("pointermove",e=>{if(!ann||id==="detail")return;cursor=clip(localPoint(c,e));if(drag&&drag.type==="move"){center=clip([drag.center[0]-(e.clientX-drag.x)/drag.s,drag.center[1]-(e.clientY-drag.y)/drag.s]);}else if(drag&&drag.type==="vertex"){points[drag.index]=cursor.slice();}draw();});
 c.addEventListener("pointerup",()=>drag=null);c.addEventListener("pointercancel",()=>drag=null);
}
$("previous").onclick=()=>openCase(index-1);$("next").onclick=()=>openCase(index+1);
$("zoom").oninput=draw;$("opacity").oninput=draw;$("show-labels").onchange=draw;
$("reset-view").onclick=()=>{if(!rec)return;center=[rec.width/2,rec.height/2];$("zoom").value=1;draw();};
$("move-mode").onclick=()=>setMode("move");$("draw-mode").onclick=()=>{orientation=[];setMode("draw");draw();};
$("layer").onchange=()=>{finishEdit();refreshPolygons();setMode("draw");draw();};
$("finish").onclick=()=>{if(!ann||points.length<3){msg("Marque pelo menos três vértices.",true);return;}const p=points.map(v=>v.map(Math.round));if(editing)polyList()[editing.index]=p;else polyList().push(p);changed();finishEdit();refreshPolygons();draw();};
$("undo").onclick=()=>{if(!editing)points.pop();draw();};
$("cancel").onclick=()=>{finishEdit();setMode("draw");draw();};
$("remove").onclick=()=>{if(ann&&polyList().length){polyList().pop();finishEdit();changed();refreshPolygons();draw();}};
$("edit-polygon").onclick=()=>{if(!ann||$("polygons").value==="")return;const i=Number($("polygons").value);editing={layer:$("layer").value,index:i};points=polyList()[i].map(p=>p.slice());setMode("draw");draw();};
$("delete-polygon").onclick=()=>{if(!ann||$("polygons").value==="")return;polyList().splice(Number($("polygons").value),1);finishEdit();changed();refreshPolygons();draw();};
$("orientation").onclick=()=>{finishEdit();setMode("orientation");msg("Marque primeiro a base e depois o possível ápice da pirâmide.");draw();};
$("remove-orientation").onclick=()=>{if(ann&&ann.orientations.length){ann.orientations.pop();changed();draw();}};
$("mark").onclick=()=>{finishEdit();setMode("mark");msg("Marque o ponto anatômico selecionado.");};
$("clear-mark").onclick=()=>{if(ann){ann.landmarks[$("landmark").value]=null;changed();draw();}};
$("notes").oninput=()=>{if(ann)changed();};$("reviewer").oninput=()=>{if(ann)changed();};
$("save").onclick=()=>save(false);$("approve").onclick=()=>save(true);
window.addEventListener("resize",draw);window.addEventListener("beforeunload",e=>{if(dirty||atlasDirty||points.length||orientation.length){e.preventDefault();e.returnValue="";}});
setMode("draw");loadAtlas().then(()=>api("/api/anatomy/items")).then(d=>{items=d.items;drawQueue();if(items.length)openCase(0);}).catch(e=>msg(e.message,true));
