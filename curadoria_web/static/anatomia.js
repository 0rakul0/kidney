"use strict";
const $=id=>document.getElementById(id);
const layers={
 rim:["Contorno renal","#ef4444"],cortex_peripheral:["Córtex periférico","#22d3ee"],
 bertin:["Colunas de Bertin","#2563eb"],pyramids:["Pirâmides medulares","#eab308"],
 cec:["CEC","#f97316"],parenchyma_unresolved:["Parênquima não resolvido","#a855f7"],
 cortex_unspecified:["Córtex sem subtipo","#16a34a"]};
const views=["original","clahe","edges","detail"];
let items=[],index=-1,rec=null,ann=null,revision="",images={},dirty=false,mode="draw",points=[],editing=null,drag=null,orientation=[],center=[0,0],cursor=[0,0],loadToken=0,busy=false;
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
 if($("show-labels").checked){
  for(const [key,[name,color]] of Object.entries(layers)){const list=key==="rim"?ann.rim:ann.regions[key];list.forEach((p,i)=>{if(editing&&editing.layer===key&&editing.index===i)return;path(ctx,p,f);ctx.fillStyle=color;ctx.globalAlpha=key==="rim"?0:Number($("opacity").value)/100;ctx.fill();ctx.globalAlpha=1;ctx.strokeStyle=color;ctx.lineWidth=1.5*devicePixelRatio;ctx.stroke();});}
  for(const [name,p] of Object.entries(ann.landmarks)){if(!p)continue;ctx.fillStyle="#fff";ctx.beginPath();ctx.arc(f.x+p[0]*f.s,f.y+p[1]*f.s,4*devicePixelRatio,0,2*Math.PI);ctx.fill();ctx.font=12*devicePixelRatio+"px sans-serif";ctx.fillText(name,f.x+p[0]*f.s+5,f.y+p[1]*f.s-4);}
  for(const p of ann.orientations||[]){path(ctx,p,f,false);ctx.strokeStyle="#fff";ctx.lineWidth=2*devicePixelRatio;ctx.stroke();const a=p[0],b=p[1],angle=Math.atan2(b[1]-a[1],b[0]-a[0]),x=f.x+b[0]*f.s,y=f.y+b[1]*f.s;ctx.beginPath();ctx.moveTo(x,y);ctx.lineTo(x-10*devicePixelRatio*Math.cos(angle-.5),y-10*devicePixelRatio*Math.sin(angle-.5));ctx.moveTo(x,y);ctx.lineTo(x-10*devicePixelRatio*Math.cos(angle+.5),y-10*devicePixelRatio*Math.sin(angle+.5));ctx.stroke();}
 }
 if(points.length){path(ctx,points,f,false);ctx.strokeStyle=layers[$("layer").value][1];ctx.lineWidth=2*devicePixelRatio;ctx.stroke();for(const p of points){ctx.beginPath();ctx.arc(f.x+p[0]*f.s,f.y+p[1]*f.s,4*devicePixelRatio,0,2*Math.PI);ctx.fillStyle="#fff";ctx.fill();}}
 if(orientation.length){const p=orientation[0];ctx.fillStyle="#fff";ctx.fillRect(f.x+p[0]*f.s-3,f.y+p[1]*f.s-3,6,6);}
 }
}
function loadImage(url){return new Promise((resolve,reject)=>{const im=new Image();im.onload=()=>resolve(im);im.onerror=()=>reject(new Error("Falha ao carregar imagem"));im.src=url;});}
async function openCase(i){
 if(busy||i<0||i>=items.length)return;
 if((dirty||points.length||orientation.length)&&!confirm("Descartar alterações não salvas?"))return;
 const token=++loadToken;busy=true;msg("Carregando caso…");
 try{const key=encodeURIComponent(items[i].id),data=await api("/api/anatomy/item/"+key);
 const loaded=await Promise.all(["original","clahe","edges"].map(v=>loadImage("/api/anatomy/media/"+key+"?view="+v)));
 if(token!==loadToken)return;
 index=i;rec=data.record;ann=data.annotation;ann.orientations=ann.orientations||[];revision=data.revision;images={original:loaded[0],clahe:loaded[1],edges:loaded[2]};
 center=[rec.width/2,rec.height/2];cursor=center.slice();$("zoom").value=1;$("notes").value=ann.notes||"";$("reviewer").value=ann.reviewer||localStorage.getItem(reviewerKey)||$("reviewer").value;$("case-name").textContent=rec.filename;$("status").textContent=ann.status;dirty=false;finishEdit();refreshPolygons();drawQueue();draw();msg("Caso carregado. Propostas não são referências clínicas.");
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
 c.addEventListener("pointerdown",e=>{if(!ann||busy||id==="detail")return;const p=clip(localPoint(c,e));c.setPointerCapture(e.pointerId);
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
window.addEventListener("resize",draw);window.addEventListener("beforeunload",e=>{if(dirty||points.length||orientation.length){e.preventDefault();e.returnValue="";}});
setMode("draw");api("/api/anatomy/items").then(d=>{items=d.items;drawQueue();if(items.length)openCase(0);}).catch(e=>msg(e.message,true));
