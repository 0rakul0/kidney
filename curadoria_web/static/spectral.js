"use strict";
function bindSpectralControls(onChange){
  const e=id=>document.getElementById("spectral-"+id);
  let timer;
  function read(){return {enabled:e("enabled").checked,strength:Number(e("strength").value)/100,
    sigma:Number(e("sigma").value),k:Math.min(.2,10**Number(e("k").value))};}
  function status(s){e("status").textContent=s;}
  function sync(immediate=false){
    const p=read();
    e("strength-value").textContent=Math.round(p.strength*100)+"%";
    e("sigma-value").textContent=p.sigma.toFixed(1);
    e("k-value").textContent=p.k.toFixed(4);
    clearTimeout(timer);
    onChange(p,false);
    if(immediate||!p.enabled)onChange(p,true);
    else timer=setTimeout(()=>onChange(read(),true),180);
  }
  for(const key of ["strength","sigma","k"])e(key).addEventListener("input",()=>sync());
  e("enabled").addEventListener("change",()=>sync(true));
  e("reset").addEventListener("click",()=>{
    e("enabled").checked=false;e("strength").value=50;e("sigma").value=1;e("k").value=-1.7;
    sync(true);
  });
  return {read,status};
}
function spectralParams(p){
  return new URLSearchParams({view:"wiener",strength:String(p.strength),sigma:String(p.sigma),k:String(p.k)});
}
