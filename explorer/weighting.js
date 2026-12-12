// Reconstruct the two estimands in Supplement O.5 from the same inputs.
const weightsByPool=new Map();
function weightingData(dataset,omit="none",reference="tier"){
  const paid=reference==="first"||reference==="direct";
  const composite=dataset==="box"||dataset==="fit";
  if(paid && !composite)throw Error("Equal-call plans are only available for the writer panels");
  const key=dataset+"/"+reference;
  if(!weightsByPool.has(key)){
    const rows=primary.map(model=>{
      let f,print,base;
      if(paid){
        const p=writerReuse(model,32,dataset);
        f=p.expectedFailures; print=p.print.hits; base=p[reference==="direct"?"blank":"first"].hits;
      }else if(composite){
        const t=writerStudy(model,dataset).total;
        f=t.f; print=t.print; base=t[reference];
      }else{
        const p=compute(dataset,model,20,5);
        f=p.f; print=p.stats.print.hits; base=p.stats[reference].hits;
      }
      return {model,f,print,base,net:print-base,gain:(print-base)/f};
    });
    weightsByPool.set(key,rows);
  }
  const rows=weightsByPool.get(key).filter(r=>r.model!==omit);
  const sum=fn=>rows.reduce((s,a)=>s+fn(a),0);
  const f=sum(r=>r.f),print=sum(r=>r.print),base=sum(r=>r.base);
  const meanPrint=sum(r=>r.print/r.f)/rows.length,meanBase=sum(r=>r.base/r.f)/rows.length;
  return {rows,f,print,base,meanPrint,meanBase,mean:meanPrint-meanBase,pool:(print-base)/f};
}
(()=>{
  if(!data.writerStudy)return;
  const panel=el("weightLab"),dataset=el("wtData"),ref=el("wtRule"),omit=el("wtOmit");
  if(!data.writerStudy.fitSample)dataset.querySelector('[value="fit"]').disabled=true;
  for(const m of primary)omit.add(new Option("Leave out "+data.models[m],m));
  const number=v=>v.toLocaleString("en-US",{maximumFractionDigits:2});
  const sign=v=>v>1e-10?"+":v< -1e-10?"−":"";
  const signed=v=>sign(v)+Math.abs(v).toFixed(2);
  const pct=v=>(100*v).toFixed(2)+"%";
  const ink=v=>v>1e-10?"var(--blue)":v< -1e-10?"var(--copper)":"var(--muted)";
  function render(){
    if(!panel.open)return;
    const writers=dataset.value==="box"||dataset.value==="fit";
    const budget=ref.value==="first"||ref.value==="direct";
    if(!writers && budget)ref.value="tier";
    for(const v of ["first","direct"])ref.querySelector('[value="'+v+'"]').disabled=!writers;
    const a=weightingData(dataset.value,omit.value,ref.value);
    const other=ref.selectedOptions[0].textContent;
    el("wtTerms").textContent=(writers && budget)?
      "Equal calls across 32 writers. Blank scores are known. All three plans pay for every additional score.":
      "Review quota fixed at 20% of each model’s eligible photos, rounded up. "+(writers?
      "Each list applies to all 32 writers.":"These quotas stay fixed when you move the review slider above.");
    for(const [tag,v] of [["Model",a.mean],["Pool",a.pool]]){
      el("wt"+tag).textContent=signed(100*v)+" points";
      el("wt"+tag).style.color=ink(v);
    }
    el("wtMeanDetail").textContent=`Print ${pct(a.meanPrint)}  ·  ${other} ${pct(a.meanBase)}. Average over ${a.rows.length} models.`;
    el("wtTotalDetail").textContent=`Print ${pct(a.print/a.f)}  ·  ${other} ${pct(a.base/a.f)}. Hits out of ${number(a.f)} · ${number(a.print)} vs. ${number(a.base)} (${sign(a.print-a.base)}${number(Math.abs(a.print-a.base))}).`;
    const maxGain=Math.max(1e-9,...a.rows.map(r=>Math.abs(r.gain)));
    const maxNet=Math.max(1e-9,...a.rows.map(r=>Math.abs(r.net)));
    const diverge=(v,extent,label)=>`<span class="wtDiverge"><span class="wtAxis" aria-hidden="true"><i style="background:${ink(v)};${v>0?"left":"right"}:50%;width:${49*Math.abs(v)/extent}%"></i></span><b style="color:${ink(v)}">${label}</b></span>`;
    el("wtRows").innerHTML='<div class="wtGrid wtHead"><span>Encoder</span><span>Gain in points</span><span>Failures</span><span>Extra hits</span></div>'+
      a.rows.map(r=>`<div class="wtGrid" data-encoder="${r.model}"><span>${escapeText(data.models[r.model])}</span>
      ${diverge(r.gain,maxGain,signed(100*r.gain))}
      <span>${number(r.f)}</span>${diverge(r.net,maxNet,sign(r.net)+number(Math.abs(r.net)))}</div>`).join("");
    const largest=a.rows.reduce((prev,r)=>r.f>prev.f?r:prev);
    const msg=Math.abs(a.mean)<1e-10||Math.abs(a.pool)<1e-10?"A difference is zero. ":
      (a.mean*a.pool<0?"The two averages favor different lists. ":"Both averages favor "+(a.mean>0?"print margin":other)+". ");
    const suggestion=omit.value==="none"?" Try leaving it out.":" Reset to restore the full panel.";
    el("wtInterpret").textContent=msg+data.models[largest.model]+" accounts for "+pct(largest.f/a.f)+" of these failures."+suggestion;
  }
  panel.ontoggle=dataset.onchange=ref.onchange=omit.onchange=render;
  el("wtReset").onclick=()=>{dataset.value="box";ref.value="tier";omit.value="none";render();};
  panel.hidden=false;
})();
