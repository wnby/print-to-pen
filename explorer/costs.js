// Report actual elapsed time separately from expected recalls over all first writers.
function measuredBudget(pool,stat){
  const a=data.plans.live.filter(r=>r.setting===pool);
  const median=x=>(x[1]+x[2])/2;
  const list=pool==="second"?["blank","first","print","tier"]:["blank","partial","full","direct"];
  return list.map(rule=>{
    const trials=a.filter(v=>v.rule===rule).sort((u,v)=>u.trial-v.trial);
    const t=stat==="median"?trials[0]:trials[Number(stat)];
    const sec=stat==="median"?median(trials.map(v=>v.total_ns/1e9).sort((u,v)=>u-v)):t.total_ns/1e9;
    const low=Math.min(...trials.map(r=>r.hits)),high=Math.max(...trials.map(r=>r.hits));
    const printed=["print","tier","partial","full"].includes(rule)?t.rank_calls:0;
    return {rule,printed,hand:t.calls-printed,calls:t.calls,batches:t.batches,sec,
      hits:stat==="median"&&low!==high?low+"–"+high:String(t.hits)};
  });
}

function planTotals(model="all",baseline="print"){
  const q=data.plans.new.filter(r=>model==="all"||r.model===model);
  return ["blank","first","print","tier","pick"].map(key=>{
    const rows=q.filter(r=>r.rule===key);
    const sum=fn=>rows.reduce((x,r)=>x+fn(r),0);
    const hits=sum(r=>r.hits),f=sum(r=>r.failures),calls=sum(r=>r.calls);
    return {key,mean:sum(r=>r.hits/r.failures)/rows.length,pooled:hits/f,hits,f,calls,
      applied:rows.length===1?rows[0].applied:key,ref:key===baseline};
  });
}

(()=>{
  const box=el("costLab");
  if(!data.plans)return;
  const pool=el("costPool"),trial=el("costTrial"),model=el("costModel"),ref=el("costRef");
  const names={blank:"Blank",partial:"Partial",full:"Full",direct:"Direct",first:"First",print:"Print",tier:"Tier",pick:"Pick"};
  const number=v=>v.toLocaleString("en-US",{maximumFractionDigits:2});
  const percent=v=>(100*v).toFixed(2)+"%";
  const points=v=>Math.abs(v)<1e-9?"0.00":(v>0?"+":"−")+Math.abs(v*100).toFixed(2);
  for(const m of primary)model.add(new Option(data.models[m],m));
  function showTime(){
    const list=measuredBudget(pool.value,trial.value);
    const total=Math.max(...list.map(q=>q.calls));
    const intro=pool.value==="second"?
      "All four rules spend exactly the same number of calls. Trials rotate the first writer and the recipients of spare slots.":
      "Direct checks every handwritten photo. Partial pays to print the hardest 40%. Full prints every eligible photo. Blank uses only the known blank scores.";
    el("costContext").textContent=intro+(trial.value==="median"?" Times are medians of four trials. Ranges show the lowest and highest hit counts.":" Each result comes from the selected trial.");
    el("costBars").innerHTML=list.map(r=>`<div class="bcItem" data-rule="${r.rule}">
        <b>${names[r.rule]}</b>
        <div><div class="bcTrack" aria-hidden="true"><i style="width:${100*r.printed/total}%"></i><i style="width:${100*r.hand/total}%"></i></div>
        <span>${number(r.printed)} print + ${number(r.hand)} hand = ${number(r.calls)} calls</span></div>
        <div><strong>${r.hits} hits</strong><span>${r.sec.toFixed(2)} s · ${r.batches} batches</span></div>
        </div>`).join("");
  }
  function showChoice(){
    const group=planTotals(model.value,ref.value);
    const pick=group.find(x=>x.key==="pick"),base=group.find(x=>x.ref);
    el("costChoice").textContent=model.value==="all"?"Pick uses Blank on OpenAI B/32 and B/16, First on L/14, and Print on the other three.":data.models[model.value]+" chose "+names[pick.applied]+" on the earlier panel.";
    el("costChoice").textContent+=" Each rule spends "+number(pick.calls)+" calls after blank checks. The test contains "+number(pick.f)+" failures.";
    el("costRates").innerHTML=`<div class="brRow brHead"><b>Rule</b><span>Expected hits</span><span>Mean recall</span><span>Pooled recall</span></div>`+
      group.map(q=>`<div class="brRow ${q.ref?"brRef":q.key==="pick"?"brPick":""}" data-rule="${q.key}"><b>${names[q.key]}</b>
        <span>${number(q.hits)}</span><span>${percent(q.mean)}</span><span>${percent(q.pooled)}</span></div>`).join("");
    el("costDelta").textContent=`Pick minus ${names[ref.value]} in recall points. Mean ${points(pick.mean-base.mean)} · Pooled ${points(pick.pooled-base.pooled)}.`;
    if(model.value!=="all"){
      el("costCI").textContent="For one model, mean and pooled recall agree. Select all six to see the paired intervals.";
    }else{
      const lines=["mean","pooled"].map(type=>{
        const interval=axis=>{
          const row=data.plans.ci.find(r=>r.averaging===type&&r.axis===axis&&r.left==="pick"&&r.right===ref.value);
          return "["+points(row.low)+", "+points(row.high)+"]";
        };
        return `${type==="mean"?"Mean":"Pooled"} · classes ${interval("object")} · words ${interval("word")}`;
      });
      el("costCI").textContent="Paired 95% intervals in points\n"+lines.join("\n");
    }
  }
  box.ontoggle=()=>{if(box.open){showTime();showChoice();}};
  pool.onchange=trial.onchange=showTime;
  model.onchange=ref.onchange=showChoice;
  box.hidden=false;
})();
