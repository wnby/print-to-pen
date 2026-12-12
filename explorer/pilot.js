// A separate full-depth, decision-only replay. No inference is run here.
const cutoffs=new Map();
function chooseCount(n,k) {
  if(k<0||n<k)return 0n;
  let out=1n;
  for(let i=1;i<=Math.min(k,n-k);i++)out=out*BigInt(n-i+1)/BigInt(i);
  return out;
}
function rankFor(n,marked,a) {
  const key=[n,marked,a].join("/");
  if(cutoffs.has(key))return cutoffs.get(key);
  const all=chooseCount(n,a);
  let tail=all;
  for(let x=0;x<=a;x++){
    tail-=chooseCount(marked,x)*chooseCount(n-marked,a-x);
    if(tail*10n<=all){cutoffs.set(key,x+1);return x+1}
  }
  throw Error("Invalid sample rank");
}
function simulate(pool,k,ids,policy) {
  const n=pool.length, cache=new Uint32Array(n), w=new Float64Array(n);
  const all=Array.from({length:n},(_,i)=>i);
  const steps=[];
  let calls=0;
  function ask(items,j,stage){
    const flag=1<<(j-1), yes=[],no=[];
    let fresh=0;
    for(const i of items){
      if(!(cache[i]&flag)){fresh++;cache[i]|=flag}
      (pool[i][4][j-1]==="1"?yes:no).push(i);
    }
    calls+=fresh;
    if(fresh)steps.push({j,stage,fresh,yes:yes.length,tested:items.length});
    return [yes,no];
  }
  function selectBin(r){
    if(r>ids.length)return 33;
    let group=ask(ids,32,"Pilot")[0],lo=0,hi=32;
    if(group.length<r)return 33;
    while(hi-lo>1){
      const j=(lo+hi)>>1,[yes,no]=ask(group,j,"Pilot");
      if(yes.length>=r){hi=j;group=yes}
      else {lo=j;group=no;r-=yes.length}
    }
    return hi;
  }
  let second=0, positives=0;
  function refine(group,j,hi){
    let lo=0,left=k;
    let step=0;
    while(hi-lo>1){
      const [yes,no]=ask(group,j,"Refine");
      if(step===0)positives=yes.length;
      if(step===1)second=j;
      step++;
      if(yes.length>left){hi=j;group=yes}
      else {
        for(const i of yes)w[i]=1;
        left-=yes.length;
        if(!left)return;
        lo=j;group=no;
      }
      j=(lo+hi)>>1;
    }
    for(const i of group)w[i]=left/group.length;
  }
  const empirical=policy==="adj7"||policy==="toward7";
  const limited=empirical||policy==="toward10"||policy==="stop2";
  const rank=policy==="full"?0:empirical?Math.ceil(ids.length*k/n):rankFor(n,policy==="filter"?k:k-1,ids.length);
  const pilotBin=policy==="full"?32:selectBin(rank),pilotCalls=calls;
  const raw=empirical?pilotBin:Math.min(32,pilotBin);
  const j=policy==="filter"?[1,2,4,8,16,32].find(x=>x>=raw):raw;
  let fallback=false, flagged=0, survivors=0;
  if(limited){
    const [yes,no]=j===33?[all,[]]:ask(all,j,"First");
    positives=yes.length;
    const under=positives<k;
    let remaining=k,group=yes;
    if(positives<=k){
      for(const i of yes)w[i]=1;
      remaining-=positives;group=no;
    }
    if(remaining>0&&remaining<group.length){
      const lo=under?j:0,hi=under?33:j;
      const q=policy==="stop2"?(hi-lo>1?(lo+hi)>>1:0):policy==="adj7"||!under?j-1:j+1;
      if(q>0&&q<33){
        second=q;
        const [hit,rest]=ask(group,q,"Second");
        if(hit.length>remaining)group=hit;
        else{
          for(const i of hit)w[i]=1;
          remaining-=hit.length;group=rest;
        }
      }
    }
    if(remaining)for(const i of group)w[i]=remaining/group.length;
  }else if(policy==="filter"&&j<32){
    let group=ask(all,j,"Screen")[0];
    flagged=group.length;
    for(let level=32;level>j&&group.length>k;level>>=1){
      group=ask(group,level,"Check")[0];
    }
    survivors=group.length;
    if(survivors<=k){fallback=true;refine(all,32,33)}
    else refine(group,j>>1,j);
  }else refine(all,j,33);
  let failures=0,hits=0,mass=0;
  for(let i=0;i<n;i++){
    mass+=w[i];
    if(pool[i][3]<0){failures++;hits+=w[i]}
  }
  if(Math.abs(mass-k)>1e-6||!failures)throw Error("Invalid quota or outcomes");
  return {calls,w,steps,rank,j,fallback,flagged,survivors,recall:hits/failures,
          second,positives,pilotCalls,pilotBin};
}
function comparePilot(model,ds,pct,t){
  const pool=data.scores[model][ds], ids=data.samples[model][ds][t];
  const n=pool.length,k=Math.ceil(n*pct/100);
  const runs=["full","sample","filter"].map(m=>simulate(pool,k,ids,m));
  for(const r of runs){
    r.changed=0;r.mass=0;
    for(let i=0;i<n;i++){
      const loss=Math.abs(r.w[i]-runs[0].w[i]);
      if(loss>0){r.changed++;r.mass+=loss/2}
    }
  }
  if(runs[2].changed)throw Error("The filter did not preserve the inclusion vector");
  return runs;
}
const stopPolicies=["adj7","toward7","toward10","stop2","sample"];
const stopNames=["Adjacent","Toward · empirical","Toward · calibrated","Stop at two","Sample · continue"];
function stopComparison(model,ds,pct,t){
  const pool=data.scores[model][ds], ids=data.samples[model][ds][t];
  const n=pool.length,k=Math.ceil(n*pct/100),ref=simulate(pool,k,ids,"full");
  return stopPolicies.map(policy=>{
    const v=simulate(pool,k,ids,policy);
    let mass=0,changed=0;
    for(let i=0;i<pool.length;i++){
      const diff=Math.abs(v.w[i]-ref.w[i]);
      if(diff){changed++;mass+=diff/2;}
    }
    return {j:v.j,second:v.second,rank:v.rank,pilot_bin:v.pilotBin,pilot_calls:v.pilotCalls,
            positives:v.positives,rounds:v.steps.length,calls:v.calls,per_case:v.calls/n,
            recall:v.recall,mass,changed};
  });
}
const stopAverage=new Map();
function stopMeans(model,ds,pct){
  const key=[model,ds,pct].join("/");
  if(!stopAverage.has(key)){
    const vals=stopNames.map(()=>({recall:0,per_case:0}));
    for(let t=0;t<256;t++){
      const records=stopComparison(model,ds,pct,t);
      for(let i=0;i<vals.length;i++)for(const field of ["recall","per_case"])vals[i][field]+=records[i][field]/256;
    }
    stopAverage.set(key,vals);
  }
  return stopAverage.get(key);
}
function showStop(){
  if(!el("pilotStop").open||!el("pilotlab").open)return;
  const {model,ds,pct}=state,t=Number(el("drawIndex").value)-1;
  const vals=stopComparison(model,ds,pct,t),avg=stopMeans(model,ds,pct);
  const pc=x=>(x*100).toFixed(2)+"%";
  el("stopRows").innerHTML=vals.map((r,i)=>"<tr><td>"+stopNames[i]+"</td><td>"+r.rank+"</td><td>"+
    (r.j===33?"33*":r.j)+"</td><td>"+(r.second||"–")+"</td><td>"+r.per_case.toFixed(2)+
    "</td><td>"+pc(r.recall)+"</td><td>"+avg[i].per_case.toFixed(2)+"</td><td>"+pc(avg[i].recall)+"</td></tr>").join("");
  const gains=(a,b)=>{
    const gain=(a.recall-b.recall)*100;
    const q=a.per_case-b.per_case;
    const sign=x=>Math.abs(x)<1e-8?"":x>0?"+":"−";
    const pretty=x=>Math.abs(x)<1e-8?"0":(sign(x)+Math.abs(x).toFixed(Math.abs(x)<.01?4:2));
    return pretty(gain)+" recall points and "+pretty(q)+" queries per case";
  };
  el("stopChange").textContent="Continuing after the same two decisions on draw "+(t+1)+" gives "+
    gains(vals[4],vals[3])+". Across 256 draws the mean change is "+gains(avg[4],avg[3])+".";
}
el("pilotStop").ontoggle=showStop;
function showPilot(){
  if(!el("pilotlab").open)return;
  const {model,ds,pct,n,k}=state,t=Number(el("drawIndex").value)-1;
  const results=comparePilot(model,ds,pct,t);
  const [base,sample,filter]=results;
  el("drawNum").textContent=(t+1)+" / 256";
  el("pilotSummary").textContent="Using "+data.models[model]+" on "+(ds==="scam"?"SCAM":"RTA-100-Triplet")+
     " with "+fmt(k)+" slots. The sampled split and the filter start with the same 32 cases. All three rules continue to a single bin or an exact fit, regardless of the depth setting above.";
  el("pilotTable").innerHTML=results.map((v,i)=>"<tr><td>"+["Full opacity first","Sampled split","Exact filter"][i]+
    "</td><td>"+v.j+"</td><td>"+fmt(v.calls)+"</td><td>"+(v.calls/n).toFixed(2)+"</td><td>"+
    v.steps.length+"</td><td>"+(100*v.recall).toFixed(2)+"%</td><td>"+(i?v.changed:"Reference")+"</td></tr>").join("");
  const change=filter.calls-base.calls;
  el("pilotConclusion").textContent=(filter.j===32?"The pilot starts the exact filter at full opacity.":
    filter.fallback?"Too few cases remain to guarantee a strict excess. The filter resumes full-first search and reuses its previous answers.":
    "At index "+filter.j+", "+fmt(filter.flagged)+" cases choose the word. Higher levels confirm "+fmt(filter.survivors)+".")+
    (change===0?" It spends the same number of queries as full-first search":
     " The filter uses "+fmt(Math.abs(change))+(change<0?" fewer":" more")+" queries than full-first search")+
    " and preserves all "+fmt(n)+" review probabilities. The sampled split moves "+sample.mass.toFixed(2)+" slots of probability mass.";
  el("pilotTrack").innerHTML=filter.steps.map(s=>'<div class="step '+s.stage+'"><span>'+s.stage+
    "</span><b>"+fmt(s.fresh)+"</b><small>index "+s.j+"</small></div>").join("");
  el("pilotExplain").textContent="Each box shows one request by the exact filter. The large number counts new image decisions, including the pilot. Index 32 is full opacity. Changed cases count any difference in review probability, even inside a tie. The paper uses 20% review. Other budgets are interactive checks.";
  showStop();
  showClock();
}
el("pilotlab").ontoggle=showPilot;
el("drawIndex").oninput=showPilot;
el("paperDraw").onclick=()=>{
  el("model").value="b16";el("dataset").value="scam";el("budget").value="20";el("depth").value="5";
  el("drawIndex").value="1";update();
};
showPilot();
