"use strict";
const el = id => document.getElementById(id);
const data = JSON.parse(el("measures").textContent);
const fmt = x => x.toLocaleString("en-US", {maximumFractionDigits:1});
const percent = x => (100*x).toFixed(1)+"%";
const escapeText = value => String(value).replace(/[&<>"']/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
const names = {blank:"Blank margin",flag:"Print flag",tier:"Flag + blank",print:"Print margin",four:"Four decisions",search:"Binary search"};
const colors = {blank:"#c25720",flag:"#637988",tier:"#596494",print:"#1465a0",four:"#5a8492",search:"#00766b"};
const notes = {
 blank:"Review cases where the object barely beats the competing word on the blank. This uses no printed image.",
 flag:"Review all printed errors first, with a random order inside each group. If too many are flagged, many errors are left unchecked.",
 tier:"Put printed errors first, then break ties using the initial blank margin. This needs a score on the blank but only a decision on the print.",
 print:"Review the smallest object-minus-word scores at full print. A negative margin means the model chose the written word.",
 four:"Ask at 25%, 50%, 75% and 100% opacity for each case. Review the scenes with the most word wins first.",
 search:"Follow only the group competing for the last slots. The trace shows which cases need another decision."
};
let active="search", page=0, state;
const perPage=10;
for (const [id,title] of Object.entries(data.models)) el("model").add(new Option(title,id));
for(const p of [5,10,20,40,60,80,100]) {
  const b=document.createElement("button");
  b.textContent=p+"%";
  b.onclick=()=>{el("budget").value=p;update()};
  el("presets").appendChild(b);
}

function priority(r,depth) {
  if (r.bits[31]!=="1") return 33;
  let lo=0,hi=32;
  for(let i=0;i<depth;i++){
    const mid=(lo+hi)>>1;
    if(r.bits[mid-1]==="1")hi=mid;
    else lo=mid;
  }
  return hi;
}

function searchTrace(items,k,d){
  let current=items, low=0,high=32,slots=k, calls=0,accepted=0;
  const steps=[];
  for(let i=0;i<=d;i++){
    const level=i===0?32:(low+high)>>1;
    const yes=[], no=[];
    for(const r of current)(r.bits[level-1]==="1"?yes:no).push(r);
    steps.push({level,total:current.length,wins:yes.length,slots});
    calls+=current.length;
    if(yes.length===slots){accepted+=slots;slots=0;current=[];break}
    if(yes.length>slots){current=yes;high=level}
    else{
      accepted+=yes.length;slots-=yes.length;current=no;low=level;
      if(i===0)break;
    }
  }
  return {steps,calls,accepted,slots,remaining:current.length};
}

function order(items,method,k) {
  const rows=items.slice().sort((a,b)=>a.s[method]-b.s[method]||a.uid.localeCompare(b.uid));
  const out=[];
  let hits=0;
  for(let i=0;i<rows.length;){
    let j=i+1;
    while(j<rows.length&&rows[j].s[method]===rows[i].s[method])j++;
    const weight=Math.max(0,Math.min(1,(k-i)/(j-i)));
    for(let n=i;n<j;n++){
      out.push({r:rows[n],rank:i+1,weight});
      if(rows[n].hand<0)hits+=weight;
    }
    i=j;
  }
  return {hits,rows:out};
}

function compute(ds,model,pct,depth){
  const pool=data.scores[model][ds].map(([uid,b,p,hand,bits])=>{
    const [object,word]=data.labels[uid];
    const r={uid,object,word,b,p,hand,bits};
    r.s={blank:b,flag:p<0?0:1,tier:(p<0?0:5)+b,print:p,
         four:-[7,15,23,31].reduce((v,i)=>v+Number(bits[i]),0),search:priority(r,depth)};
    return r;
  });
  const n=pool.length, k=Math.ceil(n*pct/100), f=pool.filter(r=>r.hand<0).length;
  const trace=searchTrace(pool,k,depth);
  const stats={};
  for(const m of Object.keys(names)){
    const o=order(pool,m,k);
    stats[m]={...o,recall:o.hits/f};
  }
  return {ds,model,pct,depth,n,k,f,cap:Math.min(k,f)/f,trace,stats};
}

function showRule(){
  const {n,k,f,stats,cap}=state;
  const chosen=stats[active];
  el("metric").textContent=percent(chosen.recall);
  el("summary").textContent=names[active]+" finds "+fmt(chosen.hits)+" of "+fmt(f)+" failures in "+fmt(k)+" review slots, in expectation.";
  el("bars").innerHTML=Object.keys(names).map(id=>
    '<button class="bar '+(id===active?'selected':'')+'" aria-pressed="'+(id===active)+'" data-method="'+id+'"><span>'+names[id]+'</span>'+
    '<span class="track" style="--limit:'+(100*cap)+'%"><i style="width:'+(stats[id].recall*100)+'%;background:'+colors[id]+'"></i></span>'+
    '<span>'+percent(stats[id].recall)+'</span></button>').join("");
  el("bars").querySelectorAll("button").forEach(b=>b.onclick=()=>{
    if(el("subset").value.startsWith("swap"))el("subset").value="any";
    active=b.dataset.method;page=0;showRule();
    el("bars").querySelector('[data-method="'+active+'"]').focus({preventScroll:true});
  });
  el("ceiling").textContent="At most "+percent(cap)+" within this budget.";
  el("methodText").textContent=notes[active];
  el("order").textContent="Ordered by "+names[active].toLowerCase()+". Equal ranks share a cutoff probability.";
  showCases();
}

function showCases(){
  const filter=el("subset").value, q=el("query").value.trim().toLowerCase();
  const group=filter.startsWith("swap")?Number(filter.slice(-1)):-1;
  const compared=group>=0?turnover(state):null;
  el("order").textContent=(compared?"Handwritten failures selected by "+swapNames[group].toLowerCase()+". ":"")+
    "Ordered by "+names[active].toLowerCase()+". Equal ranks share a cutoff probability.";
  const list=state.stats[active].rows.filter(({r,rank,weight})=>{
    if(q && !(r.uid+" "+r.object+" "+r.word).toLowerCase().includes(q))return false;
    if(compared)return r.hand<0&&compared.groups[group].ids.has(r.uid);
    return filter==="any"||filter==="included"&&weight>0||filter==="found"&&weight>0&&r.hand<0||
      filter==="missed"&&weight<1&&r.hand<0||filter==="alarm"&&weight>0&&r.hand>0;
  });
  page=Math.max(0,Math.min(page,Math.ceil(list.length/perPage)-1));
  const begin=page*perPage,end=Math.min(list.length,begin+perPage);
  el("cases").innerHTML=list.slice(begin,end).map(({r,rank,weight})=>{
    const f=r.hand<0;
    const first=r.bits.indexOf("1");
    const description=first<0?"No word wins":"First word win at "+((first+1)*100/32)+"% opacity";
    const strip='<span class="strip" role="img" title="'+description+'" aria-label="'+description+'">'+
      Array.from(r.bits,d=>'<i class="'+(d==="1"?"win":"")+'"></i>').join("")+'</span>';
    const margin=(r.p>=0?"+":"−")+Math.abs(r.p).toFixed(4);
    return "<tr><td>"+fmt(rank)+"</td><td>"+escapeText(r.uid)+"</td><td>"+escapeText(r.object)+
      "</td><td>"+escapeText(r.word)+"</td><td>"+margin+"</td><td>"+strip+"</td><td>"+percent(weight)+
      '</td><td class="'+(f?"fail":"ok")+'">'+(f?"Failure":"Correct")+"</td></tr>";
  }).join("")||'<tr><td class="empty" colspan="8">No cases match this filter.</td></tr>';
  el("count").textContent=list.length?(begin+1)+"–"+end+" of "+fmt(list.length):"0 cases";
  el("prev").disabled=begin===0;
  el("next").disabled=end===list.length;
}

function firstResults(current){
  const {n,k,f}=current;
  const pool=current.stats.blank.rows.map(x=>x.r);
  return Array.from({length:32},(_,z)=>{
    let group=pool, lo=0, hi=33, j=z+1, calls=0, left=k, hits=0, flags=0;
    while(hi-lo>1){
      const yes=[],no=[];
      for(const r of group)(r.bits[j-1]==="1"?yes:no).push(r);
      calls+=group.length;
      if(j===z+1)flags=yes.length;
      if(yes.length>left){hi=j;group=yes}
      else{
        hits+=yes.filter(r=>r.hand<0).length;
        left-=yes.length;
        if(left===0)break;
        lo=j;
        group=no;
      }
      j=(lo+hi)>>1;
    }
    if(left)hits+=group.filter(r=>r.hand<0).length*left/group.length;
    return {opacity:(z+1)*100/32,flags,calls,per:calls/n,recall:hits/f};
  });
}

function showFirst(){
  if(!el("splitlab").open)return;
  if(!state.splits)state.splits=firstResults(state);
  const chosen=Number(el("first").value)-1, rows=state.splits;
  const max=Math.max(...rows.map(t=>t.calls));
  const s=rows[chosen], base=rows[31];
  const slot=el("splitbars");
  if(!slot.childElementCount){
    for(let i=0;i<32;i++){
      const button=document.createElement("button");
      button.appendChild(document.createElement("span"));
      button.onclick=()=>{el("first").value=i+1;showFirst()};
      slot.appendChild(button);
    }
  }
  rows.forEach((t,i)=>{
    const button=slot.children[i];
    button.setAttribute("aria-pressed",i===chosen);
    button.firstChild.style.height=(100*t.calls/max)+"%";
    button.title=t.opacity+"% opacity, "+fmt(t.calls)+" queries, "+percent(t.recall)+" recall";
    button.setAttribute("aria-label",button.title);
  });
  el("first").setAttribute("aria-valuetext",s.opacity+"% opacity");
  el("splitread").innerHTML="<b>"+s.opacity+"% opacity</b><strong>"+fmt(s.calls)+" queries</strong><span>"+
     s.per.toFixed(2)+" per eligible case · "+percent(s.recall)+" recall</span>";
  const diff=s.calls-base.calls;
  el("splitnote").textContent=fmt(s.flags)+" cases choose the word on the first question for "+fmt(state.k)+
    " available slots. "+(diff===0?"This uses the same number of queries as starting at full opacity.":
    "That takes "+fmt(Math.abs(diff))+(diff<0?" fewer":" more")+" queries after refinement than starting at full opacity.")+
    " Full opacity first gives "+percent(base.recall)+" recall.";
}
el("splitlab").ontoggle=showFirst;
el("first").oninput=showFirst;

function update(){
  const pct=Number(el("budget").value),depth=Number(el("depth").value);
  state=compute(el("dataset").value,el("model").value,pct,depth);
  page=0;
  const {n,k,f,trace}=state;
  el("fraction").textContent=pct+"%";
  el("presets").querySelectorAll("button").forEach(b=>b.classList.toggle("active",b.textContent===pct+"%"));
  const total=state.ds==="scam"?1162:1000;
  el("pool").innerHTML=[[total,"scenes"],[n,"correct on blank"],[f,"handwritten failures"],[k,"review slots"]]
    .map(([x,s])=>"<span><b>"+fmt(x)+"</b> "+s+"</span>").join("");
  el("cost").textContent=fmt(trace.calls)+" queries after eligibility · "+(trace.calls/n).toFixed(2)+" per eligible case";
  el("trace").innerHTML=trace.steps.map(({level,total,wins,slots})=>
    '<tr class="'+(wins<=slots?"fit":"")+'"><td>'+(level*100/32)+'%</td><td><div class="meter" style="--limit:'+100*slots/total+'%">'+
    '<i style="width:'+100*wins/total+'%;background:'+(wins<=slots?colors.search:colors.print)+'"></i></div></td><td>'+
    fmt(wins)+' / '+fmt(total)+'</td><td>'+fmt(slots)+'</td></tr>').join("");
  el("explain").textContent=trace.slots===0?"An exact split fills all "+fmt(k)+" slots. No random tiebreak is needed.":
    fmt(trace.accepted)+" cases enter directly. The remaining "+fmt(trace.slots)+" slots are shared among "+
    fmt(trace.remaining)+" tied cases. Each has a "+percent(trace.slots/trace.remaining)+" chance of review.";
  if(el("changes").open)showTurnover();
  if(el("probelab").open)showProbes();
  showRule();
  showFirst();
  if(el("pilotlab").open)showPilot();
}
for(const key of ["dataset","model","depth"])el(key).addEventListener("change",update);
el("budget").addEventListener("input",update);
for(const key of ["query","subset"])el(key).addEventListener("input",()=>{page=0;showCases()});
el("prev").onclick=()=>{page--;showCases()};
el("next").onclick=()=>{page++;showCases()};
update();
