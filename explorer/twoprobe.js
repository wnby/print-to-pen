// The target and source use the same checkpoint. Always keep the 20% quota.
const probeCache = new Map();
const probeTitle = ds=>ds==="scam"?"SCAM":"RTA-100-Triplet";
const probeInk = k=>k===0?"Skip":(k*100/32)+"%";
const tileKey = (j,l)=>j*33+l;
function betterProbe(a,b) {
  if(!b)return true;
  // Only one group is fractional. Compare exact products of small integers.
  const diff=a.num*b.den-b.num*a.den;
  return diff>0 || (diff===0 && (a.calls<b.calls || (a.calls===b.calls &&
    (a.j>b.j || (a.j===b.j && a.l>b.l)))));
}

function probeTable(ds,model) {
  const key=ds+"/"+model;
  if(probeCache.has(key))return probeCache.get(key);
  const rows=data.scores[model][ds];
  const n=rows.length,k=Math.ceil(n/5),f=rows.filter(r=>r[3]<0).length;
  const z=rows.map(r=>priority({bits:r[4]},5)).sort((a,b)=>a-b);
  const c=z[k-1], allowance=data.pairBudget[model]?.[ds];
  let top,matched;
  const rules={}, all=[];
  for(let j=1;j<=32;j++){
    const yes=[],no=[];
    let errors=0;
    for(const r of rows){
      if(r[4][j-1]==="1"){yes.push(r);errors+=Number(r[3]<0)}
      else no.push(r);
    }
    const ahead=yes.length<=k;
    const keep=ahead?yes.length:0;
    const slots=k-keep;
    const group=slots===0?[]:ahead?no:yes;
    const left=ahead?f-errors:errors;
    for(let l=0;l<=32;l++){
      if(l===j)continue;
      let count=0, hits=0;
      if(l>0)for(const r of group)if(r[4][l-1]==="1"){
        count++;hits+=Number(r[3]<0);
      }
      let fixed=ahead?errors:0,partial,den;
      if(count<=slots){
        fixed+=hits;
        partial=(slots-count)*(left-hits);
        den=Math.max(1,group.length-count);
      } else {
        partial=slots*hits;
        den=count;
      }
      const num=fixed*den+partial;
      const calls=n+(l>0?group.length:0);
      const rule={j,l,calls,num,den,recall:num/den/f,flagged:yes.length,second:count,
                  group:group.length,slots,ahead};
      if(betterProbe(rule,top))top=rule;
      if(allowance && calls/n<=allowance[0]+1e-10 && betterProbe(rule,matched))matched=rule;
      rules[tileKey(j,l)]=rule;
      all.push(rule);
    }
  }
  const adjacent=rules[c===33?tileKey(32,0):tileKey(c,c-1)];
  const summary={ds,model,n,k,f,c,rules,all,top,matched,adjacent,allowance};
  probeCache.set(key,summary);
  return summary;
}

let probeSet,probeSelected,probeSource;
function selectProbe(r){
  probeSelected=r;
  el("probeFirst").value=r.j;
  for(const op of el("probeSecond").options)op.disabled=Number(op.value)===r.j;
  el("probeSecond").value=r.l;
  const {n,k,f}=probeSet;
  el("probeRate").textContent=(100*r.recall).toFixed(2)+"%";
  el("probeHits").textContent=fmt(r.num/r.den)+" of "+fmt(f)+" failures expected";
  el("probeQueries").textContent=fmt(r.calls)+" image queries · "+(r.calls/n).toFixed(2)+" per case";
  const first=fmt(r.flagged)+" cases choose the word at "+probeInk(r.j)+". ";
  el("probeDetail").textContent=first+(r.slots===0?
    "They exactly fill the quota. No second question is needed.":
    (r.ahead?"All enter. ":"Only these can enter. ")+(r.l===0?
    "The remaining "+fmt(r.slots)+" slots are shared uniformly among "+fmt(r.group)+" cases.":
    "Of "+fmt(r.group)+" competing for "+fmt(r.slots)+" slots, "+fmt(r.second)+" choose the word at "+
      probeInk(r.l)+". These cases get priority." ));
  const mark=el("probeMark");
  mark.setAttribute("cx",50+(r.j-0.5)*11);mark.setAttribute("cy",10+(r.l+0.5)*11);
  el("probeChoices").querySelectorAll("button").forEach(b=>b.setAttribute("aria-pressed",
    Number(b.dataset.rule)===tileKey(r.j,r.l)?"true":"false"));
}

function showProbes() {
  if(!el("probelab").open)return;
  const {ds,model}=state;
  if(probeSet?.ds===ds && probeSet?.model===model)return;
  probeSet=probeTable(ds,model);
  const from=ds==="scam"?"rta":"scam",source=probeTable(from,model).top;
  probeSource=probeSet.rules[tileKey(source.j,source.l)];
  const {n,k,c,adjacent,matched,all,top,allowance}=probeSet;
  el("probeContext").textContent=data.models[model]+" · "+probeTitle(ds)+" · Always 20% review ("+
    fmt(k)+" slots). Ask everyone once. Only the group competing for the final slots gets the second question.";
  const floor=Math.min(...all.map(r=>r.recall)),ceil=top.recall;
  el("probeLow").textContent=percent(floor);el("probeHigh").textContent=percent(ceil);
  const labels=[];
  for(const x of [1,4,8,12,16,20,24,28,32])
    labels.push(`<text x="${50+(x-.5)*11}" y="391">${x}</text>`);
  for(const y of [0,4,8,12,16,20,24,28,32])
    labels.push(`<text x="33" y="${20+y*11}">${y||"–"}</text>`);
  const tiles=all.map(({j,l,recall})=>{
    const t=(recall-floor)/Math.max(1e-12,ceil-floor);
    const rgb=[242-224*t,247-178*t,248-140*t].map(Math.round).join(",");
    const label=probeInk(j)+" then "+probeInk(l).toLowerCase()+" · "+(recall*100).toFixed(2)+"% recall";
    return `<rect x="${(j-1)*11+50}" y="${l*11+10}" width="10.6" height="10.6" fill="rgb(${rgb})" data-rule="${tileKey(j,l)}"><title>${label}</title></rect>`;
  }).join("");
  el("probeMap").innerHTML=`<svg viewBox="0 0 414 418"><g text-anchor="middle" fill="#395366" font-size="12">${labels.join("")}
    <text x="226" y="413" font-weight="600">First opacity · index out of 32</text>
    <text transform="translate(12 190) rotate(-90)" font-weight="600">Second opacity · dash skips the query</text>
    </g>${tiles}<circle id="probeMark" r="7" fill="none" stroke="#fbca67" stroke-width="3" pointer-events="none" /></svg>`;
  const choices=[["From "+probeTitle(from),probeSource],["Given cutoff "+c,adjacent]];
  if(matched)choices.push(["Best within cost",matched]);
  el("probeChoices").innerHTML=choices.map(([label,r])=>`<button type="button" data-rule="${tileKey(r.j,r.l)}">
    <b>${label}</b><span>${r.j} → ${r.l||"skip"}</span><strong>${(100*r.recall).toFixed(2)}%</strong></button>`).join("");
  el("probeInterpret").textContent="Transfer uses the best rule on the other collection. The cutoff shortcut sees every target bin for free. "+
    (allowance?"The last rule uses target failures in hindsight. It is the best single rule within Sample’s "+
      allowance[0].toFixed(2)+" queries per case (mean recall "+(100*allowance[1]).toFixed(2)+"% over 256 draws).":
      "ConvNeXt is an extra illustration outside the paper’s fixed-pair comparison.");
  selectProbe(probeSource);
}

for(let j=1;j<=32;j++)el("probeFirst").add(new Option(j+" · "+probeInk(j),j));
for(let j=0;j<=32;j++)el("probeSecond").add(new Option(j?j+" · "+probeInk(j):"Skip second",j));
for(const key of ["probeFirst","probeSecond"])el(key).onchange=()=>{
  const j=Number(el("probeFirst").value),l=Number(el("probeSecond").value);
  selectProbe(probeSet.rules[tileKey(j,l===j?0:l)]);
};
for(const key of ["probeChoices","probeMap"])el(key).onclick=e=>{
  const item=e.target.closest("[data-rule]");
  if(item)selectProbe(probeSet.rules[Number(item.dataset.rule)]);
};
el("probelab").ontoggle=showProbes;
