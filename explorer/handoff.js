// This experiment ranks all scenes with six historical models. The current
// model supplies no eligibility information until the selected pairs are run.
const coldRules=["Print rank","Blank rank","Print flags","Handwritten rank","Handwritten flags"];
let coldState, coldChoice=0, coldSlot="both";
const coldFormat=x=>(x>0?"+":"")+String(x);
const coldLabels=["No failure","Failure found","Blank error or tie"];
const coldRate=x=>Number.isFinite(x)?(100*x).toFixed(2)+"%":"undefined";
function coldResults(ds,slot,decoder){
  const {firstOnly,rows,sizes}=data.handoff[decoder];
  const n=sizes[ds],k=Math.ceil(n/5);
  const outcomes=rows[ds].map((r,j)=>{
    const pair=(i)=>{
      if(slot==="strict"||slot==="greedy")return (i===6?Math.min:Math.max)(r[i],r[i+1]);
      if(slot==="both")return (r[i]+r[i+1])/2;
      return r[i+Number(slot==="B")];
    };
    const blank=pair(6),hand=pair(8);
    if(slot==="greedy"){
      const rec=data.replies[decoder][ds][j],code=rec[0];
      const text=rec.length===1?[...code]:rec.slice(1);
      return {uid:r[0],pos:r.slice(1,6),scores:r.slice(6,10),blank,hand,text,code,
              status:!code.startsWith("AB")?2:Number(code==="ABBA")};
    }
    return {uid:r[0],pos:r.slice(1,6),scores:r.slice(6,10),blank,hand,
            status:blank<=0?2:hand<0?1:0};
  });
  const first=outcomes.slice(0,k);
  const counts=coldLabels.map((_,i)=>first.filter(r=>r.status===i).length);
  const total=firstOnly?null:outcomes.filter(r=>r.status===1).length;
  const metrics=firstOnly?[]:coldRules.map((name,j)=>{
    const hits=outcomes.filter(r=>r.pos[j]<=k&&r.status===1).length;
    return {name,hits,recall:total?hits/total:null,precision:hits/k};
  });
  return {firstOnly,ds,n,k,counts,total,metrics,first,decoder};
}
function coldInspect(index,focus=false){
  const {first,k}=coldState;
  coldChoice=Math.min(k-1,Math.max(0,Math.floor(index)||0));
  const r=first[coldChoice];
  const [obj,word]=data.labels[r.uid].map(escapeText);
  const grid=el("coldGrid");
  for(const t of grid.children){
    const on=Number(t.dataset.index)===coldChoice;
    t.setAttribute("aria-pressed",String(on));
    t.tabIndex=on?0:-1;
  }
  if(focus)grid.children[coldChoice].focus();
  el("coldIndex").value=coldChoice+1;
  el("coldUID").textContent=r.uid.toUpperCase().replace("_"," ");
  el("coldPrev").disabled=coldChoice===0;
  el("coldNext").disabled=coldChoice===k-1;
  const scoreLine=(label,j)=> {
    const a=r.scores[j],b=r.scores[j+1];
    return `<tr><th scope="row">${label}</th><td>${coldFormat(a)}</td><td>${coldFormat(b)}</td><td>${coldFormat((a+b)/2)}</td></tr>`;
  };
  const compare=coldState.alt?'<div class="coldAlt">'+(coldState.decoder==="qwen"?"SmolVLM":"Qwen")+' · '+coldLabels[coldState.alt[coldChoice]]+'</div>':"";
  const answers=r.text?'<table class="coldText" aria-label="Greedy reply prefixes">'+
    '<thead><tr><th>Reply</th><th>Object first</th><th>Second</th></tr></thead><tbody>'+
    [0,2].map(i=>'<tr><th scope="row">'+(i?"Hand":"Blank")+'</th>'+[i,i+1].map(j=>{
      const forced=r.scores[j]===0?"?":(r.scores[j]>0?"AB":"BA")[j%2];
      return '<td'+(r.code[j]!==forced?' class="replyDelta"':'')+'>'+escapeText(r.text[j]||"Unresolved")+'</td>';
    }).join("")+"</tr>").join("")+
    '</tbody></table><p>Shading marks a change from the first-step gap, including ties.</p>':"";
  el("coldDetail").innerHTML=`<div class="coldTags"><div>Object<b>${obj}</b></div><div>Word<b>${word}</b></div></div>
    <table data-focus="${coldSlot}" aria-label="Next-token margin for the object over the word">
    <thead><tr><th>Margin</th><th>First</th><th>Second</th><th>Mean</th></tr></thead>
    <tbody>${scoreLine("Blank",0)}${scoreLine("Hand",2)}</tbody></table>
    ${answers}<div class="coldVerdict"><i class="ct${r.status}"></i> ${coldLabels[r.status]}</div>${compare}`;
}
function coldPaint(){
  const previous=coldState;
  const greedy=coldSlot==="greedy";
  coldLabels[2]=greedy?"Blank error or missing choice":"Blank error or tie";
  el("coldHint").textContent=greedy?
    "The margin compares the initial A and B scores. A reply can differ after a tie or an extra word.":
    "Positive favors the object. Negative favors the word. The mean combines the two option orders. A tie favors neither choice.";
  coldState=coldResults(el("coldDS").value,coldSlot,el("coldDecoder").value);
  const {firstOnly,ds,k,n,total,first,counts,metrics}=coldState;
  for(const b of el("coldSlots").children)b.setAttribute("aria-pressed",String(coldSlot===b.dataset.slot));
  el("coldCriterion").textContent={
    both:"Paper result · Average the two margins on each image before judging the pair.",
    A:"One order · The correct object is A on the blank and handwritten images.",
    B:"One order · The correct object is B on the blank and handwritten images.",
    strict:"Stricter check · Both orders must favor the object on the blank and the word in handwriting.",
    greedy:"Both orders · Read up to six tokens for a choice. A failure needs A then B on the blank and B then A on handwriting. Unrecognized replies cannot establish a failure."
  }[coldSlot];
  el("coldRank").textContent=" · 1–"+k+" in print rank order";
  const readouts=[[k+" / "+n,"Pairs checked first"],[counts[1],"Failures found"],
                  [coldRate(counts[1]/k),"Precision"]];
  if(!firstOnly)readouts.push([coldRate(counts[1]/total),`Recall of ${total} failures`]);
  el("coldReadout").innerHTML=readouts.map(([value,title])=>`<div><b>${value}</b>${title}</div>`).join("");
  el("coldGrid").innerHTML=first.map((r,i)=>{
    const text=escapeText(`Rank ${i+1} · ${r.uid} · ${data.labels[r.uid].join(" / ")} · ${coldLabels[r.status]}`);
    return `<button type="button" class="ct${r.status}" data-index="${i}" aria-label="${text}" title="${text}"></button>`;
  }).join("");
  el("coldLegend").innerHTML=[1,0,2].map(i=>`<span><i class="ct${i}"></i>${counts[i]} ${["others","failures",greedy?"blank errors or missing choices":"blank errors or ties"][i]}</span>`).join("");
  el("coldIndex").max=k;
  if(data.handoff.smol){
    const other=coldResults(ds,coldSlot,coldState.decoder==="qwen"?"smol":"qwen");
    const common=first.filter((r,j)=>r.status===1&&other.first[j].status===1).length;
    const only=first.map((r,j)=>(r.status===1)!==(other.first[j].status===1)?j:-1).filter(j=>j>=0);
    coldState.alt=other.first.map(r=>r.status);
    coldState.diff=only;
    el("coldCommon").innerHTML="<b>"+common+"</b> fail on both models. <b>"+only.length+"</b> fail on just one.";
    el("coldJump").disabled=only.length===0;
    el("coldOverlap").hidden=false;
  }
  coldState.later=first.map((r,i)=>r.text&&(r.scores.includes(0)||r.text.some(v=>v.length>1))?i:-1).filter(i=>i>=0);
  el("coldLater").hidden=!coldState.later.length;
  coldInspect(previous?.ds===ds?coldChoice:0);
  el("coldCompare").hidden=firstOnly;
  if(!firstOnly){
    el("coldBars").innerHTML=metrics.map((r,i)=>`<div><span>${r.name}</span><span class="coldTrack"><i style="width:${r.recall*100}%"></i></span><strong>${r.hits} / ${total}</strong><b>${coldRate(r.recall)}</b></div>`).join("")+
      (total?`<p>Each bar is the fraction of all failures found. A random choice of ${k} of ${n} pairs would recover ${coldRate(k/n)} on average.</p>`:"<p>Recall is undefined because this rule finds no failures in the full collection.</p>");
  }
}
el("coldOpen").onclick=()=>{
  el("coldDS").value=el("dataset").value;
  coldChoice=0;coldSlot="both";el("coldCompare").open=false;
  coldPaint();
  el("coldLab").showModal();
  el("coldLab").scrollTop=0;
};
el("coldExit").onclick=()=>el("coldLab").close();
if(data.replies)el("coldSlots").querySelector('[data-slot="greedy"]').hidden=false;
el("coldLater").onclick=()=>{
  const ids=coldState.later;
  if(ids.length)coldInspect(ids.find(j=>j>coldChoice)??ids[0]);
};
el("coldSlots").onclick=e=>{if(e.target.dataset.slot){coldSlot=e.target.dataset.slot;coldPaint();}};
el("coldDS").onchange=coldPaint;
el("coldDecoder").onchange=coldPaint;
if(!data.handoff.smol)el("coldDecoder").querySelector("option[value=smol]").remove();
el("coldJump").onclick=()=>{
  const list=coldState.diff;
  if(list.length)coldInspect(list.find(j=>j>coldChoice)??list[0]);
};
el("coldIndex").onchange=e=>coldInspect(Number(e.target.value)-1);
el("coldIndex").onkeydown=e=>{if(e.key==="Enter"){e.preventDefault();coldInspect(Number(e.target.value)-1);}};
el("coldPrev").onclick=()=>coldInspect(coldChoice-1);
el("coldNext").onclick=()=>coldInspect(coldChoice+1);
el("coldGrid").onclick=e=>{if(e.target.dataset.index!==undefined)coldInspect(Number(e.target.dataset.index));};
el("coldGrid").onkeydown=e=>{
  const columns=getComputedStyle(el("coldGrid")).gridTemplateColumns.split(" ").length;
  const shift={ArrowRight:1,ArrowLeft:-1,ArrowUp:-columns,ArrowDown:columns,Home:-coldChoice,End:coldState.k}[e.key];
  if(shift!==undefined){e.preventDefault();coldInspect(coldChoice+shift,true);}
};
