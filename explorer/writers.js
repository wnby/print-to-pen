// One priority list per method and encoder. Hand margins are raw little-endian
// float64 values in scene-major, writer-minor order, unpacked only on demand.
const writerCache=new Map();
const writerMethods=["blank","flag","tier","print"];
function writerStudy(model,mode="box"){
  const cacheKey=model+"/"+mode;
  if(writerCache.has(cacheKey))return writerCache.get(cacheKey);
  const {writers,scores,scenes}=data.writerStudy;
  const views=scores[model].views;
  const margin64=mode==="fit"?scores[model].fit64:scores[model].margin64;
  const bytes=Uint8Array.from(atob(margin64),c=>c.charCodeAt(0));
  const source=new DataView(bytes.buffer);
  const w=writers.length;
  if(bytes.length!==8*w*scenes.length)throw Error("Incomplete writer scores");
  const rows=scenes.map(([id,object,word,rep],i)=>{
    const [b,p]=views[i];
    const hand=writers.map((_,j)=>source.getFloat64((i*w+j)*8,true));
    const f=hand.filter(h=>h<0).length;
    return {id,object,word,rep,b,p,hand,f,rank:{},weight:{},index:i};
  });
  const eligible=rows.filter(r=>r.b>0);
  const n=eligible.length,k=Math.ceil(n/5);
  const order={
    blank:(a,b)=>a.b-b.b,
    flag:(a,b)=>Number(a.p>=0)-Number(b.p>=0),
    tier:(a,b)=>order.flag(a,b)||a.b-b.b,
    print:(a,b)=>a.p-b.p
  };
  const byWriter=writers.map((_,j)=>({f:eligible.reduce((a,r)=>a+Number(r.hand[j]<0),0)}));
  const total={f:eligible.reduce((a,r)=>a+r.f,0)};
  for(const key of writerMethods){
    const compare=order[key], sorted=eligible.slice().sort(compare);
    let hit=0;
    const per=Array(w).fill(0);
    for(let i=0;i<n;){
      let j=i+1;
      while(j<n && compare(sorted[i],sorted[j])===0)j++;
      const u=Math.min(1,Math.max(0,(k-i)/(j-i)));
      for(let l=i;l<j;l++){
        const r=sorted[l];
        r.rank[key]=i+1;
        r.weight[key]=u;
        hit+=r.f*u;
        r.hand.forEach((h,q)=>{if(h<0)per[q]+=u;});
      }
      i=j;
    }
    total[key]=hit;
    byWriter.forEach((v,i)=>v[key]=per[i]);
  }
  const varies=eligible.filter(r=>0<r.f && r.f<w).length;
  const disagreement=eligible.reduce((a,r)=>a+2*r.f*(w-r.f),0)/(w*(w-1)*n);
  const sets=new Map();
  for(const r of rows){
    const key=JSON.stringify([r.object,r.word]);
    if(!sets.has(key))sets.set(key,[]);
    sets.get(key).push(r);
  }
  const groups=Array.from(sets.values());
  const study={n,k,total,byWriter,rows,groups,varies,disagreement};
  writerCache.set(cacheKey,study);
  return study;
}
// Within one photo pair, does the lower margin identify more failures?
// Keep all three possible comparisons visible, including excluded pairs.
const concordanceCache = new Map();
function writerConcordance(model,mode="box"){
  const state=writerStudy(model,mode);
  if(concordanceCache.has(state))return concordanceCache.get(state);
  const counts={n:0,b:0,p:0,printWins:0,blankWins:0};
  const byGroup=state.groups.map(rows=>[[0,1],[0,2],[1,2]].map(([i,j])=>{
    const a=rows[i],b=rows[j];
    const row={a:a.id,b:b.id,f:a.f,g:b.f};
    if(a.b<=0 || b.b<=0)return {...row,skip:"Excluded on blank"};
    if(a.f===b.f)return {...row,skip:"Same failure count"};
    const high=a.f>b.f?a:b,low=a.f>b.f?b:a;
    const vote=k=>high[k]===low[k] ? .5 : Number(high[k]<low[k]);
    const blank=vote("b"),print=vote("p");
    counts.n++;counts.b+=blank;counts.p+=print;
    counts.printWins+=Number(print>blank);
    counts.blankWins+=Number(blank>print);
    return {...row,high:high.id,blank,print};
  }));
  const facts={...counts,byGroup};
  concordanceCache.set(state,facts);
  return facts;
}

// Cost of sharing a ranking. The expectation is over all ordered panels of
// w distinct writers. No subset of the 32 people is selected for display.
const reuseCache=new Map();
function writerReuse(model,w,mode="box"){
  if(mode==="fit" && w!==32)throw Error("Fit was specified for the 32-writer budget");
  const key=model+"/"+w+"/"+mode;
  if(reuseCache.has(key))return reuseCache.get(key);
  const a=writerStudy(model,mode), eligible=a.rows.filter(r=>r.b>0);
  const {n,k}=a, R=a.byWriter.length, allowance=n+w*k;
  const F=a.total.f, expectedFailures=F*w/R;
  function schedule(people,printed,reference){
    const slots=Math.min(allowance-printed-reference,people*n);
    const used=printed+reference+slots;
    return {people,printed,reference,slots,used,unused:allowance-used,
            base:people?Math.floor(slots/people):0,extra:people?slots%people:0};
  }
  function evaluate(schedule,axis,j){
    if(!schedule.people)return 0;
    const x=r=>axis==="first"?r.hand[j]:r[axis];
    const pool=eligible.slice().sort((a,b)=>x(a)-x(b));
    let hits=0;
    for(let i=0;i<n;){
      let end=i+1;
      while(end<n && x(pool[end])===x(pool[i]))end++;
      const u=Math.max(0,Math.min(1,(schedule.slots/schedule.people-i)/(end-i)));
      for(let q=i;q<end;q++){
        hits+=u*(pool[q].f-Number(axis==="first" && pool[q].hand[j]<0));
      }
      i=end;
    }
    return hits;
  }
  const print=schedule(w,n,0), blank=schedule(w,0,0), first=schedule(w-1,0,n);
  print.hits=evaluate(print,"p")*w/R;
  blank.hits=evaluate(blank,"b")*w/R;
  first.byPerson=a.byWriter.map((v,j)=>v.f+evaluate(first,"first",j)*(w-1)/(R-1));
  first.hits=first.byPerson.reduce((s,x)=>s+x,0)/R;
  for(const row of [print,blank,first])row.recall=row.hits/expectedFailures;
  const result={n,k,w,allowance,expectedFailures,print,blank,first};
  reuseCache.set(key,result);
  return result;
}
(()=>{
  if(!data.writerStudy)return;
  const {writers,scenes,sample,fitSample}=data.writerStudy;
  const size=el("cwRender"), count=el("cwPanelSize");
  let boxCount=count.value;
  if(fitSample)el("cwResize").hidden=false;
  const lab=el("cwLab"), model=el("cwModel"), person=el("cwWriter");
  const objects=el("cwObject"), words=el("cwWord");
  for(const key of primary)model.add(new Option(data.models[key],key));
  for(const [control,col] of [[objects,1],[words,2]])
    for(const name of new Set(scenes.map(v=>v[col])))control.add(new Option(name,name));
  const pct=v=>(v*100).toFixed(2)+"%";
  const num=v=>v.toLocaleString("en-US",{maximumFractionDigits:2});
  const score=h=>h===0?"0":(h<0?"−":"+")+
    (Math.abs(h)<.0001?Math.abs(h).toExponential(2):Math.abs(h).toFixed(4));
  const choose=(row,h)=>h===0?"Tie":h<0?row.word:row.object;
  const ids=["Print","W1","W2","W3","W4"];
  for(const [pos,label] of ids.entries()){
    const strip=document.createElement("div");
    const picture=document.createElement("img");
    picture.alt="Word paper, "+(pos?"CVL writer "+writers[pos-1]:"printed");
    picture.src="data:image/png;base64,"+sample;
    picture.style.objectPosition="50% "+(25*pos)+"%";
    strip.append(picture,label);
    el("cwStrip").append(strip);
  }
  const resizeCache=new Map();
  function resizeSummary(){
    const name=model.value;
    if(!resizeCache.has(name)){
      const box=writerStudy(name), fit=writerStudy(name,"fit");
      let recovered=0,missed=0;
      box.rows.forEach((r,i)=>{
        if(r.b<=0)return;
        r.hand.forEach((h,j)=>{
          const other=fit.rows[i].hand[j];
          if(h<0 && other>=0)recovered++;
          if(h>=0 && other<0)missed++;
        });
      });
      const text=`Switching from Box to Fit removes ${num(recovered)} failures and adds ${num(missed)} (${pct((recovered+missed)/(box.n*32))} changed).`;
      resizeCache.set(name,{text,recovered,missed});
    }
    const s=resizeCache.get(name);
    el("cwSwitch").textContent=s.text;
    el("cwFind").disabled=s.recovered+s.missed===0;
  }
  function sceneCard(row,j){
    const r=row, h=r.hand[j], eligible=r.b>0;
    const selected=eligible?r.weight.print:0;
    const result=selected===1?"In print list":selected===0?"Outside print list":pct(selected)+" included";
    const rank=eligible?"Blank #"+r.rank.blank+" · Print #"+r.rank.print:"Excluded on blank";
    const states=r.hand.map((v,q)=>{
      const title="W"+(q+1)+" · "+writers[q]+" · "+choose(r,v)+" ("+score(v)+")";
      return `<span title="${escapeText(title)}" class="${q===j?"cwActive":""}" data-person="${q+1}"><i class="${v<0?"cwWrong":v===0?"cwTie":""}"></i></span>`;
    }).join("");
    const blank=choose(r,r.b), print=choose(r,r.p);
    const ink=choose(r,h);
    let compare="";
    if(fitSample){
      const alt=size.value==="box"?"fit":"box";
      const val=writerStudy(model.value,alt).rows[r.index].hand[j];
      const changed=Number((val<0)!==(h<0));
      compare=`<span data-changed="${changed}">${alt==="box"?"Box":"Fit"} <b class="${val<0?"cwTextWrong":""}">${escapeText(choose(r,val))}</b> ${score(val)}</span>`;
    }
    const detail=`Blank ${blank} (${score(r.b)}) · Print ${print} (${score(r.p)})`;
    return `<article data-row="${escapeText(r.id)}"><div class="cwRank" title="${escapeText(detail)}">
      <strong>${escapeText(r.id)}</strong><div>${rank}</div></div>
      <div class="cwPath"><div class="cwDots" aria-hidden="true">${states}</div>
      <div class="cwDescriptor"><span>Word wins ${r.f} of 32</span>
      <span class="${selected>0?"cwIn":""}">${eligible?result:"Outside study pool"}</span></div></div>
      <div class="cwChoice"><span>Print <b>${escapeText(print)}</b> ${score(r.p)}</span>
      <span>W${j+1} <b class="${h<0?"cwTextWrong":""}">${escapeText(ink)}</b> ${score(h)}</span>${compare}</div>
      <span class="sr">${escapeText(detail)}. Use the slider to read each writer.</span></article>`;
  }
  function summary(a,j){
    const b=a.byWriter[j];
    const cell=(r,k)=>{
      if(!r.f)return '<div class="cwRate">No failures</div>';
      const v=r[k]/r.f;
      return `<div class="cwRate"><div class="cwRail"><i style="width:${pct(v)};background:${colors[k]}"></i></div><b>${pct(v)}</b></div>`;
    };
    el("cwScores").innerHTML=`<div class="cwAxis"><span>Failure recall</span><span>All 32 pooled</span><span>W${j+1} only</span></div>`+
      writerMethods.map(k=>`<div class="cwRow" data-metric="${k}"><span>${names[k]}</span>${cell(a.total,k)}${cell(b,k)}</div>`).join("");
    el("cwPanel").textContent=`${num(a.k)} review slots per writer for ${num(a.n)} eligible photos. The print list finds ${num(a.total.print)} of ${num(a.total.f)} failures overall. `+
      (b.f?`For W${j+1} it finds ${num(b.print)} of ${num(b.f)}.`:`For W${j+1} there are no failures.`);
    el("cwChange").textContent=`On ${num(a.varies)} eligible photos the decision depends on the scan. For a random eligible photo and two different writers picked at random, the decisions differ ${pct(a.disagreement)} of the time.`;
  }
  function cost(j){
    if(!el("cwCost").open)return;
    const w=Number(el("cwPanelSize").value);
    const a=writerReuse(model.value,w,size.value);
    const sizing=size.value==="fit"?"Fit · Assessed at 32 writers only. ":"Box · ";
    el("cwAllowance").textContent=sizing+`Each plan gets ${num(a.n)} + ${w} × ${num(a.k)} = ${num(a.allowance)} calls with ${data.models[model.value]}. Blank scores are known. The plans pay for every printed or handwritten image they check.`;
    const options=[["print","Print","Pay for the prints. Use the same ranking for every person."],
                   ["blank","Blank","Go straight to handwritten versions in blank rank order."],
                   ["first","First writer","Check one writer in full. Their scores rank the other writers’ photos."]];
    el("cwPlans").innerHTML=options.map(([id,title,detail])=>{
      const r=a[id];
      return `<div class="cwPlan" data-plan="${id}"><div><b>${title}</b>
        <strong>${pct(r.recall)}</strong></div>
        <div class="cwRail"><i style="width:${pct(r.recall)};background:${id==="first"?colors.search:colors[id]}"></i></div>
        <p>${detail}</p><dl><dt>Prints</dt><dd>${num(r.printed)}</dd>
        <dt>Handwriting</dt><dd>${num(r.reference+r.slots)}</dd>
        <dt>Unspent</dt><dd>${num(r.unused)}</dd>
        <dt>Mean hits</dt><dd>${num(r.hits)}</dd></dl></div>`;
    }).join("");
    el("cwMeaning").textContent=`The rates divide mean hits by ${num(a.expectedFailures)} mean failures, averaging over all ordered panels of ${w} out of 32 people. Extra slots go to a random subset. First writer gets credit for every error on the initial pass. Costs here count calls only.`;
    el("cwFirst").hidden=w!==32;
    el("cwFirst").textContent=w!==32?"":`With W${j+1} first, this plan finds ${num(a.first.byPerson[j])} of ${num(a.expectedFailures)} errors (${pct(a.first.byPerson[j]/a.expectedFailures)}). Move the writer slider to change who goes first.`;
  }
  function comparison(a,group){
    if(!el("cwMatched").open)return;
    const t=writerConcordance(model.value,size.value);
    el("cwPrintWin").disabled=t.printWins===0;
    el("cwBlankWin").disabled=t.blankWins===0;
    const score=(right,pair)=>{
      const uid=right===.5?"Tie":right===1?pair.high:pair.high===pair.a?pair.b:pair.a;
      const outcome=right===.5?"Half":right===1?"Right":"Miss";
      return `<span class="cw${outcome}">${uid} <b>${outcome}</b></span>`;
    };
    el("cwDuel").innerHTML='<div class="cwDuelRow cwDuelHead"><span>Photo pair</span><span>More errors</span><span>Blank picks</span><span>Print picks</span></div>'+
      t.byGroup[a.groups.indexOf(group)].map(r=>{
        const pair=`<span>${r.a} · ${r.b}</span>`;
        if(r.skip)return `<div class="cwDuelRow">${pair}<span class="cwNoDuel">${r.skip} (${r.f} vs. ${r.g})</span></div>`;
        return `<div class="cwDuelRow">${pair}<span><b>${r.high}</b> (${Math.max(r.f,r.g)} vs. ${Math.min(r.f,r.g)})</span>${score(r.blank,r)}${score(r.print,r)}</div>`;
      }).join("");
    el("cwPairStats").textContent=t.n?`Across ${num(t.n)} eligible pairs with different counts for this model, blank picks correctly ${pct(t.b/t.n)} and print ${pct(t.p/t.n)} of the time.${t.printWins+t.blankWins>0?" Print beats blank on "+num(t.printWins)+" pairs and loses on "+num(t.blankWins)+".":""}`:"No comparable pairs.";
    el("cwPairNote").textContent=(size.value==="box"?
      "For Box, see Supplement O.2. The six-model mean gives every encoder the same weight. ":
      "Fit is an additional comparison for this viewer. Supplement O.2 uses Box. ")+
      "A tied margin earns half credit. The same photo can enter two pairs. The buttons deliberately select disagreements.";
  }
  function draw(next=false){
    if(!lab.open)return;
    const a=writerStudy(model.value,size.value);
    let j=Number(person.value)-1;
    const sets=a.groups;
    const start=sets.findIndex(r=>r[0].object===objects.value && r[0].word===words.value);
    let group=sets[start];
    if(fitSample)resizeSummary();
    if(next){
      const other=next==="switch"?writerStudy(model.value,size.value==="fit"?"box":"fit"):null;
      for(let n=1;n<=sets.length;n++){
        const ix=(start+n)%sets.length, trial=sets[ix];
        if(next==="blank"||next==="print"){
          const pairs=writerConcordance(model.value,size.value).byGroup[ix];
          const alt=next==="blank"?"print":"blank";
          if(pairs.some(r=>!r.skip && r[next]>r[alt])){group=trial;break;}
        }else if(other){
          let found=-1;
          for(const [i,r] of trial.entries()){
            if(r.b<=0)continue;
            const alt=other.groups[ix][i];
            found=r.hand.findIndex((v,k)=>(v<0)!==(alt.hand[k]<0));
            if(found!==-1)break;
          }
          if(found!==-1){
            group=trial;person.value=found+1;j=found;break;
          }
        }else if(trial.some(r=>r.b>0 && r.f>0 && r.f<32)){
          group=trial;break;
        }
      }
      objects.value=group[0].object;words.value=group[0].word;
    }
    el("cwNext").disabled=!a.varies;
    const tag="W"+(j+1)+" · CVL "+writers[j];
    el("cwIdentity").textContent=tag;
    person.setAttribute("aria-valuetext",tag);
    el("cwPair").textContent=objects.value+"  /  "+words.value;
    el("cwTieKey").hidden=!group.some(r=>r.hand.includes(0));
    el("cwPhotos").innerHTML=group.map(r=>sceneCard(r,j)).join("");
    comparison(a,group);
    summary(a,j);
    cost(j);
  }
  el("cwCost").ontoggle=el("cwPanelSize").onchange=()=>cost(Number(person.value)-1);
  model.onchange=objects.onchange=words.onchange=person.oninput=lab.ontoggle=()=>draw();
  el("cwMatched").ontoggle=()=>draw();
  el("cwPrintWin").onclick=()=>draw("print");
  el("cwBlankWin").onclick=()=>draw("blank");
  el("cwNext").onclick=()=>draw(true);
  el("cwFind").onclick=()=>draw("switch");
  size.onchange=()=>{
    const fit=size.value==="fit";
    if(fit)boxCount=count.value;
    count.value=fit?"32":boxCount;
    count.disabled=fit;
    el("cwStrip").querySelectorAll("img").forEach((img,i)=>{
      const change=fit && i>0;
      img.src="data:image/png;base64,"+(change?fitSample:sample);
      const y=change?(i-1)*100/3:i*25;
      img.style.objectPosition="50% "+y+"%";
    });
    draw();
  };
  el("cwPhotos").onclick=e=>{
    const target=e.target.closest("[data-person]");
    if(target){person.value=target.dataset.person;draw();}
  };
  el("cwFoot").hidden=lab.hidden=false;
})();
