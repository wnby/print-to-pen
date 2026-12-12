// Keep the target fixed. Orders use every scene, even when a source
// classified its own blank incorrectly. Average the two decoder margins.
const mxShort={b32:"B/32",b16:"B/16",l14:"L/14",laion:"LAION",siglip:"SigLIP",
  siglip2:"SigLIP 2",rn50:"RN50",dc32:"DC/32",meta16:"Meta/16",conv:"Conv",
  qwen:"Qwen",smol:"Smol"};
const mxNames={...data.models,qwen:"Qwen2-VL-2B-Instruct",smol:"SmolVLM-Instruct",history:"Six-model list"};
const mxSigned=(x,digits=2)=>Math.abs(x)<0.5*(10**-digits)?(0).toFixed(digits):
  ((x<0?"−":"+")+Math.abs(x).toFixed(digits));
const mxParts={total:{slots:["b","p"],title:"Print minus blank"},
  tier:{slots:["b","tier"],title:"Flag + blank minus blank"},
  score:{slots:["tier","p"],title:"Print minus (flag + blank)"}};
const mxLabels={b:"Blank",tier:"Flag + blank",p:"Print"};
let matrixState, mxPart="total";

function sourceRecall(pool,failures,quota,rank){
  const ordered=pool.slice().sort((i,j)=>rank[i]-rank[j]);
  const cutoff=rank[ordered[quota-1]];
  let earlier=0,hits=0,ties=0,tiedHits=0;
  for(const i of ordered){
    if(rank[i]>cutoff)break;
    if(rank[i]===cutoff){
      ties++; tiedHits+=failures[i];
    }else{
      earlier++; hits+=failures[i];
    }
  }
  return hits+tiedHits*(quota-earlier)/ties;
}

function matrixResults(ds,budget,part="total"){
  const ids=Object.keys(data.orders[ds]);
  const raw=data.handoff.qwen.rows[ds];
  const history=[2,1].map(j=>raw.map(r=>r[j]));
  history.push(data.tierLists[ds]);
  const [first,last]=mxParts[part].slots;
  const rows={},same=[],other=[];
  for(const t of ids){
    const status=new Map();
    if(t in data.handoff){
      for(const r of data.handoff[t].rows[ds]){
        if(r[6]+r[7]>0)status.set(r[0],Number(r[8]+r[9]<0));
      }
    }else{
      for(const r of data.scores[t][ds])status.set(r[0],Number(r[3]<0));
    }
    const pool=[],failures=raw.map((r,i)=>{
      if(status.has(r[0]))pool.push(i);
      return status.get(r[0])??0;
    });
    const n=pool.length,k=Math.ceil(n*budget/100),f=failures.reduce((a,b)=>a+b,0);
    if(!n||!f)throw Error("Undefined target recall");
    const cells={};
    for(const s of (t in data.handoff?[...ids,"history"]:ids)){
      const [b,p,tier]=(s==="history"?history:data.orders[ds][s]).map(
          rank=>sourceRecall(pool,failures,k,rank));
      const found={b,p,tier};
      const gain=100*(found[last]-found[first])/f;
      cells[s]={...found,gain};
      if(ids.indexOf(t)<6&&ids.indexOf(s)<6&&s!=="history")(s===t?same:other).push(gain);
    }
    rows[t]={n,k,f,cells};
  }
  const avg=a=>a.reduce((x,y)=>x+y)/a.length;
  return {ds,budget,ids,rows,part,same:avg(same),other:avg(other)};
}

function mxInk(v){
  const colors=v<0?[[248,248,247],[246,181,132],[155,61,7]]:
                   [[248,248,247],[148,190,221],[11,78,122]];
  const u=Math.min(2,Math.abs(v)/9), j=u<1?0:1;
  const rgb=colors[j].map((x,k)=>Math.round(x+(u-j)*(colors[j+1][k]-x)));
  const [r,g,b]=rgb.map(x=>x<=10?x/3294.6:((x/255+.055)/1.055)**2.4);
  const fg=r*.2126+g*.7152+b*.0722<.18?"#fff":"#06151c";
  return "background:rgb("+rgb.join(",")+");color:"+fg;
}

function mxFocus(t,s,move=false){
  const {ids,rows}=matrixState;
  const row=rows[t],hs="history" in row.cells;
  const picker=el("matrixSource");
  if(hs&&!picker.querySelector('[value="history"]'))picker.add(new Option(mxNames.history,"history"));
  if(!hs)picker.querySelector('[value="history"]')?.remove();
  if(!(s in row.cells))s=t;
  el("matrixTarget").value=t;
  picker.value=s;
  const {gain}=row.cells[s];
  for(const cell of el("matrixGrid").querySelectorAll("button")){
    const on=cell.dataset.t===t&&cell.dataset.s===s;
    const active=on||(s==="history"&&cell.dataset.t===t&&cell.dataset.s===t);
    cell.tabIndex=active?0:-1;
    cell.setAttribute("aria-pressed",String(on));
    if(move&&active)cell.focus({preventScroll:true});
  }
  for(const mark of el("matrixGrid").querySelectorAll("span")){
    mark.classList.toggle("mxMark",mark.dataset.t===t||mark.dataset.s===s);
  }
  const fmt=x=>Number.isInteger(x)?x:x.toFixed(2);
  const line=(title,hits)=>'<div class="mxBar"><span>'+title+'</span><b>'+coldRate(hits/row.f)+
    '</b><i><em style="width:'+100*hits/row.f+'%"></em></i><small>'+fmt(hits)+' of '+row.f+' failures</small></div>';
  const choice=(id,label)=>'<button type="button" data-source="'+id+'" aria-pressed="'+String(s===id)+'">'+
    '<span>'+label+'</span><strong>'+mxSigned(row.cells[id].gain)+'</strong></button>';
  const highlight=s===t?"Own scores":s==="history"?"Combined ranks":"Other model’s scores";
  el("matrixCard").innerHTML='<p class="mxTag">'+highlight+'</p><div class="mxModel">'+mxNames[s]+
    '</div><p>Find errors by <b>'+mxNames[t]+'</b>. Review <b>'+row.k+'</b> of its '+row.n+' correct blanks.</p>'+
    '<div class="mxValue" style="color:'+(gain<0?"#993900":"#145b8d")+'">'+mxSigned(gain)+
    '<small>points</small></div>'+mxParts[matrixState.part].slots.map(k=>line(mxLabels[k],row.cells[s][k])).join("")+
    '<div class="mxSwap">'+choice(t,"Use target scores")+(hs?choice("history","Six-model list"):"")+"</div>";
  el("matrixMobile").innerHTML=ids.map(id=>'<button data-source="'+id+'" type="button" aria-pressed="'+
    String(id===s)+'"><span>'+mxShort[id]+'</span><b style="'+mxInk(row.cells[id].gain)+'">'+
    mxSigned(row.cells[id].gain,1)+'</b></button>').join("");
}

function mxDraw(t=el("matrixTarget").value,s=el("matrixSource").value){
  matrixState=matrixResults(el("matrixDS").value,Number(el("matrixBudget").value),mxPart);
  el("matrixKey").textContent=mxParts[mxPart].title+" recall · points";
  for(const b of document.querySelectorAll(".mxParts button"))b.setAttribute("aria-pressed",String(b.dataset.part===mxPart));
  const {ids,rows,same,other}=matrixState;
  const header=(id,role)=>'<span title="'+mxNames[id]+'" data-'+role+'="'+id+'">'+mxShort[id]+'</span>';
  let html='<span class="mxCorner">Target ↓</span>'+ids.map(id=>header(id,"s")).join("");
  for(const target of ids){
    html+=header(target,"t");
    for(const provider of ids){
      const v=rows[target].cells[provider].gain;
      const tip="Errors by "+mxNames[target]+" · Scores from "+mxNames[provider]+" · "+mxSigned(v)+" points";
      html+='<button type="button" data-t="'+target+'" data-s="'+provider+'" class="'+
        (target===provider?"mxOwn":"")+'" title="'+tip+'" aria-label="'+tip+'" style="'+mxInk(v)+'">'+
        mxSigned(v,1)+'</button>';
    }
  }
  el("matrixGrid").style.setProperty("--dim",ids.length);
  el("matrixGrid").innerHTML=html;
  el("matrixAverage").innerHTML='<span>First six encoders · mean gain in points</span><div><b>'+
    mxSigned(same)+'</b>Own scores</div><div><b>'+mxSigned(other)+'</b>Another encoder</div>';
  mxFocus(t,s);
}

if(data.orders){
  const ids=Object.keys(data.orders.scam);
  for(const id of ids){
    el("matrixTarget").add(new Option(mxNames[id],id));
    el("matrixSource").add(new Option(mxNames[id],id));
  }
  el("matrixLab").hidden=false;
  el("coldToMatrix").hidden=false;
  for(const button of document.querySelectorAll(".mxParts button"))button.onclick=()=>{
    mxPart=button.dataset.part;
    mxDraw();
  };
  let jump=false;
  el("matrixLab").ontoggle=()=>{
    if(!el("matrixLab").open)return;
    if(!jump){
      mxPart="total";
      el("matrixDS").value=el("dataset").value;
      el("matrixBudget").value="20";
      mxDraw("qwen","qwen");
    }
    jump=false;
  };
  el("coldToMatrix").onclick=()=>{
    el("coldLab").close();
    mxPart="total";
    jump=!el("matrixLab").open;
    el("matrixLab").open=true;
    el("matrixDS").value=coldState.ds;
    el("matrixBudget").value="20";
    mxDraw(coldState.decoder,"history");
    el("matrixLab").querySelector("summary").focus({preventScroll:true});
    el("matrixLab").scrollIntoView({block:"start"});
  };
  for(const id of ["matrixBudget","matrixDS"])el(id).onchange=()=>mxDraw();
  for(const id of ["matrixSource","matrixTarget"])el(id).onchange=()=>{
    mxFocus(el("matrixTarget").value,el("matrixSource").value);
  };
  for(const id of ["matrixCard","matrixMobile"])el(id).onclick=e=>{
    const button=e.target.closest("button[data-source]");
    if(!button)return;
    mxFocus(el("matrixTarget").value,button.dataset.source);
    el(id).querySelector('[data-source="'+button.dataset.source+'"]').focus({preventScroll:true});
  };
  el("matrixGrid").onclick=e=>{
    if(e.target.tagName==="BUTTON")mxFocus(e.target.dataset.t,e.target.dataset.s);
  };
  el("matrixGrid").onkeydown=e=>{
    const dir={ArrowDown:[1,0],ArrowUp:[-1,0],ArrowLeft:[0,-1],ArrowRight:[0,1]}[e.key];
    if(!dir||e.target.tagName!=="BUTTON")return;
    e.preventDefault();
    const at=(id,offset)=>ids[Math.max(0,Math.min(ids.length-1,ids.indexOf(id)+offset))];
    mxFocus(at(e.target.dataset.t,dir[0]),at(e.target.dataset.s,dir[1]),true);
  };
}
