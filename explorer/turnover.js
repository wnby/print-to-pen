// Hindsight accounting is separate from either ranking function.
const swapNames=["Flag + blank only", "Both rules", "Print margin only"];
function turnover(st){
  if(st.changes)return st.changes;
  const {stats,k,n,f}=st;
  const groups=swapNames.map(name=>({name,ids:new Set(),count:0,hits:0}));
  const assigned=new Map();
  for (const [method,bit] of [["tier",1],["print",2]]){
    for(const row of stats[method].rows){
      if(row.weight!==0 && row.weight!==1)throw Error("Set comparison requires an untied cutoff");
      if(row.weight)assigned.set(row.r.uid,(assigned.get(row.r.uid)||0)+bit);
    }
  }
  let m=0,j=0;
  for(const {r} of stats.print.rows){
    if(r.p<0){m++;if(r.hand<0)j++}
    const mask=assigned.get(r.uid);
    if(mask){
      const g=groups[mask===3?1:mask===1?0:2];
      g.ids.add(r.uid);g.count++;if(r.hand<0)g.hits++;
    }
  }
  if(groups[1].hits+groups[0].hits!==stats.tier.hits||
     groups[1].hits+groups[2].hits!==stats.print.hits||
     groups[0].count!==groups[2].count)throw Error("Inconsistent review sets");
  const first=Math.min(m,k);
  const low=Math.max(0,first-(m-j))+Math.max(0,k-first-((n-m)-(f-j)));
  const high=Math.min(first,j)+Math.min(k-first,f-j);
  return st.changes={groups,m,j,low,high,cap:Math.min(k,f)};
}
function showTurnover(){
  if(!el("changes").open)return;
  const {groups,m,j,low,high,cap}=turnover(state);
  const {k,n,f,stats}=state;
  el("poolSwap").textContent=data.models[state.model]+" on "+(state.ds==="scam"?"SCAM":"RTA-100-Triplet")+
    " · "+fmt(k)+" slots per rule";
  const scale=Math.max(...groups.map(g=>g.count));
  el("matchSets").innerHTML=groups.map((g,i)=>
    '<button type="button" data-group="'+i+'" '+(g.hits===0?'disabled':'')+'>'+
    '<b>'+g.name+'</b><span class="subs">'+fmt(g.count)+' cases</span>'+
    '<span class="slots"><span style="width:'+100*g.count/scale+'%"><i style="width:'+
    (g.count?100*g.hits/g.count:0)+'%"></i></span></span>'+
    '<span class="num">'+fmt(g.hits)+' <span>'+(g.hits===1?'failure':'failures')+(g.hits?' ↘':'')+'</span></span></button>').join("");
  el("matchSets").querySelectorAll("button").forEach((b,i)=>b.onclick=()=>{
    el("subset").value="swap"+i;el("query").value="";
    active=i===0?"tier":"print";page=0;showRule();
    el("inspect").focus({preventScroll:true});
    el("inspect").scrollIntoView({block:"start"});
  });
  const gain=groups[2].hits-groups[0].hits;
  const replaced=groups[0].count;
  el("swapNote").textContent=replaced===0?
    "The review sets match. Both rankings find "+fmt(stats.tier.hits)+" failures.":
    "Switching to the print margin replaces "+fmt(replaced)+(replaced===1?" case. ":" cases. ")+
    (gain===0?"Each ranking finds "+fmt(stats.tier.hits)+" failures. They share "+fmt(groups[1].hits)+".":
    "Failures found go from "+fmt(stats.tier.hits)+" to "+fmt(stats.print.hits)+
    ", a net change of "+(gain>0?"+":"−")+fmt(Math.abs(gain))+".");
  el("loHi").textContent=low===high?fmt(low):fmt(low)+" to "+fmt(high);
  el("diffcap").textContent="Unrestricted maximum "+fmt(cap);
  el("hindsight").textContent="Of "+fmt(n)+" eligible cases, "+fmt(m)+" trigger the flag. They contain "+
    fmt(j)+" of "+fmt(f)+" handwritten failures. The range puts failures last or first inside each group in hindsight. "+
    "Blue counts failures. Both ranking rules use only blank and printed views.";
}
el("changes").ontoggle=showTurnover;
el("swapReset").onclick=()=>{
  el("model").value="b16";el("dataset").value="scam";el("budget").value="20";
  active="print";el("subset").value="any";el("query").value="";
  update();
};
showTurnover();
