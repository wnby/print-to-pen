// The common allowance in N.3. Start from the eligible pool alone.
// Rows are already in UID order. Stable sorting freezes preliminary ties.
const coverages = [0,40,60,80,100];
function allocateSpend(ds,model,price,coverage,details=false){
  const blank = data.scores[model][ds].slice().sort((a,b)=>a[1]-b[1]);
  const n = blank.length, k = Math.ceil(n/5), prints = Math.ceil(n*coverage/100);
  const extra = price==="limit" ? 0 : Math.floor((n-prints)/Number(price));
  const reviews = Math.min(n,k+extra);
  let hits = 0, failures = 0;
  const weights = details ? {} : undefined;
  const groups = [blank.slice(0,prints).sort((a,b)=>a[2]-b[2]),blank.slice(prints)];
  // Never compare scores from opposite sides of the print cutoff.
  for(const [side,rows] of groups.entries()){
    const offset = side===0 ? 0 : prints, key = side===0 ? 2 : 1;
    for(let i=0;i<rows.length;){
      let j=i+1;
      while(j<rows.length && rows[j][key]===rows[i][key])j++;
      const w=Math.max(0,Math.min(1,(reviews-offset-i)/(j-i)));
      for(let a=i;a<j;a++){
        if(details)weights[rows[a][0]]=[Number(side===0),w];
        if(rows[a][3]<0){failures++;hits+=w;}
      }
      i=j;
    }
  }
  return {n,k,prints,reviews,hits,failures,recall:hits/failures,weights};
}
function spendPlan(ds,which,price){
  const models = which==="mean" ? primary : [which];
  return coverages.map(c=>{
    const rows=models.map(m=>allocateSpend(ds,m,price,c)), mean={};
    for(const key of ["n","k","prints","reviews","hits","failures","recall"])
      mean[key]=rows.reduce((z,r)=>z+r[key],0)/rows.length;
    return {coverage:c,...mean};
  });
}
(() => {
  const lab=el("spendLab"), model=el("billModel"), rate=el("billRate");
  for(const id of primary)model.add(new Option(data.models[id],id));
  const pp=x=>Math.abs(x)<.00005 ? "0.00" : (x>0?"+":"−")+(100*Math.abs(x)).toFixed(2);
  const pct=x=>(x*100).toFixed(2)+"%";
  function paint(){
    if(!lab.open)return;
    const price=rate.value, pooled=model.value==="mean";
    const money=price!=="limit";
    const number=x=>x.toLocaleString("en-US",{minimumFractionDigits:pooled?1:0,maximumFractionDigits:pooled?1:2});
    for(const [ds,name,key] of [["scam","SCAM","billScam"],["rta","RTA-100-Triplet","billRta"]]){
      const plans=spendPlan(ds,model.value,price), v=plans[0];
      const cost=v.n+v.k*Number(price);
      const hi=Math.max(...plans.map(r=>r.recall));
      const delta=plans[1].recall-v.recall;
      const base=money?number(cost)+" units":number(v.k)+" reviews";
      el(key).innerHTML='<div class="billTitle"><h3>'+name+'</h3><span>'+base+(pooled?" on average":"")+'</span></div>'+
        '<div class="billContext">'+number(v.n)+' eligible · '+number(v.failures)+' failures'+(pooled?' per model on average':'')+'</div>'+
        '<table aria-label="'+name+' printed queries and reviews"><thead><tr>'+
        '<th>Share<br>printed</th><th>Prints</th><th>Reviews</th><th>Found</th><th>Recall</th>'+
        '</tr></thead><tbody>'+plans.map(r=>{
          const best=Math.abs(r.recall-hi)<1e-10;
          return '<tr'+(best?' class="billBest"':'')+'><th scope="row">'+r.coverage+'%</th><td>'+number(r.prints)+
            '</td><td>'+number(r.reviews)+'</td><td>'+number(r.hits)+'</td><td><b>'+pct(r.recall)+'</b>'+
            '<div class="billTrack"><i style="width:'+pct(r.recall)+'"></i></div></td></tr>';
        }).join("")+'</tbody></table>'+
        '<div class="billChange"><span>40% vs. no print</span><strong class="'+
        (delta<-.00005?"debit":delta>.00005?"credit":"")+'">'+pp(delta)+' pts</strong></div>';
    }
    el("billExplain").textContent=(pooled?
      "Each entry averages the six model results. Recall is averaged separately, so dividing counts may give a different value. ":
      "Each unit buys one printed score. Review counts include any extra cases the savings cover. ")+
      "Print the cases with the smallest blank margins. Review them by print margin first, then take any extra cases in blank order. Ties share the last slots. Shading marks the highest recall among these five plans.";
  }
  lab.ontoggle=paint;
  model.onchange=rate.onchange=paint;
})();
