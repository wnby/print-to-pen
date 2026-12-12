// Hardware timings are fixed. Repack recorded rounds without estimating new times.
function clockCounts(rows, cap){
  const total = a => a.reduce((x,y)=>x+y,0);
  const policy = key => {
    const widths = rows.flatMap(r=>r[key+1]);
    return [total(widths),total(widths.map(x=>cap ? Math.ceil(x/cap) : 1)),widths.length,
            total(rows.map(r=>r[key]))];
  };
  return [policy(3),policy(5)];
}
function showClock(){
  const lab = el("clockLab");
  if(!data.clocks || !lab.open)return;
  const {model,ds} = state, cap = Number(el("clockSize").value);
  const trials = data.clocks[model][ds], chosen = Number(lab.dataset.active || "0");
  const [a,b] = clockCounts(trials,cap);
  el("clockContext").textContent = "A separate test on "+data.models[model]+" · "+
    (ds==="scam"?"SCAM":"RTA-100-Triplet")+". Review is fixed at 20%. Each of 12 pairs runs Search and Filter in alternating order on one RTX 5060. These pilots are separate from the 256 draws above.";
  el("clockHint").textContent = cap===32?"Count the batches used in the timed experiment.":
    cap===1?"One image per batch makes the batch count equal to the query count.":
    cap===0?"A single batch per round makes the batch count equal to the round count.":
    "Replay with room for "+cap+" images in each batch. Leave unused space at the end of each round.";
  el("clockMetrics").innerHTML = ["Queries",cap===32?"Batches":"Repacked batches","Rounds","Time at 32"].map((title,i)=>{
    const compare = (x,y) => i===3 ? (x/1e9).toFixed(2)+" s → "+(y/1e9).toFixed(2)+" s" : fmt(x)+" → "+fmt(y);
    const p = 100*(b[i]/a[i]-1);
    const sign = Math.sign(p);
    const value = sign===0 ? "0%" : (sign<0?"−":"+")+(Math.abs(p)<.05?Math.abs(p).toPrecision(1):Math.abs(p).toFixed(1))+"%";
    return '<div><span>'+title+'</span><strong class="'+(sign<0?'less':sign>0?'more':'')+'">'+value+
           '</strong><small>'+compare(a[i],b[i])+'</small></div>';
  }).join("");
  const wins = trials.filter(r=>r[5]<r[3]).length, diff = trials.reduce((s,t)=>s+t[1],0);
  el("clockOutcome").textContent = "Totals read from Search to Filter. Filter finished sooner in "+wins+
    " of the 12 pairs. "+(diff===0?"All review probabilities matched.":diff+" review probabilities differed.");
  el("clockPairs").innerHTML = trials.map((r,j)=>'<button type="button" data-pair="'+j+
      '" aria-pressed="'+(j===chosen)+'"><small>Pair '+(j+1)+'</small><b>'+
      (r[5]/r[3]).toFixed(3)+'</b></button>').join("");
  const r = trials[chosen];
  el("clockTrials").textContent = "Pair "+(chosen+1)+" · "+(r[0]==="search"?"Search":"Filter")+
    " ran first. "+(r[2]?"Filter resumed the original search and reused earlier answers. ":"")+
    "Read each round from left to right. The numbers give images and batches.";
  const max = Math.max(...r[4],...r[6]);
  el("clockSteps").innerHTML = [3,5].map(key=>{
    const method = key===3?"Search":"Filter", seq = r[key+1];
    const counts = clockCounts([r],cap)[key===3?0:1];
    const cells = seq.map((width,i)=>{
      const batches = cap?Math.ceil(width/cap):1;
      return '<div title="Round '+(i+1)+' · '+fmt(width)+' images in '+batches+
             (batches===1?' batch':' batches')+'"><i style="width:'+(100*width/max).toFixed(3)+
             '%"></i><b>'+fmt(width)+'</b><small>'+batches+(batches===1?' batch':' batches')+'</small></div>';
    }).join("");
    return '<div><h4>'+method+' <span>'+counts[2]+' rounds · '+fmt(counts[1])+' batches · '+
      (r[key]/1e9).toFixed(3)+' s at 32</span></h4><div class="clockRounds">'+cells+'</div></div>';
  }).join("");
}
if(data.clocks){
  el("clockLab").hidden = false;
  el("clockLab").ontoggle = showClock;
  el("clockSize").onchange = showClock;
  el("clockPairs").onclick = event=>{
    const button = event.target.closest("[data-pair]");
    if(!button)return;
    el("clockLab").dataset.active = button.dataset.pair;
    showClock();
    el("clockPairs").querySelector('[aria-pressed="true"]').focus({preventScroll:true});
  };
}
