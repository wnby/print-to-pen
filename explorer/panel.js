// Recompute the six-checkpoint curves from the exported margins. The only
// precomputed values in this view are the 4,000-resample interval endpoints.
const primary = ["b32","b16","l14","laion","siglip","siglip2"];
const panelMethods = ["print","tier","blank","flag"];
const dash = {print:"",tier:"7 3",blank:"3 2",flag:"9 3 2 3"};
const allPools = {};
function panelCurves(ds){
  if(allPools[ds])return allPools[ds];
  const points=Array.from({length:101},()=>({cap:0,print:0,tier:0,blank:0,flag:0}));
  const results={};
  for(const model of primary){
    const {stats,n,f}=compute(ds,model,20,5);
    const recalls=results[model]={};
    for(let pct=1;pct<=100;pct++){
      points[pct].cap+=Math.min(f,Math.ceil(n*pct/100))/f/primary.length;
    }
    for(const m of panelMethods){
      const rows=stats[m].rows;
      // Each member of a tied block contributes the block's mean failure rate.
      let start=0;
      const cum=[0];
      while(start<n){
        let stop=start+1;
        while(stop<n&&rows[start].rank===rows[stop].rank)stop++;
        let hits=0;
        for(let t=start;t<stop;t++)hits+=Number(rows[t].r.hand<0);
        for(let t=start;t<stop;t++)cum.push(cum[t]+hits/(stop-start));
        start=stop;
      }
      recalls[m]=[0];
      for(let pct=1;pct<=100;pct++){
        const recall=cum[Math.ceil(n*pct/100)]/f;
        recalls[m].push(recall);
        points[pct][m]+=recall/primary.length;
      }
    }
  }
  for(const [key,m] of [["print-blank","blank"],["print-flag_blank","tier"]]){
    if(Math.abs(points[20].print-points[20][m]-data.intervals[ds][key][0])>1e-9)
      throw Error("Inconsistent paper contrast "+ds+" "+m);
  }
  return allPools[ds]={points,results};
}
(() => {
  const dialog=el("panelLab");
  const out=v=>(100*v).toFixed(2)+"%";
  const pp=v=>Math.abs(v*100)<.005?"0.00":(v>0?"+":"−")+Math.abs(v*100).toFixed(2);
  const x=p=>35+p*3.17,y=r=>182-r*166;
  function draw(ds,name,target,p){
    const {points}=panelCurves(ds),r=points[p];
    const path=m=>points.map((v,i)=>(i?"L":"M")+x(i).toFixed(2)+" "+y(v[m]).toFixed(2)).join(" ");
    const s=['<svg viewBox="0 0 372 216" role="img" aria-label="'+name+
       ' mean recall by percentage reviewed. The table gives values for the selected budget.">',
       '<path d="'+path("cap")+'V16H35Z" fill="#e8edef"/>'];
    for(const t of [0,25,50,75,100]){
      const yp=y(t/100);
      s.push('<path d="M35 '+yp+'H352" stroke="#d6dfe4"/>',
             '<text x="29" y="'+(yp+4)+'" text-anchor="end">'+t+'%</text>',
             '<text x="'+x(t)+'" y="199" text-anchor="middle">'+t+'%</text>');
    }
    s.push('<path d="'+path("cap")+'" fill="none" stroke="#b6c0c7"/>',
          '<path d="M'+x(p)+' 15V182" stroke="#163f58" stroke-dasharray="3 3"/>');
    for(const m of panelMethods.slice().reverse()){
      s.push('<path d="'+path(m)+'" fill="none" stroke="'+colors[m]+'" stroke-width="'+
        (m==="print"?2.2:1.7)+'" stroke-dasharray="'+(dash[m]||"none")+'"/>',
        '<circle cx="'+x(p)+'" cy="'+y(r[m])+'" r="3.9" fill="'+colors[m]+'" stroke="white" stroke-width="1.1"/>');
    }
    s.push('<text x="193" y="215" text-anchor="middle">Share reviewed</text></svg>');
    target.innerHTML='<h3>'+name+'</h3>'+s.join("")+
      '<table aria-label="'+name+' recall at '+p+' percent review"><tbody>'+panelMethods.map(m=>
        '<tr><th scope="row"><svg viewBox="0 0 30 8" width="30" height="8" aria-hidden="true">'+
        '<path d="M0 4H30" stroke-width="2" stroke-dasharray="'+(dash[m]||"none")+'" stroke="'+colors[m]+
        '"/></svg>'+names[m]+'</th><td>'+out(r[m])+'</td></tr>').join("")+
       '<tr><th scope="row">Mean ceiling</th><td>'+out(r.cap)+'</td></tr></tbody></table>';
  }
  function paint(){
    if(el("letterStudy").open)paintLetters();
    const p=Number(el("panelBudget").value);
    el("panelPercent").textContent=p+"%";
    el("panelBudget").setAttribute("aria-valuetext",p+" percent");
    draw("scam","SCAM",el("cScam"),p);
    draw("rta","RTA-100-Triplet",el("cRta"),p);
    function contrast(ds,field,baseline){
      const a=panelCurves(ds).points[p];
      let str=pp(a.print-a[baseline]);
      if(p===20){
        const [,l,h]=data.intervals[ds][field];
        str+=" ["+(100*l).toFixed(2)+", "+(100*h).toFixed(2)+"]";
      }
      return str;
    }
    const both=(key,b)=>["scam","rta"].map(ds=>contrast(ds,key,b)).join(" and ");
    el("interpret").innerHTML="<b>Print minus blank</b> &nbsp;"+both("print-blank","blank")+
      "<br><b>Print minus (flag + blank)</b> &nbsp;"+both("print-flag_blank","tier")+
      '<span>Differences are in percentage points, SCAM first.'+(p===20?
        " Brackets give 95% intervals over 4,000 paired word resamples.":
        " Return to 20% to see the paired intervals.")+"</span>";
  }
  el("panelOpen").onclick=()=>{el("panelBudget").value=20;paint();dialog.showModal();dialog.scrollTop=0};
  el("panelExit").onclick=()=>dialog.close();
  el("panelReset").onclick=()=>{el("panelBudget").value=20;paint()};
  el("panelBudget").oninput=paint;
  dialog.addEventListener("click",ev=>{
    if(ev.target!==dialog)return;
    const b=dialog.getBoundingClientRect();
    if(ev.clientX<b.left||ev.clientX>b.right||ev.clientY<b.top||ev.clientY>b.bottom)dialog.close();
  });
})();
