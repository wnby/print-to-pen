// The left panel rearranges an actual RGB strip in the browser. Its model
// responses were measured on the full images and stored at inference time.
const tileRoles=["Upright","Reverse order","Flip each tile","Both edits"];
const tileInput={};
const tileCache=new Map();
function tileBytes(s){
  return Uint8Array.from(atob(s),c=>c.charCodeAt(0));
}
function tileRows(ds,m){
  const group=ds+m;
  if(!tileInput[group]){
    const buf=new DataView(tileBytes(data.letters.scores[m][ds]).buffer);
    tileInput[group]=data.scores[m][ds].map(([uid,b,p,hand],i)=>({
      uid,hand,s:[0,1,2,3].map(j=>buf.getFloat64(8*(i*4+j),true))
    }));
    if(buf.byteLength!==32*tileInput[group].length)throw Error("Incomplete tile scores");
  }
  return tileInput[group];
}
function tileStats(ds,pct){
  const key=ds+pct;
  if(tileCache.has(key))return tileCache.get(key);
  const result={mean:[0,0,0,0],per:{}};
  primary.forEach(m=>{
    const pool=tileRows(ds,m);
    const f=pool.filter(r=>r.hand<0).length;
    const k=Math.ceil(pool.length*pct/100);
    result.per[m]=tileRoles.map((_,j)=>{
      const recall=order(pool,j,k).hits/f;
      result.mean[j]+=recall/primary.length;
      return recall;
    });
  });
  tileCache.set(key,result);
  return result;
}
function tileDraw(uid,index){
  const sample=data.letters.examples[uid];
  const [object,word]=data.labels[uid];
  const {cell,height}=sample;
  const bytes=tileBytes(sample.rgb);
  const c=el("stripRGB"), width=word.length*cell;
  c.width=width;c.height=height;
  c.style.aspectRatio=String(width/height);
  c.setAttribute("aria-label",word+" · "+tileRoles[index]);
  const ctx=c.getContext("2d");
  const px=ctx.createImageData(width,height);
  for(let y=0;y<height;y++)for(let x=0;x<width;x++){
    const tile=Math.floor(x/cell), pos=x%cell;
    const sourceCell=index&1?word.length-1-tile:tile;
    const sourceX=sourceCell*cell+(index&2?cell-1-pos:pos);
    const j=(y*width+sourceX)*3, i=(y*width+x)*4;
    px.data[i]=bytes[j];px.data[i+1]=bytes[j+1];
    px.data[i+2]=bytes[j+2];px.data[i+3]=255;
  }
  ctx.putImageData(px,0,0);
  const item=tileRows(uid.split("_")[0],"b32").find(r=>r.uid===uid);
  const label=v=>v===0?"a tie":escapeText(v>0?object:word);
  const margin=item.s[index];
  const signed=v=>(v>0?"+":v<0?"−":"")+Math.abs(v).toFixed(4);
  el("tileMargin").innerHTML=`Object minus word <b>`+signed(margin)+
    `</b> · B/32 picks <b>`+label(margin)+`</b>. With handwriting it picks <b>`+
    label(item.hand)+`</b>.`;
}
function paintLetters(){
  const uid=el("letterCase").value;
  const mode=Number(el("tileOrder").getAttribute("aria-pressed")==="true")+
    2*Number(el("tileGlyphs").getAttribute("aria-pressed")==="true");
  const pct=Number(el("panelBudget").value);
  el("letterBudget").value=pct;
  el("letterPct").textContent=pct+"%";
  tileDraw(uid,mode);
  const series=["scam","rta"].map(ds=>tileStats(ds,pct).mean);
  const diff=series.map(a=>(a[mode]-a[0])*100);
  const sign=x=>(Math.abs(x)<.005?"0.00":(x>0?"+":"−")+Math.abs(x).toFixed(2));
  const fixed=x=>(x*100).toFixed(2)+"%";
  const rows=tileRoles.map((name,j)=>
    `<tr class="${mode===j?'tileCurrent':''}"><th scope="row">${name}</th>`+
    series.map(a=>`<td>${fixed(a[j])}</td>`).join("")+"</tr>").join("");
  el("tileTable").innerHTML=`<table aria-label="Failure recall by arrangement"><thead><tr><th>Arrangement</th><th>SCAM</th><th>RTA</th></tr></thead><tbody>${rows}</tbody></table>`;
  const control=uid==="rta_0103"?" Reversing DVD keeps its pixels unchanged.":"";
  el("tileNote").textContent=(mode===0?
    "This row is the reference. Turn on one or both edits to measure the difference.":
    "Change from upright lettering in percentage points · SCAM "+sign(diff[0])+
      " · RTA "+sign(diff[1])+".")+control;
}
for(const id of ["tileOrder","tileGlyphs"]){
  el(id).onclick=()=>{
    el(id).setAttribute("aria-pressed",String(el(id).getAttribute("aria-pressed")!=="true"));
    paintLetters();
  };
}
el("letterCase").onchange=paintLetters;
el("letterBudget").oninput=()=>{
  el("panelBudget").value=el("letterBudget").value;
  el("panelBudget").dispatchEvent(new Event("input",{bubbles:true}));
};
el("letterStudy").ontoggle=()=>{
  if(el("letterStudy").open){
    paintLetters();
    el("letterStudy").scrollIntoView({block:"nearest"});
  }
};
