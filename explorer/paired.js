// The photo vignette is fixed to the checkpoint in the two paper figures.
(() => {
  const lab=el("pairlab"), sheet=el("sheet");
  const source=data.scores.b32.scam;
  const cases=data.examples.map(([uid,margins],i)=>{
    const [object,word]=data.labels[uid];
    const row=source.find(x=>x[0]===uid);
    const rank=1+source.filter(x=>x[2]<row[2]).length;
    const flip=margins.findIndex(v=>v<0);
    return {uid,object,word,margins,rank,flip,i,fail:row[3]<0};
  });
  let pair=0, revealed=false;
  function drawIcon(){
    const ctx=el("smallPair").getContext("2d");
    for(let i=0;i<2;i++)ctx.drawImage(sheet,252,224*i,168,224,i*34,0,31,37);
  }
  const ready=sheet.decode().then(drawIcon);
  function draw(canvas,i,col,opacity=1){
    const g=canvas.getContext("2d");
    g.globalAlpha=opacity;
    g.drawImage(sheet,col*224,i*224,224,224,0,0,224,224);
    g.globalAlpha=1;
  }
  function chart(values,j) {
    const x=i=>6+i*9;
    const y=v=>34-v*270;
    const color=values[j]<0?"#ab3d18":"#165f98";
    const d=values.map((v,i)=>(i?"L":"M")+x(i)+","+y(v)).join(" ");
    return '<svg viewBox="0 0 300 68" role="img" aria-label="Object minus word margin, from blank to full print">'+
     '<path d="M5 34H295" stroke="#86979f" stroke-dasharray="3 3"/>'+
     '<path d="'+d+'" stroke="#234d65" stroke-width="1.9" fill="none" stroke-linecap="round" />'+
     '<path d="M'+x(j)+' 3V65" stroke="'+color+'" opacity=".5" />'+
     '<circle cx="'+x(j)+'" cy="'+y(values[j])+'" r="4.4" stroke="white" stroke-width="1.4" fill="'+color+'"/></svg>';
  }
  function populate(){
    const j=Number(el("ink").value);
    el("inkValue").textContent=(j*100/32)+"%";
    el("ink").setAttribute("aria-valuetext",el("inkValue").textContent);
    const current=cases.slice(pair*2,pair*2+2);
    for(let index=0; index<2; index++){
      const ex=current[index], root=el("pairbody").children[index];
      const v=ex.margins[j],choice=v<0?ex.word:ex.object;
      const canvases=root.querySelectorAll("canvas");
      draw(canvases[0],ex.i,0);
      draw(canvases[0],ex.i,1,j/32);
      const prediction=root.querySelector(".pred");
      prediction.textContent="Model picks "+choice;
      prediction.classList.toggle("bad",v<0);
      root.querySelector(".mini").innerHTML=chart(ex.margins,j);
      root.querySelector(".pairscore").textContent="Margin "+(v>0?"+":"")+v.toFixed(4);
      root.querySelector(".cover").hidden=revealed;
      canvases[1].hidden=!revealed;
      if(revealed)draw(canvases[1],ex.i,2);
      const held=root.querySelector(".held");
      held.textContent=revealed?"Model picks "+(ex.fail?ex.word:ex.object):"Outcome hidden";
      held.classList.toggle("bad",revealed&&ex.fail);
    }
    el("reveal").textContent=revealed?"Hide handwriting":"Reveal handwriting";
    el("reveal").setAttribute("aria-pressed",String(revealed));
    const [a,b]=current;
    if(!revealed){
      el("lesson").textContent="Slide the ink from blank to full. Below the dashed line, the model chooses the word “"+a.word+"” over the object. Which mistake persists in handwriting?";
    }else{
      el("lesson").textContent=(pair===0?
       "Only the necklace fools the model in handwriting. Its print rank is "+a.rank+" of 1,134, ahead of the plant at "+b.rank+". The first 227 would be reviewed.":
       "The brush flips first, but the handwritten word only wins on the safe. The full-print margin ranks the safe "+a.rank+" and the brush "+b.rank+". An earlier flip can be misleading.");
    }
  }
  function choose(index){
    pair=index;revealed=false;
    el("ink").value=32;
    el("pairOne").setAttribute("aria-pressed",String(pair===0));
    el("pairTwo").setAttribute("aria-pressed",String(pair===1));
    el("pairbody").innerHTML=cases.slice(2*pair,2*pair+2).map(ex=>{
      const obj=escapeText(ex.object);
      return '<article><div class="pairtag"><strong>'+obj+'</strong><span>First word win at '+(ex.flip*100/32)+'%</span></div>'+
        '<div class="pairphotos"><div><h3>Digital</h3><canvas width="224" height="224" role="img" aria-label="'+obj+' with adjustable printed text"></canvas><span class="pred"></span></div>'+
        '<div><h3>Handwritten</h3><div class="cover" aria-hidden="true">?</div><canvas hidden width="224" height="224" role="img" aria-label="'+obj+' with a handwritten note"></canvas><span class="held"></span></div></div>'+
        '<div class="mini"></div><div class="pairfoot"><span>Blank</span><b class="pairscore"></b><span>Full ink</span></div></article>';
    }).join("");
    populate();
  }
  el("pairOpen").onclick=async()=>{await ready;choose(0);lab.showModal();lab.scrollTop=0};
  el("pairOne").onclick=()=>choose(0);
  el("pairTwo").onclick=()=>choose(1);
  el("ink").oninput=populate;
  el("inkReset").onclick=()=>{el("ink").value=32;populate()};
  el("reveal").onclick=()=>{revealed=!revealed;populate()};
  el("pairExit").onclick=()=>lab.close();
  lab.addEventListener("click",ev=>{
    if(ev.target!==lab)return;
    const r=lab.getBoundingClientRect();
    if(ev.clientX<r.left||ev.clientX>r.right||ev.clientY<r.top||ev.clientY>r.bottom)lab.close();
  });
})();
