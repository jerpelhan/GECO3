'use strict';
const q = (selector, root=document) => root.querySelector(selector);
const qa = (selector, root=document) => Array.from(root.querySelectorAll(selector));
const number = n => n.toLocaleString('en-US');
const labels = {geco:'GeCo3',ca:'Count Anything',sam:'SAM 3',input:'Input',ref:'Reference'};
const comparisons=new Map();
const expandIcon = '<span class="expand"><svg aria-hidden="true" viewBox="0 0 24 24" class="icon"><path d="M9 3H3v6M15 3h6v6M3 15v6h6m6 0h6v-6"/></svg></span>';
const original = key => 'images/'+data.scenes[key].src+'.webp';
const exThumb = key => '<img class="sample" src="images/'+key+'-sample.png" alt="Selected patch">';
const promptLabel = key => data.scenes[key].prompt ? '“'+data.scenes[key].prompt+'”' : exThumb(key)+' Exemplar';
function create(name, cls, html=''){
  const el=document.createElement(name);
  el.className=cls;
  el.innerHTML=html;
  return el;
}
function overlay(key,model) {
  const s=data.scenes[key], r=s.results[model], min=Math.min(s.w,s.h);
  if(model==='input' && !s.ex.length) return '';
  const ns='http://www.w3.org/2000/svg';
  function rect(b){return 'M'+b[0]+','+b[1]+'H'+b[2]+'V'+b[3]+'H'+b[0]+'Z'}
  let mask='', marks='';
  if (r?.mask) mask='<img class="masks" draggable="false" alt="" src="images/'+key+'-'+model+'.png">';
  if (r && r.n>0){
    if(model==='ca'||model==='ref'){
      const rad=min*(r.n>700 ? .0044 : r.n>180 ? .0068 : r.n>60 ? .009 : .0125);
      const points=r.xy.map(([x,y])=>'<circle cx="'+x+'" cy="'+y+'" r="'+rad+'"/>').join('');
      marks='<g class="pointmarks" fill="'+(model==='ca'?'#7725df':'#14375d')+'" stroke="#fff" stroke-width="'+rad*.34+'">'+points+'</g>';
    } else {
      const lw=min*(r.n>750 ? .0022 : r.n>200 ? .0049 : r.n>70 ? .0054 : .0065);
      marks='<path class="bounds" d="'+r.xy.map(rect).join('')+'" stroke="#ff901e" stroke-width="'+lw+'" stroke-linejoin="round" fill="none"/>';
    }
  }
  if(s.ex.length && model==='input'){
    const path=rect(s.ex[0]);
    marks+='<g class="exmark" fill="none" stroke="#101c29"><path d="'+path+'" stroke-width="'+min*.014+'"/><path d="'+path+'" stroke="#5ae7ff" stroke-width="'+min*.008+'"/></g>';
  }
  return '<span class="marks">'+mask+'<svg xmlns="'+ns+'" viewBox="0 0 '+s.w+' '+s.h+'" preserveAspectRatio="none" aria-hidden="true">'+marks+'</svg></span>';
}
function imagePanel(key,model,large=false) {
  const s=data.scenes[key], r=s.results[model];
  const photo=create(large?'div':'button','photo'+(r?.mask?'':' noMasks'));
  photo.style.setProperty('--ar',s.w/s.h);
  const title=labels[model]+', '+(s.prompt||'visual exemplar')+(r?', '+number(r.n)+' predictions':'');
  if(!large) {
    photo.setAttribute('aria-label','Inspect '+title);
    photo.addEventListener('click',()=>{
      const layer=photo.closest('.results')?.dataset.layer;
      showViewer(key,layer==='input'?'input':model,layer!=='boxes');
    });
  }
  photo.innerHTML='<span class="stack"><img class="base" draggable="false" alt="'+title+'" src="'+original(key)+'">'+overlay(key,model)+'</span>'+(large?'':expandIcon);
  return photo;
}
function startHero(){
  for(const [i,key] of data.hero.entries()){
    const s=data.scenes[key];
    const fig=create('figure','');
    fig.style.setProperty('--ar',s.w/s.h);
    fig.append(imagePanel(key,'geco'),create('figcaption','caption','<span class="prompt">'+promptLabel(key)+'</span><strong>'+number(s.results.geco.n)+'</strong>'));
    q('#hero').append(fig);
    if(i)q('#hero').style.setProperty(i===1?'--second':'--third',(s.w/s.h)+'fr');
  }
  const hero=q('#hero');
  Promise.allSettled(qa('img',hero).map(img=>img.decode())).then(()=>hero.classList.add('ready'));
}
function controls(items,active,cb,label){
  const el=create('div','switch');
  el.setAttribute('role','group');el.setAttribute('aria-label',label);
  for(const [id,title] of items){
    const button=create('button','',title);
    button.setAttribute('aria-pressed',String(id===active));
    button.onclick=()=>{
      for(const b of el.children)b.setAttribute('aria-pressed',String(b===button));
      cb(id);
    };
    el.append(button);
  }
  return el;
}
function explorer(id){
  const host=q('#'+id+' .explorer'),keys=data.sections[id],isEx=id==='examples';
  const reel=create('div','reel'),line=create('div','controls'),row=create('div','results'),note=create('p','note');
  const chooser=create('div','modelpicker');
  const models=isEx?['input','geco','sam']:['geco','ca','sam'];
  chooser.setAttribute('role','group');chooser.setAttribute('aria-label','Compare models');
  reel.setAttribute('role','group');reel.setAttribute('aria-label','Scenes');
  row.setAttribute('aria-live','polite');
  host.append(reel,line,chooser,row,note);
  let active=isEx?1:0;
  function focusModel(index){
    active=index;
    Array.from(chooser.children).forEach((b,i)=>b.setAttribute('aria-pressed',String(i===index)));
    Array.from(row.children).forEach((f,i)=>f.classList.toggle('selected',i===index));
  }
  let touchStart;
  row.addEventListener('touchstart',event=>{
    touchStart=event.touches.length===1?event.touches[0]:null;
  },{passive:true});
  row.addEventListener('touchend',event=>{
    if(!touchStart||!chooser.offsetWidth)return;
    const dx=event.changedTouches[0].clientX-touchStart.clientX;
    const dy=event.changedTouches[0].clientY-touchStart.clientY;
    if(Math.abs(dx)>40&&Math.abs(dx)>Math.abs(dy)*1.3)focusModel(Math.min(2,Math.max(0,active-Math.sign(dx))));
    touchStart=null;
  },{passive:true});
  let layer='all';
  function select(key){
    const s=data.scenes[key];
    const hasMask=s.results.geco.mask||s.results.sam.mask;
    for(const b of reel.children) b.setAttribute('aria-pressed',String(b.dataset.key===key));
    const slug=q('[data-key="'+key+'"]',reel).dataset.slug;
    const link='<a class="permalink" href="#'+slug+'" title="Link to this comparison" aria-label="Link to this comparison"><svg class="icon" aria-hidden="true" viewBox="0 0 24 24"><path d="M10 13.8a5 5 0 0 0 7.3.2l3-3a5 5 0 0 0-7.1-7.1l-1.6 1.6M14 10.2a5 5 0 0 0-7.3-.2l-3 3a5 5 0 1 0 7.1 7.1l1.6-1.6"/></svg></a>';
    const meta=create('div','metadata','<span class="prompt">'+promptLabel(key)+link+'</span>'+(s.ref!==null?'<span class="context">Reference <b>'+number(s.ref)+'</b></span>':''));
    let opts=[['input','Original'],['boxes','Boxes']];
    if(hasMask)opts.push(['all','Boxes + masks']);
    const current=layer==='all'&&!hasMask?'boxes':layer;
    if(!isEx)opts[1][1]='Detections';
    if(!isEx && hasMask)opts[2][1]='With masks';
    const tools=controls(opts,current,choice=>{layer=choice;row.dataset.layer=choice},'Visible predictions');
    line.replaceChildren(meta,tools);
    row.dataset.layer=current;
    row.replaceChildren();chooser.replaceChildren();
    for(const [i,model] of models.entries()){
      const r=s.results[model], fig=create('figure','');
      const name=model==='input'?'Input':labels[model];
      const count=r?'<strong><span class="countname">Count</span>'+number(r.n)+'</strong>':'<span class="inputlabel">1 box</span>';
      const cap=create('figcaption','caption','<span>'+name+'</span>'+count);
      fig.classList.toggle('ours',model==='geco');
      fig.append(cap,imagePanel(key,model));
      row.append(fig);
      const tab=create('button','','<span>'+name+'</span><strong>'+(r?number(r.n):'1 box')+'</strong>');
      tab.onclick=()=>focusModel(i);
      chooser.append(tab);
    }
    focusModel(active);
    const explanation=s.note||'';
    note.innerHTML=explanation+(explanation?' ':'')+'<span class="desktop-hint">Click to enlarge.</span><span class="mobile-hint">Swipe to compare. Tap to enlarge.</span>';
    row.scrollLeft=0;
  }
  keys.forEach((key,i)=>{
    const scene=data.scenes[key];
    const button=create('button','','<img src="images/'+scene.src+'-thumb.webp" alt="">');
    button.title=scene.name||'Exemplar '+(i+1);
    button.setAttribute('aria-label',button.title);
    button.dataset.key=key;
    const slug=button.title.toLowerCase().replace(/ /g,'-');
    button.dataset.slug=slug;
    function activate(){
      select(key);
      const l=button.offsetLeft-reel.offsetLeft;
      if(l<reel.scrollLeft||l+button.offsetWidth>reel.scrollLeft+reel.clientWidth)reel.scrollTo({left:l-(reel.clientWidth-button.offsetWidth)/2,behavior:'instant'});
    }
    comparisons.set(slug,()=>{activate();host.closest('section').scrollIntoView({behavior:'instant'})});
    button.onclick=()=>{
      activate();
      history.replaceState(null,'','#'+slug);
    };
    reel.append(button);
  });
  select(keys[0]);
}

const viewer=q('#viewer'),big=q('.large');
let scale=1,tx=0,ty=0;
function transform(){
  const target=q('.stack',big);
  if(!target)return;
  tx=Math.max(1-scale,Math.min(0,tx));ty=Math.max(1-scale,Math.min(0,ty));
  target.style.transform='translate('+100*tx+'%,'+100*ty+'%) scale('+scale+')';
  q('#reset').textContent=Math.round(100*scale)+'%';
  q('#less').disabled=scale<=1;q('#more').disabled=scale>=8;
}
function magnify(factor,x=.5,y=.5){
  const next=Math.max(1,Math.min(8,scale*factor));
  tx=x-(x-tx)*next/scale;ty=y-(y-ty)*next/scale;
  scale=next;transform();
}
function showViewer(key,initial,masks=true){
  scale=1;tx=0;ty=0;
  const s=data.scenes[key];
  const modes=['input','geco','ca','sam','ref'].filter(m=>m==='input'||s.results[m]);
  const toggle=q('#toggle-masks');
  toggle.checked=masks;
  toggle.onchange=()=>big.classList.toggle('boxesOnly',!toggle.checked);
  toggle.onchange();
  function display(model){
    const target=imagePanel(key,model,true);
    big.replaceChildren(target);transform();
    toggle.parentElement.hidden=!s.results[model]?.mask;
    q('#what').textContent=(s.prompt?'“'+s.prompt+'”':'Exemplar')+(model==='input'||model==='ref'?'':' / '+number(s.results[model].n)+' detections')+(s.ref===null?'':' / Reference '+number(s.ref));
    let px,py,dragging=false,fromX,fromY;
    target.onpointerdown=e=>{
      if(e.button!==0)return;
      target.setPointerCapture(e.pointerId);
      px=e.clientX;py=e.clientY;fromX=tx;fromY=ty;dragging=false;
    };
    target.onpointermove=e=>{
      if(!target.hasPointerCapture(e.pointerId))return;
      dragging ||= Math.hypot(e.clientX-px,e.clientY-py)>4;
      if(dragging){tx=fromX+(e.clientX-px)/target.clientWidth;ty=fromY+(e.clientY-py)/target.clientHeight;transform()}
    };
    target.onpointerup=e=>{
      if(!target.hasPointerCapture(e.pointerId)||dragging)return;
      const rect=target.getBoundingClientRect();
      magnify(scale>1?1/scale:2.5,(e.clientX-rect.x)/rect.width,(e.clientY-rect.y)/rect.height);
    };
    target.onwheel=e=>{
      e.preventDefault();
      const rect=target.getBoundingClientRect();
      magnify(Math.exp(-e.deltaY*.002),(e.clientX-rect.x)/rect.width,(e.clientY-rect.y)/rect.height);
    };
  }
  const modelButtons=modes.map(m=>[m,m==='ref'?'<span class="longref">Reference</span><span class="shortref">Ref.</span>':labels[m]]);
  q('.switch',viewer).replaceWith(controls(modelButtons,initial,display,'Model'));
  display(initial);viewer.showModal();
}
q('#more').onclick=()=>magnify(1.6);
q('#less').onclick=()=>magnify(1/1.6);
q('#reset').onclick=()=>magnify(1/scale);
viewer.onkeydown=e=>{
  if(e.key==='+'||e.key==='=')magnify(1.6);
  if(e.key==='-')magnify(1/1.6);
  if(e.key==='ArrowRight'||e.key==='ArrowLeft'){
    const buttons=qa('.switch button',q('.dialogbar',viewer));
    const i=buttons.findIndex(b=>b.ariaPressed==='true');
    buttons[(i+(e.key==='ArrowRight'?1:-1)+buttons.length)%buttons.length].click();
  }
};
const player=q('#video video'), play=q('#video .play');
const reducedMotion=matchMedia('(prefers-reduced-motion: reduce)');
let visibleFraction=0, autoStart=true;
function showPoster(){
  player.controls=false;
  play.hidden=false;
}
function startVideo(){
  autoStart=false;
  play.hidden=true;
  player.controls=true;
  player.play().catch(error=>{
    if(error.name!=='AbortError' && player.paused)showPoster();
  });
}
play.onclick=()=>{
  startVideo();
  player.focus({preventScroll:true});
};
player.onended=showPoster;
showPoster();
function syncVideo(){
  if(document.hidden || visibleFraction===0){
    if(!player.paused){
      autoStart=true;
      player.pause();
    }
  }else if(visibleFraction>=.5 && autoStart && !reducedMotion.matches){
    startVideo();
  }
}
if('IntersectionObserver' in window){
  const observer=new IntersectionObserver(([entry])=>{
    visibleFraction=entry.intersectionRatio;
    syncVideo();
  },{threshold:[0,.5]});
  observer.observe(player);
  document.addEventListener('visibilitychange',syncVideo);
}
q('.close',viewer).onclick=()=>viewer.close();
viewer.addEventListener('click',e=>{if(e.target===viewer&&!viewer.matches(':hover'))viewer.close()});
startHero();
Object.keys(data.sections).forEach(explorer);
function openComparison(){comparisons.get(location.hash.slice(1))?.()}
window.addEventListener('hashchange',openComparison);
document.fonts.ready.then(openComparison);
