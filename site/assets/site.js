// Used by every page. No dependencies.
(()=>{
// Smooth scrolling starts after the load, so a link from another page opens right at its section.
addEventListener('load',()=>setTimeout(()=>document.documentElement.classList.add('live')));

const still=matchMedia('(prefers-reduced-motion:reduce)').matches;
document.querySelectorAll('.ab').forEach(f=>{
  const zone=f.closest('[data-ab]')||f,r=f.querySelector('input');let to=+r.value,x=to,run=0,down=false;
  const step=()=>{x+=still?to-x:(to-x)*.2;if(Math.abs(to-x)<.05)x=to;f.style.setProperty('--x',x+'%');run=x===to?0:requestAnimationFrame(step)};
  const go=v=>{to=Math.max(0,Math.min(100,v));r.value=to;f.style.animation='none';run||(run=requestAnimationFrame(step))};
  const at=e=>{const b=f.getBoundingClientRect();go((e.clientX-b.left)/b.width*100)};
  f.go=go;
  zone.addEventListener('pointerdown',e=>{if(e.target.closest('a,button'))return;down=true;at(e)});
  zone.addEventListener('pointermove',e=>{if(down||e.pointerType==='mouse')at(e)});
  for(const n of ['pointerup','pointercancel','pointerleave'])zone.addEventListener(n,()=>down=false);
  r.addEventListener('input',()=>go(+r.value));
});
if(!still&&'requestVideoFrameCallback' in HTMLVideoElement.prototype)document.querySelectorAll('.ab video').forEach(v=>{
  const f=v.parentElement,ms=[...f.querySelectorAll('img')];
  // Without GPU acceleration Firefox draws video on a canvas at about 5 fps, so there each half is a second view of the same stream.
  if(v.mozCaptureStream)v.addEventListener('playing',()=>{
    const s=v.mozCaptureStream();
    ms.forEach((m,i)=>{
      const c=document.createElement('video'),[x,y]=getComputedStyle(m).objectPosition.split(' ');
      c.muted=c.autoplay=true;c.ariaHidden='true';c.srcObject=s;
      c.style.cssText=`position:absolute;top:${i?0:'-100%'};width:100%;height:200%;object-fit:cover;object-position:${x} ${(parseFloat(y)+(i?0:100))/2}%;pointer-events:none`;
      m.after(c);
    });
  },{once:true});
  const cs=v.mozCaptureStream?[]:ms.map(m=>{const c=document.createElement('canvas');c.width=1920;c.height=1080;return[c,m]});
  const draw=()=>{cs.forEach(([c,m],i)=>{c.getContext('2d').drawImage(v,0,i?0:1080,1920,1080,0,0,1920,1080);c.isConnected||m.after(c)});v.requestVideoFrameCallback(draw)};
  if(cs.length)v.requestVideoFrameCallback(draw);
  new IntersectionObserver(([e])=>e.isIntersecting&&!v.dataset.off?v.play().catch(()=>{}):v.pause()).observe(f);
});
if(still)document.querySelectorAll('video').forEach(v=>{v.removeAttribute('autoplay');v.pause()});

const $=(s,e=document)=>e.querySelector(s),$$=(s,e=document)=>[...e.querySelectorAll(s)],say=(b,off)=>{b.dataset.pause??=b.ariaLabel;b.ariaLabel=off?b.dataset.play:b.dataset.pause};
const up=new IntersectionObserver(es=>es.forEach(e=>{if(e.isIntersecting){e.target.classList.add('in');up.unobserve(e.target)}}),{rootMargin:'0px 0px -9% 0px'});
$$('.r').forEach(e=>up.observe(e));

// scroll progress: 'pin' runs while the tall track is stuck, 'view' while the block crosses the screen
const tracks=$$('[data-p]'),hero=$('.hero'),zoom=$('.zoom'),zs=$$('.zoom .seg button');let queued=0;
const tick=()=>{queued=0;const h=innerHeight;
  tracks.map(e=>[e,e.getBoundingClientRect()]).forEach(([e,b])=>{if(still&&e===zoom)return;const t=Math.max(0,Math.min(1,e.dataset.p==='pin'?-b.top/Math.max(1,b.height-h):(h-b.top)/(h+b.height)));e.style.setProperty('--t',t.toFixed(4));
    if(e===hero){document.body.classList.toggle('past',t>.3);e.classList.toggle('gone',t>.32)}
    if(e===zoom){const k=Math.round(Math.max(0,Math.min(1,(t-.1)/.72))*2);zs.forEach((z,i)=>z.setAttribute('aria-pressed',i===k))}})};
for(const n of ['scroll','resize'])addEventListener(n,()=>queued||(queued=requestAnimationFrame(tick)),{passive:true});tick();
zs.forEach((z,i)=>z.onclick=()=>{const t=i?.1+.36*i:0;if(!still)return scrollTo({top:zoom.offsetTop+(zoom.offsetHeight-innerHeight)*t,behavior:'smooth'});zoom.style.setProperty('--t',t,'important');zs.forEach(b=>b.setAttribute('aria-pressed',b===z))});

const ex=$('.ex'),menu=$('#menu'),shut=v=>{menu.classList.toggle('open',v);ex.setAttribute('aria-expanded',v)};
ex.onclick=()=>shut(!menu.classList.contains('open'));
addEventListener('pointerdown',e=>{if(!e.target.closest('.bar'))shut(false)});addEventListener('keydown',e=>{if(e.key==='Escape')shut(false)});menu.onclick=()=>shut(false);

if(!hero)return; // the pages with running text only need the menu

const os=navigator.userAgentData?.platform||navigator.platform||'',cta=$('[data-os]'),tile=$$('.tiles a'),get=(i,t,a)=>{cta.replaceChildren($('.i',tile[i]).cloneNode(true),t);cta.href=a.href};
if(/win/i.test(os))get(1,cta.dataset.win,tile[0]);else if(/linux/i.test(os)&&!/android/i.test(navigator.userAgent))get(2,cta.dataset.linux,tile[2]);

$$('[data-v]').forEach(s=>{const v=$('video',s),b=$('.vp',s),set=off=>{s.classList.toggle('off',off);say(b,off);if(off){v.dataset.off=1;v.pause()}else{delete v.dataset.off;v.play()}};
  if(still)v.hidden?b.hidden=true:set(true);b.onclick=()=>set(!s.classList.contains('off'))});

const hl=$('.hl'),rail=$('.rail',hl),cards=[...rail.children],dots=$$('.dots button',hl);let cur=0;
const mark=i=>{cur=i;[cards,dots].forEach(l=>l.forEach((c,k)=>c.classList.toggle('on',k===i)))};
const slide=(r,i)=>r.scrollTo({left:r.children[i].offsetLeft-r.children[0].offsetLeft,behavior:still?'auto':'smooth'});
const near=r=>{const s=r.children[1].offsetLeft-r.children[0].offsetLeft;return Math.round(r.scrollLeft/s)};
rail.addEventListener('scroll',()=>{const i=near(rail);if(i!==cur)mark(i)},{passive:true});
dots.forEach((d,i)=>d.onclick=()=>slide(rail,i));
hl.addEventListener('animationend',e=>{if(e.animationName==='fill')cur<cards.length-1?slide(rail,cur+1):hl.classList.add('off')});
$('.pp',hl).onclick=()=>{const off=hl.classList.toggle('off'),clip=$('.clip',hl);off?clip.pause():clip.play();say($('.pp',hl),off);if(!off&&cur===cards.length-1)slide(rail,0)};
if(still){$('.clip',hl).pause();$('.pp',hl).hidden=true}
new IntersectionObserver(([e])=>hl.classList.toggle('run',e.isIntersecting),{threshold:.4}).observe(rail);

const gal=$('.gal .rail'),[prev,next]=$$('.arr button');
const step=d=>slide(gal,Math.max(0,Math.min(gal.children.length-1,near(gal)+d)));prev.onclick=()=>step(-1);next.onclick=()=>step(1);
const ends=()=>{prev.disabled=gal.scrollLeft<8;next.disabled=gal.scrollLeft>gal.scrollWidth-gal.clientWidth-8};gal.addEventListener('scroll',ends,{passive:true});ends();

$$('.under .seg').forEach(s=>{const bs=$$('button',s),f=$('.ab',s.closest('.under').previousElementSibling);bs.forEach(b=>b.onclick=()=>{f.go(+b.dataset.x);bs.forEach(o=>o.setAttribute('aria-pressed',o===b))})});

const pills=$$('.pills li'),views=$$('.view img');
pills.forEach((p,i)=>$('button',p).onclick=()=>[pills,views].forEach(l=>l.forEach((e,k)=>{e.classList.toggle('on',k===i);l===pills&&$('button',e).setAttribute('aria-expanded',k===i)})));
})();
