// Biblioteca de desenho: tudo em pixels da página 2560x1440 do player.
const NS='http://www.w3.org/2000/svg', W=2560, H=1440, EDGE=96, R=W-EDGE;
const AMB='245,194,96', AMBD='245,165,36', AMBS='236,184,110';
const GRID={c1:96,c2:796,c3:1536,o1:436,o2:1180,o3:1936,w1:600,w2:640,w3:928,top:247};
let stage, svg, cur;
function el(n,a={},p=cur){const e=document.createElementNS(NS,n);for(const k in a)e.setAttribute(k,a[k]);p.appendChild(e);return e}
function bg(src,extra=''){const i=document.createElement('img');i.src=src;i.style.cssText='position:absolute;left:0;top:0;width:2560px;height:1440px;'+extra;stage.appendChild(i);return i}
function layer(){svg=document.createElementNS(NS,'svg');svg.setAttribute('width',W);svg.setAttribute('height',H);svg.setAttribute('viewBox',`0 0 ${W} ${H}`);svg.style.cssText='position:absolute;left:0;top:0;overflow:hidden';stage.appendChild(svg);cur=svg;return svg}
function box(css){const d=document.createElement('div');d.style.cssText='position:absolute;'+css;stage.appendChild(d);return d}
const stops=(s,rgb='0,0,0')=>s.map(([p,a])=>`rgba(${rgb},${a}) ${p*100}%`).join(',');
const rev=s=>s.map(([p,a])=>[1-p,a]).reverse();
function vig(x0,y0,x1,y1,dir,s,m,rgb){const main=dir==='v'?'180deg':'90deg',cross=dir==='v'?'90deg':'180deg';
  box(`left:${x0}px;top:${y0}px;width:${x1-x0}px;height:${y1-y0}px;background:linear-gradient(${main},${stops(s,rgb)});`+(m?`-webkit-mask-image:linear-gradient(${cross},${stops(m)});mask-image:linear-gradient(${cross},${stops(m)});`:''))}
function dim(a){box(`inset:0;background:rgba(6,6,9,${a})`)}
let SHADOW=true;
function T(str,x,y,o={}){const s=o.s||27,op=o.o??Math.max(6,Math.min(72,s));
  const t=el('text',{x,y},o.p||cur);t.textContent=str;
  const col=o.c||'255,255,255',a=o.a??1;
  t.style.cssText=`font-family:${o.f||(o.i?'NRI':'NR')},"Noto Serif CJK JP","Noto Serif CJK SC",serif;font-size:${s}px;font-variation-settings:"opsz" ${op},"wght" ${o.w||400};font-feature-settings:"lnum","tnum","kern";fill:rgba(${col},${a});white-space:pre;`+(o.ls?`letter-spacing:${o.ls}px;`:'')+((o.sh??SHADOW)?'filter:drop-shadow(1px 1px 0 rgba(0,0,0,.45));':'');
  const w=t.getComputedTextLength();
  if(o.anchor==='end')t.setAttribute('x',x-w);if(o.anchor==='mid')t.setAttribute('x',x-w/2);
  t._w=w;t._x=+t.getAttribute('x');t._r=t._x+w;return t}
function I(name,cx,cy,size,o={}){const k=size/48,g=el('g',{transform:`translate(${cx-size/2},${cy-size/2}) scale(${k})`});
  const p=el('path',{d:ICONS[name],fill:o.fill||'none',stroke:`rgba(${o.c||'255,255,255'},${o.a??1})`,'stroke-width':o.sw||3.2,'stroke-linecap':'round','stroke-linejoin':'round'},g);
  if(o.sh??SHADOW)g.style.filter='drop-shadow(1px 1px 0 rgba(0,0,0,.45))';return g}
function box_(x,y,w,h,fill,o={}){return el('rect',{x,y,width:w,height:h,rx:o.r||0,fill,...(o.stroke?{stroke:o.stroke,'stroke-width':o.sw||1}:{})})}
const wh=a=>`rgba(255,255,255,${a})`;
function dot(cx,cy,d,o={}){return el('circle',{cx,cy,r:d/2,fill:o.fill||wh(o.a??1),...(o.stroke?{stroke:o.stroke,'stroke-width':o.sw||2}:{})})}
function hair(x,y,w,a=.16){box_(x,y,w,1,wh(a))}

/* ---------- vinhetas do player ---------- */
const V={tl:[[0,.72],[.45,.38],[1,0]],tlm:[[0,1],[.4,.75],[1,0]],tr:[[0,.64],[.5,.28],[1,0]],trm:[[0,1],[.45,.7],[1,0]],bl:[[0,.76],[.45,.40],[1,0]],blm:[[0,1],[.5,.8],[1,0]],br:[[0,.74],[.45,.40],[1,0]],brm:[[0,1],[.4,.75],[1,0]]};
function floor(){vig(0,H-140,W,H,'v',[[0,0],[1,.52]])}
function corners(o={}){floor();
  const tw=o.tlw||1200;vig(0,0,tw,420,'v',V.tl,o.tlm||V.tlm);
  const rw=o.trw||560,rh=o.trh||260;vig(W-rw,0,W,rh,'v',V.tr,rev(V.trm));
  lower()}
function lower(){vig(0,H-400,1900,H,'v',rev(V.bl),V.blm);vig(W-1100,H-400,W,H,'v',rev(V.br),rev(V.brm))}

/* ---------- peças de hoje ---------- */
function headerNow({num,of,series,title}){const n=T(num,96,135,{s:96,w:360,o:72,ls:-1.92});const q=T(of,n._r+12,135,{s:26,a:.72});const x=q._r+36;if(series)T(series,x,92,{s:26,i:1,w:500});T(title,x,135,{s:44,w:400,o:72});return x}
function winNow(kind='restore'){I('minimize',2406,34,40,{a:.84});I(kind,2466,34,40,{a:.84});I('close',2526,34,40,{a:.84})}
function timeNow({el:e,du,clock}){const d=T(du,R,1374,{s:34,w:450,a:.84,anchor:'end'});const sl=T('/',d._x-7,1374,{s:34,w:450,a:.84,anchor:'end'});const t=T(e,sl._x-16,1374,{s:76,w:380,o:72,anchor:'end'});if(clock)T(clock,t._x-38,1374,{s:26,a:.72,anchor:'end'});return t}
function progress(f,o={}){const h=o.h||10,y=H-h;box_(0,y,W,h,'rgba(0,0,0,.45)');box_(0,y,W,h,wh(.34));box_(0,y,W*f,h,wh(1));for(const m of o.marks||[])box_(m,y,5,h,'rgba(0,0,0,.9)')}
const CAPS={marks:[163,2393]};

/* ---------- peças da proposta ---------- */
function headerNew({num,of,series,title}){return headerNow({num,of,series,title})}
const ROW=103;
// − ❐ × na margem de 96, na linha do número do episódio
function winNew(kind='restore',y=ROW){I('close',2455,y,40,{a:.84});I(kind,2395,y,40,{a:.84});I('minimize',2335,y,40,{a:.84});return 2335-24}
function chips(list,right,y=ROW){let x=right;for(const s of [...list].reverse()){const t=T(s,0,0,{s:22,w:500,c:AMB,sh:false});const w=t._w+32;x-=w;const r=box_(x+.5,y-19+.5,w-1,37,'rgba(18,16,12,.78)',{r:19,stroke:`rgba(${AMBD},.5)`});cur.insertBefore(r,t);t.setAttribute('x',x+16);t.setAttribute('y',y+7.5);x-=12}return x}
function subtitle(lines,bottom=1283,o={}){const s=o.s||70.5,lh=o.lh||82;const g=el('g');lines.forEach((l,k)=>{const y=bottom-(lines.length-1-k)*lh;const t=el('text',{x:W/2,y,'text-anchor':'middle'},g);t.textContent=l;t.style.cssText=`font-family:"Trebuchet MS";font-weight:700;font-size:${s}px;fill:#fff;stroke:#000;stroke-width:${o.sw||11}px;stroke-linejoin:round;paint-order:stroke fill;filter:drop-shadow(2px 3px 1px rgba(0,0,0,.75))`+(o.i?';font-style:italic':'')});return g}


/* ---------- barra da proposta: posições fixas ---------- */
const BX={info:766,gear:844,exitfs:922,tracks:1044};
function volNew(v,o={}){I(o.muted?'vol-muted':'vol',421,1350,44);const y=1348;
  box_(460,y,87,4,wh(.3));box_(551,y+1,39,2,wh(.3));
  if(!o.muted){box_(460,y,87*Math.min(v,100)/100,4,wh(1));if(v>100)box_(551,y,39*(v-100)/50,4,`rgb(${AMB})`)}
  T(String(v),606,1356,{s:26,a:o.muted?.36:v>100?1:.72,c:v>100&&!o.muted?AMB:undefined})}
function barNew(o={}){I('prev',112,1350,44);I(o.play||'pause',198,1350,60);I('next',284,1350,44);volNew(o.vol??100,o);
  for(const k of ['info','gear','exitfs'])I(k,BX[k],1350,44);
  if(o.tracks){I('tracks',BX.tracks,1350,44);T(o.tracks,BX.tracks+38,1356,{s:26,a:.72})}
  if(o.open)box_(BX[o.open]-14,1383,28,3,wh(1))}
const TRK='Japanese audio · Portuguese subtitles';

/* ---------- grade única dos painéis: passo de 61 a partir de 291 ---------- */
const fy=k=>291+61*k;
function head(t,x,y=GRID.top){return T(t,x,y+11,{s:36,i:1,a:.84})}
function row(k,x,w,label,ox,cells,act,o={}){const y=fy(k);hair(x,y,w,.18);T(label,x,y+40,{s:31,a:.9});let cx=ox;
  cells.forEach((c,i)=>{const on=i===act||o.all;if(i===act)dot(cx-18,y+32,9);const t=T(c,cx,y+39,{s:27,a:on?1:.6});cx+=o.flow?t._w+44:(o.cell||130)})}
function ladder(x,y0,words,act,refused=[]){const X=x+11,yc=i=>y0+84*i,dy=i=>yc(i)+6;
  if(act>0)box_(X-2,dy(0),4,dy(act)-dy(0),wh(1));
  words.forEach((w,i)=>{const no=refused.includes(i);
    if(i>act){if(no)el('line',{x1:X,x2:X,y1:dy(i-1)+(i-1===act?16:9),y2:dy(i),stroke:wh(.5),'stroke-width':3,'stroke-dasharray':'5 6'});else box_(X-2,dy(i-1),4,84,wh(.3))}
    const t=T(w,x+60,yc(i)+19,{s:58,w:360,a:i===act?1:no?.34:i<act?.78:.6});
    if(no)box_(t._x,yc(i)+3,t._w,2,wh(.66));else dot(X,dy(i),i===act?22:14)})}
function toast(label,value,o={}){const t=T(label,R,678,{s:38,i:1,a:.9,anchor:'end'});const v=T(value,R,763,{s:84,w:350,o:72,anchor:'end',c:o.c});
  if(o.detail)T(o.detail,R,826,{s:38,a:.85,anchor:'end'});
  if(o.vol!=null){const x0=R-300,y=804;box_(x0,y,198,6,wh(.34));box_(x0+203,y+1.5,97,3,wh(.34));if(!o.muted){box_(x0,y,198*Math.min(o.vol,100)/100,6,wh(1));if(o.vol>100)box_(x0+203,y,97*(o.vol-100)/50,6,`rgb(${AMB})`)}}}
// sombra do aviso: degradê contínuo na lateral, de cima a baixo
function sideShade(){vig(1500,0,W,H,'h',[[0,0],[.35,.16],[.62,.44],[1,.72]])}
function key(x,yc,label){const t=T(label,x+13,yc+8.5,{s:25,w:500,sh:false});const w=t._w+26;const r=box_(x+.5,yc-19+.5,w-1,37,'rgba(24,26,34,.88)',{r:8,stroke:wh(.2)});cur.insertBefore(r,t);return w}
function logoNew(cy){const s=77.27,cx=96-14.5+s/2;/* moldura visível em 96 */
  const it=[['logo-rest',2.25,.34],['logo-frame',2.25,1],['logo-head',5.25,1],['logo-play',2.0625,1]];
  for(const [n,sw,a] of it)I(n,cx,cy,s,{sw,a:a*.92,sh:false});
  const x=cx+s/2+4.4,b=cy+17.6;for(const [l,at] of [['r',0],['p',.4035],['v',1.007]])T(l,x+80.85*at,b,{s:80.85,w:380,o:72,a:.92,sh:false})}

async function rpv(fn){stage=document.createElement('div');stage.style.cssText='position:relative;width:2560px;height:1440px;overflow:hidden;background:#000';document.body.appendChild(stage);
  await Promise.all([document.fonts.load('40px NR'),document.fonts.load('40px NRI'),document.fonts.load('700 40px "Trebuchet MS"')]);await document.fonts.ready;
  try{await fn();document.title='ok'}catch(e){document.title='ERRO '+e.message;const p=document.createElement('pre');p.style.cssText='position:absolute;z-index:9;left:0;top:0;font:40px monospace;background:#fff;color:#c00';p.textContent=e.stack;document.body.appendChild(p)}}

/* ---------- painel de dados da reprodução ---------- */
const SHW={tlw:1640,tlm:[[0,1],[.62,.86],[1,0]],trw:960,trh:300};
function infoShade(){vig(0,0,1500,900,'v',[[0,.80],[.72,.70],[1,0]],[[0,1],[.5,.85],[1,0]]);vig(0,0,2100,230,'v',[[0,.78],[.5,.62],[1,0]],[[0,1],[.8,.92],[1,0]])}
function infoTree(file,nodes){const N=107,X=156,V=406;T(file,EDGE,116,{s:40,w:400});
  nodes=nodes.map(n=>({...n,y:n.y+16,ry:n.ry&&n.ry+16}));nodes.forEach((n,i)=>{const y=n.y,nx=nodes[i+1];
    if(nx){const step=n.dense?5:12,from=y+24,to=nx.y-24;for(let k=from;k<=to;k+=step)dot(N,k,n.dense?3:4,{a:n.off?.3:.9})}
    if(n.off)dot(N,y,14,{fill:'rgba(0,0,0,.4)',stroke:wh(.6),sw:2.5});
    else{dot(N,y,32,n.warn?{fill:`rgba(${AMB},.0)`,stroke:`rgb(${AMB})`,sw:2.5}:{a:.16});dot(N,y,16)}
    T(n.label,X,y+9,{s:36,w:430,a:n.off?.6:1});if(n.value)T(n.value,V,y+8,{s:30,w:420,a:n.off?.6:.92});
    if(n.detail)T(n.detail,V,y+46,{s:25,a:.72});if(n.why)T(n.why,V,y+81,{s:25,i:1,a:1,c:AMB});
    if(n.rate)T(n.rate,X,(n.ry||y+68)+8,{s:25,i:1,a:.72});
    if(n.budget){const x=V+84;box_(x,y+31,140,2,wh(.34));box_(x,y+30,140*n.budget,4,wh(1))}})}

/* ---------- versões isoladas: captura real de hoje, só o item muda ---------- */
// refaz um retângulo da captura (sem o texto que estava ali) com o quadro limpo e a mesma sombra
function patch(src,[x0,y0,x1,y1],shade){const s=stage;stage=box(`inset:0;clip-path:inset(${y0}px ${W-x1}px ${H-y1}px ${x0}px)`);bg(src);shade&&shade();stage=s}
// nomes da cortina: o mesmo selo do cabeçalho, em branco
function sides(y=720){const pill=(t,x,right)=>{const q=T(t,0,y+7.5,{s:22,w:500,sh:false}),w=q._w+32,l=right?x-w:x;const r=box_(l+.5,y-18.5,w-1,37,'rgba(14,15,20,.78)',{r:19,stroke:wh(.45)});cur.insertBefore(r,q);q.setAttribute('x',l+16)};
  pill('Original',W/2-28,1);pill('Redrawn',W/2+28,0)}
const infoShadeNow=()=>vig(0,0,1500,922,'v',[[0,.80],[.72,.70],[1,0]],[[0,1],[.5,.85],[1,0]]);
