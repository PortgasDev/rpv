rpv(()=>{bg('../../shots/h-inicio-ajustes.png');
 const j=box('left:11px;top:11px;width:1262px;height:1418px;border-radius:8px;background:#000;overflow:hidden');
 j.innerHTML='<img src="../../clean/cheia.png" style="position:absolute;left:-1px;top:353px;width:1264px;height:711px"><div style="position:absolute;inset:0;background:rgba(6,6,9,.72)"></div><div style="position:absolute;left:0;top:0;right:0;height:220px;background:linear-gradient(180deg,rgba(0,0,0,.5),transparent)"></div>';
 SHADOW=false;layer();const L=77,RR=1207,O=642;
 {const k=.704,s=77.27*k,cx=L-14.5*k+s/2,cy=72;for(const [n,sw,a] of [['logo-rest',2.25,.34],['logo-frame',2.25,1],['logo-head',5.25,1],['logo-play',2.0625,1]])I(n,cx,cy,s,{sw,a:a*.92});
  const x=cx+s/2+4.4*k,f=80.85*k;for(const [l,at] of [['r',0],['p',.4035],['v',1.007]])T(l,x+f*at,cy+17.6*k,{s:f,w:380,o:72,a:.92})}
 I('close',RR-7,72,36,{a:.84});I('maximize',RR-49,72,36,{a:.84});I('minimize',RR-91,72,36,{a:.84});box_(RR-124,58,1,28,wh(.24));I('gear',RR-150,72,36,{a:1});box_(RR-161,99,22,3,wh(1));
 let x=120;['Picture','Motion','Languages','Subtitles','Playback'].forEach((t,i)=>{if(!i)dot(90,166,9);const q=T(t,x,173,{s:22.8,a:i?.62:1});x=q._r+30});
 const y0=240,st=59;box_(88.5,y0+4,3,st*4,wh(1));['Original','Basic','Debanded','Restored','Redrawn'].forEach((t,i)=>{T(t,120,y0+st*i+14,{s:42,w:360,a:i===4?1:.78});dot(90,y0+st*i+5,i===4?17:11)});
 x=120;['Auto','Anime','Film'].forEach((t,i)=>{if(i===1){dot(x+3,y0+st*4+49,9);x+=17}const q=T(t,x,y0+st*4+57,{s:23,a:i===1?1:.62});x=q._r+(i?28:26)});
 [['Edge upscaling',['On','Off'],1],['HDR output',['Auto','Off'],0],['Hardware decoding',['Auto','Never'],0]].forEach(([l,o,a],i)=>{const y=580+52*i;box_(L,y,RR-L,1,wh(.18));T(l,L,y+33,{s:22,a:.92});o.forEach((t,k)=>{const cx=O+120*k;if(k===a)dot(cx-14,y+27,7);T(t,cx,y+33,{s:20.5,a:k===a?1:.62})})})})
