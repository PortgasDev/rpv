function painelAjustes(o={}){const g=GRID;
 head('Picture',g.c1);ladder(g.c1,327,['Original','Basic','Debanded','Restored','Redrawn'],4);
 let x=g.c1+60;['Auto','Anime','Film'].forEach((t,i)=>{if(i===1){dot(x+3,727,11);x+=22}const q=T(t,x,736,{s:32,a:i===1?1:.6});x=q._r+(i===0?32:36)});
 if(!o.home)T('Remember for this folder',g.c1+60,785,{s:27,a:.6});
 row(9,g.c1,g.w1,'Edge upscaling',g.o1,['On','Off'],1);row(10,g.c1,g.w1,'HDR output',g.o1,['Auto','Off'],0);row(11,g.c1,g.w1,'Hardware decoding',g.o1,['Auto','Never'],0);
 head('Motion',g.c2);ladder(g.c2,327,['Off','Light','Camera','Full'],2,[3]);
 row(6,g.c2,g.w2,'Frame pacing',g.o2,['Auto','Nearest'],1);row(7,g.c2,g.w2,'Drop repeated frames',g.o2,['Auto','Off'],1);row(8,g.c2,g.w2,'Deinterlace',g.o2,['Auto','Off'],0);row(9,g.c2,g.w2,'Steady still camera',g.o2,['On','Off'],0);
 head('Subtitles',g.c2,fy(12)-44);row(12,g.c2,g.w2,'Style',g.o2,[],-1);
 const s=el('text',{x:g.o2,y:fy(12)+39});s.textContent='Crunchyroll';s.style.cssText='font-family:"Trebuchet MS";font-weight:700;font-size:26px;fill:#fff;stroke:#000;stroke-width:5px;stroke-linejoin:round;paint-order:stroke fill';T('›',g.o2+s.getComputedTextLength()+16,fy(12)+38,{s:27,a:.6});
 row(13,g.c2,g.w2,'Position',g.o2,['Bottom','Top'],0);row(14,g.c2,g.w2,'Apply to styled subtitles',g.o2,['On','Off'],0);
 head('Languages',g.c3);row(0,g.c3,g.w3,'Interface language',g.o3,['Português','English','简体中文','日本語'],1,{flow:1});
 const pref=(k,l,a)=>{row(k,g.c3,g.w3,l,g.o3,[],-1);let x=g.o3;a.forEach((t,i)=>{const n=T(String(i+1),x,fy(k)+31,{s:17,a:.84});const q=T(t,n._r+5,fy(k)+39,{s:27});x=q._r+32})};
 pref(1,'Preferred audio',['Japanese','Portuguese','English']);pref(2,'Preferred subtitles',['Portuguese','English']);
 head('Playback',g.c3,fy(5)-44);const c={cell:150};row(5,g.c3,g.w3,'Autoplay next episode',g.o3,['On · 10 s','Off'],0,c);['Keep window open at end','Resume where you left off','Click video to pause','Auto-update'].forEach((t,i)=>row(6+i,g.c3,g.w3,t,g.o3,['On','Off'],0,c));row(10,g.c3,g.w3,'Version',g.o3,['Check for updates'],-1)}
if(!window.SO_PAINEL)rpv(()=>{bg('../../clean/p2.png');dim(.72);corners({tlw:1640,tlm:[[0,1],[.62,.86],[1,0]],trw:960,trh:300});SHADOW=false;layer();headerNew({num:'04',of:'of 23',title:'Mushoku Tensei - Isekai Ittara Honki Dasu'});winNew();painelAjustes();
 barNew({play:'play',vol:130,tracks:TRK,open:'gear'});timeNow({el:'11:08',du:'23:41'});progress(.4701)})
