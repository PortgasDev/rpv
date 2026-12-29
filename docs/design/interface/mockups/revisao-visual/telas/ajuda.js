rpv(()=>{bg('../../clean/p2.png');dim(.72);corners(SHW);SHADOW=false;layer();headerNew({num:'04',of:'of 23',title:'Mushoku Tensei - Isekai Ittara Honki Dasu'});winNew();
 const P=55,col=(x,groups)=>{let y=247,max=0;const txt=[];for(const [t,rows] of groups){head(t,x,y);rows.forEach(([ks,d],i)=>{const cy=y+62+P*i;let kx=x;for(const k of ks)kx+=key(kx,cy,k)+8;max=Math.max(max,kx-8-x);txt.push([d,cy])});y+=62+P*rows.length+42}
  for(const [d,cy] of txt)T(d,x+max+24,cy+9.5,{s:28,a:.92})};
 col(96,[['Playback',[[['Space','P'],'Play / pause'],[['[',']','Backspace'],'Adjust speed'],[['L'],'Toggle loop'],[['Ctrl+R'],'Reset overrides']]],
  ['Window & panels',[[['F','Dbl-click'],'Fullscreen'],[['O'],'Pin controls'],[['T'],'Always on top'],[['Tab'],'Audio & subtitle tracks'],[['I'],'Stats overlay'],[['S'],'Settings'],[['?','F1'],'Keyboard shortcuts'],[['Esc'],'Close panel / A/B']]]]);
 col(796,[['Navigation',[[['←','→'],'Seek 5 s'],[['↑','↓'],'Seek 1 min'],[[',','.'],'Previous / next frame'],[['PgUp','PgDn'],'Next / previous chapter'],[['<','>'],'Previous / next file']]],
  ['Image & motion',[[['U'],'Motion on / off'],[['B'],'Hold to see the original'],[['Shift+B'],'A/B curtain'],[['Shift+S'],'Clean screenshot (PNG)'],[['Ctrl+Shift+S'],'Screenshot with subtitles'],[['A'],'Cycle aspect ratio']]]]);
 col(1536,[['Audio & subtitles',[[['9','0','Wheel'],'Volume (up to 150%)'],[['M'],'Toggle mute'],[['#'],'Cycle audio track'],[['J','V'],'Cycle / hide subtitles'],[['Alt+J'],'Secondary subtitle'],[['Z','X','Shift+Z'],'Subtitle delay'],[['Ctrl+−','Ctrl+=','Ctrl+0'],'Audio delay']]]]);
 barNew({play:'play',vol:130,tracks:TRK});timeNow({el:'11:08',du:'23:41'});progress(.4701)})
