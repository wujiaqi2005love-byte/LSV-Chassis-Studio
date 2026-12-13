// Optional preview renderer. Requires @napi-rs/canvas, ffmpeg and the R4 demo.
const fs=require('fs'),vm=require('vm'),{createCanvas}=require('@napi-rs/canvas')
const {spawn}=require('child_process'),{once}=require('events')
const nodes={}
function canvas(w,h){const c=createCanvas(w,h);c.clientWidth=w;c.clientHeight=h;return c}
const document={getElementById(id){
 if(nodes[id])return nodes[id]
 if(id.startsWith('stage'))return nodes[id]=canvas(732,380)
 if(id==='plot')return nodes[id]=canvas(1480,164)
 return nodes[id]={appendChild(){},style:{},value:({load:'1',scene:'1',gain:'1',rate:'0.5'})[id]||'0'}
},createElement(){return canvas(1,1)}}
const ctx=vm.createContext({document,window:{devicePixelRatio:1},setTimeout(){},cancelAnimationFrame(){},performance})
const evalJS=s=>vm.runInContext(s,ctx)
evalJS(fs.readFileSync('results/drive/Drive.html','utf8').split('<script>')[1].split('</script>')[0])
evalJS("$('group').value=3;setup();az=.55;el=.275")
const [a,b]=evalJS('runs'),duration=a.duration
const img=createCanvas(1600,1000),c=img.getContext('2d')
const rect=(x,y,w,h,color)=>{c.fillStyle=color;c.fillRect(x,y,w,h)}
const txt=(x,y,s,n,col='#193a36',weight=500)=>{c.font=weight+' '+n+'px "Heiti TC"';c.fillStyle=col;c.fillText(s,x,y)}
function frame(k){
 const phase=k/30,tm=phase<7?phase*.25:(phase-7)*.25
 ctx.tm=tm;ctx.phase=phase
 evalJS("$('xray').checked=phase>=7;az=phase<7?.55-.047*phase:.23+.065*(phase-7);seek(tm)")
 rect(0,0,1600,1000,'#f0f3ef');rect(0,0,1600,88,'#103632')
 txt(45,57,'LSV   /   R4',33,'#adf1c2',800);txt(280,55,'单人越野车    ·    半载越障',30,'white',600)
 txt(1080,55,phase<7?'01   /   车身响应':'02   /   悬架透视',25,'#daede7',600)
 txt(1370,55,'0.25 × 慢放',23,'#daede7')
 for(let i=0;i<2;i++){
  const x=45+i*763,accent=i?'#b95025':'#086a60'
  rect(x,114,747,535,'#fff');rect(x,114,747,5,accent)
  txt(x+21,160,i?'B    低振动候选':'A    原始基型',26,accent,700)
  txt(x+445,159,'峰值   '+[a,b][i].maxAcc.toFixed(2)+' m/s²',23)
  rect(x+8,180,732,380,'#e0eae5');c.drawImage(nodes['stage'+i],x+8,180)
  for(let j=0;j<4;j++){let left=x+20+182*j;txt(left,590,['座椅 m/s²','俯仰 °','侧倾 °','最小轮载 N'][j],17,'#53736a');txt(left,627,nodes['m'+i+j].textContent,29,j===3&&nodes['m'+i+j].textContent==='0'?'#bb3311':accent,600)}
 }
 rect(45,673,1510,241,'white')
 txt(65,711,'座椅加速度   /   m/s²',23,'#143831',600);txt(490,711,'A    原始基型',20,'#086a60',600);txt(713,711,'B    低振动候选',20,'#b95025',600)
 txt(1305,711,tm.toFixed(3)+' / '+duration.toFixed(2)+' s',23)
 c.drawImage(nodes.plot,60,733)
 txt(46,963,'SIM-L2    /    七自由度仿真    ·    '+(a.v*3.6).toFixed(1)+' km/h    ·    位移 1 ×    ·    车型和零件均为假设，未经实车验证',22,'#48655f')
}
async function run(){
 frame(85);fs.writeFileSync('/tmp/lsv4-preview.png',img.toBuffer('image/png'))
 if(process.argv.includes('--still'))return
 const ff=spawn('ffmpeg',['-v','error','-y','-f','rawvideo','-pix_fmt','rgba','-s','1600x1000','-r','30','-i','pipe:0','-an','-c:v','libx264','-threads','3','-preset','veryfast','-crf','18','-pix_fmt','yuv420p','-movflags','+faststart','results/drive/Replay.mp4'],{stdio:['pipe','ignore','inherit']})
 for(let i=0;i<420;i++){
  frame(i)
  if(!ff.stdin.write(img.data()))await once(ff.stdin,'drain')
 }
 ff.stdin.end()
 const [code]=await once(ff,'exit')
 if(code!==0)throw Error('ffmpeg failed')
}
run().catch(e=>{console.error(e);process.exitCode=1})
