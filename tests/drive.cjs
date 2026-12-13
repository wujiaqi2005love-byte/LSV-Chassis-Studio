// Run with @napi-rs/canvas available for raster verification.
const {createCanvas}=require('@napi-rs/canvas')
const fs=require('fs'),vm=require('vm'),assert=require('assert')
const data=fs.readFileSync('results/drive/Drive.html','utf8').split('<script>')[1].split('</script>')[0]
let nodes={},downloads={},blobs=[]
function canvas(w,h){let el=createCanvas(w,h);el.clientWidth=w;el.clientHeight=h;return el}
const document={getElementById(id){
 if(nodes[id])return nodes[id]
 if(id.startsWith('stage'))return nodes[id]=canvas(608,304)
 if(id==='plot')return nodes[id]=canvas(1190,150)
 return nodes[id]={children:[],appendChild(v){this.children.push(v)},style:{},value:({load:'1',scene:'1',gain:'1',rate:'0.5'})[id]||'0'}
},createElement(tag){if(tag==='canvas')return canvas(1,1);return {click(){downloads[this.download]=blobs.at(-1)}}}}
const ctx=vm.createContext({document,window:{devicePixelRatio:1},assert,Blob,URL:{createObjectURL(b){blobs.push(b)}},setTimeout(){},cancelAnimationFrame(){},requestAnimationFrame(){return 1},performance})
vm.runInContext(data,ctx)
function evaluate(s){return vm.runInContext(s,ctx)}
function photo(name){fs.writeFileSync('/tmp/lsv-'+name+'.png',nodes.stage0.toBuffer('image/png'))}
photo('start')
evaluate(`
assert.equal(db.groups.length,5)
for(let g=0;g<5;g++){
 $('group').value=g;setup()
 for(let c of group.cars)for(let load of c.runs)for(let run of load){
   assert(run.frames.every((f,i)=>f.length===17&&f.every(Number.isFinite)&&(!i||f[0]>run.frames[i-1][0])))
   assert(Math.abs(Math.abs(at(run,run.peakTime)[8])-run.maxAcc)<.0001)
   for(let j=0;j<4;j++){
    assert(Math.abs(Math.min(...run.frames.map(f=>f[j+13]))-run.minF[j])<.0001)
    assert(Math.abs(Math.max(...run.frames.map(f=>f[j+9]))-run.maxJ[j])<.0001)
   }
 }
 $('scene').value=0;$('load').value=2;reset();$('peakA').onclick()
 assert.equal(t,runs[0].peakTime)
 $('swap').onclick();$('swap').onclick()
 $('scene').value=1;$('load').value=1;reset()
}
$('group').value=3;setup();$('peakA').onclick()
`)
photo('buggy');evaluate(`
const btn=$('events').children.findLast(b=>b.textContent.includes('B · 左前零轮载 116.0'))
assert(btn);btn.onclick();assert.equal($('signal').value,'8');assert.equal($('m13').textContent,'0')
$('signal').value='0';staticChart=null
`);evaluate("$('xray').checked=true;paint()");photo('spring');evaluate("$('xray').checked=false")
evaluate(`
$('group').value=4;setup();$('scene').value=0;reset();$('view').value=1;$('view').onchange();$('peakB').onclick()
assert(cars[0].checks.passed===5&&cars[1].checks.passed===0)
$('export').onclick();$('csv').onclick()
`)
photo('side')
;(async()=>{
const html=await downloads['LSV-Report-golf_cart.html'].text()
assert(html.includes('F2 / R1')&&html.includes('F1 / R1'))
assert.equal(html.match(/data:image\/png/g).length,3)
const csv=await downloads['LSV-trace.csv'].text()
assert(csv.split('\n').every(s=>s.split(',').length===23))
if(process.argv.includes('--sample'))fs.writeFileSync('results/drive/Report.html',html)
console.log('Passed motion, metrics, selections and export checks')
})()
