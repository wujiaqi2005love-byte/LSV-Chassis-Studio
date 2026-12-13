const fs=require('fs'),vm=require('vm'),assert=require('assert')
const code=path=>fs.readFileSync(path,'utf8').split('<script>')[1].split('</script>')[0]
const nodes={},document={getElementById:id=>nodes[id]??={value:0,content:{cloneNode(){}},append(){},add(){}},createElement:()=>({})}
vm.runInNewContext(code('results/twin/demo/Twin.html'),{document,Option:function(){}})
for(let i=0;i<5;i++)for(let j=0;j<9;j++){
 nodes.run.value=i;nodes.channel.value=j;nodes.channel.onchange()
 assert.strictEqual(nodes.graph.innerHTML.split('<polyline').length,4)
 assert(!/NaN|Infinity/.test(nodes.graph.innerHTML))
}
const $=document.getElementById
let sent=0,links=[]
vm.runInNewContext(code('app/upload.html'),{document,TextDecoder,fetch:async(url,init)=>{
 assert.strictEqual(url,'/fit')
 assert.strictEqual(Object.keys(JSON.parse(init.body).files).length,6)
 sent++
 return {ok:true,json:async()=>({path:'run-0',verified:sent===1})}
}})
$('links').replaceChildren=()=>links=[]
$('links').append=l=>links.push(l.href)
$('files').files=fs.readdirSync('twin/example').filter(n=>n.endsWith('.csv')).map(name=>({name,size:10,arrayBuffer:()=>fs.readFileSync('twin/example/'+name)}))
;(async()=>{
 for(let n of [6,2,0]){
  if(n===0)$('files').files.pop()
  await $('form').onsubmit({preventDefault(){}})
  assert.strictEqual(links.length,n)
 }
 assert.strictEqual(sent,2)
 console.log('45 plots and upload states OK')
})()
