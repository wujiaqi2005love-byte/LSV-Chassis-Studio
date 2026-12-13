const fs=require('fs'),assert=require('assert'),vm=require('vm'),cp=require('child_process')
const html=cp.execFileSync('python3',['-c','from app.r7 import landing;print(landing())'],{encoding:'utf8',env:{...process.env,PYTHONPATH:'src:.'}})
const code=html.split('<script>')[1].split('</script>')[0]
const nodes={},$=id=>nodes[id]??={value:id==='key'?'new':'',add(o){if(!this.value)this.value=o.value}}
const document={getElementById:$,createElement:()=>({})}
let links=[],calls=[]
$('links').replaceChildren=()=>links=[]
$('links').append=a=>links.push(a.href)
const ctx=vm.createContext({document,Option:function(label,value){this.value=value},fetch:async(url,opt)=>{
 assert.strictEqual(url,'/learn')
 calls.push(JSON.parse(opt.body))
 return {ok:true,json:async()=>({path:'test'})}
}})
vm.runInContext(code,ctx)
;(async()=>{
 for(const p of ['golf_cart','sightseeing','beach_buggy','offroad_single']){
  $('platform').value=p;$('platform').onchange()
  await $('form').onsubmit({preventDefault(){}})
  assert.strictEqual(links.length,6)
  assert.strictEqual(calls.at(-1).request.platform,p)
 }
 $('key').value=vm.runInContext('db.options[0].key',ctx)
 $('key').onchange()
 await $('form').onsubmit({preventDefault(){}})
 assert.strictEqual($('mass').disabled,true)
 assert.deepStrictEqual(Object.keys(calls.at(-1).request).sort(),['budget','comfort','road','speed'])
 console.log('R7 UI transitions and export links passed')
})()
