const fs=require('fs'),vm=require('vm'),assert=require('assert'),zlib=require('zlib')
const code=fs.readFileSync('results/inverse/Inverse.html','utf8').split('<script>')[1].split('</script>')[0]
const nodes={},download={}
const document={getElementById:k=>nodes[k]??={value:'',elements:[]},querySelectorAll:()=>[],createElement:()=>({click(){download[this.download]=this.href}})}
const ctx=vm.createContext({document,location:{hostname:''},assert,Blob,URL:{createObjectURL:b=>b},setTimeout(){},Uint8Array,atob,DecompressionStream,Response})
vm.runInContext(code,ctx)
vm.runInContext(`
for(let pid of Object.keys(db.presets)){
 $('platform').value=pid;choosePreset();assert(!changed());assert(selected.ok)
 assert.equal(view.length,d.selected.length)
 assert.equal(view[0].id,d.selected[0])
 assert($('detail').innerHTML.includes('弹簧刚度'))
 tab='all';render();assert.equal(view.length,40)
 $('mass').value=1000;mark();assert($('report').disabled);assert($('drive').disabled)
 $('reset').onclick();assert(!$('report').disabled)
}
$('platform').value='golf_cart';choosePreset();$('report').onclick();$('csv').onclick()
$('form').onsubmit({preventDefault(){}})
`,ctx)
;(async()=>{
 await nodes.drive.onclick()
 assert((await download['R5-golf_cart-Report.html'].text()).includes('底盘逆向设计对比'))
 assert((await download['R5-golf_cart-Designs.csv'].text()).trim().split('\n').length===42)
 assert.equal(JSON.parse(await download['R5-golf_cart.json'].text()).mass,500)
 assert.equal(await download['R5-golf_cart-Drive.html'].text(),fs.readFileSync('results/inverse/golf_cart/Drive.html','utf8'))
 console.log('R5 workbench UI logic and four export formats passed')
})().catch(e=>{console.error(e);process.exitCode=1})
