const fs=require('fs'),vm=require('vm'),assert=require('assert')
const source=fs.readFileSync(process.argv[2],'utf8').split('<script>')[1].split('</script>')[0]
const nodes={}
const document={getElementById(id){return nodes[id]??={value:id==='mode'?'all':id==='sort'?'ride':'',setAttribute(){}}},querySelectorAll(){return []}}
const ctx=vm.createContext({document,assert})
vm.runInContext(source,ctx)
vm.runInContext(`
assert.equal(shown.length,16)
assert.equal(items.filter(ok).length,11)
assert.equal(items.filter(p=>p.front).length,8)
assert($('detail').innerHTML.includes('id="export"'))
$('pin').onclick();assert(pin!==base)
$('mode').value='fail';render();assert.equal(shown.length,5)
assert(!$('detail').innerHTML.includes('id="export"'))
$('cap').value='500';render();assert.equal(shown.length,0)
$('cap').value='';$('mode').value='front';render();assert.equal(shown.length,8)
assert(cal.after < cal.before)
`,ctx)
console.log('Catalogue logic checks passed')
