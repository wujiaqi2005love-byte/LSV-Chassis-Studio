const fs=require('fs'),vm=require('vm'),assert=require('assert')
const filename=process.argv[2]||'results/study/Chassis.html'
const script=fs.readFileSync(filename,'utf8').split('<script>')[1].split('</script>')[0]
const elements={}
const document={getElementById(id){return elements[id]??={value:'',setAttribute(){}}},querySelectorAll(){return []}}
const ctx=vm.createContext({document,location:{hostname:'',protocol:'file:'},assert})
vm.runInContext(script,ctx)
vm.runInContext(`
for(let key of Object.keys(db.platforms)){
 load(key)
 assert(current && ok(current) && current.front)
 assert($('detail').innerHTML.includes('导出复算输入'))
 assert($('detail').innerHTML.includes('id=save disabled'))
 $('pin').onclick()
 assert(pin)
 $('filter').value='fail';render()
 assert(current && !ok(current))
 assert(!$('detail').innerHTML.includes('id=save'))
 $('cap').value='0';render();assert(!current)
 $('reset').onclick();assert(current)
}
`,ctx)
console.log('Passed',filename)
vm.runInContext(`
if(db.audit){
 load('offroad_single')
 assert(ranked.length===26)
 $('filter').value='risk';render()
 assert(ranked.length===1 && current.id==='b8d09677bff3')
 assert($('detail').innerHTML.includes('3 / 5'))
 assert(!$('detail').innerHTML.includes('id=save'))
 $('filter').value='stable';render()
 assert(current.allPass)
 $('ack').checked=true;$('ack').onchange()
 assert(!$('save').disabled)
}
`,ctx)
