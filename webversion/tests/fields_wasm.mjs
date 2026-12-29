// Every field view of out/ref.tqf in WebAssembly -> out/fields_wasm.npz (compared by fields_compare.py), and the time per picture
import{start}from'./env.mjs';const{py,call,fs,bin,put}=await start(false);put('out/ref.tqf');
let s=call('open_project');console.log('open',call.ms|0,'ms, revision',s.results.rev);
py.runPython(`
import numpy as np, json
OUT={}
def keep(name, meta, data):
    g=lambda k: np.frombuffer(data, meta["arrays"][k][2], meta["arrays"][k][1], meta["arrays"][k][0]).astype(float)
    OUT[name]=np.r_[g("values"), g("nodes")]`);
const keep=(n,m)=>{globalThis.META=JSON.stringify(m);globalThis.NAME=n;py.runPython('import js;keep(js.NAME, json.loads(js.META), open("/tmp/out.bin","rb").read())')};
let first=call('field',{});console.log('first picture',call.ms|0,'ms');const times={};
for(const v of first.views)for(const full of[0,1]){const m0=call('field',{view:v,full}),qs=m0.quantities.map(q=>q[0]);
  if(!v.includes('Rotation'))keep(`${v}||${full}`,m0);
  for(const q of['B','H','A','J','B_mean','B_max','demag_field'])if(qs.includes(q)){const m=call('field',{view:v,quantity:q,full,position:v.includes('Rotation')?5:0});(times[full]??=[]).push(call.ms);keep(`${v}|${q}|${full}`,m)}}
for(const k in times)console.log(k==1?'full machine':'sector','on average',(times[k].reduce((a,b)=>a+b)/times[k].length)|0,'ms, at most',Math.max(...times[k])|0);
let t=performance.now();for(let k=10;k<20;k++)call('field',{view:first.views[1],quantity:'B',position:k});console.log('animation, per picture',((performance.now()-t)/10)|0,'ms',(bin().length/1024)|0,'KB');
const names=call('graphs').names,slow=[];for(const n of names){try{call('graph',{name:n});slow.push([call.ms|0,n])}catch(e){console.log('ERROR',e.message)}}
console.log(names.length,'graphs, slowest',slow.sort((a,b)=>b[0]-a[0]).slice(0,4));
for(const k of['xlsx','csv']){const r=call('export',{kind:k});fs.writeFileSync('out/'+r.name,bin());console.log(r.name,call.ms|0,'ms',(bin().length/1024)|0,'KB')}
py.runPython('np.savez("/tmp/o.npz",**OUT)');fs.writeFileSync('out/fields_wasm.npz',py.FS.readFile('/tmp/o.npz'));
