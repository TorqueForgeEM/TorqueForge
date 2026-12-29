// The page's Python (editor and solver in one) in Node, the field solver in the same thread.
import fs from 'fs';import path from 'path';import vm from 'vm';import{pathToFileURL}from'url';import{createRequire}from'module';
globalThis.require=createRequire(import.meta.url);globalThis.__dirname=process.cwd();globalThis.__filename='x';
export const d='web/';
export async function start(withSolver=true){
  let out;if(withSolver){const files={'tfcore.js':fs.readFileSync(d+'tfcore.js','utf8'),'tfcore.wasm':new WebAssembly.Module(fs.readFileSync(d+'tfcore.wasm'))};
    vm.runInThisContext(fs.readFileSync(d+'tfcore_box.js','utf8'));const own=new TfBox(files);globalThis.workerPost=(k,b)=>{out=own.exec(b)};{const o=new TfBox(files);globalThis.tfExec=(b)=>o.exec(b)}
    globalThis.workerWait=()=>out;}
  globalThis.workerCount=withSolver?1:0;globalThis.runCancelled=()=>0;globalThis.runProgress=()=>{};
  const{loadPyodide}=await import(pathToFileURL(path.resolve(d+'pyodide/pyodide.mjs')));
  const py=await loadPyodide({indexURL:path.resolve(d+'pyodide')+path.sep});await py.loadPackage(['numpy','scipy','shapely','matplotlib','cryptography'],{messageCallback(){}});
  py.FS.mkdirTree('/app');for(const f of['torqueforge.zip','solver_shim.py','own_shim.py','setup.py','reference.json','ui_fields.py','qt_stub.py','speed.py'])py.FS.writeFile('/app/'+f,fs.readFileSync(d+f));
  py.runPython(fs.readFileSync(d+'setup.py','utf8'));py.runPython(fs.readFileSync(d+'ui_backend.py','utf8'));const c=py.globals.get('call');
  const call=(n,a={})=>{const t=performance.now(),r=JSON.parse(c(n,JSON.stringify(a)));call.ms=performance.now()-t;if(r.error!==undefined)throw Error(n+': '+r.error);return r.ok};
  return{py,call,fs,bin:()=>py.FS.readFile('/tmp/out.bin'),put:(f)=>py.FS.writeFile('/tmp/in.tqf',fs.readFileSync(f))};
}
