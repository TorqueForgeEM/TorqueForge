// Projects built in the browser's Python, solved and saved -> out/web_<type>.tqf: node tests/exchange.mjs <type> <section.name=value> ...
// With "back": opens the project saved by the desktop (out/desk_<type>.tqf).
import{start}from'./env.mjs';const[,,type,...edits]=process.argv;const{py,call,fs,put}=await start(edits[0]!=='back');
if(edits[0]==='back'){put(`out/desk_${type}.tqf`);const s=call('open_project');fs.writeFileSync(`out/back_${type}.json`,JSON.stringify({inputs:JSON.parse(call('inputs')),rows:s.results.rows}));console.log(type,'in the browser: current',s.results.current,'outdated',s.status.outdated,'open',s.status.solutions);process.exit()}
call('set_type',{type_id:type});for(const e of edits){const[k,v]=e.split('='),[section,name]=k.split('.');call('edit',{section,name,value:JSON.parse(v)})}
const y=call('sync');console.log(type,y.status.check,y.status.solutions);const r=call('run',{inputs:call('inputs'),processes:1});
fs.writeFileSync(`out/solved_${type}.tqf`,py.FS.readFile('/tmp/out.tqf'));put(`out/solved_${type}.tqf`);call('take_results');call('save');
fs.writeFileSync(`out/web_${type}.tqf`,py.FS.readFile('/tmp/out.tqf'));fs.writeFileSync(`out/web_${type}.json`,JSON.stringify({inputs:JSON.parse(call('inputs')),rows:call('results').rows}));console.log(r.seconds.toFixed(1),'s');
