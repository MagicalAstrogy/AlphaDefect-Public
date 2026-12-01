import hashlib,importlib,io,json,os,re,sys,tarfile,time
from pathlib import Path
d=Path(__file__).resolve().parent;c=d.parents[1];sys.path.insert(0,str(c/'ritsu-06161'));from stage import remote,root,save
out=root/'python/runs/forestcraft_colab/performance_5000/native-identity'
base=json.loads((out/'gce-on-cpu.json').read_text());app=d/'managed-map/bin/Release/net9.0/ManagedMap.dll'
payload=app.read_bytes();pids=[i['pid'] for i in base['workers']]
s=r"""
from pathlib import Path
import bisect,collections,hashlib,json,os,re,subprocess,sys
w=Path('/content/sv_rl/throughput5000/perf-identity')
payload=sys.stdin.buffer.read();assert hashlib.sha256(payload).hexdigest()==digest
m=w/'ManagedMap.dll';temp=m.with_suffix('.next');temp.write_bytes(payload);os.replace(temp,m)
def resolve(pid):
 p=Path('/proc')/str(pid);a=(p/'cmdline').read_bytes().split(bytes(1));assert b'serve' in a and any(b'/native-555cd56108db/' in x for x in a)
 d=w/str(pid);native=os.readlink(p/'exe')
 with (d/'map.log').open('wb') as log:subprocess.run(['nice','-n','12',native,str(m),str(pid),str(d),'perfmap'],env=dict(os.environ,DOTNET_ROOT=str(Path(native).parent)),stdout=log,stderr=log,check=True,timeout=30)
 by={}
 for line in (d/'methods.tsv').read_text(errors='replace').splitlines():
  addr,size,name=line.split('\t',2);by[int(addr,16)]=(int(size),name)
 initial=len(by);jit=0
 for line in (d/'runtime-perf.map').read_text(errors='replace').splitlines():
  fields=line.split(maxsplit=2)
  if len(fields)!=3:continue
  try:start=int(fields[0],16);size=int(fields[1],16)
  except ValueError:continue
  if size<1:continue
  name=fields[2]
  if start not in by:jit+=1
  by[start]=(size,name)
 starts=sorted(by)
 def lookup(ip,raw,mod):
  i=bisect.bisect_right(starts,ip)-1
  if i>=0 and ip<starts[i]+by[starts[i]][0]:return by[starts[i]][1]
  return (Path(mod).name or mod)+'!'+raw
 stacks=[];frames=[];fmt=re.compile(r'^\s*([0-9a-fA-F]+)\s+(.+?)\s+\((.*?)\)\s*$')
 for l in (d/'stacks.txt').read_text(errors='replace').splitlines():
  if not l.strip():
   if frames:stacks.append(frames);frames=[]
   continue
  x=fmt.match(l)
  if x:frames.append(lookup(int(x[1],16),x[2],x[3]))
 if frames:stacks.append(frames)
 leaf=collections.Counter();inc=collections.Counter();pairs=collections.Counter();runtime=collections.Counter();sections=collections.Counter();inclusive_phase=collections.defaultdict(collections.Counter)
 for stack in stacks:
  st=next((tag for tag,sub in [('encode','Observation.EncodeBody'),('simulation','RunSession.Choose'),('candidate','RunSession.GetDecision'),('reset','RunSession.Begin'),('protocol','Server.Run')] if any(sub in n.replace(':','.') for n in stack)),'other')
  sections[st]+=1;leaf[stack[0]]+=1;inc.update(set(stack));pairs[' <- '.join(stack[:4])]+=1;inclusive_phase[st].update(set(stack))
  if stack[0].startswith('libcoreclr'):
   closest=next((n for n in stack if not n.endswith('![unknown]') and 'coreclr' not in n),stack[0]);runtime[closest]+=1
 return dict(pid=pid,samples=len(stacks),rundown_ranges=initial,additional_ranges=jit,map_bytes=(d/'runtime-perf.map').stat().st_size,
  phases=sections,unknown_leaf_fraction=sum(v for k,v in leaf.items() if '[unknown]' in k)/len(stacks),
  leaves=dict(leaf.most_common(140)),inclusive=dict(inc.most_common(180)),top_stacks=dict(pairs.most_common(100)),runtime_callers=dict(runtime.most_common(30)),
  phase_hot={k:dict(v.most_common(75)) for k,v in inclusive_phase.items()})
print(json.dumps(dict(workers=[resolve(pid) for pid in pids])))
"""
result=json.loads(remote('gce','pids='+repr(pids)+'\ndigest='+repr(hashlib.sha256(payload).hexdigest())+'\n'+s,payload,timeout=95))
result['native']=base['native'];result['collector']=base['collector'];result['sampled_at']=base['verified_at'];save(out/'gce-on-cpu-symbols.json',result)
for v in result['workers']:print(v['pid'],v['map_bytes'],v['additional_ranges'],v['unknown_leaf_fraction'],str(list(v['leaves'].items())[:5])[:720],flush=True)
