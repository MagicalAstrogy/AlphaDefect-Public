import bisect,collections,hashlib,io,json,os,re,subprocess,sys,tarfile,time
from pathlib import Path
d=Path(__file__).resolve().parent;c=d.parents[1];sys.path.insert(0,str(c/'ritsu-06161'));from stage import remote,root,save
out=root/'python/runs/forestcraft_colab/performance_5000/native-identity';original=json.loads((out/'gce-on-cpu.json').read_text());pids=[s['pid'] for s in original['workers']]
suffixes=('stacks.txt','methods.tsv','runtime-perf.map','process-maps.txt');inputs=d/'perf-inputs'
if not all((inputs/str(p)/n).exists() for p in pids for n in suffixes):
 script=r"""
import io,os,sys,tarfile
from pathlib import Path
w=Path('/content/sv_rl/throughput5000/perf-identity')
with tarfile.open(fileobj=sys.stdout.buffer,mode='w|gz',compresslevel=3) as tf:
 for pid in pids:
  p=Path('/proc')/str(pid);args=(p/'cmdline').read_bytes().split(bytes(1));assert b'serve' in args and any(b'/native-555cd56108db/' in x for x in args)
  for n in suffixes:
   f=p/'maps' if n=='process-maps.txt' else w/str(pid)/n
   raw=f.read_bytes();meta=tarfile.TarInfo(str(pid)+'/'+n);meta.size=len(raw);tf.addfile(meta,io.BytesIO(raw))
"""
 raw=remote('gce','pids='+repr(pids)+'\nsuffixes='+repr(suffixes)+'\n'+script,timeout=80)
 with tarfile.open(fileobj=io.BytesIO(raw)) as tf:
  assert set(tf.getnames())=={str(p)+'/'+n for p in pids for n in suffixes};tf.extractall(inputs,filter='data')
while not (d/'r2r-layouts/manifest.json').exists():time.sleep(1)
layouts=json.loads((d/'r2r-layouts/manifest.json').read_text())
def idx(values):
 keys=sorted(values);return (keys,[values[k] for k in keys])
def lookup(table,addr):
 keys,vals=table;i=bisect.bisect_right(keys,addr)-1
 if i>=0 and addr<keys[i]+vals[i][0]:return vals[i][1]
native={}
classify=lambda s:s.replace('::','.').replace('_','.')
for name,proof in layouts.items():
 assert proof['primary']==proof['with_symbols']
 entries={}
 with Path(proof['maps'][0]).open() as f:
  for l in f:
   if not l.rstrip().endswith('(MethodWithGCInfo)'):continue
   m=re.match(r'(0x[\da-fA-F]+)\s*\|\s*(0x[\da-fA-F]+)\s*\|[^|]*\|[^|]*\|\s*(.*?)\s+\(MethodWithGCInfo\)',l)
   if m:entries[int(m[1],16)]=(int(m[2],16),name+'!'+m[3])
 native[name]=(idx(entries),[(q['start'],q['size'],q['rva']) for q in proof['original_sections'].values()])
libs={}
rt=d.parent/'optimized-v2/extracted/dotnet/shared/Microsoft.NETCore.App/9.0.23'
def build_id(p):
 return re.search(r'Build ID: (\w+)',subprocess.check_output(['readelf','-n',str(p)],text=True,stderr=subprocess.DEVNULL))[1]
for name in ('libcoreclr.so','libclrjit.so'):
 dbg=d/'runtime-symbols'/(name+'.dbg');assert build_id(dbg)==build_id(rt/name)
 ranges={}
 nm=subprocess.run(['nm','-C','-S','-n','--defined-only',str(dbg)],capture_output=True,text=True,check=True)
 for line in nm.stdout.splitlines():
  m=re.match(r'(\w+)\s+(\w+)\s+[tTwW]\s+(.*)',line)
  if m:ranges[int(m[1],16)]=(int(m[2],16),name+'!'+m[3])
 segs=[]
 for line in subprocess.check_output(['readelf','-Wl',str(rt/name)],text=True).splitlines():
  z=line.split()
  if z[:1]==['LOAD']:segs.append((int(z[1],16),int(z[4],16),int(z[2],16)))
 libs[name]=(idx(ranges),segs)
res=[]
for pid in pids:
 p=inputs/str(pid);jit={}
 for l in (p/'methods.tsv').read_text().splitlines():
  a,size,name=l.split('\t',2);jit[int(a,16)]=(int(size),name)
 for l in (p/'runtime-perf.map').read_text().splitlines():
  vals=l.split(maxsplit=2)
  if len(vals)==3:
   a,size,name=vals
   try:x,z=int(a,16),int(size,16)
   except ValueError:continue
   if z:jit[x]=(z,name)
 jidx=idx(jit)
 regions={}
 for l in (p/'process-maps.txt').read_text().splitlines():
  z=l.split(maxsplit=5);a,b=(int(i,16) for i in z[0].split('-'));regions[a]=(b-a,(a,int(z[2],16),Path(z[5]).name if len(z)>5 else ''))
 maps=idx(regions)
 def sym(ip,raw,dso):
  result=lookup(jidx,ip)
  if result:return result
  seg=lookup(maps,ip);name=Path(dso).name
  if seg:
   start,off,region=seg;off=off+ip-start;name=region or name
   module=native.get(name) or libs.get(name)
   if module:
    table,parts=module
    for a,size,v in parts:
     if a<=off<a+size:
      resolved=lookup(table,v+off-a)
      if resolved:return resolved
  return name+'!'+raw
 leaves=collections.Counter();inc=collections.Counter();sub=collections.defaultdict(collections.Counter);stages=collections.Counter();paths=collections.Counter();cpu=collections.Counter();unknown=collections.Counter()
 def counts(frame):
  if not frame:return
  phase=next((k for k,t in [('encode','Observation.EncodeBody'),('simulation','RunSession.Choose'),('candidates','RunSession.GetDecision'),('reset','RunSession.Begin'),('protocol','Server.Run')] if any(t in classify(n) for n in frame)),'other')
  stages[phase]+=1;leaves[frame[0]]+=1;inc.update(set(frame));sub[phase].update(set(frame));paths[' <- '.join(frame[:5])]+=1
  if frame[0].endswith('![unknown]'):unknown[frame[0]]+=1
  for k in ('ModelCapabilityHookListeners','IterateHookListeners','CastHelpers','ConditionalWeakTable','libclrjit','gc.heap','GCHeap','ModifyDamageInternal','GetOwnerCandidates','ModifyEnergyCost','GetPower','MemoryManager','System.Linq','Array.Copy','Contains','GetOwnerHookCapabilities','ModelCapabilitySet'):
   if any(k.lower() in classify(n).lower() for n in frame):cpu[k]+=1
 stack=[]
 for l in (p/'stacks.txt').read_text().splitlines():
  if not l.strip():counts(stack);stack=[];continue
  m=re.match(r'^\s*([0-9a-fA-F]+)\s+(.+?)\s+\((.*?)\)\s*$',l)
  if m:stack.append(sym(int(m[1],16),m[2],m[3]))
 counts(stack);n=sum(stages.values());assert n==next(a['samples'] for a in original['workers'] if a['pid']==pid)
 res.append(dict(pid=pid,samples=n,unknown=sum(unknown.values()),unresolved=dict(unknown),phases=dict(stages),key_inclusive=dict(cpu),leaves=dict(leaves.most_common(150)),inclusive=dict(inc.most_common(180)),phase_hot={k:dict(v.most_common(75)) for k,v in sub.items()},hot_stacks=dict(paths.most_common(90))))
report=dict(native=original['native'],method='199 Hz process-scoped user CPU samples, live CLR JIT/perf map, byte-identical R2R --map builds and matching build-ID Microsoft native runtime symbols.',dlls={n:v['primary'] for n,v in layouts.items()},runtime_build_ids={n:build_id(rt/n) for n in libs},roles=res,source=original['verified_at'])
save(out/'gce-on-cpu-resolved.json',report)
for a in res:print(a['pid'],a['samples'],a['unknown'],a['phases'],a['key_inclusive'],flush=True)
