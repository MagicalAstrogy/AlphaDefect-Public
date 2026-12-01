"""Sample only two verified native collectors, resolve JIT/R2R addresses from their own CLR rundown."""
import bisect,collections,concurrent.futures,hashlib,io,json,os,re,subprocess,sys,tarfile,time
from pathlib import Path
d=Path(__file__).resolve().parent;c=d.parents[1];sys.path.insert(0,str(c/'ritsu-06161'));from stage import remote,root,save
out=root/'python/runs/forestcraft_colab/performance_5000/native-identity'
while not (out/'rolling/gce/apply-accepted.json').is_file():time.sleep(8)
stage=json.loads((d/'release-identity/manifest.json').read_text());dll_sha=next(v for k,v in stage['files'].items() if k.endswith('/Sts2Headless.dll'))
folder=d/'managed-map/bin/Release/net9.0';files={f.name:f.read_bytes() for f in folder.iterdir() if f.suffix in ('.dll','.json')}
buf=io.BytesIO()
with tarfile.open(fileobj=buf,mode='w:gz',compresslevel=2) as tf:
 for n,binary in files.items():
  i=tarfile.TarInfo(n);i.size=len(binary);tf.addfile(i,io.BytesIO(binary))
params=dict(expected={n:hashlib.sha256(b).hexdigest() for n,b in files.items()},dll_sha=dll_sha)
code=r"""
from pathlib import Path
import bisect,collections,concurrent.futures,hashlib,io,json,os,re,subprocess,sys,tarfile,time
w=Path('/content/sv_rl/throughput5000/perf-identity');w.mkdir(parents=True,exist_ok=True)
if (w/'result.json').is_file():print((w/'result.json').read_text());sys.exit()
parent=int(subprocess.check_output(['systemctl','show','forestcraft-gce-collector','-p','MainPID','--value']))
assert b'500' in Path('/proc',str(parent),'cmdline').read_bytes().split(bytes(1))
with tarfile.open(fileobj=io.BytesIO(sys.stdin.buffer.read())) as tf:
 assert set(tf.getnames())==set(expected)
 for n,h in expected.items():
  raw=tf.extractfile(n).read();assert hashlib.sha256(raw).hexdigest()==h;(w/n).write_bytes(raw)
family=collections.defaultdict(list)
hz=os.sysconf('SC_CLK_TCK')
for p in Path('/proc').glob('[0-9]*'):
 try:
  if (p/'comm').read_text().strip()!='dotnet':continue
  a=[os.fsdecode(x) for x in (p/'cmdline').read_bytes().split(bytes(1)) if x]
  if 'serve' not in a:continue
  dll=next(x for x in a if x.endswith('Sts2Headless.dll'))
  if hashlib.sha256(Path(dll).read_bytes()).hexdigest()!=dll_sha:continue
  fields=(p/'stat').read_text().rsplit(') ',1)[1].split()
  owner=int(fields[1]);q=owner
  while q>1 and q!=parent:q=int(Path('/proc',str(q),'stat').read_text().rsplit(') ',1)[1].split()[1])
  if q==parent:family[owner].append((int(p.name),int(fields[19])/hz))
 except (OSError,ValueError,IndexError,StopIteration):pass
assert len(family)==3 and all(len(v)==10 for v in family.values())
group=sorted(family[min(family)]);selected=(group[1],group[-2])
def run(item):
 pid,born=item;p=Path('/proc')/str(pid);d=w/str(pid);d.mkdir(exist_ok=True)
 age=float(Path('/proc/uptime').read_text().split()[0])-born
 if age<180:time.sleep(180-age)
 assert int((p/'stat').read_text().rsplit(') ',1)[1].split()[19])/hz==born
 def cpu():
  fields=(p/'stat').read_text().rsplit(') ',1)[1].split();return (int(fields[11])+int(fields[12]))/hz
 ct=cpu();t=time.monotonic()
 with (d/'record.log').open('wb') as log:
  subprocess.run(['sudo','-n','/usr/bin/perf','record','-q','-F','199','-e','cpu-clock:u','--call-graph','fp','-p',str(pid),'-o',str(d/'perf.data'),'--','sleep','35'],
   check=True,stdout=log,stderr=log,timeout=55)
 seconds=time.monotonic()-t;elapsed_cpu=cpu()-ct;dotnet=os.readlink(p/'exe')
 with (d/'symbols.log').open('wb') as log:
  subprocess.run(['nice','-n','14',dotnet,str(w/'ManagedMap.dll'),str(pid),str(d)],env=dict(os.environ,DOTNET_ROOT=str(Path(dotnet).parent)),stdout=log,stderr=log,check=True,timeout=90)
 with (d/'stacks.txt').open('wb') as f:
  sub=subprocess.run(['sudo','-n','/usr/bin/perf','script','-i',str(d/'perf.data'),'-F','ip,sym,dso'],stdout=f,stderr=subprocess.PIPE,timeout=50,check=True)
 idx=[];names=[]
 for line in (d/'methods.tsv').read_text(errors='replace').splitlines():
  addr,size,name=line.split('\t',2);idx.append(int(addr,16));names.append((int(size),name))
 assert len(idx)>500
 def symbol(ip,original,mod):
  i=bisect.bisect_right(idx,ip)-1
  if i>=0 and ip<idx[i]+names[i][0]:return names[i][1]
  return (Path(mod).name or mod)+'!'+original
 stacks=[];frame=[];pattern=re.compile(r'^\s*([0-9a-fA-F]+)\s+(.+?)\s+\((.*?)\)\s*$')
 for line in (d/'stacks.txt').read_text(errors='replace').splitlines():
  if not line.strip():
   if frame:stacks.append(frame);frame=[]
   continue
  m=pattern.match(line)
  if m:frame.append(symbol(int(m[1],16),m[2],m[3]))
 if frame:stacks.append(frame)
 assert len(stacks)>100
 leaf=collections.Counter();inc=collections.Counter();stages=collections.Counter();chain=collections.Counter();special=collections.Counter()
 for stack in stacks:
  stage='other'
  for label,term in [('observation','Observation.EncodeBody'),('simulation','RunSession.Choose'),('candidate','RunSession.GetDecision'),('reset','RunSession.Begin'),('protocol','Server.Run')]:
   if any(term in x for x in stack):stage=label;break
  stages[stage]+=1;leaf[stack[0]]+=1;inc.update(set(stack));chain[' <- '.join(stack[:4])]+=1
  if any('libcoreclr.so!' in x for x in stack[:2]):
   nearest=next((x for x in stack if any(x.startswith(n+'!') for n in ('Sts2Headless','sts2','shadowversebydmod','STS2-RitsuLib.Runtime','MinionLib'))),stack[0]);special[nearest]+=1
 return dict(pid=pid,age_at_start=age,seconds=seconds,process_cpu_s=elapsed_cpu,expected_native=dll_sha,samples=len(stacks),symbol_ranges=len(idx),
  mean_stack_frames=sum(map(len,stacks))/len(stacks),phase=dict(stages),leaf=dict(leaf.most_common(130)),inclusive=dict(inc.most_common(170)),
  hottest_stacks=dict(chain.most_common(80)),native_runtime_caller=dict(special.most_common(40)),
  unknown_leaf_fraction=sum(v for k,v in leaf.items() if '[unknown]' in k)/len(stacks))
with concurrent.futures.ThreadPoolExecutor(2) as pool:results=list(pool.map(run,selected))
result=dict(node='gce',collector=parent,actor=min(family),native=dll_sha,verified_at=time.time(),workers=results,method='per-process user-space CPU-clock sampling at 199Hz with native frame pointers and CLR rundown address intervals')
(w/'result.json').write_text(json.dumps(result));print(json.dumps(result))
"""
row=json.loads(remote('gce','\n'.join(k+'='+repr(v) for k,v in params.items())+'\n'+code,buf.getvalue(),timeout=300))
save(out/'gce-on-cpu.json',row)
print([(w['pid'],w['samples'],round(w['process_cpu_s'],2),w['phase'],list(w['leaf'].items())[:4]) for w in row['workers']],flush=True)
