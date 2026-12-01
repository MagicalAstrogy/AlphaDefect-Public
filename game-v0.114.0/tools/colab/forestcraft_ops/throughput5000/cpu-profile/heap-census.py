"""Capture retained managed object types from one aged and one recent Forestcraft simulator."""
import concurrent.futures,hashlib,io,json,sys,tarfile,time
from pathlib import Path
d=Path(__file__).resolve().parent;c=d.parents[1];sys.path.insert(0,str(c/'ritsu-06161'));from stage import remote,root,save
out=root/'python/runs/forestcraft_colab/performance_5000/cpu-collectors';known=json.loads((out/'gc-counter-probes.json').read_text())
tool=next((d/'heap-tools/.store').rglob('dotnet-gcdump.dll')).parent
files=[p for p in tool.rglob('*') if p.is_file()]
buf=io.BytesIO()
with tarfile.open(fileobj=buf,mode='w:gz',compresslevel=2) as tf:
 for f in files:tf.add(f,arcname=f.relative_to(tool),recursive=False)
overlay=buf.getvalue();sha=hashlib.sha256(overlay).hexdigest()
def get(node):
 pid=known[node]['pid']
 script=r"""
from pathlib import Path
import hashlib,io,json,os,subprocess,sys,tarfile,time
b=Path('/content/sv_rl');w=b/'throughput5000/simulator-heap-types';w.mkdir(parents=True,exist_ok=True)
p=Path('/proc')/str(pid);a=(p/'cmdline').read_bytes().split(bytes(1));assert b'serve' in a and any(s.endswith(b'/Sts2Headless.dll') for s in a)
native=os.readlink(p/'exe');before=(p/'stat').read_text().rsplit(') ',1)[1].split()[19]
payload=sys.stdin.buffer.read();assert hashlib.sha256(payload).hexdigest()==digest
tool=w/'tools';tool.mkdir(exist_ok=True)
with tarfile.open(fileobj=io.BytesIO(payload)) as tf:
 for m in tf.getmembers():assert m.isfile() and not Path(m.name).is_absolute() and '..' not in Path(m.name).parts
 tf.extractall(tool,filter='data')
dump=w/(str(pid)+'.gcdump');report=w/(str(pid)+'-types.txt')
assert (p/'stat').read_text().rsplit(') ',1)[1].split()[19]==before
env=dict(os.environ,DOTNET_ROOT=str(Path(native).parent),DOTNET_ROLL_FORWARD='Major',DOTNET_GCHeapHardLimit='C0000000',DOTNET_CLI_TELEMETRY_OPTOUT='1')
cmd=['nice','-n','16',native,str(tool/'dotnet-gcdump.dll')]
with (w/(str(pid)+'-collection.log')).open('wb') as f:
 cp=subprocess.run(cmd+['collect','--process-id',str(pid),'--timeout','75','--output',str(dump)],env=env,stdout=f,stderr=f,timeout=105)
if cp.returncode:raise RuntimeError('GC type census failed with exit '+str(cp.returncode))
with report.open('wb') as f:
 cp=subprocess.run(cmd+['report',str(dump)],env=env,stdout=f,stderr=subprocess.PIPE,timeout=60)
assert cp.returncode==0 and report.stat().st_size>100
print(json.dumps(dict(pid=pid,boot=Path('/proc/sys/kernel/random/boot_id').read_text().strip(),dump_bytes=dump.stat().st_size,report=report.read_text(),sampled_at=time.time())))
"""
 raw=json.loads(remote(node,f'pid={pid}\ndigest={sha!r}\n'+script,overlay,timeout=240))
 report=raw.pop('report');f=d/('heap-types-'+node+'.txt');f.write_text(report)
 save(out/('retained-heap-'+node+'.json'),dict(**raw,local_type_report=str(f)));print(node,pid,raw['dump_bytes'],report.splitlines()[:2],flush=True)
with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
 futures={pool.submit(get,node):node for node in ('sv-elf-cpu','sv-elf-cpu3')}
 for job in concurrent.futures.as_completed(futures):
  try:job.result()
  except Exception as e:print(futures[job],repr(e)[:400],flush=True)
