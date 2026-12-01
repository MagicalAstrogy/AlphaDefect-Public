import concurrent.futures,hashlib,io,json,os,sys,tarfile,time
from pathlib import Path
d=Path(__file__).resolve().parent;c=d.parents[1];sys.path.insert(0,str(c/'ritsu-06161'))
from stage import remote,root,save
report=root/'python/runs/forestcraft_colab/performance_5000/cpu-collectors';rec=json.loads((report/'fleet-native-memory.json').read_text())
files={q.name:q.read_bytes() for q in (d/'counter-capture/bin/Release/net9.0').iterdir() if q.suffix in ('.dll','.json')}
assert 'CounterCapture.dll' in files
buf=io.BytesIO()
with tarfile.open(fileobj=buf,mode='w:gz',compresslevel=2) as tf:
 for filename,raw in files.items():
  entry=tarfile.TarInfo(filename);entry.size=len(raw);tf.addfile(entry,io.BytesIO(raw))
payload=buf.getvalue();hs={n:hashlib.sha256(v).hexdigest() for n,v in files.items()}
def take(n):
 v=rec[n];mean=v['median_private_mib'];chosen=min(v['engines'],key=lambda x:abs(x['private_mib']-mean))
 context=dict(pid=chosen['pid'],hashes=hs,node=n)
 script=r"""
from pathlib import Path
import hashlib,io,json,os,subprocess,sys,tarfile
b=Path('/content/sv_rl');w=b/'throughput5000/native-runtime-counters';w.mkdir(parents=True,exist_ok=True)
proc=Path('/proc')/str(pid);argv=proc.joinpath('cmdline').read_bytes().split(bytes(1));assert b'serve' in argv and any(x.endswith(b'/Sts2Headless.dll') for x in argv)
with tarfile.open(fileobj=io.BytesIO(sys.stdin.buffer.read())) as tf:
 assert set(tf.getnames())==set(hashes)
 for name,h in hashes.items():
  data=tf.extractfile(name).read();assert hashlib.sha256(data).hexdigest()==h
  f=w/name;tmp=f.with_suffix('.incoming');tmp.write_bytes(data);os.replace(tmp,f)
host=os.readlink(proc/'exe');result=w/(str(pid)+'.nettrace')
env=dict(os.environ,DOTNET_ROOT=str(Path(host).parent))
completed=subprocess.run(['nice','-n','15',host,str(w/'CounterCapture.dll'),str(pid),str(result)],capture_output=True,timeout=45,env=env)
if completed.returncode:raise RuntimeError(completed.stderr.decode(errors='replace')[-360:])
assert result.stat().st_size<2_000_000
sys.stdout.buffer.write(result.read_bytes())
"""
 raw=remote(n,'\n'.join(k+'='+repr(v) for k,v in context.items())+'\n'+script,payload,timeout=70)
 assert len(raw)>512;dest=d/('counters-'+n+'.nettrace');dest.write_bytes(raw)
 return n,dict(pid=chosen['pid'],native=chosen,sha256=hashlib.sha256(raw).hexdigest(),bytes=len(raw),at=time.time())
with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:result=dict(pool.map(take,['sv-elf-cpu','sv-elf-cpu3']))
save(report/'gc-counter-probes.json',result);print({k:v['bytes'] for k,v in result.items()})
