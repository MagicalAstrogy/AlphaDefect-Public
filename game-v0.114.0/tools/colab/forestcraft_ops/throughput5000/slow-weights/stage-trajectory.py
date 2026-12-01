"""Stage the compatible collector separately on AWS and verify the original learner decoder."""
import hashlib
import io
import json
import sys
import tarfile
import time
from pathlib import Path

d=Path(__file__).resolve().parent;t=d.parent;c=t.parent
sys.path.insert(0,str(c/"ritsu-06161"));from stage import remote,root,save
p=root/"python/runs/forestcraft_colab/performance_5000"
assert "26 passed" in (d/"trajectory-compat-tests.log").read_text()
assert (p/"weight-slow-clients/compatible-trajectories.json").is_file()
while not (p/"hardware/t4-before.json").exists() and not (p/"collector-t4/candidate-release.json").exists():time.sleep(12)
defs=["python/sts2rl/bridge.py","tools/remote/remote_actors.py"]
base=t/"cpu-profile/release-identity/extracted/game-v0.114.0"
sha=lambda data:hashlib.sha256(data).hexdigest()
before={q:sha((base/q).read_bytes()) for q in defs}
files={q:(root/q).read_bytes() for q in defs}
files.update({"fixtures/"+f.name:f.read_bytes() for f in sorted((t/"corpus").glob("trajectory-*.bin"))})
assert len(files)==34
hashes={q:sha(x) for q,x in files.items()};profile=sha(json.dumps(hashes,sort_keys=True).encode())
buf=io.BytesIO()
with tarfile.open(fileobj=buf,mode="w:gz",compresslevel=1) as tf:
    for q,x in files.items():
        info=tarfile.TarInfo(q);info.size=len(x);tf.addfile(info,io.BytesIO(x))
smoke = '''
import hashlib,importlib.util,json,os,statistics,struct,sys,time,zlib
from pathlib import Path
stage,old,new=map(Path,sys.argv[1:])
sys.path.insert(0,str(new/"python"))
import sts2rl.bridge as latest
spec=importlib.util.spec_from_file_location("sts2rl.previous_codec",old/"python/sts2rl/bridge.py")
legacy=importlib.util.module_from_spec(spec);spec.loader.exec_module(legacy)
def split(data):
 assert data[:4]==b"SLS2"
 hl,pl=struct.unpack_from("<QQ",data,4);assert 20+hl+pl==len(data)
 return data[20:20+hl],data[20+hl:]
passes={1:[],6:[]};decisions=0
for i in range(5):
 timing={1:[0,0],6:[0,0]}
 for f in sorted((stage/"fixtures").glob("*.bin")):
  orig=f.read_bytes();h,p=split(orig);item=legacy.decode(h,p)
  if i==0:decisions+=item[2]["len"]
  oldwire=legacy.encode(item);oh,op=split(oldwire)
  assert oh==h and zlib.decompress(op)==zlib.decompress(p)
  for k in ((1,6) if i%2==0 else (6,1)):
   start=time.thread_time_ns();wire=latest.encode(item,compression_level=k)
   timing[k][0]+=(time.thread_time_ns()-start)/1e9;timing[k][1]+=len(wire)
   nh,np=split(wire);assert nh==oh and zlib.decompress(np)==zlib.decompress(op)
   recovered=legacy.decode(nh,np)
   assert legacy.encode(recovered)==oldwire
 for k in timing:passes[k].append(timing[k])
print(json.dumps(dict(profile=stage.name,source=str(old),candidate=str(new),frame_count=len(list((stage/"fixtures").glob("*.bin"))),
 decisions=decisions,version=zlib.ZLIB_RUNTIME_VERSION,passes=passes,
 median_encode_cpu_s={k:statistics.median(v[0] for v in passes[k]) for k in passes},
 wire={k:passes[k][0][1] for k in passes},exact_header_and_decoded_array_bytes=True)))
'''
script='''
import fcntl,hashlib,io,json,os,shutil,subprocess,sys,tarfile,tempfile,time
from pathlib import Path
b=Path("/content/sv_rl");assert Path("/proc/sys/kernel/random/boot_id").read_text().strip()==boot
w=b/"throughput5000"/("trajectory-"+profile[:12]);w.mkdir(parents=True,exist_ok=True);f=(w/"stage.lock").open("a");fcntl.flock(f,fcntl.LOCK_EX)
record=w/"verified.json"
if record.exists():print(record.read_text());sys.exit()
pid=int(subprocess.check_output(["systemctl","show","forestcraft-aws-collector","-p","MainPID","--value"]))
pr=Path("/proc")/str(pid);args=[os.fsdecode(x) for x in (pr/"cmdline").read_bytes().split(bytes(1)) if x]
entry=next(Path(x) for x in args if x.endswith("/remote_actors.py"))
base=entry.parents[2];assert base.is_relative_to(b) and args[args.index("--rank0")+1]=="600"
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
assert all(sha(base/q)==v for q,v in before.items())
temp=Path(tempfile.mkdtemp(dir=w));dest=temp/"game-v0.114.0"
shutil.copytree(base,dest,copy_function=os.link,symlinks=True,ignore=shutil.ignore_patterns("__pycache__","*.pyc"))
with tarfile.open(fileobj=io.BytesIO(sys.stdin.buffer.read())) as tf:
 assert set(tf.getnames())==set(hashes)
 for q in tf.getnames():
  raw=tf.extractfile(q).read();assert hashlib.sha256(raw).hexdigest()==hashes[q]
  target=(dest if q in before else w)/q;target.parent.mkdir(parents=True,exist_ok=True)
  tmp=target.with_suffix(".pending");tmp.write_bytes(raw)
  if q in before:tmp.chmod((base/q).stat().st_mode&0o777)
  os.replace(tmp,target)
release=w/"release"
if not release.exists():os.rename(temp,release)
else:shutil.rmtree(temp)
dest=release/"game-v0.114.0"
sources=sorted(p.relative_to(base) for p in base.rglob("*.py") if p.is_file())
assert set(sources)=={p.relative_to(dest) for p in dest.rglob("*.py") if p.is_file()}
assert all(Path(q) in sources for q in (*before,"python/sts2rl/model.py","python/sts2rl/actor.py","python/sts2rl/features.py"))
for q in sources:assert sha(dest/q)==hashes.get(str(q),sha(base/q))
wrapper=next(Path(x) for x in args if x.endswith("/capture_intake.py"))
src=wrapper.read_text()
assert src.count("def encode(item):")==src.count("wire = original(item)")==1
(w/"capture_intake.py").write_text(src.replace("def encode(item):","def encode(item, **options):").replace("wire = original(item)","wire = original(item, **options)"))
env=dict(os.fsdecode(x).split("=",1) for x in (pr/"environ").read_bytes().split(bytes(1)) if b"=" in x)
exe=str(b/".venv/bin/python");assert os.path.samefile(exe,pr/"exe")
help_=subprocess.run([exe,"-I",str(dest/"tools/remote/remote_actors.py"),"--help"],env=env,text=True,capture_output=True,check=True,timeout=30)
assert "--trajectory-compression-level" in help_.stdout
(w/"smoke.py").write_text(smoke)
result=subprocess.run(["nice","-n","19",exe,"-I",str(w/"smoke.py"),str(w),str(base),str(dest)],env=env,text=True,capture_output=True,check=True,timeout=140)
rec=json.loads(result.stdout);rec.update(boot=boot,original_pid=pid,python_files=len(sources),release=str(dest),launcher=str(w/"capture_intake.py"),sha256={q:sha(dest/q) for q in before},evidence_time=time.time())
assert rec["frame_count"]==32 and rec["decisions"]==1544 and rec["wire"]["6"]<rec["wire"]["1"]
tmp=record.with_suffix(".next");tmp.write_text(json.dumps(rec));os.replace(tmp,record);print(json.dumps(rec))
'''
boot=next(q["boot"] for q in json.loads((t/"cpu-profile/fleet-before-identity.json").read_text()) if q["node"]=="aws")
params=dict(hashes=hashes,before=before,profile=profile,boot=boot,smoke=smoke)
cmd="\n".join(k+"="+repr(v) for k,v in params.items())+"\n"+script
for attempt in range(3):
    try:rec=json.loads(remote("aws",cmd,buf.getvalue(),timeout=220));break
    except RuntimeError as exc:
        if attempt==2 or "ssh:" not in str(exc):raise
        time.sleep(8)
save(p/"weight-slow-clients/aws-trajectory-compatibility.json",rec)
print("Verified on the serving AWS image",rec["python_files"],rec["decisions"],rec["wire"],rec["median_encode_cpu_s"],flush=True)
