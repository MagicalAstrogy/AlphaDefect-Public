"""Compare worker spin and forward time on the active GCE CPU with a frozen real actor."""
import hashlib
import io
import json
import statistics
import subprocess
import sys
import tarfile
import time
from pathlib import Path

d = Path(__file__).resolve().parent
c = d.parents[1]
sys.path.insert(0, str(c/"ritsu-06161"))
from stage import remote, root, save

out = root/"python/runs/forestcraft_colab/performance_5000/cpu-collectors"
files = {"thread-bench.py": (d/"thread-bench.py").read_bytes(), "observations.pkl": (d.parent/"corpus/parity-corpus.pkl").read_bytes()}
hashes = {n:hashlib.sha256(data).hexdigest() for n,data in files.items()}
stream = io.BytesIO()
with tarfile.open(fileobj=stream, mode="w:gz", compresslevel=1) as tf:
    for n, content in files.items():
        info = tarfile.TarInfo(n)
        info.size = len(content)
        tf.addfile(info, io.BytesIO(content))
w = "/content/sv_rl/throughput5000/openmp-bench"
boot = next(r["boot"] for r in json.loads((d/"fleet-before-identity.json").read_text()) if r["node"]=="gce")
remote_driver = '''
import hashlib,json,os,subprocess,sys,time
from pathlib import Path
w=Path(__file__).resolve().parent;plan=json.loads((w/"plan.json").read_text())
modes=["stock2","passive2","single"]
for block, order in enumerate([(0,1,2),(2,1,0),(1,2,0),(0,2,1),(1,0,2),(2,0,1)]):
    for j in order:
        mode=modes[j];env=dict(os.environ)
        for key in ("OMP_WAIT_POLICY","GOMP_SPINCOUNT"):env.pop(key,None)
        if mode=="passive2":env.update(OMP_WAIT_POLICY="PASSIVE",GOMP_SPINCOUNT="0")
        result=w/(mode+"-"+str(block)+".json")
        if result.is_file():continue
        subprocess.run([sys.executable,"-I",str(w/"thread-bench.py"),"--mode",mode,"--block",str(block),"--project",plan["project"],
                        "--config",plan["config"],"--work",str(w)],env=env,check=True,timeout=90)
with (w/"actor.pt").open("rb") as stream:weight_hash=hashlib.file_digest(stream,"sha256").hexdigest()
doc=dict(files=[json.loads(f.read_text()) for f in sorted(w.glob("*-*.json")) if f.name.split("-")[0] in modes],
         weight=weight_hash,plan=plan,finished=time.time())
tmp=w/"done.new";tmp.write_text(json.dumps(doc));os.replace(tmp,w/"done.json")
'''
code = '''
import fcntl,hashlib,io,json,os,shutil,subprocess,sys,tarfile,time
from pathlib import Path
w=Path(w);w.mkdir(parents=True,exist_ok=True);file=(w/"start.lock").open("a");fcntl.flock(file,fcntl.LOCK_EX)
assert Path("/proc/sys/kernel/random/boot_id").read_text().strip()==boot
rec=w/"start.json"
if rec.exists():
 print(rec.read_text());sys.exit()
pid=int(subprocess.check_output(["systemctl","show","forestcraft-gce-collector","-p","MainPID","--value"]))
p=Path("/proc")/str(pid);cwd=Path(os.readlink(p/"cwd"));args=[os.fsdecode(x) for x in (p/"cmdline").read_bytes().split(bytes(1)) if x]
env=dict(os.fsdecode(x).split("=",1) for x in (p/"environ").read_bytes().split(bytes(1)) if b"=" in x)
get=lambda key:args[args.index("--"+key)+1]
assert get("device")=="cpu" and get("rank0")=="500" and get("actor-threads")=="2"
entry=next(cwd/x for x in args if x.endswith("/remote_actors.py"));project=entry.parents[2]
assert "native-555cd56108db" in env.get("STS2_DLL","")
config=cwd/get("config")
weights=cwd/get("weights") if "--weights" in args else Path("/dev/shm/sts2rl_remote.pt")
with weights.open("rb") as f,(w/"actor.tmp").open("wb") as g:shutil.copyfileobj(f,g,length=1<<20)
os.replace(w/"actor.tmp",w/"actor.pt")
exe=shutil.which(args[0],path=env.get("PATH")) or args[0];assert os.path.samefile(exe,p/"exe")
with tarfile.open(fileobj=io.BytesIO(sys.stdin.buffer.read())) as tf:
 assert set(tf.getnames())==set(hashes)
 for n,h in hashes.items():
  data=tf.extractfile(n).read();assert hashlib.sha256(data).hexdigest()==h;(w/n).write_bytes(data)
(w/"driver.py").write_text(driver)
plan=dict(boot=boot,serving_pid=pid,project=str(project),config=str(config),source=hashes,requested_thread_count=2)
(w/"plan.json").write_text(json.dumps(plan))
with (w/"trial.log").open("wb") as log:
 proc=subprocess.Popen(["nice","-n","16","timeout","--kill-after=10s","9m",exe,"-I","-u",str(w/"driver.py")],cwd=cwd,env=env,
                       stdin=subprocess.DEVNULL,stdout=log,stderr=log,start_new_session=True)
value=dict(pid=proc.pid,started=time.time(),boot=boot,serving_pid=pid);rec.write_text(json.dumps(value));print(json.dumps(value))
'''
args = dict(w=w,boot=boot,hashes=hashes,driver=remote_driver)
def call(code, data=b"", timeout=45):
    for attempt in range(4):
        try:
            return remote("gce",code,data,timeout=timeout)
        except (RuntimeError,subprocess.TimeoutExpired) as error:
            if attempt==3 or (isinstance(error,RuntimeError) and "ssh:" not in str(error)):
                raise
            time.sleep(8)

start=json.loads(call("\n".join(f"{k}={v!r}" for k,v in args.items())+"\n"+code,stream.getvalue(),timeout=100))
print("Frozen GCE actor thread comparison",start["pid"],flush=True)
deadline=time.monotonic()+570
while time.monotonic()<deadline:
    q=json.loads(call(f"from pathlib import Path\nimport json\nw=Path({w!r});a=w/'done.json';p=Path('/proc',{str(start['pid'])!r},'cmdline');print(json.dumps(dict(done=json.loads(a.read_text()) if a.is_file() else None,live=p.is_file() and str(w/'driver.py').encode() in p.read_bytes().split(bytes(1)),progress=len(list(w.glob('*-[0-9].json'))))))"))
    if q["done"]:
        report=q["done"];rows=report["files"];assert len(rows)==18 and len({x["indices"] for x in rows})==len({x["version"] for x in rows})==1
        assert all(x["rows"]==236 for x in rows)
        report["modes"]={}
        for mode in ("stock2","passive2","single"):
            group=[r for r in rows if r["mode"]==mode]
            fields=("forward_cpu_ms","forward_wall_ms","gap_cpu_ms","gap_wall_ms")
            report["modes"][mode]={field:statistics.median(sum(s[field] for s in r["samples"]) for r in group) for field in fields}
            report["modes"][mode]["max_abs_prob_value_phi"]=[max(r["max_abs_prob_value_phi"][j] for r in group) for j in range(3)]
            report["modes"][mode]["argmax_different"]=max(r["argmax_different"] for r in group)
        report["method"]="Six order-balanced passes in independent processes, identical full FP32 weights, v30 observations and action order within each block. CPU time includes all process threads. Synthetic 0, 2, 6, 12 millisecond gaps model bursty calls and are reported separately from native training."
        save(out/"gce-openmp.json",report);print(report["modes"],flush=True);break
    if not q["live"]:raise RuntimeError("GCE frozen workload ended at "+str(q["progress"])+" blocks")
    time.sleep(15)
else:raise TimeoutError("GCE thread comparison timeout")
