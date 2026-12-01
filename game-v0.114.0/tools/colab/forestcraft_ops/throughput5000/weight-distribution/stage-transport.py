"""Stage the tested transport endpoints and a verified optional zstd wheel beside each running image."""
import concurrent.futures,hashlib,io,json,os,shlex,subprocess,sys,tarfile,time,urllib.request
from pathlib import Path
d=Path(__file__).resolve().parent;c=d.parents[1];sys.path.insert(0,str(c/"ritsu-06161"));from stage import remote,root,save
out=root/"python/runs/forestcraft_colab/performance_5000/weight-distribution"
final=os.environ.get("FORESTCRAFT_TRANSPORT_RELEASE")=="1"
report_dir="staged-transport-release" if final else "staged-transport"
assert ("38 passed" in (d/"transport-release-suite.log").read_text()) if final else ("30 passed" in (d/"worktree-suite.log").read_text())
sha=lambda content:hashlib.sha256(content).hexdigest()
version="1.8.1";wheels=d/"wheels";wheels.mkdir(exist_ok=True);index=json.load(urllib.request.urlopen("https://pypi.org/pypi/backports.zstd/"+version+"/json",timeout=25))
def wheel(tag):
    x,=[x for x in index["urls"] if ("-"+tag+"-"+tag+"-") in x["filename"] and "manylinux" in x["filename"] and "x86_64" in x["filename"]]
    f=wheels/x["filename"]
    if not f.exists():
        data=urllib.request.urlopen(x["url"],timeout=40).read()
        assert sha(data)==x["digests"]["sha256"];tmp=f.with_suffix(".new");tmp.write_bytes(data);os.replace(tmp,f)
    assert sha(f.read_bytes())==x["digests"]["sha256"];return f
packages={k:wheel(k) for k in ("cp312","cp313")}
files=("python/sts2rl/bridge.py","python/sts2rl/weight_delta.py","tools/remote/collector_relay.py","tools/remote/remote_actors.py")
top=json.loads((out/"topology-initial.json").read_text())
def stage(node):
    pkg=packages["cp313" if node.startswith("sv-elf") else "cp312"]
    payload={name:(root/name).read_bytes() for name in files};payload[pkg.name]=pkg.read_bytes();digests={n:sha(q) for n,q in payload.items()}
    buf=io.BytesIO()
    with tarfile.open(fileobj=buf,mode="w") as tf:
        for n,x in payload.items():
            q=tarfile.TarInfo(n);q.size=len(x);tf.addfile(q,io.BytesIO(x))
    code='''
import fcntl,hashlib,io,json,os,shutil,subprocess,sys,tarfile,tempfile,zipfile
from pathlib import Path
b=Path("/content/sv_rl");assert Path("/proc/sys/kernel/random/boot_id").read_text().strip()==boot
primary=node=="sv-elf"
pid=int((b/"forestcraft-job.pid").read_text()) if primary else int((b/"collector.pid").read_text()) if node.startswith("sv-elf") else int(subprocess.check_output(["systemctl","show","forestcraft-"+node+"-collector","-p","MainPID","--value"]))
pr=Path("/proc")/str(pid);args=[os.fsdecode(x) for x in (pr/"cmdline").read_bytes().split(bytes(1)) if x]
if primary:
 src=b/"throughput5000/native-526567384b79/release/game-v0.114.0";assert src.is_dir();exe=sys.executable
else:
 entry=next((Path(os.readlink(pr/"cwd"))/x).resolve() for x in args if x.endswith("/remote_actors.py"));src=entry.parents[2];exe=(sys.executable if node.startswith("sv-elf") else str(b/".venv/bin/python"))
prior=src.parents[1]/"transport.json"
if prior.is_file():
 prior_meta=json.loads(prior.read_text());assert prior_meta["updated_project"]==str(src);src=Path(prior_meta["basis"])
orig={str(f.relative_to(src)):hashlib.sha256(f.read_bytes()).hexdigest() for f in src.rglob("*.py") if f.is_file()}
profile=hashlib.sha256(json.dumps([orig,digests],sort_keys=True).encode()).hexdigest();w=b/"throughput5000"/("transport-"+profile[:12]);w.mkdir(exist_ok=True,parents=True)
lock=(w/"stage.lock").open("a");fcntl.flock(lock,fcntl.LOCK_EX)
receipt=w/"transport.json"
if receipt.is_file():print(receipt.read_text());sys.exit()
target=w/"release";stage=Path(tempfile.mkdtemp(dir=w));dest=stage/"game-v0.114.0"
shutil.copytree(src,dest,copy_function=os.link,symlinks=True,ignore=shutil.ignore_patterns("__pycache__","*.pyc"))
with tarfile.open(fileobj=io.BytesIO(sys.stdin.buffer.read())) as tf:
 assert set(tf.getnames())==set(digests)
 for n,h in digests.items():
  raw=tf.extractfile(n).read();assert hashlib.sha256(raw).hexdigest()==h
  if n==whl:
   with zipfile.ZipFile(io.BytesIO(raw)) as z:
    assert all(not Path(k).is_absolute() and ".." not in Path(k).parts for k in z.namelist())
    for k in z.namelist():
     path=dest/"python"/k
     if not k.endswith("/"):
      path.parent.mkdir(exist_ok=True,parents=True);tmp=path.with_suffix(".incoming");tmp.write_bytes(z.read(k));os.replace(tmp,path)
  else:
   p=dest/n;tmp=p.with_suffix(".incoming");tmp.write_bytes(raw);tmp.chmod(p.stat().st_mode&0o777);os.replace(tmp,p)
for name,h in orig.items():assert hashlib.sha256((dest/name).read_bytes()).hexdigest()==digests.get(name,h)
if not target.exists():os.rename(stage,target)
else:shutil.rmtree(stage)
dest=target/"game-v0.114.0"
test="""import sys,hashlib
sys.path.insert(0,sys.argv[1])
from sts2rl.weight_delta import pack_weights,unpack_zstd_blocks,zstd_module
assert zstd_module() is not None
base=bytes(range(255))*2033
raw=bytearray(base);raw[10]=10;raw[-6]=57;delta,wire=pack_weights(raw,base,codec="zstd")
out=b"".join(unpack_zstd_blocks([wire[:17],wire[17:]],len(raw),lambda i,n:base[i:i+n]))
assert out==raw and delta;print(zstd_module().zstd_version)
"""
zstd_version=subprocess.check_output([exe,"-I","-c",test,str(dest/"python")],text=True,timeout=25).strip()
cmd=subprocess.run([exe,"-I",str(dest/"tools/remote/remote_actors.py"),"--help"],capture_output=True,check=True,timeout=25)
assert b"--weight-port" in cmd.stdout and b"--weight-codec" in cmd.stdout
rec=dict(node=node,boot=boot,basis=str(src),updated_project=str(dest),tracked_python_files=len(orig),hashes=digests,profile=profile,zstd_version=zstd_version,python_executable=exe)
tmp=receipt.with_suffix(".new");tmp.write_text(json.dumps(rec));os.replace(tmp,receipt);print(json.dumps(rec))
'''
    params=dict(whl=pkg.name,node=node,boot=top["roles"][node]["boot"],digests=digests)
    script="\n".join(k+"="+repr(v) for k,v in params.items())+"\n"+code
    v=json.loads(remote(node,script,buf.getvalue(),timeout=130));save(out/report_dir/(node+".json"),v)
    print(node,v["profile"][:12],v["zstd_version"],v["tracked_python_files"],flush=True)
with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:list(pool.map(stage,sys.argv[1:] or ("gce","sv-elf")))
