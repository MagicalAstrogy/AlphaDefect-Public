"""Install and run the verified wide Colab collector, using the normal remote actor entry point."""
from pathlib import Path
import hashlib,importlib.util,json,os,shutil,subprocess,sys,tarfile,tempfile,time
w=Path(__file__).resolve().parent;b=w.parent;rt=w/"release";game=rt/"game-v0.114.0";run=b/"runs/collector"
def read(p):return json.loads(p.read_text())
def write(p,v):
 tmp=p.with_suffix(".incoming");tmp.write_text(json.dumps(v,indent=2)+"\n");os.replace(tmp,p)
def sha(p):
 with p.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def env():
 return dict(os.environ,STS2_DOTNET=str(rt/"dotnet/dotnet"),STS2_GAME_DIR=str(game/"game/v0.114.0"),
  STS2_VOCAB=str(game/"engine/catalog/vocab.txt"),STS2_NO_DOWNSIDE_RELICS=str(game/"engine/catalog/no_downside_relics.txt"),
  DOTNET_TieredPGO="1",DOTNET_EnableWriteXorExecute="0",STS2_ACTOR_ENGINE_RECYCLE_MIB="520",
  OMP_NUM_THREADS="1",MKL_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",PYTHONUNBUFFERED="1")
def install():
 manifest=read(w/"manifest.json");index=read(w/"file-hashes.json");archive=w/"runtime.tar.gz"
 assert sha(archive)==manifest["bundle"] and len(index)==manifest["total_files"]
 if not rt.is_dir():
  tmp=Path(tempfile.mkdtemp(dir=w,prefix="runtime-"))
  try:
   with tarfile.open(archive) as tf:tf.extractall(tmp,filter="data")
   for n,(h,mode) in index.items():assert sha(tmp/n)==h and (tmp/n).stat().st_mode&0o111==mode&0o111,n
   tmp.rename(rt)
  finally:
   if tmp.exists():shutil.rmtree(tmp)
 expected=game/"engine/Sts2Headless/bin/Release/net9.0/Sts2Headless.dll"
 rec=dict(bundle=manifest["bundle"],native_sha=sha(expected),files=len(index),time=time.time())
 write(w/"installed.json",rec);write(w/"staged.json",rec)
 (b/".forestcraft-distributed-revision").write_text(manifest["bundle"]+"\n")
 missing=[pkg for mod,pkg in (("xxhash","xxhash"),("psutil","psutil"),("pynvml","nvidia-ml-py")) if importlib.util.find_spec(mod) is None]
 if sys.version_info<(3,14):
  try:from backports import zstd
  except ImportError:missing.append("backports.zstd")
 if missing:subprocess.run([sys.executable,"-m","pip","--disable-pip-version-check","install","--quiet",*missing],check=True,timeout=180)
 subprocess.run([sys.executable,"-I","-u",str(w/"preflight.py")],env=env(),check=True,timeout=250)
 proof=read(w/"preflight.json");assert proof["device"]=="cuda" and proof["native_v30"]==13 and proof["max_probability_error"]<.015
 write(w/"ready.json",dict(boot=Path("/proc/sys/kernel/random/boot_id").read_text().strip(),native=rec["native_sha"],time=time.time()))
def collect():
 assert Path("/proc/self/cgroup").read_text().strip()=="0::/" and os.getsid(0)==os.getpid()
 assert read(w/"ready.json")["boot"]==Path("/proc/sys/kernel/random/boot_id").read_text().strip()
 plan=read(w/"shape.json");assert plan["rank0"]==910
 entry=game/"tools/remote/remote_actors.py";pidfile=b/"collector.pid"
 if pidfile.is_file():
  cmd=Path("/proc")/pidfile.read_text().strip()/"cmdline";assert not(cmd.is_file() and os.fsencode(entry) in cmd.read_bytes().split(bytes(1)))
 token=b/".bridge-token";assert len(bytes.fromhex(token.read_text().strip()))==32 and token.stat().st_mode&0o077==0
 run.mkdir(parents=True,exist_ok=True)
 args=[sys.executable,"-I","-u",str(entry),"--config",str(w/"train-config.json"),"--run-dir",str(run),"--host","127.0.0.1","--port","47321",
  "--token-file",str(token),"--actors",str(plan["actors"]),"--envs",str(plan["envs"]),"--rank0",str(plan["rank0"]),"--device","cuda","--actor-threads","1",
  "--weight-deltas","--weight-codec","zstd","--trajectory-compression-level","1"]
 tmp=pidfile.with_suffix(".pending");tmp.write_text(str(os.getpid())+"\n");os.replace(tmp,pidfile)
 os.chdir(b);os.execve(sys.executable,args,env())
if __name__=="__main__":{"setup":install,"collect":collect}[sys.argv[1]]()
