"""Read the exact Ritsu runtime mapped by all G4 games and the CLR loader identities of both active roles."""
from pathlib import Path
import hashlib,importlib,io,json,sys
from controller import c,d,name,out,read,remote,remote_program,save
sys.path.insert(0,str(c/"ritsu-06161"))
probe=importlib.import_module("loaded-clr")
cfg=read(d/"handoff-choice.json");accepted=read(out/"canonical-accepted.json")
code=remote_program(r'''
import collections,io,psutil,tarfile
r=b/stage/"release";game=r/"game-v0.114.0/game/v0.114.0";native=r/"game-v0.114.0/engine/Sts2Headless/bin/Release/net9.0/Sts2Headless.dll"
runtime=game/"mods/STS2-RitsuLib/compat/0.114.0/STS2-RitsuLib.Runtime.dll"
assert sha(runtime)==runtime_sha and sha(native)==native_sha
dest=w/"runtime-proof";dest.mkdir(exist_ok=True)
with tarfile.open(fileobj=io.BytesIO(sys.stdin.buffer.read())) as tf:
 assert set(tf.getnames())==set(hashes)
 for n,h in hashes.items():
  raw=tf.extractfile(n).read();assert hashlib.sha256(raw).hexdigest()==h
  f=dest/n
  if not f.is_file() or sha(f)!=h:
   tmp=f.with_suffix(".tmp");tmp.write_bytes(raw);os.replace(tmp,f)
trainer=psutil.Process(pid);assert str(native.parents[4]) in str(native)
direct=[ch for ch in trainer.children() if any("spawn_main" in v for v in ch.cmdline())]
worlds=[];roles={}
for parent in direct:
 members=[ch for ch in parent.children(recursive=True) if ch.name()=="dotnet" and str(native) in ch.cmdline()]
 role="actor" if len(members)==30 else "evaluator"
 for ch in members:
  assert ch.environ()["STS2_GAME_DIR"]==str(game) and ch.environ()["DOTNET_EnableWriteXorExecute"]=="0"
  assert any(l.endswith(" "+str(runtime)) and l.split()[4]==str(runtime.stat().st_ino) for l in (Path("/proc")/str(ch.pid)/"maps").read_text().splitlines())
  roles.setdefault(role,ch.pid);worlds.append(dict(pid=ch.pid,role=role))
counts=dict(collections.Counter(v["role"] for v in worlds));assert counts["actor"]==240 and counts.get("evaluator",0)>0
rundowns={}
for k,ch in roles.items():
 data=json.loads(subprocess.check_output([str(r/"dotnet/dotnet"),str(dest/"Rundown.dll"),str(ch)],timeout=25,text=True))
 assert data["pid"]==ch and data["identities"]==["STS2-RitsuLib.Runtime, Version=0.6.16.1, Culture=neutral, PublicKeyToken=null"]
 rundowns[k]=data
print(json.dumps(dict(boot=boot,learner=pid,release=stage,native_sha=native_sha,runtime_sha=runtime_sha,runtime_inode=runtime.stat().st_ino,
 verified_maps=worlds,counts=counts,clr_samples=rundowns,time=time.time())))
''',hashes=probe.hashes,stage=cfg["runtime_stage"],pid=accepted["pid"],native_sha=cfg["native_sha"],
 runtime_sha="4ea213c4eb6c77966ec784a6b6c02d2e34d720f7f6ebc5cb6264b9013a529ac2")
import time
deadline=time.monotonic()+650
while time.monotonic()<deadline:
 ready=json.loads(remote(name,remote_program("""
import psutil
p=psutil.Process(pid)
print(json.dumps(sum(ch.name()=="dotnet" for ch in p.children(recursive=True))))
""",pid=accepted["pid"]),timeout=25))
 if ready<244:time.sleep(8);continue
 try:doc=json.loads(remote(name,code,probe.data,timeout=65,nice=True));break
 except RuntimeError as exc:
  if not any(k in str(exc) for k in ("AssertionError","FileNotFoundError","process no longer exists")):raise
  time.sleep(5)
else:raise RuntimeError("No simultaneous active evaluator and all native workers for the CLR sample")
save(out/"canonical-native-runtime.json",doc)
print("Loaded game and evaluator runtime",doc["counts"],doc["clr_samples"])
