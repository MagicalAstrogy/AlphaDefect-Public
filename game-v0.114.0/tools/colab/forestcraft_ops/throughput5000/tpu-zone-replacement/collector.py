"""Install the verified Forestcraft v6e build and attest its real decisions before replacing the older TPU."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from guest import identify,call,transfer,install_app_token,c,sha
from locate import here,t,active,candidate,leader,ident,read,save,record,list_now,provider
from prepare import run
from roles import m

u=t/"tpu-v6e1"
pkg=u/"closed-hand-compiled-release"
release=read(pkg/"release.json")
setup_script = """from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import tpu_host as host
host.rt=host.w/("standby-"+host.read(host.w/"release.json")["bundle"][:12])
host.game=host.rt/"game-v0.114.0"
host.setup()
"""


def stage(h):
    materials={"tpu_host.py":u/"tpu_host.py","runtime-probe.py":u/"runtime-probe.py","parity.py":u/"parity.py",
       "parity-corpus.pkl":t/"corpus/parity-corpus.pkl","parity-weight.pt":t/"corpus/actor-1306.pt","parity-weight-1305.pt":t/"corpus/actor-1305.pt",
       "release.json":pkg/"release.json","file-hashes.json":pkg/"file-hashes.json","tpu-collector.tar.gz":pkg/"tpu-collector.tar.gz",
       "train-config.json":c/"recover-primary/train-config.json","field-telemetry.py":u/"field-telemetry.py","frame_repack.py":u/"frame_repack.py"}
    assert sha(materials["tpu-collector.tar.gz"])==release["bundle"]
    for name,src in materials.items():transfer(h,name,src)
    install_app_token(h)
    fs=call(h,"""
import importlib.util
required=read(w/"release.json")
assert required["native"]==native and required["bundle"]==bundle
cfg=read(w/"train-config.json")
assert cfg["nostalgic_cards"] and cfg["full_card_pool"] and cfg["rolling_archetypes"]
if not (w/"host.json").is_file():subprocess.run([sys.executable,"-I","-u",str(w/"tpu_host.py"),"hardware"],check=True,stdout=subprocess.PIPE)
hs=read(w/"host.json");assert hs["boot"]==expected_boot and hs["root_cgroup"]=="0::/"
(w/"session-name").write_text(session_name)
shutil.copyfile(w/"release.json",w/"adaptive-release.json")
script=w/"zone-setup.py";script.write_text(setup_script)
pidfile=w/"zone-setup-state.json";prior=read(pidfile) if pidfile.is_file() else {};pid=prior.get("pid",0)
cmd=Path("/proc")/str(pid)/"cmdline"
if not (w/"ready.json").exists() and not (cmd.is_file() and os.fsencode(script) in cmd.read_bytes().split(bytes([0]))):
 with (w/"zone-setup.log").open("ab") as f:
  child=subprocess.Popen([sys.executable,"-I","-u",str(script)],cwd=w,stdin=subprocess.DEVNULL,stdout=f,stderr=f,start_new_session=True)
 pid=child.pid;put(pidfile,dict(pid=pid,boot=expected_boot))
print(json.dumps(dict(boot=expected_boot,bundle=bundle,setup_pid=pid,host=hs["cpu"],at=time.time())))
""",session_name=h["session"],setup_script=setup_script,bundle=release["bundle"],native=release["native"])
    record("tpu-setup-started",fs)

def await_setup(h):
    while True:
        r=call(h,"""
f=w/"ready.json";p=read(w/"zone-setup-state.json")["pid"];cmd=Path("/proc")/str(p)/"cmdline"
lines=(w/"zone-setup.log").read_text(errors="replace").splitlines()
print(json.dumps(dict(ready=read(f) if f.is_file() else None,live=cmd.is_file() and os.fsencode(w/"zone-setup.py") in cmd.read_bytes().split(bytes([0])),
   runtime=read(w/"runtime-probe.json") if (w/"runtime-probe.json").exists() else None,
   parity=read(w/"device-parity.json")["native_policy_preflight"] if f.is_file() else None,
   error=next((s[:210] for s in reversed(lines) if s.startswith(("AssertionError","RuntimeError","subprocess.CalledProcessError"))),None))))
""")
        if r["ready"]:
            assert r["ready"]["boot"]==h["boot"] and r["ready"]["native"]==release["native"] and r["runtime"]["backend"]=="TPU"
            record("tpu-setup",r);return
        if not r["live"]:raise RuntimeError("Candidate v6e setup ended early: "+str(r["error"]))
        time.sleep(15)

def actor(h,rank):
    cut=m.native(2**31,node=read(c/"campaign-ownership.json")["learner_session"])["version"]
    cfg=dict(envs=240,actors=1,rank=rank,baseline_version=cut,release_field=release["bundle"],trajectory_compression_level=1,lesson_enabled=True)
    r=call(h,"""
import psutil
ready=read(w/"ready.json");assert ready["boot"]==expected_boot
def job(name,argv):
 pf=w/(name+"-process.json");prior=read(pf) if pf.is_file() else {};p=prior.get("pid",0)
 if p and psutil.pid_exists(p) and psutil.Process(p).status()!="zombie" and str(argv[3]) in psutil.Process(p).cmdline():return p
 with (w/(name+".log")).open("ab") as out:
  child=subprocess.Popen(argv,stdin=subprocess.DEVNULL,stdout=out,stderr=out,cwd=w,start_new_session=True)
 put(pf,dict(pid=child.pid,boot=expected_boot));return child.pid
py=ready["python"];relay=job("zone-repack",[py,"-I","-u",str(w/"frame_repack.py"),"--listen","47321","--upstream","47327","--token-file",str(b/".bridge-token"),"--stats",str(w/"trajectory-relay-47321.jsonl")])
telemetry=job("zone-telemetry",[py,"-I","-u",str(w/"field-telemetry.py")])
pidfile=b/"collector.pid"
if pidfile.exists():
 p=int(pidfile.read_text());process=psutil.Process(p) if psutil.pid_exists(p) else None
 if process and process.status()!="zombie" and any(a.endswith("/remote_actors.py") for a in process.cmdline()):
  assert read(w/"collector-start.json")["rank"]==plan["rank"]
  print(json.dumps(dict(pid=p,rank=plan["rank"],reused=True)));sys.exit()
put(w/"shape.json",plan)
with (w/"collect.log").open("ab") as sink:
 p=subprocess.Popen([sys.executable,"-I","-u",str(w/"tpu_host.py"),"collect"],cwd=w,stdout=sink,stderr=sink,stdin=subprocess.DEVNULL,start_new_session=True)
print(json.dumps(dict(pid=p.pid,rank=plan["rank"],boot=expected_boot,cut=plan["baseline_version"],relay=relay,telemetry=telemetry,at=time.time())))
""",plan=cfg)
    r.update(cut=cut,boot=h["boot"],envs=240)
    record("tpu-start-"+str(rank),r)
    return r

def verify(h,start):
    # The optimizer receipt is independent of the new collector's own sent counters.
    deadline=time.monotonic()+1200
    while time.monotonic()<deadline:
        detail=call(h,"""
import psutil
p=Path("/proc")/str(pid);a=[os.fsdecode(x) for x in (p/"cmdline").read_bytes().split(bytes([0])) if x] if (p/"cmdline").exists() else []
r={};native=0;both=0;xla=False
if "--rank0" in a and int(a[a.index("--rank0")+1])==rank:
 expected=w/("standby-"+bundle[:12])/"game-v0.114.0";nr=expected/"engine/Sts2Headless/bin/Release/net9.0/Sts2Headless.dll"
 gr=expected/"game/v0.114.0";rr=gr/"mods/STS2-RitsuLib/compat/0.114.0/STS2-RitsuLib.Runtime.dll"
 expected_paths={(str(f),f.stat().st_ino) for f in (nr,rr)}
 for ch in [psutil.Process(pid),*psutil.Process(pid).children(recursive=True)]:
  try:
   if ch.status()=="zombie":continue
   maps=(Path("/proc")/str(ch.pid)/"maps").read_text()
   if ch.name()!="dotnet":
    xla=xla or "libtpu.so" in maps;continue
   if str(nr) not in ch.cmdline():continue
   native+=1
   fields={(a[5],int(a[4])) for line in maps.splitlines() if len(a:=line.split(maxsplit=5))==6 and a[5] in (str(rr),str(nr))}
   if expected_paths<=fields and Path(ch.environ()["STS2_GAME_DIR"]).resolve()==gr:both+=1
  except (psutil.Error,OSError):pass
 file=b/"runs/collector/collector.json";q=read(file) if file.is_file() else {}
 r=dict(status={k:q.get(k) for k in ("version","sent","connected","restarts","time")},native=sha(nr),ritsu=sha(rr),game=str(gr))
print(json.dumps(dict(r,pid=pid,rank=rank,xla=xla,worlds=native,both_mapped=both,alive=bool(a),at=time.time())))
""",bundle=release["bundle"],pid=start["pid"],rank=start["rank"])
        if not detail["alive"]:raise RuntimeError("The candidate sampler exited during admission")
        if detail["both_mapped"]==240 and detail["xla"] and detail["status"].get("connected") and detail["status"].get("sent"):
            assert detail["native"]==release["native"] and detail["ritsu"]==read(t/"closed-hand/gce-admission.json")["ritsu"]
            history=m.native(start["cut"]+1,node=read(c/"campaign-ownership.json")["learner_session"])
            for q in history["records"]:
                z=q["ranks"].get(str(start["rank"]))
                if q["epochs"] and not q["skipped"] and z and z[0]>0 and z[1]>start["cut"]:
                    record("tpu-admitted-"+str(start["rank"]),dict(device=detail,commit=q["version"],rows=z[0],policy_range=z[1:],
                        learner_pid=history["pid"],boot=h["boot"],time=time.time()))
                    return
        time.sleep(8)
    raise RuntimeError("The candidate did not prove native TPU samples at the learner")

def main():
    with (here/"tpu-bootstrap.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        while True:
            while not any((here/k).is_file() for k in ("matched.json","anchor-tpu.json")):
                if read(run/"archetypes_state.json")["mastered"]:return
                time.sleep(15)
            f=here/("matched.json" if (here/"matched.json").exists() else "anchor-tpu.json")
            allocated=read(f)
            h=identify(candidate,allocated,collector=True)
            if h["usable_vcpus"]>=40:break
            # The user requested at least 40 usable vCPUs. This candidate has never started an actor.
            assert not (here/"tpu-start-901.json").exists() and ident(candidate)==allocated["assigned"]
            provider.official(["stop","-s",candidate],timeout=95)
            assert candidate not in list_now()
            subprocess.run(["systemctl","--user","stop","forestcraft-zone-tpu-control"],capture_output=True)
            evidence="rejected-tpu-"+h["endpoint_sha"][:16]
            record(evidence,dict(allocation=allocated,hardware=h,released=True,time=time.time()))
            f.rename(here/(evidence+"-"+f.name))
        if not (here/"tpu-setup.json").exists():
            stage(h);await_setup(h)
        if not (here/"tpu-admitted-901.json").exists():
            # Check that this temporary replacement rank is unused at the primary.
            startfile=here/"tpu-start-901.json"
            if not startfile.is_file():
                owner=read(c/"campaign-ownership.json")["learner_session"]
                prior=m.native(max(0,m.native(2**31,node=owner)["version"]-100),node=owner)
                assert not any("901" in q["ranks"] for q in prior["records"])
                s=actor(h,901)
            else:s=read(startfile)
            verify(h,s)
if __name__=="__main__":main()
