"""Move one fenced checkpoint from the old Colab learner to a measured G4 configuration."""
import argparse
import hashlib
import importlib
import json
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path

from controller import c,d,name,out,read,remote,remote_program,save,ssh,upload

old="sv-elf"
intent=read(d/"handoff-intent.json")
old_path=intent["old_dir"]

def digest(path):
    with path.open("rb") as stream:return hashlib.file_digest(stream,"sha256").hexdigest()

def old_program(code,**kwargs):
    params=dict(place=old_path,expected_boot=intent["source_boot"],**kwargs)
    return "\n".join(k+"="+repr(v) for k,v in params.items())+"\n"+'''
from pathlib import Path
import hashlib,json,os,signal,subprocess,sys,time
w=Path(place);b=Path("/content/sv_rl")
assert Path("/proc/sys/kernel/random/boot_id").read_text().strip()==expected_boot
def load(p):return json.loads(p.read_text()) if p.is_file() else None
def write(p,v):
 tmp=p.with_suffix(".incoming");tmp.write_text(json.dumps(v));os.replace(tmp,p)
'''+code

def old_call(code,**kwargs):
    return json.loads(remote(old,old_program(code,**kwargs),timeout=45))

def g4_call(code,**kwargs):
    return json.loads(remote(name,remote_program(code,**kwargs),timeout=55))

def g4_write(filename, data):
    assert "/" not in filename
    code=remote_program('''
p=w/member;temp=p.with_suffix(".inbox");temp.write_bytes(sys.stdin.buffer.read());os.replace(temp,p)
''',member=filename)
    remote(name,code,json.dumps(data).encode(),timeout=45)

def select(worlds, reserve):
    comparison=read(out/"core-reservation-comparison.json")
    rows=[r for r in comparison["results"] if r["envs"]==worlds and r["label"]==f"pinned-{worlds}"]
    assert len(rows)==1 and reserve==4
    point=rows[0]
    assert point["wall_s"]>=600 and point["valid_committed_sps"]>0 and point["stale_fraction"] is not None
    release=read(d/"production-runtime.json")
    assert str(release["manifest"]["bundle"])==read(out/"production-runtime.json")["release"]
    for n in ("normal-affinity-tests.log","packaged-affinity-tests.log"):
        line=(d/n).read_text().strip().splitlines()[-1];assert "passed" in line and "failed" not in line,line
    ports=read(d/"primary-ports.json");links=read(d/"primary-links-state.json")
    assert {ports["raw"],ports["weights"]}<=set(links["ports"]) and time.time()-links["at"]<30
    cfg=dict(intent,shape=point["layout"],reserve_cores=reserve,cpu_ranks=comparison["cpu_ranks"],trial_sps=point["valid_committed_sps"],
             transaction=intent["target_boot"]+":"+intent["source_boot"],native_sha=read(out/"production-runtime.json")["native_sha"],
             runtime_stage=release["runtime_stage"],release=release["manifest"]["bundle"],gpu=read(d/"hardware.json")["gpu"],
             pilot_checkpoint=read(d/"kit/kit.json")["checkpoint_sha256"],at=time.time())
    save(d/"handoff-choice.json",cfg);save(out/"handoff-choice.json",cfg);return cfg

def prepare(cfg):
    for n,p in (("canonical-handoff-job.py",d/"canonical-handoff-job.py"),("canonical-resume.py",c/"recover-primary/resume.py"),
                ("canonical-gpu-sampler.py",d/"g4-gpu-sampler.py")):
        upload(n,p,digest(p))
    secret=(c/"bridge-token").read_bytes()
    assert len(bytes.fromhex(secret.decode().strip()))==32
    proof=old_call('''
print(json.dumps(hashlib.sha256(bytes.fromhex((b/".bridge-token").read_text().strip())).hexdigest()==expected))
''',expected=hashlib.sha256(bytes.fromhex(secret.decode().strip())).hexdigest())
    assert proof
    remote(name,remote_program('''
p=b/".bridge-token";raw=sys.stdin.buffer.read()
assert len(bytes.fromhex(raw.decode().strip()))==32
if p.is_file():assert bytes.fromhex(p.read_text().strip())==bytes.fromhex(raw.decode().strip())
else:
 fd=os.open(p,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600)
 with os.fdopen(fd,"wb") as f:f.write(raw)
assert p.stat().st_mode&0o077==0
'''),secret,timeout=35)
    del secret
    g4_write("handoff-request.json",cfg)
    child=g4_call('''
f=w/"canonical-handoff-launch.json"
if f.is_file():print(f.read_text())
else:
 assert not (b/"forestcraft-job.pid").exists()
 with (w/"canonical-handoff.log").open("ab") as log:
  ch=subprocess.Popen([sys.executable,"-I","-u",str(w/"canonical-handoff-job.py")],cwd=w,stdin=subprocess.DEVNULL,stdout=log,stderr=log,start_new_session=True)
 doc=dict(pid=ch.pid,boot=boot,started=time.time());tmp=f.with_suffix(".tmp");tmp.write_text(json.dumps(doc));os.replace(tmp,f)
 print(json.dumps(doc))
''')
    save(out/"canonical-transfer-target.json",child)

def capture():
    task=old_call('''
f=w/"capture-process.json";stored=load(f)
if load(w/"payload.json"):print(json.dumps(stored))
else:
 p=Path("/proc")/str(stored["pid"])/"cmdline" if stored else None
 if not(p and p.is_file() and os.fsencode(w/"capture-boundary.py") in p.read_bytes().split(bytes(1))):
  assert not (w/"target-permit.json").is_file()
  with (w/"capture.log").open("ab") as log:
   child=subprocess.Popen([sys.executable,"-I","-u",str(w/"capture-boundary.py"),"capture"],cwd=w,stdin=subprocess.DEVNULL,stdout=log,stderr=log,start_new_session=True)
  stored=dict(pid=child.pid,at=time.time());write(f,stored)
 print(json.dumps(stored))
''')
    save(out/"canonical-transfer-source.json",task)
    while True:
        try:
            state=old_call('''
f=load(w/"capture-process.json");p=Path("/proc")/str(f["pid"])/"cmdline"
print(json.dumps(dict(live=p.is_file() and os.fsencode(w/"capture-boundary.py") in p.read_bytes().split(bytes(1)),
 held=load(w/"held.json"),payload=load(w/"payload.json"))))
''')
        except (RuntimeError,OSError,subprocess.SubprocessError):
            time.sleep(5);continue
        if state["held"]:save(out/"source-held.json",state["held"])
        if state["payload"]:
            save(out/"source-payload.json",state["payload"]);return state["payload"]
        if not state["live"]:raise RuntimeError("The source checkpoint capture ended before it produced a verified archive")
        time.sleep(4)

def transfer(data):
    folder=d/"source-generations";folder.mkdir(exist_ok=True,mode=0o700)
    label=f'canonical-state-v{data["version"]}-{data["sha256"][:12]}.tar.gz'
    archive=folder/label
    if not archive.exists():
        part=folder/(label+".part")
        for _ in range(4):
            offset=part.stat().st_size if part.exists() else 0
            code=old_program('''
p=w/"state.tar.gz";assert p.stat().st_size==size and load(w/"payload.json")["sha256"]==expected
with p.open("rb") as f:
 f.seek(offset)
 import shutil
 shutil.copyfileobj(f,sys.stdout.buffer,1<<20)
''',offset=offset,size=data["bytes"],expected=data["sha256"])
            try:
                with part.open("ab") as dst:
                    subprocess.run(ssh(old)+[shlex.join(["nice","-n","13","python3","-c",code])],stdout=dst,stderr=subprocess.PIPE,check=True,timeout=620)
            except (subprocess.TimeoutExpired,subprocess.CalledProcessError):
                time.sleep(3);continue
            if part.stat().st_size==data["bytes"] and digest(part)==data["sha256"]:
                os.replace(part,archive);break
            part.rename(part.with_name(part.name+"-rejected-"+str(time.time_ns())))
    assert archive.is_file() and digest(archive)==data["sha256"]
    upload(label,archive,data["sha256"])
    ready=dict(data,filename=label)
    g4_write("source-ready.json",ready)
    save(out/"source-transferred.json",dict(version=data["version"],bytes=data["bytes"],sha256=data["sha256"],local=str(archive),at=time.time()))

def authorize_target(cfg,data):
    permit=old_call('''
doc=load(w/"payload.json");assert doc["sha256"]==digest and doc["version"]==version
intent=load(w/"intent.json");pr=Path("/proc")/str(intent["source_pid"])
stat=(pr/"stat").read_text().rsplit(")",1)[1].split()
assert stat[0] in ("T","t") and int(stat[19])==intent["source_ticks"]
assert os.fsencode(intent["entry"]) in (pr/"cmdline").read_bytes().split(bytes(1))
last=load(b/"runs/forestcraft/status.json");assert (last["version"],last["total_steps"])==(version,doc["total_steps"])
v=dict(version=version,checkpoint=doc["checkpoint"],payload=digest,transaction=transaction,source_stopped=True,at=time.time())
write(w/"target-permit.json",v);print(json.dumps(v))
''',digest=data["sha256"],version=data["version"],transaction=cfg["transaction"])
    g4_write("launch-permit.json",permit);save(out/"source-fence.json",permit)

def begin(worlds,reserve):
    cfg=read(d/"handoff-choice.json") if (d/"handoff-choice.json").is_file() else select(worlds,reserve)
    assert cfg["shape"]==[8,worlds//8] and cfg["reserve_cores"]==reserve
    prepare(cfg)
    data=capture();print("Committed old generation is fenced",data["version"],data["total_steps"],flush=True)
    transfer(data);authorize_target(cfg,data)
    while True:
        st=g4_call('''
def f(name):
 p=w/name;return json.loads(p.read_text()) if p.is_file() else None
print(json.dumps(dict(start=f("canonical-start.json"),loaded=f("canonical-loaded.json"),failure=f("handoff-failure.json"))))
''')
        if st["failure"]:raise RuntimeError("Inspect target startup: "+str(st["failure"]))
        if st["loaded"]:
            assert st["loaded"]["version"]==data["version"] and st["loaded"]["total_steps"]==data["total_steps"]
            save(out/"canonical-restoration.json",st);print("Exact model, optimizer, Muon and EMA restored on G4",data["version"],flush=True)
            return
        time.sleep(3)

if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("--worlds",type=int,required=True);ap.add_argument("--reserve",type=int,default=4);a=ap.parse_args()
    begin(a.worlds,a.reserve)
