"""Transfer the live learner only after staging a G4 with the same provider zone as the chosen TPU."""
import fcntl
import gzip
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import time

from guest import call as target_call, c, sha
from locate import t,here,read,save,record,run,ident,list_now,leader,gpu_candidate
from prepare import root
import bootstrap
from stage import remote

job=here/"primary-transfer";job.mkdir(exist_ok=True)
old=t/"g4-replacement"
def staged_source():
    plan=read(here/"g4-staged.json")
    origin,release=plan["source"],plan["release_spec"]
    assert plan["bundle"]==origin["release"]==release["bundle"] and origin["native"]==release["native"]
    return origin,release

def source_direct():
    origin,_=staged_source()
    binding=read(c/"active-direct-state.json")
    assert binding["source"]==leader and binding["g4_boot"]==origin["boot"]
    directory=Path(binding["directory"]).resolve()
    assert directory.parent==t.resolve()
    return directory

def actual_program(body,**values):
    plan=read(here/"g4-staged.json")
    args=dict(boot=plan["source"]["boot"],target=plan["boot"],campaign=read(c/"campaign-ownership.json")["tag"],**values)
    return "\n".join(k+"="+repr(v) for k,v in args.items())+"""
import fcntl,hashlib,json,os,shutil,subprocess,sys,time
from pathlib import Path
b=Path("/content/sv_rl");w=b/"throughput5000"/("zone-transfer-"+target[:12]);w.mkdir(mode=0o700,parents=True,exist_ok=True)
assert (b/".forestcraft-campaign-id").read_text().strip()==campaign and Path("/proc/sys/kernel/random/boot_id").read_text().strip()==boot
def read(p):return json.loads(p.read_bytes())
def put(p,d):
 tmp=p.with_suffix(".next");tmp.write_text(json.dumps(d));os.replace(tmp,p)
def sha(p):
 with p.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
"""+body

def source(body,data=b"",timeout=60,**values):
    return json.loads(remote(leader,actual_program(body,**values),data,timeout=timeout))

def start_gate(h):
    from primary_stage import current_source
    origin,release=staged_source()
    assert current_source()==(origin,release)
    assert ident(gpu_candidate)["endpoint_sha"]==h["endpoint_sha"] and ident(leader)["endpoint_sha"]==read(old/"hardware.json")["endpoint_sha"]
    # The learner's independent management connection can prepare its checkpoint
    # while the TPU continues sending real training rows over the incumbent peer link.
    source_direct()
    files={"source_gate.py":here/"source_gate.py","gate_helpers.py":t/"lycoris-rewards/primary_guest.py"}
    data=io.BytesIO()
    with tarfile.open(fileobj=data,mode="w") as tf:
        for n,p in files.items():tf.add(p,arcname=n,recursive=False)
    s=source("""
import io,tarfile,psutil
p=psutil.Process(old["pid"]);entry=str(b/old["stage"]/"release/game-v0.114.0/python/train_defect.py")
assert entry in p.cmdline() and sha(b/"recovery/profile.json")==old["profile_sha"]
assert os.getpgid(p.pid)==p.pid==os.getsid(p.pid)
plan=dict(pid=p.pid,boot=boot,birth=p.create_time(),entry=entry,release=old["release"],config_sha=old["config_sha"],
 profile_sha=old["profile_sha"],target_boot=target)
with tarfile.open(fileobj=io.BytesIO(sys.stdin.buffer.read())) as tf:
 assert set(tf.getnames())==set(expected)
 for name,digest in expected.items():
  buf=tf.extractfile(name).read();assert hashlib.sha256(buf).hexdigest()==digest
  compile(buf,name,"exec");(w/name).write_bytes(buf)
f=w/"plan.json"
if f.is_file():assert read(f)==plan
else:put(f,plan)
gate=w/"gate-process.json";prior=read(gate) if gate.is_file() else {}
pid=prior.get("pid",0);cmd=Path("/proc")/str(pid)/"cmdline"
if not (w/"retired.json").exists() and not(cmd.is_file() and os.fsencode(w/"source_gate.py") in cmd.read_bytes().split(bytes([0]))):
 assert not (w/"fenced.json").exists(),"An earlier source gate requires reconciliation"
 with (w/"gate.log").open("ab") as out:child=subprocess.Popen([sys.executable,"-I","-u",str(w/"source_gate.py")],cwd=w,
  stdin=subprocess.DEVNULL,stdout=out,stderr=out,start_new_session=True)
 prior=dict(pid=child.pid,at=time.time(),boot=boot);put(gate,prior)
print(json.dumps(prior))
""",data.getvalue(),expected={n:sha(p) for n,p in files.items()},old=origin)
    record("source-gate",s)

def wait_for(name,seconds):
    end=time.monotonic()+seconds
    while time.monotonic()<end:
        d=source('print(json.dumps({n:read(w/n) if (w/n).is_file() else None for n in (item,"resumed.json","error.json","mastered.json")}))',item=name)
        if d["resumed.json"] or d["error.json"] or d["mastered.json"]:raise RuntimeError("Source gate ended: "+str(d))
        if d[name]:return d[name]
        time.sleep(4)
    raise RuntimeError("Waiting for the source checkpoint timed out")

def capture(q):
    origin,_=staged_source()
    sys.path.insert(0,str(t/"lycoris-rewards"));import primary
    proof=primary.backup(q,directory=job,target_stage=origin["stage"],write_receipt=record)
    kit=job/"source-generation";idx=read(kit/"index.json");assert idx["version"]==q["version"] and idx["checkpoint_sha256"]==q["sha"]
    if not (job/"state.tar.gz").exists():
        tmp=job/"state.tar.partial"
        with tmp.open("wb") as dest:
            subprocess.run(["gzip","-n","-1","-c",str(kit/"state.tar")],stdout=dest,check=True)
        with gzip.open(tmp,"rb") as f:assert hashlib.file_digest(f,"sha256").hexdigest()==idx["state_sha256"]
        os.replace(tmp,job/"state.tar.gz")
    prior_metrics=here/"released-branch";prior_metrics.mkdir(exist_ok=True)
    # These assignment-local journals start over on the new VM. The mirror writes
    # by replacement, so each open file contains one complete pre-transfer version.
    preserved={}
    for name in ("stuck.jsonl","resource.jsonl","learner_gpu.jsonl"):
        original=run/name;retained=prior_metrics/name
        if not retained.is_file() and original.is_file():
            pending=retained.with_suffix(".incoming")
            shutil.copy2(original,pending)
            os.replace(pending,retained)
        if retained.is_file():
            preserved[name]=dict(sha256=sha(retained),bytes=retained.stat().st_size)
    record("source-journals",dict(boot=q["boot"],checkpoint=q["sha"],version=q["version"],files=preserved))
    metric=prior_metrics/"gpu_window.jsonl"
    if not metric.is_file():shutil.copy2(run/"gpu_window.jsonl",metric)
    last_time=None
    with (run/"log.jsonl").open("rb") as f:
        end=f.seek(0,2);f.seek(max(0,end-3000000))
        for l in f.read().splitlines()[1:]:
            v=json.loads(l)
            if v["version"]==q["version"]:last_time=v["time"];break
    assert last_time is not None
    record("hardware-history",dict(file="released-branch/gpu_window.jsonl",sha=sha(metric),version=q["version"],cutoff=last_time,old_boot=q["boot"]))
    import best_history as hist
    hist.here=job;hist.index=idx;hist.record=lambda k,d:save(job/(k+".json"),d);hist.main()
    local=run/"native_updates"/Path(origin["stage"]).name/"ppo-ranks.jsonl";prefix=job/"rank-prefix.jsonl"
    last=None
    with local.open("rb") as src,prefix.open("wb") as dst:
        for line in src:
            if not line.endswith(b"\n"):continue
            a=json.loads(line)
            if a["version"]>q["version"]:break
            if last is not None:assert a["version"]==last+1
            dst.write(line);last=a["version"]
    assert last==q["version"]
    save(job/"recovery-source.json",dict(checkpoint=q["sha"],packed_sha=sha(job/"state.tar.gz")))
    record("source-transfer",dict(prior_boot=origin["boot"],prior_pid=origin["pid"],prior_session=leader,
          recovery=idx,proof=proof,at=time.time()))
    return idx

def bind_target(h,idx):
    origin,release=staged_source()
    directory=Path(release["directory"])
    root_job=job
    def write(k,d):
        save(root_job/(k+".json"),d)
        record(k,d)
    bootstrap.name=gpu_candidate;bootstrap.here=job;bootstrap.index=idx;bootstrap.origin=origin;bootstrap.spec=release
    bootstrap.kit=job/"source-generation";bootstrap.runtime=directory/release["source_archive"]
    bootstrap.record=write
    def preflight():
        assert ident(gpu_candidate)["endpoint_sha"]==h["endpoint_sha"]
        assert read(here/"g4-staged.json")["boot"]==h["boot"]
        return h
    bootstrap.connect=preflight
    save(job/"hardware.json",h)
    # Both checked archives reside on this target. Hard-link immutable files instead of uploading them twice.
    target_call(h,"""
other=Path("/content/forestcraft-recover-"+expected_boot[:12]);other.mkdir(mode=0o700,exist_ok=True)
for n in ("runtime.tar.gz","restore_tree.py","resource_guard.py"):
 src=w/n;dst=other/n
 if not dst.exists():os.link(src,dst)
 assert sha(dst)==sha(src)
print(json.dumps(True))
""")
    return bootstrap

def main():
    with (here/"primary-move.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        while not (here/"g4-staged.json").is_file():time.sleep(8)
        h=read(here/"g4-hardware.json")
        if not (here/"source-gate.json").exists():start_gate(h)
        if not (here/"source-exam-handoff.json").exists() and not (here/"source-fenced.json").exists():
            from finish_source_exam import hold_exam
            record("source-exam-handoff",hold_exam())
        try:
            if not (here/"source-fenced.json").exists():record("source-fenced",wait_for("fenced.json",1900))
            q=read(here/"source-fenced.json")
            if not (here/"source-retired.json").is_file():
                marker=source_direct()/"maintenance"
                if not marker.is_file():
                    with marker.open("x") as f:f.write("forestcraft-zone-transfer-"+q["target_boot"]+"\n")
            idx=capture(q) if not (here/"source-transfer.json").exists() else read(job/"source-generation/index.json")
            b=bind_target(h,idx)
            if not (job/"device.json").exists():b.restore()
            if not (here/"source-retired.json").is_file():
                ok=source("""
import psutil
d=read(w/"fenced.json");p=psutil.Process(d["pid"])
assert not (w/"resumed.json").exists() and p.status()==psutil.STATUS_STOPPED and p.create_time()==d["pid_start"]
assert (d["sha"],d["version"],d["target_boot"])==(permit["sha"],permit["version"],permit["target_boot"])
put(w/"permit.json",permit);print(json.dumps(True))
""",permit=dict(version=q["version"],sha=q["sha"],target_boot=h["boot"],target_prepared=read(job/"device.json"),
                  state_sha=idx["state_sha256"]))
                assert ok
                record("source-retired",wait_for("retired.json",100))
            b.launch(live_source=read(here/"source-retired.json"))
        except Exception:
            if not (here/"source-retired.json").exists():
                # Before the retirement permit, the incumbent can return to training immediately.
                try:
                    result=source('''allowed=not (w/"permit.json").exists()
if allowed:(w/"abort").touch()
print(json.dumps(allowed))''')
                    if result:(source_direct()/"maintenance").unlink(missing_ok=True)
                except (OSError,RuntimeError,subprocess.SubprocessError):pass
            raise

if __name__=="__main__":main()
