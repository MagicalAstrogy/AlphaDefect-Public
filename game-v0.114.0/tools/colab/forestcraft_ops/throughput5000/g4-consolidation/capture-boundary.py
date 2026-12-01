"""Pin one committed learner update and archive its state at a completed evaluation boundary."""
import fcntl
import hashlib
import json
import os
import shutil
import signal
import sys
import tarfile
import time
from pathlib import Path

w=Path(__file__).resolve().parent
b=Path("/content/sv_rl")
run=b/"runs/forestcraft"

def read(p):return json.loads(p.read_text())
def save(path,value):
    tmp=path.with_suffix(".incoming")
    tmp.write_text(json.dumps(value,indent=2))
    os.replace(tmp,path)
def digest(path):
    with path.open("rb") as stream:return hashlib.file_digest(stream,"sha256").hexdigest()
def tail(path):
    with path.open("rb") as f:
        f.seek(max(0,f.seek(0,2)-240000));return json.loads(f.read().splitlines()[-1])
def done_eval():
    q=read(run/"eval_progress.json")
    return (q.get("total",0)>0 and q.get("done")==q["total"] and tail(run/"eval.jsonl")["version"]==q["version"]
            and not (run/".eval_pending.json").exists() and not read(run/"archetypes_state.json")["mastered"])
def process(intent):
    assert Path("/proc/self/cgroup").read_text().strip()=="0::/"
    assert Path("/proc/sys/kernel/random/boot_id").read_text().strip()==intent["source_boot"]
    assert (b/".forestcraft-campaign-id").read_text().strip()==intent["campaign"]
    pid=int((b/"forestcraft-job.pid").read_text())
    assert pid==intent["source_pid"] and os.getpgid(pid)==pid and os.getsid(pid)==pid
    proc=Path("/proc")/str(pid)
    assert os.fsencode(intent["entry"]) in (proc/"cmdline").read_bytes().split(bytes(1))
    assert digest(b/"memory-update/train-config.json")==intent["cfg_sha"]
    state=(proc/"stat").read_text().rsplit(")",1)[1].split()
    assert int(state[19])==intent["source_ticks"]
    return pid,state[0]

def capture(intent):
    import torch
    pid,_=process(intent)
    if (w/"payload.json").is_file():
        assert process(intent)[1] in ("T","t")
        return
    source=run/"latest.pt";candidate=w/"candidate.pt";pin=w/"boundary.pt";held=False
    start=time.monotonic()
    try:
        while time.monotonic()-start<1350:
            if not done_eval():
                time.sleep(1);continue
            last=tail(run/"log.jsonl")
            if last["version"]%5:
                time.sleep(.18);continue
            candidate.unlink(missing_ok=True);os.link(source,candidate)
            ck=torch.load(candidate,weights_only=False,map_location="cpu",mmap=True)
            version,steps=ck["version"],ck["total_steps"]
            if (version,steps)!=(last["version"],last["total_steps"]):
                del ck;time.sleep(.15);continue
            proof=dict(version=version,total_steps=steps,model=len(ck["state"]),optimizer=len(ck["opt"]["state"]),
                       muon=len(ck["muon"]["buf"]),ema=len(ck["ema"]),obs_format=ck["obs_format"])
            del ck
            assert proof["obs_format"]==30 and all(proof[k]>0 for k in ("model","optimizer","muon","ema"))
            process(intent);os.killpg(pid,signal.SIGSTOP);held=True
            for _ in range(50):
                if process(intent)[1] in ("T","t"):break
                time.sleep(.02)
            last=tail(run/"log.jsonl")
            if (process(intent)[1] in ("T","t") and source.samefile(candidate) and
                (version,steps)==(last["version"],last["total_steps"]) and done_eval()):
                os.replace(candidate,pin);break
            os.killpg(pid,signal.SIGCONT);held=False
        else:raise TimeoutError("No completed evaluation and checkpoint boundary within this attempt")
        assert held
        proof.update(sha256=digest(pin),boot=intent["source_boot"],pid=pid,held_at=time.time(),course=read(run/"archetypes_state.json"),
                     last_eval=tail(run/"eval.jsonl")["version"])
        save(w/"held.json",proof)
        prior=read(w/"previous-history.json")["files"]
        content={}; members={}
        scratch=w/"bounded-files";scratch.mkdir(exist_ok=True)
        for path in sorted(run.rglob("*")):
            if not path.is_file() or path.is_symlink():continue
            name=str(path.relative_to(run))
            if path.name.endswith((".lock",".part",".tmp",".pending")):continue
            if name=="latest.pt":path=pin
            # Detached hardware samplers may append while the game/trainer group is paused.
            if path.suffix in (".log",".jsonl",".json"):
                dest=scratch/name;dest.parent.mkdir(exist_ok=True,parents=True)
                with path.open("rb") as src,dest.open("wb") as target:
                    left=os.fstat(src.fileno()).st_size
                    while left:
                        chunk=src.read(min(left,1<<20))
                        if not chunk:raise IOError("A captured log prefix was truncated")
                        target.write(chunk);left-=len(chunk)
                path=dest
            h=digest(path);size=path.stat().st_size
            old=prior.get(name,{});route="payload"
            if old.get("sha256")==h and old.get("bytes")==size:
                route="archived_diagnostic" if name.startswith("nan_batches/") else "prepositioned"
            content[name]=dict(sha256=h,bytes=size,storage=route)
            if route=="payload":members[h]=path
        assert content["latest.pt"]["sha256"]==proof["sha256"]
        index=dict(proof=proof,files=content,source=intent["entry"],config_sha=intent["cfg_sha"],history=intent["history"])
        save(w/"run-index.json",index)
        temp=w/"state.tar.gz.part";final=w/"state.tar.gz"
        with tarfile.open(temp,"w:gz",compresslevel=1) as archive:
            archive.add(w/"run-index.json",arcname="run-index.json",recursive=False)
            for h,path in members.items():archive.add(path,arcname="objects/"+h,recursive=False)
        os.replace(temp,final)
        assert process(intent)[1] in ("T","t") and tail(run/"log.jsonl")["version"]==version
        save(w/"payload.json",dict(version=version,total_steps=steps,sha256=digest(final),bytes=final.stat().st_size,
             checkpoint=proof["sha256"],course=proof["course"],historic=sum(x["storage"]=="prepositioned" for x in content.values()),
             local_diagnostics=sum(x["storage"]=="archived_diagnostic" for x in content.values()),files=len(content),at=time.time(),boot=intent["source_boot"]))
    except BaseException:
        if held and not (w/"target-permit.json").exists() and process(intent)[1] in ("T","t"):
            os.killpg(pid,signal.SIGCONT)
        raise

if __name__=="__main__":
    intent=read(w/"intent.json")
    mode=sys.argv[1]
    if mode=="check":
        p,state=process(intent);print(json.dumps(dict(pid=p,state=state,eval_complete=done_eval(),version=tail(run/"log.jsonl")["version"])))
    elif mode=="capture":
        lock=(w/"capture.lock").open("a");fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);capture(intent)
    else:raise ValueError(mode)
