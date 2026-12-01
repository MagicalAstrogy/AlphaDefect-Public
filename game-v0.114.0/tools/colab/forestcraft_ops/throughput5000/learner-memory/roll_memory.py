"""Install the learner-only allocator limit at a committed checkpoint on the same G4."""
import fcntl
import hashlib
import sys
import time
from pathlib import Path

from package_memory import here, previous, read, record, run, setting, start, t
import roll_cut as handoff

spec = read(here/"g4-release.json")


def stage():
    folder = Path(spec["directory"])
    code = (t/"arrow-release/stage_guest.py").read_text().split("def main(plan):")[0]
    changes = spec["changed"]
    files = {n:(folder/"extracted"/n).read_bytes() for n in changes}
    for n in ("manifest.json","file-hashes.json"):
        files[n] = (folder/n).read_bytes()
    body = """
import io,psutil,pynvml as nv,torch
assert boot==source['boot'] and Path('/proc/self/cgroup').read_text().strip()=='0::/'
src=b/source['stage'];dst=b/target['runtime_stage']
p=psutil.Process(source['pid'])
assert p.pid == int((b/'forestcraft-job.pid').read_text()) == os.getsid(p.pid)
assert str(src/'release/game-v0.114.0/python/train_defect.py') in p.cmdline()
assert sha(b/'recovery/profile.json') == source['profile_sha']
assert sha(b/'memory-update/train-config.json') == source['config_sha']
with tarfile.open(fileobj=io.BytesIO(sys.stdin.buffer.read())) as archive:
 parts={e.name:archive.extractfile(e).read() for e in archive if e.isfile()}
assert {n:hashlib.sha256(body).hexdigest() for n,body in parts.items()}==digests
index=json.loads(parts['file-hashes.json']);prior=value(src/'file-hashes.json');cfg=target['config_member']
assert set(prior)==set(index) and {k for k in prior if prior[k]!=index[k]}==set(changes)
assert all(index[k][0]==v for k,v in changes.items()) and value(src/'manifest.json')['bundle']==target['parent']==source['release']
assert json.loads(parts[cfg])==dict(value(src/'release'/cfg),**setting)
assert json.loads(parts['manifest.json'])['bundle']==target['bundle']
assert hasattr(torch.cuda,'set_per_process_memory_fraction') and not torch.cuda.is_initialized()
stage_tree(src/'release',dst/'release',index,changes,parts)
for n in ('manifest.json','file-hashes.json'):install_file(dst/n,parts[n])
install_file(dst/'ppo-audit.py',(src/'ppo-audit.py').read_bytes())
native=dst/'release/game-v0.114.0/engine/Sts2Headless/bin/Release/net9.0/Sts2Headless.dll'
assert sha(native)==source['native']==target['native']
nv.nvmlInit();h=nv.nvmlDeviceGetHandleByIndex(0)
memory=nv.nvmlDeviceGetMemoryInfo(h,version=nv.nvmlMemory_v2)
clients=[{'pid':c.pid,'bytes':c.usedGpuMemory} for c in nv.nvmlDeviceGetComputeRunningProcesses(h)]
assert any(c['pid']==p.pid for c in clients)
result=dict(source_pid=p.pid,boot=boot,bundle=target['bundle'],native=sha(native),torch=torch.__version__,
 files=len(index),changes=changes,config=target['config_sha'],board_bytes=nv.nvmlDeviceGetMemoryInfo(h).used,
 driver_reserved_bytes=memory.reserved,board_v2_used_bytes=memory.used,clients=clients,at=time.time())
atom(dst/'staged.json',result);print(json.dumps(result))
"""
    rec = handoff.call(code+body, handoff.overlay(files), source=start, target=spec, changes=changes, setting=setting,
                       digests={k:hashlib.sha256(v).hexdigest() for k,v in files.items()}, timeout=180)
    assert rec["source_pid"] == start["pid"] and rec["files"] == spec["files"]
    record("g4-preflight",rec)


def main():
    with (here/"primary.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        handoff.here = here
        handoff.record = record
        handoff.origin = handoff.previous.old = start
        handoff.pred = previous
        handoff.spec = handoff.previous.spec = spec
        if not (here/"g4-preflight.json").exists():
            stage()
        if sys.argv[-1] == "stage":
            return
        while not all((here/(k+"-suite.json")).is_file() for k in ("public","g4")):
            if read(run/"archetypes_state.json")["mastered"]:return
            time.sleep(12)
        for role in ("g4","public"):
            assert read(here/(role+"-suite.json"))["bundle"] == spec["bundle"]
        # Preserve the endpoints of the preceding TPU-only experiment before changing the G4.
        practice = t/"pair-practice"
        while not all((practice/k).is_file() for k in ("checkpoints/after.json","return/tpu-admission.json","whole-operation.json")):
            if read(run/"archetypes_state.json")["mastered"]:return
            time.sleep(12)
        if read(run/"archetypes_state.json")["mastered"]:return
        if not (here/"g4-started.json").is_file():
            assert handoff.m.current_learner()["pid"] == start["pid"]
            if not (here/"g4-plan.json").is_file():
                handoff.prepare(setting)
            active = handoff.activate()
        else:
            active = read(here/"g4-started.json")
        handoff.verify(active)


if __name__ == "__main__":
    main()
