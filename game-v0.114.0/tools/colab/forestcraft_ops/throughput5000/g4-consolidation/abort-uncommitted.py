"""Return the old source to service only after proving that the target has no newer committed optimizer update."""
import importlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from controller import c,d,out,read,remote,save
move=importlib.import_module("handoff-control")

def main():
    cfg=read(d/"handoff-choice.json");held=read(out/"source-held.json");floor=held["version"]
    proof=move.g4_call('''
import signal
req=json.loads((w/"handoff-request.json").read_text());assert req["transaction"]==transaction
def args(pid):
 p=Path("/proc")/str(pid)/"cmdline"
 return p.read_bytes().split(bytes(1)) if p.is_file() else []
guard=json.loads((w/"canonical-handoff-launch.json").read_text())["pid"]
f=w/"handoff-cancelled.json";f.write_text(json.dumps(dict(at=time.time(),transaction=transaction)))
guard_live=os.fsencode(w/"canonical-handoff-job.py") in args(guard)
if guard_live:os.kill(guard,signal.SIGSTOP)
start=w/"canonical-start.json";ids=set()
if start.is_file():ids.add(json.loads(start.read_text())["pid"])
marker=b/"forestcraft-job.pid"
if marker.is_file():ids.add(int(marker.read_text()))
import psutil
if guard_live:
 for ch in psutil.Process(guard).children():
  if os.fsencode(b/"recovery/resume.py") in args(ch.pid) or any(x.endswith(b"/train_defect.py") for x in args(ch.pid)):ids.add(ch.pid)
frozen=[]
for pid in ids:
 words=args(pid)
 if not words or not any(words):continue
 assert any(x.endswith((b"/recovery/resume.py",b"/train_defect.py")) for x in words) and os.getpgid(pid)==pid
 os.killpg(pid,signal.SIGSTOP);frozen.append(pid)
time.sleep(.25)
versions=[0]
for path in (b/"runs/forestcraft/log.jsonl",b/req["runtime_stage"]/"ppo-ranks.jsonl"):
 if path.is_file() and path.stat().st_size:
  with path.open("rb") as stream:
   stream.seek(max(0,stream.seek(0,2)-180000));lines=stream.read().splitlines()
   if lines:versions.append(json.loads(lines[-1])["version"])
if max(versions)>floor:
 for pid in frozen:os.killpg(pid,signal.SIGCONT)
 if guard_live:os.kill(guard,signal.SIGCONT)
 f.unlink(missing_ok=True)
 print(json.dumps(dict(eligible=False,new_head=max(versions),at=time.time())));sys.exit()
for pid in frozen:
 os.killpg(pid,signal.SIGTERM);os.killpg(pid,signal.SIGCONT)
if guard_live:os.kill(guard,signal.SIGTERM);os.kill(guard,signal.SIGCONT)
for _ in range(40):
 if all(not any(args(pid)) for pid in [guard,*frozen]):break
 time.sleep(.25)
assert all(not any(args(pid)) for pid in [guard,*frozen])
print(json.dumps(dict(eligible=True,last=max(versions),stopped=frozen,boot=boot,at=time.time())))
''',floor=floor,transaction=cfg["transaction"])
    save(out/"uncommitted-rollback-proof.json",proof)
    if not proof["eligible"]:raise RuntimeError("The G4 owns newer updates. Continue on it or migrate its newer checkpoint back.")
    ingress=c/"selected-learner-ingress.json"
    if ingress.is_file():
        assert read(ingress)["boot"]==cfg["target_boot"]
        ingress.replace(d/("rolled-back-ingress-"+str(time.time_ns())+".json"))
        subprocess.run(["systemctl","--user","restart","forestcraft-weight-relay-zstd.service"],check=True,timeout=90)
    original=d/"ownership-before-handoff.json"
    if original.is_file():save(c/"campaign-ownership.json",read(original))
    resumed=move.old_call('''
intent=load(w/"intent.json");p=Path("/proc")/str(intent["source_pid"])
stat=(p/"stat").read_text().rsplit(")",1)[1].split()
assert int(stat[19])==intent["source_ticks"] and stat[0] in ("T","t") and load(w/"held.json")["version"]==floor
assert os.fsencode(intent["entry"]) in (p/"cmdline").read_bytes().split(bytes(1))
os.killpg(intent["source_pid"],signal.SIGCONT)
write(w/"uncommitted-rollback.json",dict(at=time.time(),target=proof))
print(json.dumps(dict(pid=intent["source_pid"],boundary=floor,at=time.time())))
''',floor=floor,proof=proof)
    for item in (out/"colab-standby").glob("*.json"):
        receipt=read(item);node=item.stem
        script="receipt="+repr(receipt)+"\n"+'''
from pathlib import Path
import json,os,signal
assert Path("/proc/sys/kernel/random/boot_id").read_text().strip()==receipt["boot"]
pid=receipt["pid"];p=Path("/proc")/str(pid);state=(p/"stat").read_text().rsplit(")",1)[1].split()
assert int(state[19])==receipt["tick"] and os.getpgid(pid)==pid
if state[0] in ("T","t"):os.killpg(pid,signal.SIGCONT)
'''
        remote(node,script,timeout=25)
    subprocess.run(["systemctl","--user","start","forestcraft-weight-source.timer"],check=True)
    save(out/"old-source-resumed.json",resumed)
    print("Old canonical source resumed from its exact boundary",floor)

if __name__=="__main__":main()
