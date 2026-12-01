"""Monitor the real short runs, restore production, and assess every completed arm against the same native exam."""
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

w=Path(__file__).resolve().parent
sys.path.insert(0,str(w.parent/"ritsu-06161"))
from stage import root,remote,save

out=root/"python/runs/forestcraft_colab/performance_5000"
def load(path):return json.loads(path.read_text())


def state():
    result=remote("sv-elf",r"""
from pathlib import Path
import os,json,time
b=Path('/content/sv_rl');w=b/'throughput5000/short-ppo';r=b/'runs/forestcraft'
def doc(path):return json.loads(path.read_text()) if path.is_file() else {}
p=(b/'forestcraft-job.pid').read_text().strip();pc=Path('/proc')/p/'cmdline';args=pc.read_bytes().split(bytes(1)) if pc.is_file() else []
intent=doc(w/'enqueued.json');sw=doc(w/'learner-switch.json');s=doc(r/'status.json')
study={}
for bs,ep in intent.get('options',[]):
 name=f'{bs}-e{ep}';arm=w/name;tr=doc(arm/'train/status.json');ev=doc(arm/'eval/eval_progress.json')
 study[name]=dict(version=tr.get('version'),steps=tr.get('total_steps'),complete=doc(arm/'short-training.json'),exam=doc(arm/'eval/paired-eval.json'),
                  eval_done=ev.get('done'),eval_total=ev.get('total'))
study['initial']=dict(exam=doc(w/'initial/eval/paired-eval.json'),progress=doc(w/'initial/eval/eval_progress.json'))
driver=doc(w/'exam-driver.json')
ep=Path('/proc')/str(driver.get('pid',0))/'cmdline'
expr=ep.is_file() and str(w/'paired-exams.py').encode() in ep.read_bytes().split(bytes(1))
print(json.dumps(dict(pid=int(p),version=s['version'],live=any(a.endswith((b'/train_defect.py',b'/forestcraft-job.sh')) for a in args),
  native=bool(intent) and os.fsencode(intent['source']) in args,study=study,sw=sw,intent=intent,failed=(w/'failed').is_file(),
  complete=(w/'completed').is_file(),driver=driver,exam_live=expr,exams_done=doc(w/'paired-exams.json'))))
""")
    return json.loads(result)


def launch_exams():
    payload=(w/"paired-exams.py").read_bytes()
    code=r"""
import hashlib,json,os,sys,subprocess,time
from pathlib import Path
b=Path('/content/sv_rl');w=b/'throughput5000/short-ppo';r=b/'runs/forestcraft'
assert Path('/proc/self/cgroup').read_text().strip()=='0::/' and (w/'completed').is_file() and not (w/'failed').is_file()
p=(b/'forestcraft-job.pid').read_text().strip();proc=Path('/proc')/p;plan=json.loads((w/'enqueued.json').read_text());assert os.fsencode(plan['source']) in (proc/'cmdline').read_bytes().split(bytes(1))
record=w/'exam-driver.json'
if record.exists():print(record.read_text());sys.exit(0)
data=sys.stdin.buffer.read();assert hashlib.sha256(data).hexdigest()==digest
target=w/'paired-exams.py';tmp=target.with_suffix('.pending');tmp.write_bytes(data);os.replace(tmp,target)
env=dict(os.fsdecode(s).split('=',1) for s in (proc/'environ').read_bytes().split(bytes(1)) if b'=' in s)
with (w/'exam-driver.log').open('ab') as log:
 driver=subprocess.Popen([os.readlink(proc/'exe'),'-I','-u',str(target)],env=env,cwd=b,stdin=subprocess.DEVNULL,stdout=log,stderr=log,start_new_session=True)
value=dict(pid=driver.pid,started=time.time(),source=plan['source'],sha256=digest)
tmp=record.with_suffix('.pending');tmp.write_text(json.dumps(value));os.replace(tmp,record);print(json.dumps(value))
"""
    return json.loads(remote("sv-elf","digest="+repr(hashlib.sha256(payload).hexdigest())+"\n"+code,payload))


if __name__=="__main__":
    while True:
        try:
            s=state()
        except (OSError,subprocess.SubprocessError,RuntimeError,json.JSONDecodeError) as exc:
            print("Study transport unavailable",type(exc).__name__,flush=True)
            time.sleep(25)
            continue
        assert s["live"] and not s["failed"],"Inspect the actual short-study supervisor and its cases.log"
        if (out/"timing-decision.json").is_file() and not load(out/"timing-decision.json")["beneficial"]:
            print("No improved timing case to short-train",flush=True);break
        for name,arm in s["study"].items():
            if arm.get("complete") and not (out/"learning"/name/"training.json").is_file():
                save(out/"learning"/name/"training.json",arm["complete"])
            if arm["exam"] and not (out/"learning"/name/"exam.json").is_file():
                save(out/"learning"/name/"exam.json",arm["exam"])
        if s["complete"] and s["native"] and s["version"]>s["sw"]["version"] and not s["driver"]:
            print("Started paired native exams",launch_exams(),flush=True)
        if s["driver"] and not s["exam_live"] and not s["exams_done"]:
            raise RuntimeError("The auxiliary exam driver exited before all frozen exams completed")
        if s["exams_done"]:
            assert all(arm["exam"] for arm in s["study"].values())
            save(out/"learning"/"completed.json",dict(exams=s["exams_done"],protected=s["sw"],production_version=s["version"]))
            print("Completed paired learning trials",flush=True);break
        print("primary",s["pid"],s["version"],"short runs",
              {k:(v.get("steps"),v.get("eval_done")) for k,v in s["study"].items() if k!="initial"},flush=True)
        time.sleep(36)
