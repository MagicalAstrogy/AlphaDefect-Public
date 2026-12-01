"""Test the fitted single network and two frozen single-policy references on a new paired TPU exam."""
import fcntl
import hashlib
import sys
import time
from prepare import here, record, read, save, sha
from standby_exam import m

file = here/"student-exam-plan.json"
arms=("parent","recovered","student")

def design():
    base=read(here/"standby-eval-design.json")
    seeds=[f"FOREST-SINGLE-STUDENT-TEST-{i:03}" for i in range(240)]
    allowed={x["seed"] for x in read(here/"positions-plan.json")["seeds"]}
    assert not set(seeds).intersection(allowed|set(base["seeds"]))
    d=dict(seeds=seeds,native=base["native"],origin=base["checkpoint"],parent=read(here/"v25130/design.json")["checkpoint"],
           arms=arms,ascension=10,archetypes=["combo","fairy","evolution","unkilling"],
           purpose="Compare each single model on all 240 identical fresh seeds. The parent is the v25130 EMA and the current recovery checkpoint is v26200. Count unfinished games in the denominator.")
    if file.is_file():
        q=read(file);assert q["arms"]==list(arms) and all(q[k]==v for k,v in d.items() if k!="arms")
    else:save(file,d)
    return base,seeds


def launch(arm):
    base,seeds=design()
    version=26200 if arm=="recovered" else 25130
    expected=(read(here/"student-fit.json")["weights"] if arm=="student" else
              read(here/"v25130/design.json")["checkpoint"] if arm=="parent" else base["checkpoint"])
    with (here/"tpu-use.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if (here/"stop-standby-eval").exists():return
        r=m.call("""
import importlib.util,psutil
assert arm in ("parent","recovered","student")
area=w/("student-evaluation-"+arm);area.mkdir(exist_ok=True);entry=area/"standby_eval_guest.py"
if (area/"start.json").exists():
 s=json.loads((area/"start.json").read_text())
 if (area/"standby-eval-end.json").exists() or psutil.pid_exists(s["pid"]) and psutil.Process(s["pid"]).status()!="zombie" and str(entry) in psutil.Process(s["pid"]).cmdline():
  print(json.dumps(s));sys.exit()
assert not any(p.name()=="dotnet" and any("Sts2Headless" in x for x in p.cmdline()) for p in psutil.process_iter() if p.is_running() and p.status()!="zombie")
if not entry.exists():os.link(w/"standby_eval_guest.py",entry)
assert sha(entry)==guest
weights=area/"standby-eval-ema.pt"
if arm=="student":
 src=w/"single-student/student.pt";assert sha(src)==expected
 if not weights.exists():
  # The fitted file is already a normal single network. Add its checkpoint identity for the common evaluator.
  cmd='import torch,sys; from pathlib import Path; p=Path(sys.argv[2]);d=torch.load(sys.argv[1],mmap=True,map_location="cpu",weights_only=False);torch.save(dict(version=d["version"],checkpoint=sys.argv[3],state=d["state"]),p);'
  tmp=weights.with_suffix(".next");subprocess.run([str(w/"xla-env312/bin/python"),"-I","-c",cmd,str(src),str(tmp),expected],check=True);os.replace(tmp,weights)
else:
 src=(w/"standby-assessment-v25130/standby-eval-ema.pt") if arm=="parent" else w/"standby-eval-ema.pt"
 if not weights.exists():os.link(src,weights)
 assert sha(weights)==base_weight
runtime=w/base["runtime_stage"]
design=dict(base,version=version,checkpoint=expected,weights=sha(weights),runtime_stage=str(runtime),seeds=seeds)
(area/"standby-eval-design.json").write_text(json.dumps(design))
mod=importlib.util.spec_from_file_location("host",w/"tpu_host.py");host=importlib.util.module_from_spec(mod);mod.loader.exec_module(host)
host.rt=runtime;host.game=runtime/"game-v0.114.0";env=host.env_base()
env["STS2_DLL"]=str(host.game/"engine/Sts2Headless/bin/Release/net9.0/Sts2Headless.dll")
assert sha(Path(env["STS2_DLL"]))==base["native"]
with (area/"exam.log").open("ab") as output:
 proc=subprocess.Popen([str(w/"xla-env312/bin/python"),"-I","-u",str(entry)],env=env,cwd=area,stdout=output,stderr=output,
                       stdin=subprocess.DEVNULL,start_new_session=True)
s=dict(assessment_arm=arm,pid=proc.pid,birth=psutil.Process(proc.pid).create_time(),boot=expected_boot,entry=str(entry),checkpoint=expected,at=time.time())
(area/"start.json").write_text(json.dumps(s));print(json.dumps(s))
""",base=base,arm=arm,version=version,seeds=seeds,expected=expected,guest=sha(here/"standby_eval_guest.py"),
             base_weight=read(here/"v25130/design.json")["weights"] if arm=="parent" else base["weights"])
        record("student-exam-start-"+arm,r);record("standby-active",r)


def harvest(arm):
    state=m.call("""
import psutil
a=w/("student-evaluation-"+arm);results=a/"standby-eval-results.jsonl";end=a/"standby-eval-end.json"
s=json.loads((a/"start.json").read_text());pid=s["pid"]
rows=[json.loads(l) for l in results.open("rb") if l.endswith(bytes([10]))] if results.exists() else []
print(json.dumps(dict(rows=rows,end=json.loads(end.read_text()) if end.exists() else None,live=psutil.pid_exists(pid) and psutil.Process(pid).status()!="zombie" and s["entry"] in psutil.Process(pid).cmdline())))
""",arm=arm)
    rows=state.pop("rows");seeds=set(read(file)["seeds"])
    assert len(rows)==len({r["seed"] for r in rows}) and all(r["seed"] in seeds for r in rows)
    path=here/("student-exam-"+arm+"-runs.json");save(path,rows)
    record("student-exam-"+arm,dict(state,n=len(rows),complete=len(rows)==len(seeds),wins=sum(r["win"] for r in rows),
          stuck=sum(r["stuck"] for r in rows),records=sha(path),at=time.time()))
    if not state["live"] and not state["end"] and len(rows)!=len(seeds) and not (here/"stop-standby-eval").exists():
        raise RuntimeError("The "+arm+" assessment process exited before recording its result")
    return len(rows)==len(seeds) and state["end"] is not None


def summary():
    import numpy as np
    seeds=read(file)["seeds"];rows={}
    for arm in arms:
        q=read(here/("student-exam-"+arm+".json"));f=here/("student-exam-"+arm+"-runs.json")
        assert q["complete"] and q["records"]==sha(f)
        rows[arm]={r["seed"]:r for r in read(f)}
        assert set(rows[arm])==set(seeds)
    paired={}
    for arm in arms[:-1]:
        diff=np.array([int(rows["student"][s]["win"])-int(rows[arm][s]["win"]) for s in seeds])
        boot=np.random.default_rng(162073).choice(diff,(8000,len(diff))).mean(axis=1)
        paired[arm]=dict(gains=int(sum(diff>0)),losses=int(sum(diff<0)),difference=float(diff.mean()),interval=np.quantile(boot,[.025,.975]).tolist())
    record("student-exam-result",dict(n=len(seeds),design=sha(file),pairs=paired,
          wins={k:sum(r["win"] for r in data.values()) for k,data in rows.items()},at=time.time()))


def main():
    design()
    while not read(here/"earlier-ema-24444.json")["complete"]:
        if (here/"stop-standby-eval").exists():return
        time.sleep(10)
    for arm in arms:
        if arm=="student":
            while not (here/"student-fit.json").exists():
                if (here/"stop-standby-eval").exists():return
                time.sleep(10)
        if (here/"stop-standby-eval").exists():return
        if not (here/("student-exam-start-"+arm+".json")).exists():launch(arm)
        while not (here/"stop-standby-eval").exists():
            if harvest(arm):break
            time.sleep(22)
    if not (here/"stop-standby-eval").exists():summary()


if __name__=="__main__":main()
