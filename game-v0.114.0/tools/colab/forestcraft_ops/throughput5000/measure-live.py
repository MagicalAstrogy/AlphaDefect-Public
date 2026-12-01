"""Report guard-driven compilation and completed learner work over a prespecified live interval."""
import argparse
import collections
import json
import math
import re
import statistics
import subprocess
import sys
import time
from pathlib import Path

w=Path(__file__).resolve().parent
sys.path.insert(0,str(w.parent/"ritsu-06161"))
from stage import remote, root, save

run=root/"python/runs/forestcraft_colab"
output=run/"performance_5000"


def read_native(label):
    code=r"""
import json,time
from pathlib import Path
b=Path('/content/sv_rl');w=b/'throughput5000'/label;r=b/'runs/forestcraft'
p=int((b/'forestcraft-job.pid').read_text())
f=Path('/proc')/str(p)/'cmdline'
def read(name,default):return json.loads((w/name).read_text()) if (w/name).is_file() else default
def lines(name):return [json.loads(l) for l in (w/name).read_bytes().splitlines(keepends=True) if l.endswith(b'\n')] if (w/name).is_file() else []
status=json.loads((r/'status.json').read_text())
print(json.dumps(dict(pid=p,version=status['version'],live=f.exists() and any(x.endswith((b'/train_defect.py',b'/forestcraft-job.sh')) for x in f.read_bytes().split(bytes(1))),
    switch=read('learner-switch.json',None),observed=lines('versions.jsonl'),events=lines('compile.jsonl'),
    error=(r/'eval_error.txt').exists() or (w/'capture-errors.jsonl').exists(),gate_failed=(w/'validation-failed').exists())))
"""
    return json.loads(remote("sv-elf",f"label={label!r}\n"+code))


def summary_events(events,low,high):
    starts=[e for e in events if e["phase"]=="start" and low<=e["version"]<=high]
    ids=[e["compile_id"] for e in starts if e["trigger"]=="DYNAMO"]
    parsed=[re.fullmatch(r"(?:!\d+/)?(\d+)/(\d+)",s) for s in ids]
    assert all(parsed),ids
    repeats=[s for s,m in zip(ids,parsed) if int(m[2])>0]
    return dict(dynamo_attempts=len(ids),initial=sum(int(m[2])==0 for m in parsed),recompiles=len(repeats),
                recompiled_frames=dict(collections.Counter(s.split("/")[0] for s in repeats)),
                triggers=dict(collections.Counter(e["trigger"] for e in starts)))


def assess(label):
    native=read_native(label)
    if native["error"] or native["gate_failed"] or not native["live"]:
        raise RuntimeError(f"Live learner requires inspection: pid={native['pid']}, v{native['version']}, validation_failed={native['gate_failed']}")
    sw=native["switch"]
    if not sw or not native["observed"]:return f"v{native['version']} awaiting {label} learner initialization"
    start=sw["version"];previous=start+10
    assert native["pid"]==sw["new_pid"]
    wanted=("version","total_steps","time","t_ppo","t_collect","nan_skipped","epochs")
    rows={}
    with (run/"log.jsonl").open("rb") as f:
        for l in f:
            if l.endswith(b"\n"):
                r=json.loads(l)
                if r["version"]>=start:rows[r["version"]]={k:r[k] for k in wanted}
    if previous not in rows:return f"v{native['version']} warming to v{previous}"
    end=next((v for v in sorted(rows) if rows[v]["time"]>=rows[previous]["time"]+600),None)
    if end is None:return f"v{native['version']} measured {rows[max(rows)]['time']-rows[previous]['time']:.0f} of 600 seconds"
    if max(rows)<start+38:return f"v{native['version']} collecting 38 equal startup updates"
    observed={r["version"]:r for r in native["observed"]}
    assert {start,start+10,start+38,end}<=observed.keys()
    for v in (start,start+10,start+38,end):
        assert observed[v]["total_steps"]==rows[v]["total_steps"]
    cap=json.loads(subprocess.check_output(["python3",str(w.parent/"capacity.py"),str(previous+1),str(end)]))
    cap["fresh_received_by_rank"]=cap.pop("used_by_rank")
    times=[rows[i]["t_ppo"] for i in range(previous+1,end+1)]
    samples=[rows[i] for i in range(previous+1,end+1)]
    percent=lambda k:100*sum(r[k] for r in samples)/(rows[end]["time"]-rows[previous]["time"])
    report=dict(switch=sw,steady=cap,ppo_p50_s=statistics.median(times),ppo_p95_s=sorted(times)[math.ceil(.95*len(times))-1],
                ppo_max_s=max(times),ppo_s_per_10000=10000*sum(times)/cap["steps"],armed_after_updates=10,
                learner_wait_pct=percent("t_collect"),stale_received_pct=100*cap["stale_received_fraction"],
                skipped_updates=[r["version"] for r in samples if r["nan_skipped"]],epochs=dict(collections.Counter(r["epochs"] for r in samples)),
                cold_first_10=summary_events(native["events"],start,start+10),first_38=summary_events(native["events"],start,start+38),
                warmed_compilation=summary_events(native["events"],previous+1,end),backend_snapshot=observed[end],
                matched_first_38=dict(steps=rows[start+38]["total_steps"]-rows[start]["total_steps"],
                    seconds=rows[start+38]["time"]-observed[start]["time"],
                    steps_per_second=(rows[start+38]["total_steps"]-rows[start]["total_steps"])/(rows[start+38]["time"]-observed[start]["time"])))
    lines=json.loads(remote("sv-elf",f"pid={sw['new_pid']}\n"+r"""
from pathlib import Path
import json,re
logs=[]
with Path('/content/sv_rl/runs/forestcraft/train.log').open(errors='replace') as file:
 for line in file:
  if not re.match(r'[A-Z]\d{4} [\d:.]+\s+'+str(pid)+r' ',line):continue
  if '[__recompiles]' in line or 'last reason:' in line or 'hit config.recompile_limit' in line:
   logs.append(line.rstrip()[:1100])
print(json.dumps(logs))
"""))
    save(output/(label+"-guards.json"),dict(pid=sw["new_pid"],events=native["events"],log=lines))
    report["logged_guard_headers"]=sum("Recompiling function " in line for line in lines)
    report["logged_cache_limit_events"]=sum("hit config.recompile_limit" in line for line in lines)
    save(output/(label+"-window.json"),report)
    return f"COMPLETE {label} v{previous+1}-{end} {cap['steps_per_second']} effective decisions/s"


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("label",choices=["control","candidate","candidate2","candidate3"])
    ap.add_argument("--watch",action="store_true")
    args=ap.parse_args()
    while True:
        value=assess(args.label)
        print(value,flush=True)
        if value.startswith("COMPLETE") or not args.watch:break
        time.sleep(32)
