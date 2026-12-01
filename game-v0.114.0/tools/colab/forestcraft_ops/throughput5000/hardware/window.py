"""Measure whole committed updates and audited collector contributions across a hardware transition."""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

h=Path(__file__).resolve().parent;c=h.parent.parent
sys.path.insert(0,str(c/"ritsu-06161"))
from stage import root,remote,save
from provider import inventory
run=root/"python/runs/forestcraft_colab"
out=run/"performance_5000/hardware"
out.mkdir(parents=True,exist_ok=True)
def read(p):return json.loads(p.read_text())


def native(start,node=None):
    code=r"""
from pathlib import Path
import hashlib,json,os
b=Path('/content/sv_rl');r=b/'runs/forestcraft';p=(b/'forestcraft-job.pid').read_text().strip()
args=[os.fsdecode(a) for a in (Path('/proc')/p/'cmdline').read_bytes().split(bytes(1)) if a]
entry=next((a for a in args if a.endswith('/train_defect.py')),None)
observer=next((Path(a).parent/'ppo-ranks.jsonl' for a in args if a.endswith('/ppo-audit.py')),None)
rows=[]
if observer and observer.exists():
 with observer.open('rb') as f:
  for l in f:
   if l.endswith(b'\n'):
    a=json.loads(l)
    if a['version']>=start:
     rows.append(dict(version=a['version'],rows=a['rows'],steps=a['total_steps'],epochs=a['epochs'],skipped=a['nan_skipped'],
                      ranks={k:[v['used'],v['min_policy'],v['max_policy']] for k,v in a['ranks'].items()}))
st=json.loads((r/'status.json').read_text())
cfg=Path(args[args.index('--config')+1]) if entry else None
effective=(r/'config.json').read_bytes() if cfg else None
print(json.dumps(dict(native=bool(entry),pid=int(p),version=st['version'],entry=entry,audit=str(observer) if observer else None,
                      startup_config_sha=hashlib.sha256(cfg.read_bytes()).hexdigest() if cfg else None,
                      config_sha=hashlib.sha256(effective).hexdigest() if effective else None,records=rows)))
"""
    primary=node or json.loads((c/"campaign-ownership.json").read_text()).get("learner_session","sv-elf")
    return json.loads(remote(primary,f"start={start}\n"+code))


def analyze(label,rank_ids,cutoff,duration,retired_ranks=(),*,independent_intake=False):
    if not (run/"performance_5000/learning-decision.json").is_file():return "Awaiting the paired on-policy learning decision"
    settings=out/(label+"-anchor.json");dest=out/(label+".json")
    if dest.is_file():return "COMPLETE "+label
    if not settings.exists():
        now=native(2**31)
        if not now["native"] or not now["audit"]:return "Waiting for the mainline learner with exact rank attribution"
        config=dict(current_at_request=now["version"],cutoff=cutoff if cutoff is not None else now["version"],
                    first_allowed=now["version"]+1,config_sha=now["config_sha"],entry=now["entry"],ranks=rank_ids,
                    duration=duration,retired_ranks=list(retired_ranks),started=time.time(),billing_before=inventory())
        save(settings,config)
    config=read(settings)
    assert config["ranks"]==rank_ids and config["duration"]==duration and config.get("retired_ranks",[])==list(retired_ranks)
    now=native(config["first_allowed"])
    if not now["native"] or not now["audit"]:return "Waiting for the real audited learner"
    assert now["config_sha"]==config["config_sha"] and now["entry"]==config["entry"],"Hardware window straddles a learner configuration change"
    records={r["version"]:r for r in now["records"]}
    official={}
    with (run/"log.jsonl").open("rb") as file:
        for line in file:
            if line.endswith(b"\n"):
                r=json.loads(line)
                if r["version"]>=config["first_allowed"]-1:
                    official[r["version"]]={k:r[k] for k in ("time","total_steps","epochs","nan_skipped","remote_used","rank_lag")}
    valid={}
    for v in sorted(records.keys()&official.keys()):
        a=records[v];r=official[v]
        if v-1 not in official:continue
        assert a["steps"]==r["total_steps"] and a["rows"]==r["total_steps"]-official[v-1]["total_steps"]
        assert a["rows"]==sum(x[0] for x in a["ranks"].values()) and r["remote_used"]==sum(x[0] for k,x in a["ranks"].items() if int(k)>=100)
        assert a["epochs"]==r["epochs"] and abs(a["skipped"]-r["nan_skipped"])<1e-6
        if a["epochs"]>0 and a["skipped"]==0:valid[v]=a
    if not valid:return f"v{now['version']}: waiting for a complete valid PPO update"
    def ready(a):
        return all(k in a["ranks"] and a["ranks"][k][0]>0 and a["ranks"][k][1]>config["cutoff"] for k in rank_ids)
    last_retired=max((v for v,rec in records.items() if any(rec["ranks"].get(k,[0])[0]>0 for k in retired_ranks)),default=config["first_allowed"]-1)
    first_by_rank={}
    if independent_intake and rank_ids:
        for version,record in sorted(valid.items()):
            if version<=last_retired:continue
            for rank in rank_ids:
                used,oldest,_=record["ranks"].get(rank,[0,-1,-1])
                if used>0 and oldest>config["cutoff"]:first_by_rank.setdefault(rank,version)
            if len(first_by_rank)==len(rank_ids):break
        first=max(first_by_rank.values()) if len(first_by_rank)==len(rank_ids) else None
    else:
        first=next((v for v,rec in valid.items() if v>last_retired and ready(rec)),None)
    if first is None:return f"v{now['version']}: waiting for the requested fresh ranks"
    warm=official[first]["time"]+120
    anchor=next((v for v in sorted(valid) if official[v]["time"]>=warm),None)
    if anchor is None:return f"v{first}: warming after verified intake"
    latest=max(valid)
    end=next((v for v in sorted(valid) if v>anchor and official[v]["time"]>=official[anchor]["time"]+duration),None)
    if not end:return f"v{latest}: measured {official[latest]['time']-official[anchor]['time']:.0f} of {duration} seconds"
    assert all(v in records and v in official for v in range(anchor+1,end+1))
    measured=range(anchor+1,end+1)
    totals={k:sum(valid[v]["ranks"].get(k,[0,0,0])[0] for v in measured if v in valid)
            for k in sorted(set().union(*(records[v]["ranks"].keys() for v in measured)),key=int)}
    if rank_ids:
        assert all(totals.get(k,0)>0 for k in rank_ids)
    assert all(totals.get(k,0)==0 for k in retired_ranks)
    observed_8xx=sorted({"800","801"}|{k for k in totals if 800<=int(k)<900},key=int)
    windows=[v for v in measured if any(records[v]["ranks"].get(k,[0])[0] for k in observed_8xx)]
    detail=json.loads(subprocess.check_output(["python3",str(c/"capacity.py"),str(anchor+1),str(end)]))
    detail["fresh_received_by_rank"]=detail.pop("used_by_rank")
    counts={k:sum(1 for v in measured if records[v]["ranks"].get(k,[0])[0]>0) for k in observed_8xx}
    quarters=[]
    edges=[official[anchor]["time"]+(official[end]["time"]-official[anchor]["time"])*j/4 for j in range(5)]
    for j in range(4):
        bucket=[v for v in measured if edges[j]<official[v]["time"]<=edges[j+1]]
        quarters.append({k:sum(valid[v]["ranks"].get(k,[0])[0] for v in bucket if v in valid) for k in counts})
    result=dict(settings=config,window=detail,first_eligible_ppo=valid[first],confirmed_ppo_by_rank=totals,
                unconfirmed_partial_updates=[v for v in measured if v not in valid],windows_4090_rows={k:totals.get(k,0) for k in counts},
                windows_4090_updates_with_rows=counts,windows_4090_first_and_last=[min(windows),max(windows)] if windows else None,
                windows_4090_rows_per_quarter=quarters,observed_8xx_ranks=observed_8xx,
                measured_source_policy_min={k:min(records[v]["ranks"][k][1] for v in measured if k in records[v]["ranks"])
                                            for k in rank_ids},
                billing_after=inventory(),source=now["audit"])
    if first_by_rank:result["first_fresh_ppo_by_rank"]=first_by_rank
    save(dest,result)
    print(label,detail["steps_per_second"],totals,flush=True)
    return "COMPLETE "+label


if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("label");ap.add_argument("--ranks",nargs="*",default=[])
    ap.add_argument("--cutoff",type=int);ap.add_argument("--seconds",type=int,default=600)
    ap.add_argument("--retired-ranks",nargs="*",default=[])
    a=ap.parse_args()
    if not a.label.replace("-","").isalnum():raise ValueError("Invalid local measurement name")
    while True:
        try:
            message=analyze(a.label,a.ranks,a.cutoff,a.seconds,a.retired_ranks)
        except (OSError,subprocess.SubprocessError,RuntimeError,json.JSONDecodeError) as exc:
            print("Waiting for measurement transport",type(exc).__name__,flush=True)
            time.sleep(25)
            continue
        print(message,flush=True)
        if message.startswith("COMPLETE"):break
        time.sleep(30)
