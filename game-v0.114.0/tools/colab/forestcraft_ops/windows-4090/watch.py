"""Watch the advertised Windows ranks at canonical learner intake and in completed PPO updates."""
import gzip
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

d=Path(__file__).resolve().parent;c=d.parent
sys.path.insert(0,str(c/"ritsu-06161"))
from stage import root,remote,save

run=root/"python/runs/forestcraft_colab"
out=run/"collectors/windows-4090"
out.mkdir(exist_ok=True,parents=True)
expected={"800","801"}
anchor=1535


def get_live(start):
    code=r"""
from pathlib import Path
import json,time
b=Path('/content/sv_rl');r=b/'runs/forestcraft';p=(b/'forestcraft-job.pid').read_text().strip();f=Path('/proc')/p/'cmdline'
args=f.read_bytes().split(bytes(1)) if f.is_file() else []
listeners=[h.split()[1] for h in Path('/proc/net/tcp').read_text().splitlines()[1:] if h.split()[3]=='0A' and h.split()[1].endswith(':'+format(47321,'04X'))]
proof={}
paths=sorted((b/'throughput5000').glob('*/ppo-ranks.jsonl'))
for path in paths:
 with path.open('rb') as stream:
  for line in stream:
   if not line.endswith(b'\n'):continue
   a=json.loads(line)
   if a["version"]>=start and any(k in a["ranks"] for k in wanted):
    a["all_used"]=sum(v["used"] for v in a["ranks"].values())
    a["remote_used"]=sum(v["used"] for k,v in a["ranks"].items() if int(k)>=100)
    a["ranks"]={k:a["ranks"][k] for k in wanted if k in a["ranks"]}
    proof[a["version"]]=a
state=json.loads((r/'archetypes_state.json').read_text());status=json.loads((r/'status.json').read_text())
print(json.dumps(dict(pid=int(p),live=bool(args) and any(v.endswith((b'/train_defect.py',b'/forestcraft-job.sh')) for v in args),
 bridge_listening=bool(listeners),version=status["version"],total_steps=status["total_steps"],mastered=state["mastered"],epoch=state["epoch"],
 phase=state["phase"],supervisor=next((v.decode() for v in args if v.endswith(b'/forestcraft-job.sh')),None),
 proof=list(proof.values()))))
"""
    primary=json.loads((c/"campaign-ownership.json").read_text()).get("learner_session","sv-elf")
    return json.loads(remote(primary,"start="+str(start)+"\nwanted={str(k) for k in range(800,900)}\n"+code,timeout=20))


def rows():
    with (run/"log.jsonl").open("rb") as f:
        for l in f:
            if l.endswith(b"\n"):
                r=json.loads(l)
                if r["version"]>=anchor:yield r


history={}
archived=d/"previous-canonical-audits.jsonl.gz"
if archived.is_file():
    with gzip.open(archived,"rt",encoding="utf-8") as stream:
        for line in stream:
            row=json.loads(line)
            history[row["version"]]=row
def observe():
    native=get_live(max(anchor,max(history,default=anchor)-3))
    audits=native.pop("proof")
    for a in audits:history[a["version"]]=a
    current={};previous=None;after=set();through_log=None
    for row in rows():
        version=row["version"];through_log=version;after.update(row["rank_lag"])
        observed={k for k in row["rank_lag"] if 800<=int(k)<900}
        if previous is not None and (observed or version in history):
            current[version]=dict(version=version,total_steps=row["total_steps"],wall=row["time"],received={},accepted={},detail={})
            hit=current[version]
            for k in expected | observed:
                raw,stale,*_=row["rank_lag"].get(k,[0,0,0])
                hit["received"][k]=dict(raw=raw,stale=stale,fresh=raw-stale)
            if version in history and previous is not None:
                a=history[version]
                assert a['total_steps']==row['total_steps'] and a['rows']==row['total_steps']-previous['total_steps']
                assert a['epochs']==row['epochs'] and abs(a['nan_skipped']-row['nan_skipped'])<1e-6
                assert a["all_used"]==a['rows'] and a["remote_used"]==row["remote_used"]
                if a['epochs']>=1 and a['nan_skipped']==0:
                    hit["accepted"]={k:a['ranks'].get(k,{}).get('used',0) for k in sorted(expected | a['ranks'].keys())}
                    hit["detail"]=a['ranks']
        previous=row
    samples={k:sum(r["received"][k]["raw"] for r in current.values()) for k in sorted(expected)}
    fresh={k:sum(r["received"][k]["fresh"] for r in current.values()) for k in sorted(expected)}
    used={k:sum(r["accepted"].get(k,0) for r in current.values()) for k in sorted(expected)}
    first={k:next((r for r in current.values() if r["accepted"].get(k,0)>0),None) for k in sorted(expected)}
    alternate=sorted({k for r in current.values() for k,v in r["accepted"].items() if v>0 and k not in expected},key=int)
    alternatives={}
    for k in alternate:
        hits=[r for r in current.values() if r["accepted"].get(k,0)>0]
        alternatives[k]=dict(first_version=hits[0]["version"],first_rows=hits[0]["accepted"][k],last_version=hits[-1]["version"],
                             confirmed_rows=sum(r["accepted"][k] for r in hits),commits=len(hits))
        if not (out/f"first-ppo-rank-{k}.json").is_file():
            save(out/f"first-ppo-rank-{k}.json",dict(rank=k,first=hits[0],attribution="Learner rank only"))
    if alternatives:
        save(out/"additional-ranks.json",dict(observed=time.time(),latest_version=native["version"],verified_log_through=through_log,ranks=alternatives))
    together=next((r for r in current.values() if all(r["accepted"].get(k,0)>0 for k in expected)),None)
    ss=subprocess.run(["ss","-Htn","state","established","( sport = :22 )"],capture_output=True,text=True,timeout=8)
    lan_sessions=sum(bool(re.search(r"(?<![\d.])192\.168\.1\.5:\d+\b",s)) for s in ss.stdout.splitlines())
    status=dict(observed=time.time(),expected_ranks=sorted(expected),anchor_version=anchor,learner=native,windows_ssh_sessions=lan_sessions,
                verified_log_through=through_log,last_rank_audit_in_log=max((v for v in current if v in history),default=None),
                received=samples,fresh_at_intake=fresh,confirmed_ppo_rows=used,additional_8xx_ppo=alternatives,first_version={k:(r["version"] if r else None) for k,r in first.items()},
                other_new_advertised_ranks=sorted(after-expected-{"0","1","2","100","101","200","201","300","301","500","501","502","600","601"},key=int))
    save(out/"status.json",status)
    if any(samples.values()) and not (out/"first-intake.json").is_file():
        save(out/"first-intake.json",next(r for r in current.values() if any(r["received"][k]["raw"] for k in expected)))
    if together and not (out/"first-ppo.json").is_file():
        save(out/"first-ppo.json",dict(same_update=together,first_individual=first))
    if together:
        end=next((r for r in current.values() if r["wall"]>=together["wall"]+600),None)
        if end and not (out/"first-ten-minutes.json").exists():
            span=[r for r in current.values() if together["version"]<r["version"]<=end["version"]]
            save(out/"first-ten-minutes.json",dict(from_version=together["version"],through_version=end["version"],
                 wall_s=end["wall"]-together["wall"],cluster_effective_steps=end["total_steps"]-together["total_steps"],
                 confirmed_ppo_rows={k:sum(r["accepted"].get(k,0) for r in span) for k in sorted(expected)}))
        save(out/"ppo-usage.json",dict(first=together["version"],latest=native["version"],verified_log_through=through_log,confirmed=used,
                                       recent_commits=[r for r in current.values() if r["version"]>=native["version"]-60 and any(r["accepted"].values())]))
    print(native["version"],native["bridge_listening"],samples,used,flush=True)
    return native["mastered"] or (run/"mastery-release.json").is_file()


if __name__=="__main__":
    while True:
        if (run/"mastery-release.json").is_file():
            break
        try:
            if observe():break
        except (OSError,subprocess.SubprocessError,RuntimeError,ValueError) as exc:
            print("Retrying admission observation",type(exc).__name__,flush=True)
        time.sleep(45)
