"""Record the separate, untouched ten-minute baseline requested after RitsuLib acceptance."""
import json
import math
import re
import statistics
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

c=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(c/"ritsu-06161"))
from stage import remote,root,reports as ritsu,save
from finish import finish

out=root/"python/runs/forestcraft_colab/performance_5000"
log=out.parent/"log.jsonl"

def native_state():
    return json.loads(remote("sv-elf", r"""
from pathlib import Path
import json,time
b=Path('/content/sv_rl');r=b/'runs/forestcraft';p=int((b/'forestcraft-job.pid').read_text());f=Path(f'/proc/{p}/cmdline')
s=json.loads((r/'status.json').read_text())
print(json.dumps(dict(live=f.exists() and any(x.endswith(b'/ritsu-06161/release/game-v0.114.0/python/train_defect.py') for x in f.read_bytes().split(bytes(1))),
    pid=p,version=s['version'],steps=s['total_steps'],age=round(time.time()-s['time']),error=(r/'eval_error.txt').exists())))
"""))

def collect():
    if not (ritsu/"acceptance.json").is_file():return "Awaiting completed RitsuLib acceptance"
    if not (ritsu/"completed.json").is_file():finish()
    done=json.loads((ritsu/"completed.json").read_text())
    rows={}
    with log.open("rb") as f:
        for line in f:
            if not line.endswith(b"\n"):continue
            r=json.loads(line)
            if r["version"]>=done["at_version"]+2 and r["time"]>=done["at_time"]:
                rows[r["version"]]={k:r[k] for k in ("version","time","t_ppo","t_collect")}
    if len(rows)<2:return "Waiting for the first updates after disabling the audit"
    anchor=min(rows);first=anchor+1
    end=next((v for v,r in rows.items() if r["time"]>=rows[anchor]["time"]+600),None)
    if not (out/"baseline-start.json").exists():
        save(out/"baseline-start.json",dict(release=done["release"],source_pid=done["expected_pid"],anchor=anchor,
                                          anchor_time=rows[anchor]["time"],first_included=first,after_acceptance=done["at_time"]))
    if end is None:return f"Baseline v{first}: {round(rows[max(rows)]['time']-rows[anchor]['time'])} of 600 seconds"
    report=json.loads(subprocess.check_output(["python3",str(c/"capacity.py"),str(first),str(end)]))
    report["fresh_received_by_rank"]=report.pop("used_by_rank")
    times=sorted(rows[i]["t_ppo"] for i in range(first,end+1))
    report.update(ppo_p50_s=statistics.median(times),ppo_p95_s=times[math.ceil(.95*len(times))-1],ppo_s_per_10000=10000*sum(times)/report["steps"],
                  learner_wait_pct=100*sum(rows[i]["t_collect"] for i in range(first,end+1))/(rows[end]["time"]-rows[anchor]["time"]),
                  stale_received_pct=100*report["stale_received_fraction"],configuration="16384 effective rows per batch, 3 PPO epochs",
                  release=done["release"],supervisor=done["expected_pid"],base_time_utc=datetime.fromtimestamp(rows[anchor]["time"],timezone.utc).isoformat())
    src=r"""
from pathlib import Path
import json,re,datetime
b=Path('/content/sv_rl');r=b/'runs/forestcraft'
lines=[]
with (r/'train.log').open(errors='replace') as f:
    for line in f:
        m=re.match(r'[VWIE](\d{2})(\d{2}) (\d\d:\d\d:\d\d\.\d+)\s+(\d+)',line)
        if not m or int(m[4])!=pid:continue
        year=datetime.datetime.fromtimestamp(start,datetime.timezone.utc).year
        t=datetime.datetime.fromisoformat(f'{year}-{m[1]}-{m[2]}T{m[3]}+00:00').timestamp()
        if start<=t<=stop and any(s in line for s in ('hit config.recompile_limit','last reason:',"function: ")):
            lines.append(line.strip())
print(json.dumps(lines))
"""
    report["cache_limit_log_lines"]=json.loads(remote("sv-elf",f"start={rows[anchor]['time']!r};stop={rows[end]['time']!r};pid={done['expected_pid']}\n"+src))
    report["compile_log_scope"]="Default production verbosity only reports cache-limit events; exact recompile comparisons require matched verbose runs."
    save(out/"initial-baseline.json",report)
    return f"COMPLETE v{first}-{end} {report['steps_per_second']} committed steps/s"


if __name__=="__main__":
    while True:
        try:
            state=native_state()
            if not state["live"] or state["error"]:raise RuntimeError(str(state))
            result=collect();print(state["pid"],state["version"],result,flush=True)
            if result.startswith("COMPLETE"):break
        except (subprocess.SubprocessError,OSError) as exc:
            print("Retrying the same control connection",type(exc).__name__,flush=True)
        time.sleep(32)
