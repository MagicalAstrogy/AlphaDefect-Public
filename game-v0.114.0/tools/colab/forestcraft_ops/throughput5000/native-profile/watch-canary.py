"""Verify use of the new engine's actual trajectories before measuring the unchanged production topology."""
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from canary import actual,native,out,r,save,w

cutpath=out/"canary-policy-boundary.json"
receipt=out/"canary-admission.json"
def inspect():
    state=actual()
    if not state["real"]:return "Awaiting the new collector executable"
    if not cutpath.exists():
        live=native(2**31);assert live["native"]
        save(cutpath,dict(upper_version_of_retired_process=live["version"],old_process_ended=True,new_pid=state["pid"],at=time.time()))
    bound=json.loads(cutpath.read_text())["upper_version_of_retired_process"]
    if len(state["engines"])!=48 or state.get("trajs",0)<=0 or state.get("status_started",0)<state["process_started"]-1:
        return f"Verified {len(state['engines'])}/48 native processes; waiting for the new collector publication"
    assert state["restarts"]==0
    official={}
    with (r/"log.jsonl").open("rb") as f:
        for line in f:
            if line.endswith(b"\n"):
                x=json.loads(line)
                if x['version']>=bound:official[x['version']]={k:x[k] for k in ('epochs','nan_skipped','total_steps','remote_used')}
    observed=native(bound+1)
    for a in sorted(observed['records'],key=lambda a:a['version']):
        v=a['version']
        if v not in official or v-1 not in official:continue
        src=a['ranks']
        if not all(k in src and src[k][1]>bound and src[k][0]>0 for k in ("700","701")):continue
        o=official[v];assert a['rows']==o['total_steps']-official[v-1]['total_steps']==sum(x[0] for x in src.values())
        assert a['epochs']==o['epochs'] and a['skipped']==o['nan_skipped']==0
        assert sum(x[0] for k,x in src.items() if int(k)>=100)==o['remote_used']
        save(receipt,dict(cutoff=bound,version=v,rows=a["rows"],effective_steps=o["total_steps"],
                          ranks={k:dict(used=src[k][0],policy_min=src[k][1],policy_max=src[k][2]) for k in ("700","701")},native=state))
        return "VERIFIED"
    return f"Through v{max(official,default=bound)} waiting for fresh committed rows from both new-engine actors"
while not receipt.exists():
    try:message=inspect()
    except (OSError,subprocess.SubprocessError,RuntimeError,ValueError) as exc:message=type(exc).__name__
    print(message,flush=True)
    if not receipt.exists():time.sleep(25)
while not (r/"performance_5000/trainer-hardware/released.json").exists():
    time.sleep(15)
bound=json.loads(receipt.read_text())["cutoff"];window=w.parent/"hardware/window.py"
os.execv(sys.executable,[sys.executable,"-u",str(window),"native-listener-canary","--ranks","700","701","--cutoff",str(bound),"--retired-ranks","200","201"])
