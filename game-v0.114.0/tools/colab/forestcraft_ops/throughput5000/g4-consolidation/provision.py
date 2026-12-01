"""Claim at most one named G4 for the single-Colab-machine trial and account for its marginal CU rate."""
import argparse
import fcntl
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

d=Path(__file__).resolve().parent;t=d.parent;c=t.parent
sys.path.insert(0,str(t/"hardware"));sys.path.insert(0,str(c/"ritsu-06161"))
import provider
from stage import root,save
out=root/"python/runs/forestcraft_colab/performance_5000/g4-consolidation";out.mkdir(exist_ok=True)
name="sv-elf-g4-one"
def read(path):return json.loads(path.read_text())
def endpoint_identity():
    script="from colab_cli.common import state;from colab_cli.auth import AuthProvider;import hashlib,sys;state.auth_provider=AuthProvider.ADC;s=state.store.get(sys.argv[1]);assert s and s.name==sys.argv[1];print(hashlib.sha256(s.endpoint.encode()).hexdigest())"
    q=subprocess.run([provider.cli_python,"-I","-c",script,name],capture_output=True,timeout=12)
    if q.returncode or not re.fullmatch(r"[0-9a-f]{64}",q.stdout.decode().strip()):raise RuntimeError("No official identity stamp for the allocated Colab")
    return q.stdout.decode().strip()
def list_now():
    return re.findall(r"\[([^\[\]]+)\](?=\s)",provider.official(["sessions"],timeout=55))
def live_rates():
    msg=provider.official(["usage"],timeout=55)
    return dict(rate=float(re.search(r"Usage rate:\s*([\d.]+)",msg)[1]),balance=float(re.search(r"Current balance:\s*([\d.]+)",msg)[1]),
        count=int(re.search(r"Active assignments:\s*(\d+)",msg)[1]),time=time.time())
def rates(names):
    try:q=live_rates();q["source"]="live Colab consumption";return q
    except (RuntimeError,OSError,subprocess.SubprocessError):
        source=root/"python/runs/forestcraft_colab/performance_5000/hardware/weights-zstd-mixed-routes.json"
        q=read(source)["billing_after"]
        if set(q["active_names"])!=set(names) or time.time()-q["time"]>7200:return None
        return dict(rate=q["rate_cu_per_hour"],balance=q["balance"],count=q["active_assignments"],time=q["time"],source="last official consumption reading for the same assignments")
def assign(high):
    lock=(d/"allocate.lock").open("a");fcntl.flock(lock,fcntl.LOCK_EX)
    tracked=d/"allocation.json";intent=d/"intent.json"
    for retry in range(3):
        try:before=list_now();break
        except (OSError,RuntimeError,subprocess.SubprocessError):
            if retry==2:raise
            time.sleep(4+retry*3)
    if name in before:
        if tracked.is_file():return read(tracked)
        assert intent.is_file() and name not in read(intent)["existing"]
        old=read(intent);after=before;code=None;reason="confirmed existing owned request"
    else:
        if tracked.is_file():raise RuntimeError("The previous G4 allocation is absent, reconcile its end before requesting another")
        r=rates(before);assert r and r["balance"]>35
        old=dict(name=name,variant="G4",high_mem=high,existing=before,before=r,requested=time.time())
        save(intent,old)
        env=dict(provider.env,COLAB_CLI_ASSIGN_RETRIES="0",COLAB_CLI_REQUEST_TIMEOUT="75")
        try:
            proc=subprocess.run([provider.cli_python,str(d/"observe-provider.py"),"--auth=adc","new","-s",name,"--gpu","G4",*(["--high-mem"] if high else [])],
                                capture_output=True,text=True,env=env,timeout=220)
            safe=[line.strip() for line in (proc.stdout+"\n"+proc.stderr).splitlines() if re.fullmatch(r"HTTP \d{3}: provider [a-zA-Z_]+ response|PROVIDER [a-zA-Z_]+: [a-zA-Z]+",line.strip())]
            details=[json.loads(line.partition(" ")[2]) for line in (proc.stdout+"\n"+proc.stderr).splitlines() if line.startswith("FORESTCRAFT_PROVIDER ")]
            code=proc.returncode;reason=safe[-1] if safe else ("requested" if code==0 else "official client returned a failure")
            if details:reason=details[-1]
        except subprocess.TimeoutExpired:
            code=124;reason="official allocation reply timed out"
        after=None
        for retry in range(4):
            try:after=list_now();break
            except (OSError,RuntimeError,subprocess.SubprocessError):time.sleep(5)
        if after is None:raise RuntimeError("The G4 request was sent, awaiting authoritative assignment reconciliation")
    acquired=name in after
    value=dict(session=name,variant="G4",allocated=acquired,at=time.time(),high_mem=old["high_mem"],before=old["before"],before_names=old["existing"],
        after_names=after,response=reason,exit=code)
    if acquired:
        # Record custody before accounting or bootstrap: this is the only extra resource this controller can terminate.
        save(tracked,value);save(out/"allocation.json",value)
        value["endpoint_sha256"]=endpoint_identity();save(tracked,value);save(out/"allocation.json",value)
    with (out/"requests.jsonl").open("a") as f:f.write(json.dumps(value)+"\n")
    if acquired:
        try:new=live_rates()
        except (RuntimeError,OSError,subprocess.SubprocessError):new=None
        if new and set(after)-{name}==set(old["existing"]):
            value["after"]=new;value["marginal_cu_h"]=new["rate"]-old["before"]["rate"];save(tracked,value);save(out/"allocation.json",value)
    print("G4 assignment",acquired,reason,value.get("marginal_cu_h"),flush=True)
    return value
def release(why):
    owned=read(d/"allocation.json");assert owned["session"]==name and owned["allocated"] and name not in owned["before_names"]
    if (d/"promoted.json").is_file() or ((out/"source-fence.json").is_file() and not (out/"old-source-resumed.json").is_file()):
        raise RuntimeError("A canonical generation is protected on this G4")
    current=list_now()
    if name in current:
        expected=owned.get("endpoint_sha256")
        if expected:assert endpoint_identity()==expected
        elif (d/"hardware.json").is_file():
            from stage import remote
            probe=remote(name,"from pathlib import Path;print(Path('/proc/sys/kernel/random/boot_id').read_text().strip())").decode().strip()
            assert probe==read(d/"hardware.json")["boot"]
        else:raise RuntimeError("Check the candidate ownership stamp before release")
        provider.official(["stop","-s",name],timeout=70)
    result=list_now()
    assert name not in result
    receipt=dict(session=name,confirmed_absent=True,reason=why,time=time.time(),survivors=result)
    save(d/"released.json",receipt);save(out/"released.json",receipt)
    subprocess.run(["systemctl","--user","stop","forestcraft-combined-g4-links.service","forestcraft-g4-one-control.service"],capture_output=True,timeout=22)
    return receipt

def occupied_extension(active):
    lease_path=d/"active-trial-extension.json"
    if not lease_path.exists():return False
    lease=read(lease_path)
    if lease["endpoint_sha256"]!=active["endpoint_sha256"] or time.time()>=lease["until"]:return False
    from stage import remote
    query="boot="+repr(lease["boot"])+"\n"+'''
from pathlib import Path
import json,os,time
assert Path("/proc/sys/kernel/random/boot_id").read_text().strip()==boot
w=Path("/content/forestcraft_combined_g4");busy=[]
for label in ("hybrid","contention","affinity","canonical-handoff"):
 f=w/(label+"-launch.json")
 if not f.is_file():continue
 pid=json.loads(f.read_text())["pid"];p=Path("/proc")/str(pid)/"cmdline"
 if p.is_file() and os.fsencode(w/(label+"-job.py")) in p.read_bytes().split(bytes(1)):busy.append(label)
recent=any(p.is_file() and time.time()-p.stat().st_mtime<180 for p in (w/"affinity-complete.json",w/"hybrid-complete.json"))
print(json.dumps(dict(busy=busy,recent_final_result=recent,at=time.time())))
'''
    last=d/"active-test-heartbeat.json"
    try:
        observation=json.loads(remote(name,query,timeout=18))
        save(last,observation)
        return bool(observation["busy"] or observation["recent_final_result"])
    except (RuntimeError,subprocess.SubprocessError,OSError):
        return last.is_file() and time.time()-read(last)["at"]<480 and bool(read(last)["busy"])

if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("op",choices=("request","expire","release"));ap.add_argument("--high-mem",action="store_true");ap.add_argument("--reason",default="")
    a=ap.parse_args()
    if a.op=="request":assign(a.high_mem)
    elif a.op=="release":assert a.reason;print(release(a.reason))
    elif (d/"allocation.json").is_file() and not (d/"released.json").is_file() and not (d/"promoted.json").is_file():
        active=read(d/"allocation.json")
        fenced=(out/"source-fence.json").is_file() and not (out/"old-source-resumed.json").is_file()
        if not fenced and time.time()-active["at"]>=78*60 and not occupied_extension(active):print(release("Bounded unpromoted combined trainer/sampler pilot expired"))
