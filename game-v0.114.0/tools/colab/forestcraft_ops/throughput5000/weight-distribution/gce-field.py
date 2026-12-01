"""Compare the same serving GCE ranks on the management relay and the direct L4 route."""
import argparse
import bisect
import collections
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

here = Path(__file__).resolve().parent
cache = here.parents[1]
sys.path[:0] = [str(cache/"ritsu-06161"), str(here.parent/"hardware")]
from stage import remote, root, save
from window import read, native, analyze

run = root/"python/runs/forestcraft_colab"
perf = run/"performance_5000"
out = perf/"weight-distribution"
ranks = ["500", "501", "502"]
active_stage = cache/"gce-west4/active-stage.json"
stage = read(active_stage) if active_stage.is_file() else read(out/"staged-transport/gce.json")
enrol = read(out/"gce-direct-enrolment.json")

def node(code, **params):
    header = "\n".join(k+"="+repr(v) for k,v in dict(stage=stage, port=enrol["collector_port"], **params).items())
    for attempt in range(6):
        try:return json.loads(remote("gce", header+"\n"+code, timeout=157))
        except (OSError, RuntimeError, subprocess.SubprocessError) as exc:
            msg=str(exc).lower()
            if attempt==5 or not any(x in msg for x in ("connection timed out","connection reset","broken pipe","timed out after","connection refused")):raise
            time.sleep(min(15,3+attempt*2))

inspect_code = """
from pathlib import Path
import fcntl, hashlib, json, os, shlex, subprocess, sys, time
unit = "forestcraft-gce-collector.service"
campaign = Path("/content/sv_rl")
assert Path("/proc/sys/kernel/random/boot_id").read_text().strip() == stage["boot"]
dest = Path(stage["updated_project"])
work = dest.parents[1]
def process():
    pid = int(subprocess.check_output(["systemctl","show",unit,"-p","MainPID","--value"]))
    pr = Path("/proc")/str(pid)
    args = [os.fsdecode(s) for s in (pr/"cmdline").read_bytes().split(bytes(1)) if s]
    env = dict(os.fsdecode(s).split("=",1) for s in (pr/"environ").read_bytes().split(bytes(1)) if b"=" in s)
    cwd = Path(os.readlink(pr/"cwd"))
    cfg = cwd/args[args.index("--config")+1]
    rd = cwd/args[args.index("--run-dir")+1]
    return dict(pid=pid,args=args,config_sha=hashlib.sha256(cfg.read_bytes()).hexdigest(),dll=env["STS2_DLL"],run_dir=str(rd))
def write(path, obj):
    temp=path.with_suffix(".new")
    temp.write_text(json.dumps(obj))
    os.replace(temp,path)
"""
def status():
    return node(inspect_code + """
p=process()
p["status"]=json.loads((Path(p["run_dir"])/"collector.json").read_text())
print(json.dumps(p))
""")

def switch(arm):
    original = read(out/"gce-field-original.json")
    return node(inspect_code+'''
lock=(work/"field.lock").open("a")
fcntl.flock(lock,fcntl.LOCK_EX)
old=process()
orig=original["args"]
new_entry=str(dest/"tools/remote/remote_actors.py")
entry=next(i for i,v in enumerate(orig) if v.endswith("/tools/remote/remote_actors.py"))
def params(which):
    a=orig.copy()
    if which!="relay":
        a[entry]=new_entry
        a+=["--weight-port",str(port),"--weight-codec",which]
    return a
assert old["args"] in [params(k) for k in ("relay","zlib","zstd")]
assert old["config_sha"]==original["config_sha"] and old["dll"]==original["dll"]
assert "--weight-deltas" in orig and orig[orig.index("--port")+1]=="47321"
assert [orig[orig.index("--"+k)+1] for k in ("rank0","actors","envs","actor-threads")]==["500","3","10","2"]
for name,h in stage["hashes"].items():
    if name.endswith(".py"):assert hashlib.sha256((dest/name).read_bytes()).hexdigest()==h
conf=Path("/etc/systemd/system")/(unit+".d")/"95-forestcraft-direct-weights.conf"
def body(which):
    a=params(which)
    assert not any(any(ch in v for ch in ("\\n","\\r","$","%")) for v in a)
    return "[Service]\\nExecStart=\\nExecStart="+shlex.join(a)+"\\n"
if conf.exists():assert conf.read_text() in [body(k) for k in ("zlib","zstd")]
if old["args"]==params(arm):
    assert (not conf.exists()) if arm=="relay" else conf.read_text()==body(arm)
    print(json.dumps(dict(previous=old["pid"],current=old["pid"],arm=arm,unchanged=True)))
    sys.exit()
oldconf=conf.read_text() if conf.exists() else None
def install(content):
    if content is None:
        if conf.exists():subprocess.run(["sudo","-n","rm","--",str(conf)],check=True)
    else:
        local=work/"95-field.conf"
        local.write_text(content)
        subprocess.run(["sudo","-n","install","-m","0644",str(local),str(conf)],check=True)
    subprocess.run(["sudo","-n","systemctl","daemon-reload"],check=True)
    subprocess.run(["sudo","-n","systemctl","restart",unit],check=True,timeout=95)
try:
    install(None if arm=="relay" else body(arm))
    for _ in range(18):
        time.sleep(.5)
        try:actual=process()
        except (FileNotFoundError,ValueError,KeyError):continue
        if actual["args"]==params(arm) and actual["config_sha"]==old["config_sha"] and actual["dll"]==old["dll"]:break
    else:raise RuntimeError("Managed service did not accept the exact requested launch arguments")
except Exception:
    install(oldconf)
    raise
record=dict(previous=old["pid"],current=actual["pid"],arm=arm,at=time.time(),actual=actual)
write(work/("latest-"+arm+".json"),record)
print(json.dumps(record))
''', original=original, arm=arm)

def analyze_sources(label):
    raw=read(perf/"hardware"/(label+".json"))
    w=raw["window"]
    with (run/"log.jsonl").open() as stream:
        policies=[{k:v[k] for k in ("time","version","rank_lag","total_steps")} for line in stream if line.endswith("\n") for v in [json.loads(line)]]
    times=[v["time"] for v in policies]
    selected=[v for v in policies if w["start_version"]<=v["version"]<=w["end_version"]]
    by_rank=collections.defaultdict(lambda:[0,0,0])
    for v in selected:
        for rank,(received,stale,age) in v["rank_lag"].items():
            agg=by_rank[rank];agg[0]+=received;agg[1]+=stale;agg[2]+=age*received
    by_rank={k:dict(received=a,stale=b,stale_fraction=b/a,mean_source_age=c/a,verified_used=raw["confirmed_ppo_by_rank"].get(k,0)) for k,(a,b,c) in by_rank.items() if a}
    installs={}
    for line in (run/"collectors/gce-singapore/history.jsonl").open():
        if not line.endswith("\n"):continue
        m=json.loads(line);s=m.get("status") or {};at=s.get("weights_t",0)
        if not w["first_time"]<=at<=w["last_time"] or not s.get("weight_transfer_s"):continue
        i=bisect.bisect_right(times,at)-1
        if i<0:continue
        installs[s["version"]]=dict(lag_versions=policies[i]["version"]-s["version"],seconds=s["weight_transfer_s"],
            bytes=s.get("weight_wire_bytes"),route=s.get("weight_route","relay"),codec=s.get("weight_codec","zlib"),at=at)
    gce_total=sum(by_rank[k]["received"] for k in ranks);gce_stale=sum(by_rank[k]["stale"] for k in ranks)
    committed=sum(raw["confirmed_ppo_by_rank"].values())
    return dict(label=label,first_version=w["start_version"],last_version=w["end_version"],wall_s=w["elapsed_s"],
        step_delta=w["steps"],committed_sps=w["steps"]/w["elapsed_s"],verified_nonskipped_steps=committed,partial_updates=raw["unconfirmed_partial_updates"],
        whole_stale_fraction=w["stale_received_fraction"],gce_stale_fraction=gce_stale/gce_total,gce_verified_sps=sum(by_rank[k]["verified_used"] for k in ranks)/w["elapsed_s"],
        wait=w["collect_wall_share"],ppo_wall_share=w["ppo_wall_share"],mean_gpu=w.get("mean_gpu"),peak_gpu_gib=w.get("gpu_peak_gib"),
        gce_cpu=w["collectors"]["gce-singapore"]["cpu"],rank_lag=by_rank,observed_gce_installs=installs)

def wait_for(path):
    while not path.is_file():time.sleep(15)

def field(arm):
    before="final-room-fleet" if arm=="zlib" else "weights-direct-zlib-gce"
    if arm=="zlib":wait_for(perf/"native-final-room/throughput-comparison.json")
    else:wait_for(out/"zstd-origin-verified.json")
    wait_for(perf/"hardware"/(before+".json"))
    if not (out/"gce-field-original.json").exists():
        orig=status()
        assert "--weight-port" not in orig["args"] and orig["pid"]>0 and "native-526567384b79" in orig["dll"]
        save(out/"gce-field-original.json",orig)
    handover=out/("gce-field-"+arm+"-started.json")
    if not handover.is_file():
        boundary=native(2**31)["version"]
        change=switch(arm)
        save(handover,dict(cutoff=boundary,change=change))
    launched=read(handover)
    cutoff=launched["cutoff"]
    receipt=out/("gce-field-"+arm+"-ready.json")
    if not receipt.is_file():
        deadline=time.monotonic()+410
        while time.monotonic()<deadline:
            try:
                p=status();s=p["status"]
                if p["pid"]==launched["change"]["current"] and s.get("weight_route")=="direct" and s.get("weight_port")==enrol["collector_port"] and s.get("weight_codec")==arm and s["version"]>cutoff and s.get("alive")==3:
                    save(receipt,dict(process=p,cutoff=cutoff));break
            except (OSError,ValueError,RuntimeError,subprocess.SubprocessError):pass
            time.sleep(12)
        else:
            fallback=switch("relay" if arm=="zlib" else "zlib")
            save(out/("gce-field-"+arm+"-fallback.json"),fallback)
            raise RuntimeError("Fresh installations via the intended codec and route did not appear on the serving actors")
    if arm=="zlib":wait_for(out/"rtc-lab-phase-ended.json")
    label="weights-direct-"+arm+"-gce"
    while True:
        try:msg=analyze(label,ranks,cutoff,600)
        except (OSError,RuntimeError,subprocess.SubprocessError,ValueError) as exc:
            print("Rechecking collection",type(exc).__name__,flush=True);time.sleep(16);continue
        print(msg,flush=True)
        if msg.startswith("COMPLETE"):break
        time.sleep(23)
    a,b=analyze_sources(before),analyze_sources(label)
    assert len(b["observed_gce_installs"])>=3
    save(out/("gce-field-"+arm+"-comparison.json"),dict(before=a,after=b,change=launched,policy_lag_limit=6))
    print("Compared",arm,"committed/s",a["committed_sps"],b["committed_sps"],"fresh GCE decisions/s",a["gce_verified_sps"],b["gce_verified_sps"],flush=True)
if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("arm",choices=("zlib","zstd","relay"))
    arm=ap.parse_args().arm
    if arm=="relay":print(switch("relay"))
    else:field(arm)
