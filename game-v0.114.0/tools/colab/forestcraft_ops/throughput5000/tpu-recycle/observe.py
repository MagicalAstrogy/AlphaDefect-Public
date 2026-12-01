"""Measure actual native replacements on the active TPU collector without moving any training data."""
import importlib
import json
from pathlib import Path
import statistics
import sys
import time
from collections import Counter

here = Path(__file__).resolve().parent
t = here.parent
sys.path.insert(0, str(t / "tpu-v6e1"))
m = importlib.import_module("tpu-control")
report = m.report.parent / "tpu-recycle"


def record(name, value):
    for directory in (here, report):
        m.save(directory / (name + ".json"), value)


def sample():
    binding = m.read(m.c / "active-direct-state.json")
    health = m.read(Path(binding["directory"]) / "health.json")
    assert health["device"]["boot"] == binding["tpu_boot"] and time.time()-health["at"] < 150
    pid = health["device"]["pid"]
    measured = m.inspect_direct("""
import psutil, statistics
start=json.loads((w/'collector-start.json').read_bytes())
assert start['pid']==pid and start['boot']==expected_boot and int((b/'collector.pid').read_text())==pid
collector=psutil.Process(pid)
children=[]
for p in collector.children(recursive=True):
    try:
        if p.name()=='dotnet' and any(a.endswith('/Sts2Headless.dll') for a in p.cmdline()):
            status={k:int(v.split()[0]) for k,v in [s.split(':',1) for s in (Path('/proc')/str(p.pid)/'status').read_text().splitlines() if s.startswith(('RssAnon:','VmHWM:'))]}
            children.append((time.time()-p.create_time(),status['RssAnon']/1024,status['VmHWM']/1024))
    except (FileNotFoundError,ProcessLookupError,psutil.NoSuchProcess):
        continue
assert len(children)>=start['envs']-2
with (w/'collect.log').open('rb') as f:
    f.seek(start['log_offset'])
    sizes=[int(l.split(b'anonymous memory ')[1].split()[0]) for l in f if b' replaced by ' in l and b' at episode reset, anonymous memory ' in l]
now=time.time();age=now-start['time']
def summary(a):
    return dict(min=min(a),median=statistics.median(a),max=max(a))
print(json.dumps(dict(boot=expected_boot,pid=pid,start=start['time'],elapsed=age,native_count=len(children),
    threshold=int(collector.environ()['STS2_ACTOR_ENGINE_RECYCLE_MIB']),events=len(sizes),events_per_second=len(sizes)/age,
    replacement_anon_mib=summary(sizes) if sizes else {},current_age_s=summary([x[0] for x in children]),
    current_anon_mib=summary([x[1] for x in children]),peak_rss_mib=summary([x[2] for x in children]),
    available_gib=psutil.virtual_memory().available/2**30,release=start['release'],at=now)))
""", pid=pid, probe_timeout=35)
    points={}
    with (Path(binding["directory"]) / "health.jsonl").open() as stream:
        for line in stream:
            if not line.endswith("\n"):
                continue
            row=json.loads(line)
            d=row.get("device",{})
            q=d.get("measured") or {}
            if (d.get("pid")==pid and q.get("pid")==pid and q.get("boot")==measured["boot"]
                    and measured["at"]-3600 <= q.get("time",0) <= measured["at"]):
                points[q["time"]]=q
    # A census of processes can include a retiring engine. The running collector's
    # allocation and the admission-time native mappings establish the world count.
    assert points and int(health["device"]["worlds"])==240
    measured["recent_host"]=dict(samples=len(points),seconds=max(points)-min(points),
        native_counts=dict(sorted(Counter(q["envs"] for q in points.values()).items())),
        min_available_gib=min(q["available_gib"] for q in points.values()),
        median_cpu_percent=statistics.median(q["cpu"] for q in points.values()))
    return measured


if __name__=="__main__":
    q=sample()
    record(sys.argv[1],q)
    print(json.dumps(q))
