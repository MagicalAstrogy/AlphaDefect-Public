"""Adjust the live workstation weight relay's cgroup after measuring its reclaim stalls."""
import os
import json
from pathlib import Path
import re
import statistics
import subprocess
import time

PROJECT_ROOT = Path(
    os.environ.get("FORESTCRAFT_PROJECT_ROOT") or Path(__file__).resolve().parents[5]
).expanduser().resolve()

here = Path(__file__).resolve().parent
t = here.parent
run = PROJECT_ROOT / "python/runs/forestcraft_colab"
out = run/"performance_5000/weight-reconnect"
out.mkdir(exist_ok=True)
unit = "forestcraft-weight-relay-zstd.service"
manager = t/"weight-distribution/management"
mib = 1 << 20


def properties():
    output=subprocess.check_output(["systemctl","--user","show",unit,"-p","MainPID,ControlGroup,MemoryMax,MemoryHigh,NRestarts"],text=True)
    return dict(s.split("=",1) for s in output.strip().splitlines())


def read_json(p):
    return json.loads(p.read_bytes())


def record(name, doc):
    for folder in (here,out):
        f=folder/(name+".json")
        tmp=f.with_suffix(".pending");tmp.write_text(json.dumps(doc,indent=2)+"\n");tmp.replace(f)


def sample():
    props=properties()
    pid=int(props["MainPID"]);proc=Path("/proc")/str(pid)
    assert str(manager/"serve.py").encode() in (proc/"cmdline").read_bytes().split(bytes(1))
    cg=Path("/sys/fs/cgroup"+props["ControlGroup"])
    assert cg.name==unit
    def number(p):return int((cg/p).read_text().strip())
    def values(p):return {k:int(v) for k,v in (line.split() for line in (cg/p).read_text().splitlines())}
    psi={q.split()[0]:dict(x.split("=",1) for x in q.split()[1:]) for q in (cg/"memory.pressure").read_text().splitlines()}
    mem=values("memory.stat");ev=values("memory.events")
    free=int(next(q.split()[1] for q in Path("/proc/meminfo").read_text().splitlines() if q.startswith("MemAvailable:")))/1024
    log=manager/"serve.log"
    with log.open("rb") as f:
        length=f.seek(0,2);f.seek(max(0,length-64000))
        samples=[(int(m[1]),int(m[2]),float(m[3])) for m in re.finditer(rb"Received v(\d+), (\d+) bytes in ([0-9.]+)s",f.read())]
    weight,wire,transfer=samples[-1]
    status=read_json(run/"status.json")
    return dict(at=time.time(),pid=pid,learner=status["pid"],version=status["version"],weight=weight,wire=wire,transfer=transfer,
                high=int(props["MemoryHigh"]),limit=int(props["MemoryMax"]),restarts=int(props["NRestarts"]),
                memory=number("memory.current"),anon=mem["anon"],file=mem["file"],kernel=mem["kernel"],host_available_mib=free,
                high_events=ev["high"],oom=ev["oom_kill"],full_stall_us=int(psi["full"]["total"]),full_stall_avg10=float(psi["full"]["avg10"]),
                file_refaults=mem["workingset_refault_file"],log_offset=length)


def span(first, last):
    seconds=last["at"]-first["at"]
    with (manager/"serve.log").open("rb") as f:
        f.seek(first["log_offset"]);raw=f.read(last["log_offset"]-first["log_offset"])
    arrivals=[(int(m[1]),float(m[2])) for m in re.finditer(rb"Received v(\d+), \d+ bytes in ([0-9.]+)s",raw)]
    return dict(seconds=seconds,pid_unchanged=first["pid"]==last["pid"],oom_delta=last["oom"]-first["oom"],
                restarts_delta=last["restarts"]-first["restarts"],high_events_per_second=(last["high_events"]-first["high_events"])/seconds,
                reclaim_stall_percent=(last["full_stall_us"]-first["full_stall_us"])/10000/seconds,
                file_refaults_per_second=(last["file_refaults"]-first["file_refaults"])/seconds,
                publications=len(arrivals),median_complete_s=statistics.median(a[1] for a in arrivals) if arrivals else None,
                start=[first["version"],first["weight"]],end=[last["version"],last["weight"]])


def main():
    if not (here/"relay-adjusted.json").exists():
        initial=sample()
        assert initial["high"]==288*mib and initial["limit"]==320*mib
        time.sleep(45)
        before=sample();duration=span(initial,before)
        assert duration["pid_unchanged"] and before["host_available_mib"]>1024
        if duration["reclaim_stall_percent"]<3 and before["anon"]+before["kernel"]<295*mib:
            record("relay-recheck",dict(initial=initial,before=before,prior=duration))
            return
        # One working 115 MB weight file can fit alongside the measured private working set.
        subprocess.run(["systemctl","--user","set-property","--runtime",unit,"MemoryMax=512M","MemoryHigh=448M"],check=True,timeout=20)
        after=sample()
        assert after["pid"]==before["pid"] and after["high"]==448*mib and after["limit"]==512*mib
        record("relay-adjusted",dict(initial=initial,before=before,prior=duration,after=after))
    initial=read_json(here/"relay-adjusted.json")["after"]
    for seconds in (60,180,600):
        f=here/f"relay-after-{seconds}.json"
        if f.exists():continue
        while time.time()<initial["at"]+seconds:
            time.sleep(min(15,max(.1,initial["at"]+seconds-time.time())))
        last=sample()
        record(f"relay-after-{seconds}",dict(window=span(initial,last),last=last))


if __name__=="__main__":main()
