"""Measure the current TPU collector's host capacity before changing its simulation count."""
def _forestcraft_shape_headroom():
    import json
    import statistics
    import time
    from pathlib import Path
    import psutil

    root=Path("/content/sv_rl/tpu-v6e1")
    boot=Path("/proc/sys/kernel/random/boot_id").read_text().strip()
    proc=json.loads((root/"collector-start.json").read_bytes())
    assert proc["boot"]==boot and proc["rank"]==900 and proc["envs"]>=200
    parent=psutil.Process(proc["pid"])
    assert any(a.endswith("/tools/remote/remote_actors.py") for a in parent.cmdline())
    footprint=[]
    for sub in parent.children(recursive=True):
        try:
            if not any(a.endswith("/Sts2Headless.dll") for a in sub.cmdline()):continue
            rows={}
            for line in (Path("/proc")/str(sub.pid)/"status").read_text().splitlines():
                k,_,v=line.partition(":")
                if k in ("RssAnon","VmHWM","VmRSS"):rows[k]=int(v.split()[0])/1024
            footprint.append(rows)
        except (psutil.NoSuchProcess,FileNotFoundError,ProcessLookupError):
            pass
    now=time.time()
    points=[]
    with (root/"field-telemetry.jsonl").open("rb") as f:
        f.seek(max(0,f.seek(0,2)-4_000_000))
        for line in f:
            try:r=json.loads(line)
            except ValueError:continue
            if r["time"]>=now-5400 and r["pid"]==proc["pid"] and r["boot"]==boot and r["envs"]==proc["envs"]:
                points.append(r)
    assert len(points)>20 and now-points[-1]["time"]<100 and abs(len(footprint)-proc["envs"])<=2
    span=points[-1]["time"]-points[0]["time"]
    def quant(values,p):
        seq=sorted(values)
        return seq[round((len(seq)-1)*p)]
    def describe(values):
        return dict(min=min(values),median=statistics.median(values),p95=quant(values,.95),max=max(values))
    actorid=points[-1]["actors"][0]["pid"]
    actors=[r for r in points if r["actors"] and r["actors"][0]["pid"]==actorid]
    a,b=actors[0]["actors"][0],actors[-1]["actors"][0]
    result=dict(boot=boot,collector=proc["pid"],actor=actorid,envs=proc["envs"],native_count=len(footprint),
                seconds=span,points=len(points),from_version=points[0]["version"],to_version=points[-1]["version"],
                cpu=describe([r["cpu"] for r in points]),available_gib=describe([r["available_gib"] for r in points]),
                tpu_duty=describe([r["tpu_duty_percent"] for r in points if r["tpu_duty_percent"] is not None]),
                actor_main_cpu_core_seconds_per_second=(b["utime"]+b["stime"]-a["utime"]-a["stime"])/(actors[-1]["time"]-actors[0]["time"]),
                private_anonymous_mib=describe([r["RssAnon"] for r in footprint]),
                peak_process_rss_mib=describe([r["VmHWM"] for r in footprint]),restarts=points[-1]["restarts"],at=now)
    print("FOREST_SHAPE_CAPACITY "+json.dumps(result,separators=(",",":")))


_forestcraft_shape_headroom()
del _forestcraft_shape_headroom
