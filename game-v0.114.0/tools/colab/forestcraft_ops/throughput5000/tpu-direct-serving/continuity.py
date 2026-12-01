"""Measure completed optimizer steps across consecutive wall-clock windows, including transport interruptions."""
import json,statistics,time
from pathlib import Path

def records(path):
    with path.open("rb") as f:
        for line in f:
            if line.endswith(b"\n"):yield json.loads(line)

def adjacent(tag,srv,prior=None):
    m=srv.m;d=srv.d;run=m.root/"python/runs/forestcraft_colab"
    def read(p):return json.loads(p.read_text())
    prior=prior or ("live-560" if tag=="stable-second" else "stable-second")
    while not (d/(prior+"-result.json")).exists() and not srv.course_done():time.sleep(6)
    if srv.course_done():return
    base=read(d/(prior+"-result.json"));first=read(d/"live-560-result.json")
    start=base["last_time"];lo=base["versions"][-1]+1;target=start+600
    launch=read(d.parent/"lycoris-rewards/g4-started.json");stage=Path(launch["stage"]).name
    school=read(m.c/"gce-west4/admission.json")
    assert launch["pid"]==base["learner"]==school["learner"] and school["cut"]<lo
    native=run/"native_updates"/stage/"ppo-ranks.jsonl"
    while not srv.course_done():
        status=read(run/"status.json")
        if status["time"]<target:time.sleep(10);continue
        if status["pid"]!=launch["pid"]:raise RuntimeError("The learner changed during throughput observation")
        official={}
        for row in records(run/"log.jsonl"):
            v=row["version"]
            if v<lo-1:continue
            official[v]={k:row[k] for k in ("rank_lag","epochs","nan_skipped","t_ppo","t_collect","time","total_steps")}
            if row["time"]>=target:break
        hi=max(official);end=official[hi]["time"]
        if end<target:time.sleep(8);continue
        assert official[lo-1]["time"]==start and len(official)==hi-lo+2
        audited={r["version"]:r for r in records(native) if lo<=r["version"]<=hi}
        if len(audited)!=hi-lo+1:time.sleep(10);continue
        break
    else:return
    rows_by_rank={};skipped=[];wire={};wall=end-start
    for v in range(lo,hi+1):
        r=official[v];n=audited[v]
        assert n["total_steps"]==r["total_steps"] and n["rows"]==r["total_steps"]-official[v-1]["total_steps"]
        assert n["rows"]==sum(z["used"] for z in n["ranks"].values()) and n["epochs"]==r["epochs"] and abs(n["nan_skipped"]-r["nan_skipped"])<1e-6
        if n["epochs"]>0 and n["nan_skipped"]==0:
            for k,q in n["ranks"].items():rows_by_rank[k]=rows_by_rank.get(k,0)+q["used"]
        else:skipped.append(v)
        for k,(received,stale,_) in r["rank_lag"].items():
            count=wire.setdefault(k,[0,0]);count[0]+=received;count[1]+=stale
    sources={};must={"G4":list(map(str,range(8))),"GCE":["500","501","502"],"AWS":["600","601"],"TPU":["900"]}
    for name,keys in must.items():
        recv=sum(wire.get(k,[0,0])[0] for k in keys);stale=sum(wire.get(k,[0,0])[1] for k in keys)
        sources[name]=dict(received=recv,stale=stale,fraction=stale/recv if recv else None,sps=sum(rows_by_rank.get(k,0) for k in keys)/wall)
    boards=[r for r in records(run/"gpu_window.jsonl") if start<=r["start"] and r["end"]<=end and "peak_learner_gpu_bytes" in r]
    assert boards
    devices=[r for r in records(d/"health.jsonl") if start<=r["device"]["at"]<=end]
    observed=sorted({r["pair"] for r in devices})
    returned=[q["at"] for p in d.glob("fallback-one-*.json") if start<=(q:=read(p))["at"]<=end]
    actual=int(sum(rows_by_rank.values()));rate=actual/wall;total=official[hi]["total_steps"]-official[lo-1]["total_steps"]
    periods=[official[v] for v in range(lo,hi+1)]
    ret=dict(tag=tag,measurement="consecutive complete optimizer updates including reconnections",learner=launch["pid"],versions=[lo,hi],
             first_time=start,last_time=end,wall_seconds=wall,total_committed=total,valid_rows=actual,valid_sps=rate,skipped=skipped,rank_rows=rows_by_rank,
             sources=sources,previous_sps=base["valid_sps"],net_sps_gain=rate-base["valid_sps"],cu_per_h=first["cu_per_h"],
             cu_per_million=first["cu_per_h"]*1e6/3600/rate,achieved_5000=rate>=5000,
             cpu_pct=sum(r["n"]*r["cpu"] for r in boards)/sum(r["n"] for r in boards),
             gpu_pct=sum(r["n"]*r["gpu"] for r in boards)/sum(r["n"] for r in boards),
             collect_share=sum(r["t_collect"] for r in periods)/wall,ppo_median=statistics.median(r["t_ppo"] for r in periods),
             board_peak_gib=max(r["peak_mib"] for r in boards)/1024,learner_peak_gib=max(r["peak_learner_gpu_bytes"] for r in boards)/2**30,
             min_g4_available_gib=min(r["min_available_gib"] for r in boards),direct_sessions_observed=observed,
             managed_fallback_receipts=returned,regional_instance=school["instance_id"],time=time.time())
    srv.rec(tag+"-result",ret);print("Consecutive window",tag,rate,lo,hi,flush=True)
    if tag=="stable-third":
        group=[first,read(d/"stable-second-result.json"),ret]
        assert all(a["versions"][-1]+1==b["versions"][0] and a["last_time"]==b["first_time"] for a,b in zip(group,group[1:]))
        seconds=group[-1]["last_time"]-group[0]["first_time"];used=sum(r["valid_rows"] for r in group)
        srv.rec("three-windows",dict(consecutive=True,achieved=all(r["achieved_5000"] for r in group),sps=[r["valid_sps"] for r in group],
                versions=[r["versions"] for r in group],valid_rows=used,wall_seconds=seconds,valid_sps=used/seconds,lowest_sps=min(r["valid_sps"] for r in group),
                board_peak_gib=max(r["board_peak_gib"] for r in group),learner=launch["pid"],time=time.time()))
    return ret
