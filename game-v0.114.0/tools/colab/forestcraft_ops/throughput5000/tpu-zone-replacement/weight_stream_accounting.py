"""Reconcile every measured G4 policy frame against its receiving actor or checksum-verified diagnostic."""
from collections import Counter
from pathlib import Path
from weight_streams import here,run,area,read,record


def wire_window(events,start,end,samples):
    frames=[r for r in events if start<r["at"]<=end and r["event"]=="weight_frame"]
    acks=[r for r in events if start<r["at"]<=end and r["event"]=="collector_ack"]
    emitted=Counter((r["version"],r["base"],r["wire_bytes"],r["sha256"]) for r in frames)
    measured=Counter((r["version"],s["base_version"],r["bytes"],r["target"]) for s in samples for r in s["rows"])
    assert measured<=emitted
    real=emitted-measured
    acknowledged=Counter((r["version"],r["sha256"]) for r in acks)
    by_target=Counter()
    for (v,base,n,h),count in real.items():
        by_target[v,h]+=count
    assert by_target==acknowledged
    size=sum(r["wire_bytes"] for r in frames);benchmark=sum(s["bytes"] for s in samples)
    seconds=end-start
    return dict(start=start,end=end,seconds=seconds,frames=len(frames),policy_installs=len(acks),
                diagnostic_frames=measured.total(),total_bytes=size,diagnostic_bytes=benchmark,
                all_mb_s=size/seconds/1e6,actor_mb_s=(size-benchmark)/seconds/1e6)


def optimizer(logs,ledger,start,end):
    selected=[v for v,row in logs.items() if v-1 in logs and logs[v-1]["time"]>=start and row["time"]<=end]
    assert selected==list(range(selected[0],selected[-1]+1))
    seconds=logs[selected[-1]]["time"]-logs[selected[0]-1]["time"]
    rows=remote=received=stale=0
    for v in selected:
        q=logs[v];proof=ledger[v]
        assert q["epochs"]==proof["epochs"]>0 and not q["nan_skipped"] and not proof["nan_skipped"]
        assert proof["rows"]==q["total_steps"]-logs[v-1]["total_steps"]==sum(z["used"] for z in proof["ranks"].values())
        rows+=proof["rows"];remote+=proof["ranks"].get("900",{}).get("used",0)
        r=q["rank_lag"].get("900",[0,0]);received+=r[0];stale+=r[1]
    return dict(versions=[selected[0],selected[-1]],seconds=seconds,committed=rows,valid_sps=rows/seconds,
                tpu_committed=remote,tpu_sps=remote/seconds,tpu_stale=stale/received)


def main():
    anchor=read(area/"g4-started.json")
    prefix="weight-streams-"+anchor["boot"][:8]
    samples=[read(here/f"{prefix}-{i}.json") for i in range(1,5)]
    all_events=read(here/(prefix+"-events.json"));events=all_events["events"]
    assert all_events["boot"]==anchor["boot"] and len({r["route"]["pair"] for r in samples})==1
    def wall(s,v):
        return s["at"]-max(q["checked"] for q in s["rows"])+v
    first=wall(samples[0],min(q["sent"] for q in samples[0]["rows"]))
    last=wall(samples[-1],max(q["last_byte"] for q in samples[-1]["rows"]))
    boundaries=[r["at"] for r in events if r["event"]=="collector_ack"]
    begin=max(t for t in boundaries if t<first);end=min(t for t in boundaries if t>=last)
    prior=max(t for t in boundaries if t<=begin-(end-begin))
    before=wire_window(events,prior,begin,[])
    during=wire_window(events,begin,end,samples)
    import json
    with (run/"log.jsonl").open("rb") as f:
        logs={r["version"]:r for l in f if l.endswith(b"\n") and prior-60<=(r:=json.loads(l))["time"]<=end+30}
    with (run/"native_updates"/Path(anchor["stage"]).name/"ppo-ranks.jsonl").open("rb") as f:
        ledger={r["version"]:r for l in f if l.endswith(b"\n") and (r:=json.loads(l))["version"] in logs}
    before["optimizer"]=optimizer(logs,ledger,prior,begin)
    during["optimizer"]=optimizer(logs,ledger,begin,end)
    result=dict(before=before,during=during,pair=samples[0]["route"]["pair"],actor=samples[0]["pid"],
                supported_transfers=sum(q["streams"] for q in samples),aggregate_mb_s_ratio=during["all_mb_s"]/before["all_mb_s"],
                production_mb_s_ratio=during["actor_mb_s"]/before["actor_mb_s"])
    record(prefix+"-accounting",result)
    for phase in (before,during):
        print(phase["frames"],phase["policy_installs"],round(phase["all_mb_s"],3),round(phase["actor_mb_s"],3),
              round(phase["optimizer"]["valid_sps"],1),round(phase["optimizer"]["tpu_sps"],1))


if __name__=="__main__":
    main()
