"""Measure the existing learner's native PPO intake, lesson exposure, and independent full-run exams."""
import argparse
import collections
import concurrent.futures
import json
import os
import statistics
import subprocess
import sys
import time

from role_stage import t, w, l, m, read, record, checks

run=m.root/"python/runs/forestcraft_colab"
direct=t/"tpu-direct-serving"
out=m.report.parent/"glade-lesson"


def records(path):
    with path.open("rb") as stream:
        for line in stream:
            if line.endswith(b"\n"):
                yield json.loads(line)


def training_rows(first, last=None):
    """Read a range from the chronological learner log, including only complete records."""
    with (run / "log.jsonl").open("rb") as stream:
        end = stream.seek(0, 2)
        width = 1 << 20
        while True:
            offset = max(0, end - width)
            stream.seek(offset)
            if offset:
                stream.readline()
            start = stream.tell()
            line = stream.readline()
            if not offset or (line.endswith(b"\n") and json.loads(line)["version"] < first):
                stream.seek(start)
                break
            width *= 2
        for line in stream:
            if not line.endswith(b"\n"):
                break
            row = json.loads(line)
            if last is not None and row["version"] > last:
                break
            if row["version"] >= first:
                yield row


def segment(lo,hi,additional_owners=(),hardware_archives=()):
    first=read(l/"g4-started.json")
    generations={(first["boot"],first["pid"]):first}
    for owner in (*m.learner_generations(),*additional_owners):
        if owner["version"]>=first["version"] and owner.get("stage") and owner.get("release"):
            generations[(owner["boot"],owner["pid"])]=owner
    starts=sorted(generations.values(),key=lambda owner:owner["version"])
    ledger={};owners=[]
    for j,owner in enumerate(starts):
        began=max(lo,owner["version"]+1)
        end=min(hi,starts[j+1]["version"]) if j+1<len(starts) else hi
        if began>end:
            continue
        path=run/"native_updates"/owner["stage"].split("/")[-1]/"ppo-ranks.jsonl"
        part={r["version"]:r for r in records(path) if began<=r["version"]<=end}
        assert len(part)==end-began+1 and not (ledger.keys() & part.keys())
        ledger.update(part)
        owners.append(dict(pid=owner["pid"],release=owner["release"],versions=[began,end]))
    logs={r["version"]:r for r in training_rows(lo-1,hi)}
    assert len(ledger)==hi-lo+1 and len(logs)==hi-lo+2
    total=0;rank_counts=collections.Counter();population={};act3=fresh_run=0;skipped=[]
    for v in range(lo,hi+1):
        log=logs[v];audit=ledger[v]
        assert audit["rows"]==log["total_steps"]-logs[v-1]["total_steps"]==sum(z["used"] for z in audit["ranks"].values())
        assert log["total_steps"]==audit["total_steps"] and log["epochs"]==audit["epochs"] and log["nan_skipped"]==audit["nan_skipped"]
        if not log["epochs"] or log["nan_skipped"]:
            skipped.append(v);continue
        total+=audit["rows"]
        rank_counts.update({k:z["used"] for k,z in audit["ranks"].items()})
        act3+=log["run_fresh_act"][2][1];fresh_run+=sum(a[1] for a in log["run_fresh_act"])
        for group,values in log["cur"].items():
            s=population.setdefault(group,[0,0,0,0])
            for j in range(4):s[j]+=values[j]
    start=logs[lo-1]["time"];end=logs[hi]["time"];duration=end-start
    samples={}
    for path,cutoff in (*hardware_archives,(run/"gpu_window.jsonl",end)):
        for row in records(path):
            if start<=row["start"] and row["end"]<=min(end,cutoff) and "peak_learner_gpu_bytes" in row:
                samples[(row["start"],row["end"])]=row
    resources=list(samples.values())
    assert resources
    count=sum(r["n"] for r in resources)
    hardware=dict(cpu_percent=sum(r["n"]*r["cpu"] for r in resources)/count,
                  gpu_percent=sum(r["n"]*r["gpu"] for r in resources)/count,
                  board_peak_gib=max(r["peak_mib"] for r in resources)/1024,
                  learner_peak_bytes=max(r["peak_learner_gpu_bytes"] for r in resources),
                  minimum_available_ram_gib=min(r["min_available_gib"] for r in resources))
    formal=[{k:r[k] for k in ("version","runs","win_rate","stuck","floor_mean","archetype_epoch","archetype_phase","reach_act3")}
            for r in records(run/"eval.jsonl") if lo<=r["version"]<=hi]
    return dict(range=[lo,hi],start=start,end=end,seconds=duration,used=total,valid_sps=total/duration,ranks=rank_counts,
                valid_tpu_sps=(rank_counts["900"]+rank_counts["901"])/duration,skipped=skipped,hardware=hardware,learners=owners,
                act3_run_fresh=act3,all_run_fresh=fresh_run,act3_fraction=act3/max(1,fresh_run),official=formal,
                lesson_categories=population,category_columns=["completed","received","fresh_steps","wins"])


def wait_receipt(path):
    while not path.is_file():
        if read(run/"archetypes_state.json")["mastered"]:
            return False
        time.sleep(9)
    return True


def command(script,*args):
    with (w/(script.removesuffix(".py")+"-"+"-".join(args)+".log")).open("ab") as log:
        subprocess.run([sys.executable,"-u",str(w/script),*args],cwd=w,stdout=log,stderr=subprocess.STDOUT,check=True)


def main():
    if not wait_receipt(direct/"sustained-5000.json"):
        return
    checks()
    if not (w/"field-plan.json").is_file():
        base=read(direct/"sustained-5000.json")
        assert min(base["sps"])>=5000 and len(base["sps"])==3
        cut=base["versions"][-1][-1]
        summary=segment(cut-599,cut)
        record("before-exposure",summary)
        record("field-plan",dict(source_pid=m.current_learner()["pid"],cut=cut,updates=600,warm_s=180,
               preflight_game="S340_286315062",production_seeds="actor generated",official_course=read(run/"archetypes_state.json"),
               before_sps=base["sps"],time=time.time()))
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        before=pool.submit(command,"quality_probe.py","before") if not (w/"before-exam.json").is_file() else None
        if not (w/"tpu-admission.json").is_file():
            command("tpu_roll.py")
        # Roll the other collectors separately while the TPU's established service reconnects.
        for role in ("aws","gce"):
            if not (w/(role+"-admission.json")).is_file():
                command("cpu_roll.py",role)
        if not (w/"active-field.json").is_file():
            latest=max(read(w/(r+"-admission.json"))["time"] for r in ("aws","gce","tpu"))
            while True:
                if read(run/"archetypes_state.json")["mastered"]:
                    return
                health=read(direct/"health.json")
                if (time.time()>=latest+180 and health["device"]["bundle"]==read(w/"tpu-release.json")["bundle"]
                    and health["device"]["status"].get("connected") and (direct/"active.json").is_file()
                    and read(direct/"active.json")["pair"]==health["pair"] and time.time()-health["at"]<100):
                    break
                time.sleep(8)
            n=m.native(2**31,node=m.leader)
            record("active-field",dict(cut=n["version"],learner=n["pid"],direct_pair=health["pair"],at=time.time()))
        field=read(w/"active-field.json")
        hi=field["cut"]+read(w/"field-plan.json")["updates"]
        while read(run/"status.json")["version"]<hi+1:
            if read(run/"archetypes_state.json")["mastered"]:
                return
            time.sleep(18)
        for _ in range(30):
            try:
                data=segment(field["cut"]+1,hi)
                break
            except (KeyError,AssertionError):
                time.sleep(8)
        else:raise RuntimeError("Optimizer audit for the late-act intake has not synchronized")
        record("after-exposure",data)
        if before:
            before.result()
        if not (w/"after-exam.json").is_file():
            # The normal checkpoint mirror replaces latest.pt atomically. Pin a synchronized generation after the trial.
            import torch
            for _ in range(100):
                state=torch.load(run/"latest.pt",map_location="cpu",mmap=True,weights_only=False)
                if state["version"]>=hi:
                    del state;break
                del state;time.sleep(10)
            else:raise RuntimeError("The post-trial checkpoint is still pending in the local mirror")
            command("quality_probe.py","after")
    pre,post=(read(w/(a+"-exam.json")) for a in ("before","after"))
    assert pre["version"]<field["cut"]<hi<=post["version"] and pre["seeds"]==post["seeds"]
    pairs=collections.Counter()
    left={r["seed"]:r for r in records(out/"before-runs.jsonl")}
    right={r["seed"]:r for r in records(out/"after-runs.jsonl")}
    assert set(left)==set(right)==set(pre["seeds"])
    for key,first in left.items():
        pairs[str(int(first["win"]))+"->"+str(int(right[key]["win"]))]+=1
    record("trial-result",dict(before_version=pre["version"],after_version=post["version"],paired_wins=pairs,
           before_wins=pre["wins"],after_wins=post["wins"],runs=pre["runs"],
           paired_floor_difference=statistics.mean(right[k]["floor"]-v["floor"] for k,v in left.items()),
           official_frontier=read(run/"archetypes_state.json"),time=time.time()))


if __name__=="__main__":
    main()
