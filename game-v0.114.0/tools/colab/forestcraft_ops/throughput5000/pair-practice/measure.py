"""Attribute the TPU's ordered training packets to completed optimizer updates on the G4."""
from collections import Counter, defaultdict
import gzip
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

from stage_trial import here, t, run, arrow, read, record, candidate
from packet_lag import PacketAges,align_packets

certified = t / "certified-practice"
sys.path.insert(0,str(certified))
module = importlib.util.spec_from_file_location("measured_fifo",certified/"field.py")
ledger = importlib.util.module_from_spec(module)
module.loader.exec_module(ledger)
ledger.ranks = ("900",)
rank = "900"
report = run / "performance_5000/pair-practice"


def download(pid):
    assert pid == read(here/"tpu-admission.json")["ppid"] == read(here/"tpu-process.json")["pid"]
    path = f"/content/sv_rl/runs/collector/practice-stream-{pid}.jsonl"
    with tempfile.TemporaryDirectory(dir=here) as directory:
        tmp = Path(directory)/"stream.jsonl"
        cmd = [str(Path.home()/".local/bin/colab"),"--auth=adc","download","-s",arrow.prev.m.name,path,str(tmp)]
        subprocess.run(cmd,env=dict(os.environ,COLAB_CLI_REQUEST_TIMEOUT="45"),capture_output=True,check=True,timeout=150)
        raw = tmp.read_bytes()
    raw = raw[:raw.rfind(b"\n")+1]
    rows = [json.loads(line) for line in raw.splitlines()]
    assert rows and all(str(r[0])==rank and 0<r[1] and len(r)==5 for r in rows)
    dst=here/"wire-order.jsonl.gz"
    if dst.exists():
        old=gzip.decompress(dst.read_bytes())
        assert raw.startswith(old), "The collector's saved FIFO prefix changed"
    temp=dst.with_suffix(".new");temp.write_bytes(gzip.compress(raw,compresslevel=3,mtime=0));temp.replace(dst)
    return rows,hashlib.sha256(raw).hexdigest()


def exposure(last, name):
    cut = read(here/"tpu-cut.json")["version"]
    start = read(here/"start-plan.json")
    owner = read(t/"arrow-release/g4-started.json")
    logs = ledger.logs_from(cut-1,last)
    if set(range(cut-1,last+1))-logs.keys():
        return False
    path=run/"native_updates"/Path(owner["stage"]).name/"ppo-ranks.jsonl"
    versions=max(300,read(run/"status.json")["version"]-cut+150)
    audits={r["version"]:r for r in ledger.recent(path,versions) if cut<=r["version"]<=last}
    if set(range(cut,last+1))-audits.keys():
        return False
    assert start["learner"] == owner["pid"]
    rows, raw_sha = download(read(here/"tpu-process.json")["pid"])
    aligned=align_packets(rows,logs,rank,cut,last)
    if not aligned:return False
    selected,skipped=aligned
    ages=PacketAges()
    joined=ledger.join_stream(selected,logs,rank,cut,last,on_packet=ages.add)
    if not joined:
        return False
    assert joined["matched_packets"]==len(selected)
    eligible=set(read(here/"design.json")["eligible"])
    groups=defaultdict(Counter); used=Counter();details=[];distinct=set()
    for b in joined["battles"]:
        v=b["version"]; log=logs[v]; audit=audits[v]
        assert audit["total_steps"]==log["total_steps"] and (audit["epochs"],audit["nan_skipped"])==(log["epochs"],log["nan_skipped"])
        assert audit["rows"]==sum(r["used"] for r in audit["ranks"].values())==log["total_steps"]-logs[v-1]["total_steps"]
        if b["cert"]:
            assert b["cert"] in eligible and b["chain"] and b["real"] and not b["second"] and not b["probe"]
            kind="certified_pair"
        elif b["chain"] and b["real"] and not b["second"] and not b["probe"]:
            kind="ordinary_pair"
        else:
            kind="other_boss"
        keep = b["fresh"] if audit["epochs"] and not audit["nan_skipped"] else 0
        used[v]+=keep
        assert used[v]<=audit["ranks"].get(rank,{}).get("used",0)
        groups[kind].update(battles=1,wins=int(b["win"]),stuck=int(b["stuck"]),received=b["length"],
                            fresh=b["fresh"],optimized=keep,optimized_winning=keep*int(b["win"]))
        if b["cert"]:
            details.append(dict(**b,optimized=keep))
            if keep:distinct.add(b["cert"])
    dest=report/(name+"-certified.jsonl.gz")
    body=b"".join((json.dumps(r,separators=(",",":"))+"\n").encode() for r in details)
    tmp=dest.with_suffix(".building");tmp.write_bytes(gzip.compress(body,mtime=0));tmp.replace(dest)
    record(name,dict(cut=cut,through=last,learner=owner["pid"],collector=read(here/"tpu-process.json")["pid"],
                     source_bundle=candidate["bundle"],matched_packets=joined["matched_packets"],from_version=joined["first_version"],
                     groups=groups,packet_ages=ages.totals,sender_packets_excluded=skipped,distinct_optimized=len(distinct),wire_prefix_sha256=raw_sha,certified_rows_sha256=hashlib.sha256(body).hexdigest(),
                     max_lag=6,at=time.time()))
    return True


def training_mix(name,lo,hi):
    if (here/(name+".json")).exists():return True
    try:
        group=ledger.segment(lo,hi)
    except (AssertionError,FileNotFoundError,KeyError):return False
    assert group["learners"]==[dict(pid=read(here/"start-plan.json")["learner"],release=read(here/"start-plan.json")["release"],versions=[lo,hi])]
    selected=("run","mid","boss3","boss3_probe","boss3_second","boss3_chain")
    population={}
    for key in selected:
        n,arrived,fresh,wins=group["lesson_categories"].get(key,[0,0,0,0])
        population[key]=dict(completed=n,wins=wins,received=arrived,fresh_at_ingestion=fresh,
                             wins_per_million_optimizer_rows=wins*1e6/group["used"])
    record(name,dict(versions=[lo,hi],seconds=group["seconds"],used=group["used"],sps=group["valid_sps"],
                     tpu_used=group["ranks"].get("900",0),completed_training_episodes=population,
                     official=group["official"],skipped=group["skipped"],at=time.time()))
    return True


def return_windows(end,baseline):
    while not (here/"return/tpu-admission.json").exists():
        if read(run/"archetypes_state.json")["mastered"]:return
        time.sleep(18)
    first=read(here/"return/tpu-admission.json")["first_ppo"]["version"]
    assert first>end["version"]
    while True:
        if read(run/"status.json")["pid"]!=end["learner"] or read(run/"archetypes_state.json")["mastered"]:return
        logs=ledger.logs_from(baseline,first)
        if first in logs:
            try:
                for name,lo in (("return-window",end["version"]+1),("whole-operation",baseline+1)):
                    if not (here/(name+".json")).exists():record(name,ledger.window(lo,first,logs))
                return
            except (AssertionError,FileNotFoundError,KeyError):
                pass
        time.sleep(20)


def main():
    while not (here/"tpu-admission.json").exists():
        if read(run/"archetypes_state.json")["mastered"] or (here/"cancelled.json").exists():return
        time.sleep(20)
    first=read(here/"tpu-admission.json")["first_ppo"]["version"]
    cut=read(here/"tpu-cut.json")["version"]
    source_record=read(here/"start-plan.json")
    admit_time=read(here/"tpu-admission.json")["time"]
    if not (here/"endpoint.json").exists():
        update=subprocess.run([sys.executable,str(t/"tpu-v6e1/update-accepted-modules.py")],timeout=180)
        if update.returncode:
            print("The active trial source inventory needs reconciliation",flush=True)
    while True:
        state=read(run/"status.json")
        current=state["version"]
        end=read(here/"endpoint.json") if (here/"endpoint.json").exists() else None
        last=min(current-3,end["version"] if end else current-3)
        if state["pid"]!=source_record["learner"] or read(run/"archetypes_state.json")["mastered"]:return
        baseline=source_record["baseline_version"]
        training_mix("before-training-600",baseline-599,baseline)
        for i in range(2):
            lo=first+1+i*600
            if last>=lo+599:training_mix("during-training-"+str(i+1),lo,lo+599)
        logs=ledger.logs_from(cut-280,last)
        def window(name, span):
            if span and not (here/(name+".json")).is_file():
                try:
                    record(name,ledger.window(*span,logs))
                except (AssertionError,FileNotFoundError,KeyError):return
        if cut in logs:
            window("baseline",ledger.bounds(logs,None,600,end=cut))
        baseline_cut=source_record["baseline_version"]
        if baseline_cut in logs and first in logs:
            window("switch",(baseline_cut+1,first))
        start=next((v+1 for v in sorted(logs) if v>=first and logs[v]["time"]>=admit_time+120),None)
        i=1
        while start is not None:
            span=ledger.bounds(logs,start,600)
            if not span:break
            window("window-"+str(i),span);start=span[1]+1;i+=1
        try:
            if last>=first+200 and not (here/"intake-200.json").exists():
                exposure(first+200,"intake-200")
            if end and last==end["version"] and exposure(last,"intake"):
                frames=[read(here/("window-"+str(k)+".json")) for k in range(1,i) if (here/("window-"+str(k)+".json")).exists()]
                if frames:
                    assert len(frames)==i-1 and all(a["range"][1]+1==b["range"][0] for a,b in zip(frames,frames[1:]))
                    count=sum(f["used"] for f in frames);seconds=sum(f["seconds"] for f in frames)
                    record("throughput",dict(windows=[f["valid_sps"] for f in frames],range=[frames[0]["range"][0],frames[-1]["range"][1]],
                           used=count,seconds=seconds,sps=count/seconds,board_peak_gib=max(f["hardware"]["board_peak_gib"] for f in frames),
                           three_consecutive_5000=any(all(q["valid_sps"]>=5000 and not q["skipped"] for q in frames[k:k+3]) for k in range(len(frames)-2))))
                return_windows(end,baseline_cut)
                return
        except (OSError,subprocess.SubprocessError) as exc:
            print(type(exc).__name__,flush=True)
        time.sleep(30)


if __name__ == "__main__":
    main()
