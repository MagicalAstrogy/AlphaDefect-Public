"""Measure actual PPO commits with direct routes across the reachable fleet, then change only the codec."""
import argparse
import bisect
import collections
import importlib
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

here=Path(__file__).resolve().parent
rtc=importlib.import_module("webrtc-pair")
ga=importlib.import_module("gce-field")
actors=importlib.import_module("rtc-actors")
origin=importlib.import_module("zstd-origin")
run=ga.run;out=rtc.out;perf=ga.perf
read=ga.read;save=rtc.save
nodes={"sv-elf-gpu1":["700","701"],"aws":["600","601"],"sv-elf-cpu3":["300","301"],"sv-elf-cpu":["100","101"]}
def record(snapshot,name,data):
    save(out/"fleet-fields"/snapshot/name,data)
def fresh_proofs(cutoffs):
    low=min(cutoffs.values())
    readout=ga.native(low+1)
    official={}
    with (run/"log.jsonl").open("rb") as file:
        file.seek(max(0,(run/"log.jsonl").stat().st_size-14_000_000))
        if file.tell():file.readline()
        for line in file:
            if line.endswith(b"\n"):
                v=json.loads(line)
                if v["version"]>=low:official[v["version"]]=(v["total_steps"],v["remote_used"],v["epochs"],v["nan_skipped"])
    verified={}
    for item in readout["records"]:
        i=item["version"]
        if not item["rows"] or item["epochs"]<1 or item["skipped"] or i not in official or i-1 not in official:continue
        total,remote,epochs,skipped=official[i]
        assert item["steps"]==total and item["rows"]==total-official[i-1][0]==sum(a[0] for a in item["ranks"].values())
        assert remote==sum(a[0] for k,a in item["ranks"].items() if int(k)>=100) and item["epochs"]==epochs and skipped==0
        for k,cut in cutoffs.items():
            if k in verified or k not in item["ranks"]:continue
            count,min_v,max_v=item["ranks"][k]
            if count>0 and min_v>=cut:
                verified[k]=dict(commit=i,trained_rows=count,source_min=min_v,source_max=max_v,cutoff=cut,learner_steps=total)
    return verified
def addition_telemetry(label):
    raw=read(perf/"hardware"/(label+".json"));w=raw["window"];a,b=w["first_time"],w["last_time"]
    with (run/"log.jsonl").open("rb") as file:
        times=[];versions=[]
        for line in file:
            if line.endswith(b"\n"):
                x=json.loads(line);times.append(x["time"]);versions.append(x["version"])
    result={}
    for f in (run/"collectors").glob("*/history.jsonl"):
        obs={}
        for line in f.open():
            if not line.endswith("\n"):continue
            rec=json.loads(line);p=rec.get("status",{});when=p.get("weights_t",0)
            if not a<=when<=b or p.get("version") is None:continue
            i=bisect.bisect_right(times,when)-1
            if i<0:continue
            obs[p["version"]]=dict(at=when,install_lag=versions[i]-p["version"],bytes=p.get("weight_wire_bytes"),seconds=p.get("weight_transfer_s"),codec=p.get("weight_codec","zlib"),route=p.get("weight_route","relay"))
        if obs:
            v=list(obs.values())
            result[f.parent.name]=dict(observed=len(v),median_lag=statistics.median(x["install_lag"] for x in v),p90_lag=sorted(x["install_lag"] for x in v)[int(.9*(len(v)-1))],
                median_install_s=statistics.median(x["seconds"] for x in v if x["seconds"] is not None),samples=obs)
    return result
def gather(arm,label,previous,cutoffs,destination=None):
    wanted=["0","1"] # per-source fresh proofs are checked across completed updates before opening the window.
    evidence=out/"fleet-fields"/arm/"fresh-proofs.json"
    if not evidence.is_file():
        timeout=time.monotonic()+1050
        while True:
            recs=fresh_proofs(cutoffs)
            if set(cutoffs)<=set(recs):break
            if time.monotonic()>timeout:raise RuntimeError("Missing source PPO intake "+str(sorted(set(cutoffs)-set(recs))))
            time.sleep(12)
        save(evidence,recs)
    boundary=max(a["commit"] for a in read(evidence).values())
    while True:
        try:result=ga.analyze(label,wanted,boundary,600)
        except (OSError,ValueError,RuntimeError,subprocess.SubprocessError) as exc:
            print("Reading complete optimizer interval",type(exc).__name__,flush=True);time.sleep(15);continue
        print(result,flush=True)
        if result.startswith("COMPLETE"):break
        time.sleep(22)
    before,after=ga.analyze_sources(previous),ga.analyze_sources(label)
    assert all(after["rank_lag"].get(k,{}).get("verified_used",0)>0 for k in cutoffs)
    comp=dict(before=before,after=after,source_members={**nodes,"gce":ga.ranks},cutoffs=cutoffs,warm_after_verified_ppo=boundary,
        preceding_telemetry=addition_telemetry(previous),installed_policy_telemetry=addition_telemetry(label),policy_lag_limit=6)
    save(destination or out/("fleet-direct-"+arm+"-comparison.json"),comp);return comp
def perform(arm):
    if arm=="zlib":
        ga.wait_for(out/"gce-field-zlib-comparison.json")
        ga.wait_for(out/"rtc-lab-phase-ended.json")
        for n in nodes:
            probe=out/"webrtc-live"/(n+"-zlib.json")
            if not probe.exists():
                raise RuntimeError("Real lossless direct witness is pending for "+n)
            assert read(probe)["verified"]
    else:
        ga.wait_for(out/"fleet-direct-zlib-comparison.json")
        if not (out/"zstd-origin-verified.json").is_file():origin.start()
    ready=out/"fleet-fields"/arm
    begin=ready/"started.json"
    if not begin.is_file():save(begin,dict(wall=time.time(),canonical=ga.native(2**31)["version"]))
    started=read(begin);cutoffs={}
    if arm=="zstd":
        origin.gce_source(47325)
        receipt=ready/"gce.json"
        if not receipt.is_file():
            before=ga.native(2**31)["version"];ga.switch("zstd")
            end=time.monotonic()+400
            while time.monotonic()<end:
                st=ga.status();s=st["status"]
                if s.get("weight_route")=="direct" and s.get("weight_codec")=="zstd" and s["version"]>before and s.get("alive")==3:break
                time.sleep(8)
            else:raise RuntimeError("Waiting for the GCE zstd production receiver")
            save(receipt,dict(state=st,policy=s["version"]))
        cutoffs.update({k:read(receipt)["policy"] for k in ga.ranks})
    else:
        s=ga.status()["status"]
        assert s.get("weight_route")=="direct" and s.get("weight_codec")=="zlib"
        cutoffs.update({k:started["canonical"] for k in ga.ranks})
    for node,ranks in nodes.items():
        receipt=ready/(node+".json")
        if not receipt.is_file():
            old_policy=ga.native(2**31)["version"];since=time.time()
            pair=rtc.connect(node,47322 if arm=="zlib" else 47325,4*3600)
            if arm=="zlib":
                actors.change(node,"direct")
            try:
                st=actors.ready(node,"direct",arm,old_policy,since)
            except Exception:
                if arm=="zlib":actors.change(node,"relay")
                else:rtc.connect(node,47322,4*3600)
                raise
            save(receipt,dict(pair=pair["pair"],state=st,policy=st["status"]["version"],at=time.time()))
            print(node,arm,"serving direct at",st["status"]["version"],flush=True)
        cutoffs.update({k:read(receipt)["policy"] for k in ranks})
    cur="weights-direct-"+arm+"-fleet"
    prev="weights-direct-zlib-gce" if arm=="zlib" else "weights-direct-zlib-fleet"
    result=gather(arm,cur,prev,cutoffs)
    print(arm,result["after"]["committed_sps"],result["after"]["whole_stale_fraction"],flush=True)
    return result
if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("codec",choices=("zlib","zstd"));args=ap.parse_args();perform(args.codec)
