"""Check admitted TPU rows and complete learner updates after the simulator pipe repair."""
import json
import os
import subprocess
import time
from roll import build, read, record, p, q, t, tpu_roll
import roll
from lesson_field import records, run, segment

m=tpu_roll.m
direct=t/"tpu-direct-serving"


def done():
    return read(run/"archetypes_state.json")["mastered"]


def profile():
    code=q/"device_waits.py"
    args=[str(p.home()/".local/bin/colab"),"--auth=adc","exec","-s",m.name,"--timeout","52","-f",str(code)]
    for attempt in range(2):
        result=subprocess.run(args,env=dict(os.environ,COLAB_CLI_REQUEST_TIMEOUT="52"),capture_output=True,timeout=78)
        if result.returncode==0:
            line=next((x for x in result.stdout.splitlines() if x.startswith(b"FORESTCRAFT_WAITS ")),None)
            if line is not None:
                post=json.loads(line.partition(b" ")[2]);admission=read(p/"tpu-admission.json")
                assert post["boot"]==admission["boot"] and post["collector"]==admission["ppid"] and post["bundle"]==build()["bundle"]
                pre=json.loads((q/"waits-resolved.capture").read_bytes().partition(b"FORESTCRAFT_WAITS ")[2])
                record("actor-waits",dict(before=pre,after=post,at=time.time()))
                return
        if not attempt:time.sleep(12)
    raise RuntimeError("The authenticated TPU status read did not return its performance sample")


def main():
    while not all((p/(name+"-suite.json")).is_file() for name in ("public","packaged")):
        if done():return
        time.sleep(4)
    roll.main()
    if done():return
    accepted=read(p/"tpu-admission.json")
    if not (p/"field-cut.json").is_file():
        while True:
            if done():return
            health=read(direct/"health.json")
            if (time.time()>=accepted["time"]+120 and health["device"]["pid"]==accepted["ppid"] and health["device"]["status"].get("connected")
                    and health["device"]["bundle"]==build()["bundle"] and (direct/"active.json").is_file()
                    and read(direct/"active.json")["pair"]==health["pair"] and time.time()-health["at"]<75):
                try:n=m.native(2**31,node=m.leader)
                except (OSError,RuntimeError,subprocess.SubprocessError):
                    time.sleep(6);continue
                record("field-cut",dict(cut=n["version"],learner=n["pid"],pair=health["pair"],at=time.time()))
                break
            time.sleep(7)
    if not (p/"actor-waits.json").is_file():profile()
    cut=read(p/"field-cut.json")["cut"];groups=[]
    while not done():
        name="window-"+str(len(groups)+1)
        if (p/(name+".json")).is_file():
            value=read(p/(name+".json"))
        else:
            start=groups[-1]["end"] if groups else next((z["time"] for z in records(run/"log.jsonl") if z["version"]==cut),None)
            if start is None or read(run/"status.json")["time"]<start+600:
                time.sleep(12);continue
            hi=next((r["version"] for r in records(run/"log.jsonl") if r["time"]>=start+600),None)
            if hi is None:time.sleep(9);continue
            try:value=segment(cut+1,hi)
            except (OSError,KeyError,AssertionError):
                time.sleep(9);continue
            value["direct_sessions"]=sorted({r["pair"] for r in records(direct/"health.jsonl") if value["start"]<=r["device"]["at"]<=value["end"]})
            record(name,value)
        assert value["range"][0]==cut+1 and value["seconds"]>=600
        if groups:assert value["start"]==groups[-1]["end"]
        groups.append(value);cut=value["range"][-1]
        record("window-history",dict(rates=[v["valid_sps"] for v in groups],tpu_rates=[v["valid_tpu_sps"] for v in groups],
                                    versions=[v["range"] for v in groups],at=time.time()))
        if len(groups)>=3 and min(v["valid_sps"] for v in groups[-3:])>=5000:
            window=groups[-3:];seconds=window[-1]["end"]-window[0]["start"]
            record("throughput",dict(rates=[v["valid_sps"] for v in window],seconds=seconds,
                   total_valid=sum(v["used"] for v in window),valid_sps=sum(v["used"] for v in window)/seconds,
                   tpu_sps=sum(v["ranks"]["900"] for v in window)/seconds,
                   board_peak_gib=max(v["hardware"]["board_peak_gib"] for v in window),
                   versions=[v["range"] for v in window],windows_seen=len(groups),time=time.time()))
            return


if __name__=="__main__":main()
