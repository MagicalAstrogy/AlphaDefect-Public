"""Compare the observed native A10 games for the same recovered EMA across CPU and TPU inference."""
import json
from pathlib import Path
import time
from prepare import here,record,read,sha
sources={"tpu":("standby-eval-field","standby-eval-runs"),"gce":("gce-exam-field","gce-evaluation-runs"),"aws":("aws-exam-field","aws-evaluation-runs")}
def snapshot():
    design=read(here/"standby-eval-design.json");expected=set(design["seeds"])
    data={};proof={}
    for role,(receipt,name) in sources.items():
        if not (here/(receipt+".json")).is_file():return False
        field=read(here/(receipt+".json"));f=here/(name+".json")
        if not f.is_file() or sha(f)!=field["records"]:return False
        table={r["seed"]:r for r in read(f)}
        assert set(table)<=expected and len(table)==field["n"] and sum(r["win"] for r in table.values())==field["wins"]
        data[role]=table;proof[role]=dict(n=len(table),sha=field["records"])
    assert not data["gce"].keys()&data["aws"].keys()
    cpu={**data["gce"],**data["aws"]};chip=data["tpu"];common=sorted(cpu.keys()&chip.keys())
    complete=set(common)==expected
    released=(here/"stop-standby-eval").exists() and all((here/("stop-"+r+"-exam")).exists() for r in ("gce","aws"))
    if not (complete or released):return False
    totals=lambda table:dict(wins=sum(table[s]["win"] for s in common),stuck=sum(table[s]["stuck"] for s in common),
         finished=sum(table[s]["finished"] for s in common),reached_act3=sum(table[s]["act"]==2 for s in common),
         mean_floor=sum(table[s]["floor"] for s in common)/len(common) if common else None)
    record("standby-evaluation",dict(design=sha(here/"standby-eval-design.json"),single_model=design["checkpoint"],native=design["native"],
           prescribed=len(expected),paired=len(common),complete=complete,returned_to_sampling=released,collectors=proof,
           cpu=totals(cpu),tpu=totals(chip),tpu_gained=sum(chip[s]["win"] and not cpu[s]["win"] for s in common),
           tpu_lost=sum(cpu[s]["win"] and not chip[s]["win"] for s in common),
           matched_floors=sum(chip[s]["floor"]==cpu[s]["floor"] for s in common),
           observed_only=not complete,at=time.time()))
    return True
if __name__=="__main__":
    while not snapshot():time.sleep(25)
