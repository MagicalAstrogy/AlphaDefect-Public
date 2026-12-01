"""Test allocation-only and frozen-frame alternatives against the same shipped game and true action traces."""
import json
import os
import subprocess
import sys
from pathlib import Path
w=Path(__file__).resolve().parent
ref=json.loads((w/"production/result.json").read_text())["runs"][-1]["games"];digest=[x["frame_sha256"] for x in ref]
rows=[]
for i,name in enumerate(("original","capacity","combined","combined","capacity","original")):
    dst=w/f"capacity-{i}-{name}";dst.mkdir(exist_ok=True)
    with (dst/"runner.log").open("wb") as f:
        subprocess.run(["nice","-n","15",sys.executable,"-I","-u",str(w/"replay-winners.py"),"--dll",str(w/name/"publish/Sts2Headless.dll"),
                        "--out",str(dst),"--passes","1"],stdout=f,stderr=f,check=True,timeout=200)
    r=json.loads((dst/"result.json").read_text())["runs"][0]
    assert [x["frame_sha256"] for x in r["games"]]==digest
    hooked="Combat listener capacity hint active" in (dst/"pass-0.log").read_text(errors="replace")
    v=dict(variant=name,hint_applied=hooked,engine_cpu=r["engine_cpu_seconds"],python_cpu=r["python_cpu_seconds"],
           elapsed=sum(x["wall_seconds"] for x in r["games"]),server=r["server"])
    rows.append(v)
    print(i,name,hooked,round(v["elapsed"],2),round(v["engine_cpu"],2),r["server"]["step"]["mean_ms"],r["server"]["encode"]["mean_ms"],flush=True)
    if name!="original":assert hooked,"Inspect the native iterator IL shape before interpreting the capacity trial"
tmp=w/"capacity-pairs.next";tmp.write_text(json.dumps(rows,indent=2)+"\n");os.replace(tmp,w/"capacity-pairs.json")
