"""Compare the candidate against the exact frames from the shipped binary on three native winning trajectories."""
import json
import os
import statistics
import subprocess
import sys
from pathlib import Path
w=Path(__file__).resolve().parent
reference=json.loads((w/"production/result.json").read_text())["runs"][-1]["games"]
framehashes=[g["frame_sha256"] for g in reference]
results=[]
for i,variant in enumerate(("original","candidate","candidate","original")):
    dst=w/f"paired-{i}-{variant}";dst.mkdir(exist_ok=True)
    dll=w/variant/"publish/Sts2Headless.dll"
    with (dst/"runner.log").open("wb") as log:
        subprocess.run(["nice","-n","15",sys.executable,"-I","-u",str(w/"replay-winners.py"),"--dll",str(dll),"--out",str(dst),"--passes","1"],
                   stdout=log,stderr=log,check=True,timeout=240)
    row=json.loads((dst/"result.json").read_text())["runs"][0]
    assert [g["frame_sha256"] for g in row["games"]]==framehashes,(variant,"Different v30 observation bytes")
    elapsed=sum(g["wall_seconds"] for g in row["games"]);results.append(dict(variant=variant,elapsed=elapsed,server=row["server"],games=row["games"]))
    print(i,variant,round(elapsed,3),row["server"]["encode"]["mean_ms"],flush=True)
dst=w/"paired.json";tmp=dst.with_suffix(".next");tmp.write_text(json.dumps(results,indent=2)+"\n");os.replace(tmp,dst)
