import json
import os
import subprocess
import sys
import time
from pathlib import Path
w=Path(__file__).resolve().parent
while not (w/"capacity-pairs.json").is_file() or not (w/"enumerator/publish/Sts2Headless.dll").is_file():time.sleep(2)
reference=[x["frame_sha256"] for x in json.loads((w/"production/result.json").read_text())["runs"][-1]["games"]]
rows=[]
for i,name in enumerate(("original","candidate","enumerator","enumerator","candidate","original")):
    dst=w/f"enum-{i}-{name}";dst.mkdir(exist_ok=True)
    with (dst/"runner.log").open("wb") as f:
        subprocess.run(["nice","-n","15",sys.executable,"-I","-u",str(w/"replay-winners.py"),"--dll",str(w/name/"publish/Sts2Headless.dll"),
                        "--out",str(dst),"--passes","1"],check=True,stdout=f,stderr=f,timeout=240)
    r=json.loads((dst/"result.json").read_text())["runs"][0];assert [x["frame_sha256"] for x in r["games"]]==reference
    v=dict(name=name,engine_cpu=r["engine_cpu_seconds"],elapsed=sum(x["wall_seconds"] for x in r["games"]),server=r["server"],python_cpu=r["python_cpu_seconds"])
    rows.append(v);print(i,name,round(v["elapsed"],2),round(v["engine_cpu"],2),v["server"]["encode"]["mean_ms"],flush=True)
tmp=w/"enum-pairs.next";tmp.write_text(json.dumps(rows,indent=2)+"\n");os.replace(tmp,w/"enum-pairs.json")
