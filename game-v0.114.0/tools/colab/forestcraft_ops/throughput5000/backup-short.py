"""Preserve completed on-policy branches locally so their paired evaluations survive VM replacement."""
import hashlib
import json
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path

w=Path(__file__).resolve().parent
sys.path.insert(0,str(w.parent/"ritsu-06161"))
from stage import root,remote,ssh,save

out=root/"python/runs/forestcraft_colab/performance_5000"
while True:
    data=json.loads(remote("sv-elf",r"""
from pathlib import Path
import json
b=Path('/content/sv_rl');w=b/'throughput5000/short-ppo';p=(b/'forestcraft-job.pid').read_text().strip()
def doc(f):return json.loads(f.read_text()) if f.is_file() else {}
plan=doc(w/'enqueued.json')
arms={}
for s,e in plan.get('options',[]):
 n=f'{s}-e{e}';f=w/n/'short-training.json'
 if f.is_file():arms[n]=doc(f)
print(json.dumps(dict(live=Path('/proc',p,'cmdline').is_file(),arms=arms,expected=len(plan.get('options',[])),failed=(w/'failed').is_file())))
"""))
    assert data["live"] and not data["failed"],data
    if (out/"timing-decision.json").is_file() and not json.loads((out/"timing-decision.json").read_text())["beneficial"]:break
    for name,record in data["arms"].items():
        directory=w/"quality-backups"/name;directory.mkdir(exist_ok=True,parents=True)
        target=directory/"latest.pt";receipt=directory/"verified.json"
        if receipt.is_file() and target.is_file():
            assert json.loads(receipt.read_text())["sha256"]==record["final_sha256"]
            continue
        path=f"/content/sv_rl/throughput5000/short-ppo/{name}/train/latest.pt"
        tmp=target.with_suffix(".pending")
        with tmp.open("wb") as f:
            subprocess.run(ssh("sv-elf")+[shlex.join(["nice","-n","15","cat",path])],stdout=f,timeout=480,check=True)
        with tmp.open("rb") as f:digest=hashlib.file_digest(f,"sha256").hexdigest()
        assert digest==record["final_sha256"]
        os.replace(tmp,target)
        save(receipt,dict(sha256=digest,bytes=target.stat().st_size,source=path,training=record))
        print("Verified protected branch",name,record["final_version"],digest,flush=True)
    if data["expected"] and len(data["arms"])==data["expected"]:break
    time.sleep(45)
