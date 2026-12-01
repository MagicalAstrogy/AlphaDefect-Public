"""Mirror native study seeds, progress receipts, and source course for resumption after VM turnover."""
import hashlib
import io
import json
import os
import sys
import tarfile
import time
from pathlib import Path

w=Path(__file__).resolve().parent
sys.path.insert(0,str(w.parent/"ritsu-06161"))
from stage import remote,save
dest=w/"quality-backups"
src=r"""
from pathlib import Path
import hashlib,io,json,sys,tarfile
b=Path('/content/sv_rl/throughput5000');d=b/'short-ppo'
files={}
if case=='source':
 for n in ('course-at-handoff.json','learner-switch.json'):files['original-'+n]=b/'control'/n
 for n in ('enqueued.json','learner-switch.json','course-at-handoff.json','loaded-checkpoint.json'):files[n]=d/n
else:
 p=d/case/'eval';receipt=p/'paired-eval.json'
 if not receipt.exists():sys.exit()
 rec=json.loads(receipt.read_text());v=rec['version'];assert len(rec['results'])==len(rec['seeds'])==80
 files=dict(receipt=receipt,**{'eval.jsonl':p/'eval.jsonl','per-seed.jsonl':p/'eval_runs'/f'v{v}.jsonl','exam-config.json':p/'exam-config.json'})
 assert set(rec['seeds'])=={json.loads(s)['seed'] for s in files['per-seed.jsonl'].read_text().splitlines()}
buf=io.BytesIO()
with tarfile.open(fileobj=buf,mode='w:gz',compresslevel=2) as tf:
 manifest={}
 for n,p in files.items():
  raw=p.read_bytes();assert len(raw)<25_000_000;manifest[n]=hashlib.sha256(raw).hexdigest()
  item=tarfile.TarInfo(n);item.size=len(raw);tf.addfile(item,io.BytesIO(raw))
 raw=json.dumps(manifest).encode();it=tarfile.TarInfo('sha256.json');it.size=len(raw);tf.addfile(it,io.BytesIO(raw))
sys.stdout.buffer.write(buf.getvalue())
"""

def copy(case):
    path=dest/(case+"-evidence")
    if (path/"sha256.json").is_file():return True
    data=remote("sv-elf","case="+repr(case)+"\n"+src,timeout=50)
    if not data:return False
    path.mkdir(exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(data)) as tar:
        manifest=json.load(tar.extractfile("sha256.json"));assert set(manifest)|{"sha256.json"}==set(tar.getnames())
        for n,h in manifest.items():
            assert Path(n).name==n
            raw=tar.extractfile(n).read();assert hashlib.sha256(raw).hexdigest()==h
            tmp=path/(n+".part");tmp.write_bytes(raw);os.replace(tmp,path/n)
        save(path/"sha256.json",manifest)
    print("Verified",case,*manifest,flush=True)
    return True

cases=["source","initial","16384-e3","32768-e3","32768-e2"]
while cases:
    for case in cases[:]:
        try:
            if copy(case):cases.remove(case)
        except (OSError,ValueError,RuntimeError) as exc:print(case,type(exc).__name__,flush=True)
    if cases:time.sleep(55)
