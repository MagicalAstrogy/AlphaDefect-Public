"""Retain the original four matched trajectory batches locally across an ephemeral VM replacement."""
import gzip
import hashlib
import json
import os
import shlex
import subprocess
import sys
import tarfile
import time
from pathlib import Path

w=Path(__file__).resolve().parent
sys.path.insert(0,str(w.parent/"ritsu-06161"))
from stage import root,remote,ssh,save

p=root/"python/runs/forestcraft_colab/performance_5000"
while not (p/"control-window.json").is_file():
    answer=remote("sv-elf","from pathlib import Path;import json\nb=Path('/content/sv_rl');pid=(b/'forestcraft-job.pid').read_text().strip();s=json.loads((b/'runs/forestcraft/status.json').read_text());print(pid,s['version'],Path('/proc',pid,'cmdline').is_file())").decode().strip()
    assert answer.endswith(" True"),answer
    time.sleep(30)
base="/content/sv_rl/throughput5000/control"
files=json.loads(remote("sv-elf",f"from pathlib import Path;import hashlib,json\nd=Path({base!r});out={{}}\nfor s in (d/'capture.jsonl').read_text().splitlines():\n r=json.loads(s);q=d/r['file']\n with q.open('rb') as f:r['sha256']=hashlib.file_digest(f,'sha256').hexdigest()\n out[q.name]=r\nprint(json.dumps(out))"))
assert len(files)==4
for name in files:assert name==f"batch-{files[name]['version']}.pkl"
tmp=w/"corpus/native-batches.partial"
command=shlex.join(["nice","-n","15","tar","-C",base,"-cf","-",*sorted(files)])+" | nice -n 15 gzip -1"
with tmp.open("wb") as output:
    subprocess.run(ssh("sv-elf")+[shlex.join(["bash","-o","pipefail","-c",command])],stdout=output,check=True,timeout=480)
seen=set()
with tarfile.open(tmp,"r|gz") as tar:
    for entry in tar:
        assert entry.name in files and entry.size==files[entry.name]["bytes"]
        with tar.extractfile(entry) as f:assert hashlib.file_digest(f,"sha256").hexdigest()==files[entry.name]["sha256"]
        seen.add(entry.name)
assert seen==files.keys()
archive=w/"corpus/native-batches.tar.gz"
os.replace(tmp,archive)
with archive.open("rb") as f:archive_hash=hashlib.file_digest(f,"sha256").hexdigest()
save(p/"fixed-corpus.json",dict(archive_sha256=archive_hash,archive_bytes=archive.stat().st_size,files=files))
print("Verified",len(files),"real updates across",sum(v["rows"] for v in files.values()),"selected training decisions",flush=True)
