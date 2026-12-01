"""Stage the exact current G4 runtime for the still-unallocated TPU collector."""
import hashlib,json,os,shutil
from pathlib import Path

PROJECT_ROOT = Path(
    os.environ.get("FORESTCRAFT_PROJECT_ROOT") or Path(__file__).resolve().parents[5]
).expanduser().resolve()

w=Path(__file__).resolve().parent
out=PROJECT_ROOT / "python/runs/forestcraft_colab/performance_5000/tpu-v6e1"
def read(p):return json.loads(p.read_text())
def sha(p):
 with p.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def copy(a,b):
 part=b.with_suffix(".incoming");part.unlink(missing_ok=True)
 try:os.link(a,part)
 except OSError:shutil.copyfile(a,part)
 os.replace(part,b)
def save(p,data):
 t=p.with_suffix(".incoming");t.write_text(json.dumps(data,indent=2)+"\n");os.replace(t,p)
a=read(w.parent/"g4-consolidation/memory-runtime.json");p=Path(a["directory"]);tar=p/"forestcraft-g4.tar.gz";manifest=a["manifest"]
old=read(w/"release.json")
assert not (w/"allocation.json").is_file() and read(out/"allocation-reconciliation.json")["confirmed_tpu"]==False
assert sha(tar)==manifest["bundle"]
if old["bundle"]!=manifest["bundle"]:
 copy(w/"tpu-collector.tar.gz",w/("initial-collector-"+old["bundle"][:12]+".tar.gz"))
 copy(w/"release.json",out/"collector-release-initial.json")
 copy(out/"local-validation.json",out/"local-validation-initial.json")
 copy(tar,w/"tpu-collector.tar.gz");copy(p/"file-hashes.json",w/"file-hashes.json")
 index=read(w/"file-hashes.json");assert index["game-v0.114.0/python/sts2rl/tpu_actor.py"]==read(p/"file-hashes.json")["game-v0.114.0/python/sts2rl/tpu_actor.py"]
 info=dict(bundle=manifest["bundle"],parent=manifest["previous_primary"],size=tar.stat().st_size,files=len(index),changed=manifest["files"],native=old["native"])
 save(w/"release.json",info);save(out/"collector-release.json",info)
print(p/"extracted")
