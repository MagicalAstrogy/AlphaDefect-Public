"""Make a collector-only copy of the verified G4 v30 release plus the explicit TPU actor."""
from pathlib import Path
import copy,hashlib,io,json,os,shutil,tarfile,tempfile

PROJECT_ROOT = Path(
    os.environ.get("FORESTCRAFT_PROJECT_ROOT") or Path(__file__).resolve().parents[5]
).expanduser().resolve()

w=Path(__file__).resolve().parent
root=PROJECT_ROOT
out=root/"python/runs/forestcraft_colab/performance_5000/tpu-v6e1";out.mkdir(exist_ok=True)
base=json.loads((w.parent/"g4-consolidation/production-runtime.json").read_text())
orig=Path(base["directory"])
def sha(p):
 with p.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def save(p,x):
 tmp=p.with_suffix(".incoming");tmp.write_text(json.dumps(x,indent=2)+"\n");os.replace(tmp,p)
def main():
 full=json.loads((orig/"file-hashes.json").read_text());archive=orig/"forestcraft-g4.tar.gz"
 assert sha(archive)==base["manifest"]["bundle"]
 paths=["python/sts2rl/actor.py","python/sts2rl/model.py","python/sts2rl/tpu_actor.py","tools/remote/remote_actors.py","python/tests/test_forestcraft.py"]
 overlay={"game-v0.114.0/"+n:(root/n).read_bytes() for n in paths}
 expected=full.copy()
 for path,data in overlay.items():expected[path]=[hashlib.sha256(data).hexdigest(),full.get(path,["",0o644])[1]]
 target=w/"tpu-collector.tar.gz";part=target.with_suffix(".part")
 with tarfile.open(part,"w:gz",compresslevel=2) as tf,tarfile.open(archive,"r|gz") as src:
  for m in src:
   if m.name in overlay:
    new=copy.copy(m);new.size=len(overlay[m.name]);tf.addfile(new,io.BytesIO(overlay[m.name]))
   else:tf.addfile(m,src.extractfile(m) if m.isfile() else None)
  for n in sorted(overlay.keys()-full.keys()):
   m=tarfile.TarInfo(n);m.mode=0o644;m.size=len(overlay[n]);tf.addfile(m,io.BytesIO(overlay[n]))
 with tarfile.open(part,"r|gz") as tf:
  found={m.name:[hashlib.file_digest(tf.extractfile(m),"sha256").hexdigest(),m.mode&0o777] for m in tf if m.isfile()}
 assert found==expected
 os.replace(part,target);save(w/"file-hashes.json",expected)
 record=dict(bundle=sha(target),size=target.stat().st_size,files=len(expected),parent=base["manifest"]["bundle"],
             changed={k:v[0] for k,v in expected.items() if full.get(k)!=v},
             native=expected["game-v0.114.0/engine/Sts2Headless/bin/Release/net9.0/Sts2Headless.dll"][0])
 save(w/"release.json",record);save(out/"collector-release.json",record)
 for n in ("eager-parity","xla-host-parity"):
  data=json.loads((w/(n+".json")).read_text())
  assert len(data["rows"])==8 and max(v["probability"] for v in data["rows"])<2e-4
  if n=="xla-host-parity":assert data["backend"]=="CPU" and not data["aten_fallbacks"] and len({v["CompileTime"] for v in data["rows"]})==1
  save(out/(n+".json"),data)
 print("Collector release",record["bundle"],record["files"],flush=True)
if __name__=="__main__":main()
