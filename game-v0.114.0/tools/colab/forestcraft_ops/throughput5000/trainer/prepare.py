"""Assemble the exact L4 benchmark inputs for a different authorized training GPU."""
import hashlib
import io
import json
import os
import sys
import tarfile
from pathlib import Path

d=Path(__file__).resolve().parent;w=d.parent;c=w.parent
sys.path.insert(0,str(c/"ritsu-06161"))
from stage import root,save
p=root/"python/runs/forestcraft_colab/performance_5000"

def sha(path):
    with path.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()

def main():
    decision=json.loads((p/"learning-decision.json").read_text());assert decision["selected"]=="16384-e3" and decision["study_complete"]
    runtime=json.loads((p/"compiler-comparison.json").read_text())["runtime_release"]
    cohort=json.loads((p/"fixed-corpus.json").read_text());timing=json.loads((p/"matched-ppo.json").read_text())
    inputs={"runtime.tar.gz":w/"optimized-v2/forestcraft-ppo.tar.gz","file-hashes.json":w/"optimized-v2/file-hashes.json",
            "checkpoint.pt":w/"corpus/last-before-ritsu.pt","v30-batches.tar.gz":w/"corpus/native-batches.tar.gz","replay-native.py":w/"replay-native.py"}
    hashes={n:sha(f) for n,f in inputs.items()}
    assert hashes["runtime.tar.gz"]==runtime and hashes["checkpoint.pt"]==timing["checkpoint_sha256"] and hashes["v30-batches.tar.gz"]==cohort["archive_sha256"]
    details=dict(files=hashes,cohort_sha256=timing["cohort_sha256"],batches={n:v["sha256"] for n,v in cohort["files"].items()},
                 checkpoint_sha256=timing["checkpoint_sha256"],runtime_sha256=runtime)
    target=d/"matched-kit.tar";tmp=d/"matched-kit.new"
    with tarfile.open(tmp,"w") as tar:
        for n,f in inputs.items():tar.add(f,arcname=n,recursive=False)
        raw=json.dumps(details).encode();member=tarfile.TarInfo("kit.json");member.size=len(raw);tar.addfile(member,io.BytesIO(raw))
    os.replace(tmp,target);save(d/"kit-proof.json",dict(sha256=sha(target),size=target.stat().st_size,**details))
    print(target.stat().st_size,sha(target),flush=True)
if __name__=="__main__":main()
