"""Verify the offline timing harness against a small slice of the same genuine capture."""
import hashlib
import json
import os
import pickle
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(
    os.environ.get("FORESTCRAFT_PROJECT_ROOT") or Path(__file__).resolve().parents[4]
).expanduser().resolve()

w=Path(__file__).resolve().parent;c=w.parent
root=PROJECT_ROOT
reports=root/"python/runs/forestcraft_colab/performance_5000"
selection=json.loads((reports/"compiler-comparison.json").read_text())
stage=Path(selection["production_entry"]).parents[3].name
release=(c/"ritsu-06161/extracted" if stage=="ritsu-06161" else w/stage/"extracted")/"game-v0.114.0"
assert (release/"python/train_defect.py").is_file()
sys.path.insert(0,str(release/"python"))
with (w/"corpus/parity-corpus.pkl").open("rb") as f:batch=pickle.load(f)
checkpoint=w/"corpus/last-before-ritsu.pt"
with checkpoint.open("rb") as f:before=hashlib.file_digest(f,"sha256").hexdigest()
with tempfile.TemporaryDirectory(dir=w,prefix="native-loop-smoke-") as tmp:
    tmp=Path(tmp)
    idx=np.arange(32)
    sample=dict(version=batch["version"],data=batch["data"].select(idx),targets={k:v[idx] for k,v in batch["targets"].items()},use=batch["source_rows"][idx])
    file=tmp/"true-rows.pkl"
    with file.open("wb") as f:pickle.dump(sample,f,protocol=5)
    result=tmp/"proof.json"
    cmd=[sys.executable,"-I","-u",str(w/"replay-native.py"),"--python-dir",str(release/"python"),"--checkpoint",str(checkpoint),
         "--batches",str(file),"--output",str(result),"--batch-steps","16","--epochs","1","--decisions","32","--trials","1",
         "--device","cpu","--fixed-passes"]
    subprocess.run(cmd,check=True,timeout=240,env=dict(os.environ,OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1"))
    proof=json.loads(result.read_text())
    assert proof["effective_decisions"]==32 and proof["checkpoint_sha256"]==before and len(proof["trials"])==2
    for t in proof["trials"]:assert t["epochs"]==[1,1] and len(t["ppo_seconds"])==2 and all(x>0 for x in t["ppo_seconds"])
    assert proof["trials"][0]["policy_losses"]==proof["trials"][1]["policy_losses"]
    with checkpoint.open("rb") as f:assert hashlib.file_digest(f,"sha256").hexdigest()==before
    (w/"replay-smoke.json").write_text(json.dumps(proof,indent=2)+"\n")
    print("Verified native optimizer and replay reset at",proof["version"],flush=True)
