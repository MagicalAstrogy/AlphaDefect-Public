"""Freeze the released branch and validate the last portable checkpoint before recovery."""
import gzip
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tarfile
import tempfile
from request import here,t,read,save

PROJECT_ROOT = Path(
    os.environ.get("FORESTCRAFT_PROJECT_ROOT") or Path(__file__).resolve().parents[5]
).expanduser().resolve()

c=t.parent
root=PROJECT_ROOT
run=root/"python/runs/forestcraft_colab"
out=run/"performance_5000/g4-replacement"
out.mkdir(exist_ok=True)
old=t/"closed-hand"
kit=old/"restore-kit"
state=kit/"state.tar"
index=read(kit/"index.json")
spec=read(old/"g4-release.json")
origin=read(old/"g4-started.json")
runtime=Path(spec["directory"])/spec["source_archive"]
def sha(p):
    with p.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def record(k,v):
    for directory in (here,out):save(directory/(k+".json"),v)
def prepare():
    assert read(here/"released.json")["prior_boot"]==origin["boot"] and sha(state)==index["state_sha256"]
    assert sha(runtime)==index["archive_sha256"]==spec["bundle"] and read(kit/"index.json")==index
    current=run.parent/".forestcraft_recovery/current"
    last=read(current/"recovery.json")
    assert last["version"]==index["version"] and last["sha256"]==index["checkpoint_sha256"]==sha(run/"latest.pt")
    assert last["runtime_release"]==spec["bundle"] and not read(run/"archetypes_state.json")["mastered"]
    archive=here/"released-branch";archive.mkdir(exist_ok=True)
    summary={}
    local_audit=run/"native_updates"/Path(origin["stage"]).name
    for src in [*(run/f for f in ("log.jsonl","eval.jsonl","stuck.jsonl","status.json","eval_progress.json","gpu_window.jsonl","learner_gpu.jsonl","resource.jsonl","archetypes_state.json","latest.pt","config.json")),*(local_audit/f for f in ("ppo-ranks.jsonl","switch.json","loaded-checkpoint.json","ppo-audit.py"))]:
        if not src.is_file():continue
        rel=src.relative_to(run);dest=archive/rel;dest.parent.mkdir(parents=True,exist_ok=True)
        if not dest.exists():
            # The cache and workspace can reside on distinct filesystems.
            try:os.link(src,dest)
            except OSError:shutil.copy2(src,dest)
        summary[str(rel)]=[dest.stat().st_size,sha(dest)]
    log=archive/"log.jsonl";tail=[];audit_kept=[];audit_extra=[]
    with log.open("rb") as f:
        for line in f:
            if not line.endswith(b"\n"):continue
            r=json.loads(line)
            if r["version"]>index["version"]:tail.append([r["version"],r["total_steps"],r["time"]])
    with (archive/local_audit.relative_to(run)/"ppo-ranks.jsonl").open("rb") as f:
        for line in f:
            if not line.endswith(b"\n"):continue
            a=json.loads(line);(audit_kept if a["version"]<=index["version"] else audit_extra).append((a["version"],line))
    assert tail and [r[0] for r in tail]==list(range(index["version"]+1,tail[-1][0]+1))
    assert [v for v,_ in audit_kept]==list(range(origin["version"]+1,index["version"]+1))
    assert [v for v,_ in audit_extra][:len(tail)]==[r[0] for r in tail]
    (here/"rank-prefix.jsonl").write_bytes(b"".join(v for _,v in audit_kept))
    packed=here/"state.tar.gz"
    if not packed.exists():
        tmp=here/"state.tar.gz.incoming"
        with tmp.open("wb") as f:
            subprocess.run(["gzip","-n","-1","-c",str(state)],stdout=f,check=True)
        with gzip.open(tmp,"rb") as f:assert hashlib.file_digest(f,"sha256").hexdigest()==index["state_sha256"]
        tmp.replace(packed)
    r=dict(origin=origin,recovered=index["version"],steps=index["total_steps"],checkpoint=index["checkpoint_sha256"],
       release=spec["bundle"],packaged_bytes=packed.stat().st_size,packed_sha=sha(packed),native=spec["native"],state=sha(state),
       last_observed=tail[-1],unrecoverable_observed_updates=len(tail),unrecoverable_observed_steps=tail[-1][1]-index["total_steps"],
       prefix_rows=len(audit_kept),ppo_prefix=sha(here/"rank-prefix.jsonl"),archived=summary)
    record("recovery-source",r)
if __name__=="__main__":prepare()
