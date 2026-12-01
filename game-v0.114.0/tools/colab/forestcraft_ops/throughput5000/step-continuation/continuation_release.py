"""Tie the next finite training interval to the current learner, native game, and exact launch configuration."""
import gzip,hashlib,io,json,os,shutil,tarfile,tempfile,time
from pathlib import Path

PROJECT_ROOT = Path(
    os.environ.get("FORESTCRAFT_PROJECT_ROOT") or Path(__file__).resolve().parents[5]
).expanduser().resolve()

w=Path(__file__).resolve().parent;t=w.parent;c=t.parent;l=t/"lycoris-rewards"
run=PROJECT_ROOT / "python/runs/forestcraft_colab"
out=run/"performance_5000/step-continuation"
def read(p):return json.loads(p.read_text())
def sha(p):
    with p.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def save(p,v):
    p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix(".incoming");tmp.write_text(json.dumps(v,ensure_ascii=False,indent=2)+"\n");tmp.replace(p)
def record(n,x):
    save(w/(n+".json"),x);save(out/(n+".json"),x)
def build():
    src=read(l/"g4-release.json");previous=Path(src["directory"]);profile=read(c/"recover-primary"/("profile-"+previous.name+".json"))
    cfg=c/"recover-primary/configurations"/(profile["config_sha256"]+".json")
    assert sha(cfg)==profile["config_sha256"] and read(l/"g4-started.json")["release"]==src["bundle"]
    current=read(cfg);assert current["total_steps"]==200_000_000 and current["rolling_archetypes"] and current["stop_on_archetype_mastery"]
    revised=dict(current,total_steps=400_000_000)
    assert {k for k in current if current[k]!=revised[k]}=={"total_steps"}
    q=w/"train-config.json";save(q,revised);cfg_hash=sha(q)
    archive=previous/"forestcraft-g4.tar.gz";assert sha(archive)==src["bundle"]
    index=read(previous/"file-hashes.json");cfg_key="forestcraft-training.json";assert cfg_key not in index
    with tempfile.TemporaryDirectory(dir=w) as tmp:
        dest=Path(tmp);new=dest/"forestcraft-g4.tar.gz"
        with new.open("wb") as raw,gzip.GzipFile(fileobj=raw,mode="wb",filename="",mtime=0,compresslevel=3) as comp,tarfile.open(fileobj=comp,mode="w") as tf,tarfile.open(archive) as original:
            for member in original:
                if member.isfile():tf.addfile(member,original.extractfile(member))
                else:tf.addfile(member)
            data=q.read_bytes();item=tarfile.TarInfo(cfg_key);item.mode=0o644;item.size=len(data);tf.addfile(item,io.BytesIO(data))
        target=dict(index);target[cfg_key]=[cfg_hash,0o644]
        with tarfile.open(new) as tf:
            hashes={item.name:[hashlib.file_digest(tf.extractfile(item),"sha256").hexdigest(),item.mode&0o777] for item in tf if item.isfile()}
        assert hashes==target
        digest=sha(new);destination=t/("native-"+digest[:12])
        manifest=dict(bundle=digest,base=src["bundle"],previous_primary=src["bundle"],files={cfg_key:cfg_hash},total_files=len(target),
                      unchanged=len(index),runtime_version="0.6.16.1",previous_total_steps=current["total_steps"],total_steps=revised["total_steps"])
        if not destination.exists():
            destination.mkdir();shutil.move(new,destination/new.name)
        assert sha(destination/new.name)==digest
        save(destination/"manifest.json",manifest);save(destination/"file-hashes.json",target);shutil.copyfile(previous/"source-hashes.json",destination/"source-hashes.json")
        conf_store=c/"recover-primary/configurations"/(cfg_hash+".json")
        if conf_store.exists():assert sha(conf_store)==cfg_hash
        else:shutil.copyfile(q,conf_store)
        record("release",dict(source=src["bundle"],release=digest,directory=str(destination),stage="throughput5000/"+destination.name,
               source_stage=src["runtime_stage"],previous_config=profile["config_sha256"],config_sha=cfg_hash,config_path=cfg_key,
               prior_cap=current["total_steps"],next_cap=revised["total_steps"],native=src["native"],unchanged_files=len(index),total_files=len(target),at=time.time()))
        print("Verified capacity to continue the same policy at its natural step limit",len(index),digest,flush=True)
if __name__=="__main__":build()
