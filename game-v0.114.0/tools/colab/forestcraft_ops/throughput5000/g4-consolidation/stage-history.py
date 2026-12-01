"""Pre-stage deduplicated evaluation weights and replay state on the isolated G4 before any learner switch."""
import hashlib
import io
import json
import os
import tarfile
import time
from pathlib import Path

from controller import d, name, out, read, remote, remote_program, save, upload

def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()

def main():
    base=d/"history"
    ready=out/"history-preserved/sv-elf.json"
    while not ready.exists():time.sleep(5)
    snapshot=read(base/"sv-elf-inventory.json")
    fields={n:v for n,v in snapshot["files"].items() if not n.startswith("nan_batches/")}
    members={v["sha256"]:v["bytes"] for v in fields.values()}
    tag=hashlib.sha256(json.dumps(fields,sort_keys=True).encode()).hexdigest()
    archive=base/("run-history-"+tag[:12]+".tar.gz")
    if not archive.exists():
        tmp=archive.with_suffix(".part")
        with tarfile.open(tmp,"w:gz",compresslevel=1) as tar:
            raw=json.dumps(fields,sort_keys=True).encode()
            member=tarfile.TarInfo("paths.json");member.size=len(raw);tar.addfile(member,io.BytesIO(raw))
            for h,size in members.items():
                src=base/"objects"/h
                assert src.stat().st_size==size
                tar.add(src,arcname="objects/"+h,recursive=False)
        os.replace(tmp,archive)
    digest=sha(archive);print("Historical payload",archive.stat().st_size,digest,flush=True)
    upload(archive.name,archive,digest)
    code=remote_program('''
import tarfile,tempfile
arc=w/filename;assert sha(arc)==digest
directory=w/"migration-history"/history_id
receipt=directory/"receipt.json"
if not receipt.exists():
 directory.parent.mkdir(exist_ok=True)
 stage=Path(tempfile.mkdtemp(dir=directory.parent))
 with tarfile.open(arc) as tf:
  index=json.load(tf.extractfile("paths.json"));assert hashlib.sha256(json.dumps(index,sort_keys=True).encode()).hexdigest()==history_id
  sizes={v["sha256"]:v["bytes"] for v in index.values()}
  assert set(tf.getnames())=={"paths.json"}|{"objects/"+h for h in sizes}
  tf.extractall(stage,filter="data")
 for value,size in sizes.items():
  p=stage/"objects"/value;assert p.stat().st_size==size and sha(p)==value
 for relative,metadata in index.items():
  target=stage/"run"/relative;assert not Path(relative).is_absolute() and ".." not in Path(relative).parts
  target.parent.mkdir(exist_ok=True,parents=True);os.link(stage/"objects"/metadata["sha256"],target)
 (stage/"receipt.json").write_text(json.dumps(dict(boot=boot,tag=history_id,archive=digest,source_files=len(index),distinct=len(sizes),at=time.time())))
 stage.rename(directory)
print(receipt.read_text())
''',filename=archive.name,digest=digest,history_id=tag)
    receipt=json.loads(remote(name,code,timeout=180,nice=True))
    save(out/"history-staged.json",receipt)
    print("Verified historical objects on G4",receipt["distinct"],flush=True)

if __name__=="__main__":
    main()
