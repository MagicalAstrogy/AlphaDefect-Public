"""Retain the current evaluation weights, solver snapshots and diagnostic replays before a possible VM handoff."""
import concurrent.futures
import errno
import hashlib
import json
import os
import shlex
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
from pathlib import Path

from controller import c, d, out, read, save
from stage import remote, root, ssh

folder=d/"history"
objects=folder/"objects"
objects.mkdir(parents=True,exist_ok=True)
prior=d/"ownership-before-handoff.json"
owner=read(prior if prior.is_file() else c/"campaign-ownership.json")
mirror=root/"python/runs/forestcraft_colab"
def digest(path):
    with path.open("rb") as stream:return hashlib.file_digest(stream,"sha256").hexdigest()

def snapshot(node):
    primary=node==owner.get("learner_session","sv-elf")
    args={"boot":owner["colab"][node]["boot"],"tag":owner["tag"],"primary":primary}
    prefix="\n".join(k+"="+repr(v) for k,v in args.items())+"\n"
    script=prefix+r'''
from pathlib import Path
import hashlib,json,os,shutil,tempfile,time
root=Path("/content/sv_rl")
assert Path("/proc/sys/kernel/random/boot_id").read_text().strip()==boot and (root/".forestcraft-campaign-id").read_text().strip()==tag
if primary:run=root/"runs/forestcraft"
else:
 pid=int((root/"collector.pid").read_text());proc=Path("/proc")/str(pid)
 argv=[os.fsdecode(v) for v in (proc/"cmdline").read_bytes().split(bytes(1)) if v]
 assert any(v.endswith("/remote_actors.py") for v in argv)
 run=Path(os.readlink(proc/"cwd"))/argv[argv.index("--run-dir")+1];assert run.resolve().is_relative_to(root)
cache=root/".g4-history"/"objects";cache.mkdir(parents=True,exist_ok=True)
paths=[p for name in ("solver","replays","best","high","nan_batches") for p in (run/name).rglob("*") if p.is_file()]
names=("train.log","calib.jsonl","engine.log","relic_skip.jsonl") if primary else ("collector.json","engine.log","resource.jsonl","archetypes_state.json")
paths.extend(run/n for n in names if (run/n).is_file())
result={}
with tempfile.TemporaryDirectory(dir=cache.parent) as temporary:
 for index,path in enumerate(sorted(paths)):
  if path.is_symlink() or path.name.endswith((".part",".tmp",".pending")):continue
  temp=Path(temporary)/str(index)
  try:
   if path.suffix in (".pt",".pkl",".gz"):os.link(path,temp)
   else:
    with path.open("rb") as src,temp.open("wb") as dst:
     remaining=os.fstat(src.fileno()).st_size
     while remaining:
      data=src.read(min(remaining,1<<20))
      if not data:raise IOError("A live log was truncated during the archival snapshot")
      dst.write(data);remaining-=len(data)
  except FileNotFoundError:continue
  with temp.open("rb") as f:s=hashlib.file_digest(f,"sha256").hexdigest()
  final=cache/s
  try:os.link(temp,final)
  except FileExistsError:pass
  result[str(path.relative_to(run))]={"sha256":s,"bytes":temp.stat().st_size}
print(json.dumps(dict(boot=boot,run=str(run),files=result,at=time.time())))
'''
    inv=json.loads(remote(node,script,timeout=190,nice=True))
    save(folder/(node+"-inventory.json"),inv)
    missing={}
    for name,q in inv["files"].items():
        h=q["sha256"];f=objects/h
        if f.is_file():continue
        available=(mirror/"best"/Path(name).name) if primary and name.endswith(".pt") else None
        if available and available.is_file() and available.stat().st_size==q["bytes"] and digest(available)==h:
            try:os.link(available,f)
            except FileExistsError:pass
            except OSError as exc:
                if exc.errno != errno.EXDEV:raise
                with tempfile.NamedTemporaryFile(dir=objects,delete=False) as tmp, available.open("rb") as src:
                    dest=Path(tmp.name)
                    shutil.copyfileobj(src,tmp,1<<20)
                assert digest(dest)==h
                os.replace(dest,f)
        else:
            missing[h]=q["bytes"]
    if missing:
        script=prefix+r'''
from pathlib import Path
import json,os,sys,tarfile
root=Path("/content/sv_rl")
assert Path("/proc/sys/kernel/random/boot_id").read_text().strip()==boot and (root/".forestcraft-campaign-id").read_text().strip()==tag
members=json.load(sys.stdin)
with tarfile.open(fileobj=sys.stdout.buffer,mode="w|gz",compresslevel=1) as archive:
 for value,size in members.items():
  name=root/".g4-history/objects"/value
  assert name.stat().st_size==size
  archive.add(name,arcname=value,recursive=False)
'''
        command=ssh(node)+[shlex.join(["nice","-n","17","python3","-c",script])]
        with subprocess.Popen(command,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE) as proc:
            proc.stdin.write(json.dumps(missing).encode())
            proc.stdin.close()
            seen=set()
            with tarfile.open(fileobj=proc.stdout,mode="r|gz") as archive:
                for member in archive:
                    h=member.name
                    assert h in missing and member.isreg() and member.size==missing[h]
                    with tempfile.NamedTemporaryFile(dir=objects,delete=False) as tmp:
                        dest=Path(tmp.name)
                        with archive.extractfile(member) as src:
                            shutil.copyfileobj(src,tmp,1<<20)
                    if digest(dest)!=h:
                        dest.unlink()
                        raise RuntimeError("Incoming history item failed its SHA-256 check")
                    os.replace(dest,objects/h);seen.add(h)
            if proc.wait(timeout=35)!=0 or seen!=set(missing):
                raise RuntimeError("Incomplete immutable history stream from "+node)
    assert all((objects/q["sha256"]).stat().st_size==q["bytes"] for q in inv["files"].values())
    summary=dict(node=node,boot=inv["boot"],files=len(inv["files"]),bytes=sum(q["bytes"] for q in inv["files"].values()),
                 distinct_payloads=len({v["sha256"] for v in inv["files"].values()}),new_payload_bytes=sum(missing.values()),at=inv["at"])
    save(out/"history-preserved"/(node+".json"),summary)
    print(node,summary["files"],summary["new_payload_bytes"],flush=True)

if __name__=="__main__":
    while not (out.parent/"hardware/current-fleet-during-g4.json").is_file():time.sleep(8)
    nodes=sys.argv[1:] or ["sv-elf","sv-elf-cpu","sv-elf-cpu3","sv-elf-gpu1"]
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(snapshot,nodes))
