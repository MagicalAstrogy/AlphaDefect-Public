"""Freeze the current verified training generation for the isolated combined-machine pilot."""
import hashlib
import importlib.util
import json
import os
import shutil
import sys
from pathlib import Path

d=Path(__file__).resolve().parent;c=d.parents[1];rec=c/"recover-primary";k=d/"kit";k.mkdir(exist_ok=True)
spec=importlib.util.spec_from_file_location("cold_primary",rec/"prepare.py");m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
latest=json.loads((m.generations/"current/recovery.json").read_text())
name="profile-native-"+latest["runtime_release"][:12]+".json"
assert (rec/name).is_file(),"A matching verified live startup profile is required to freeze the G4 generation"
changed=False
for n in (name,"train-config.json","learner-gpu-sampler.py","resume.py"):
    f=k/n
    if f.is_symlink() or not f.exists() or f.read_bytes()!=(rec/n).read_bytes():
        tmp=f.with_suffix(".input");shutil.copyfile(rec/n,tmp);os.replace(tmp,f);changed=True
m.d=k
latest=json.loads((m.generations/"current/recovery.json").read_text())
if changed or not (k/"index.json").exists() or ("--refresh" in sys.argv and json.loads((k/"index.json").read_text())["version"]<latest["version"]):m.prepare()
a=json.loads((k/"index.json").read_text())
native=c/a["runtime_stage"]/a["runtime_archive"]
with native.open("rb") as fp:assert hashlib.file_digest(fp,"sha256").hexdigest()==a["archive_sha256"]
runtime_meta=json.loads((c/a["runtime_stage"]/"manifest.json").read_text())
assert a["archive_sha256"]==latest["runtime_release"]==runtime_meta["bundle"]
runtime_files=json.loads((c/a["runtime_stage"]/"file-hashes.json").read_text())
shutil.copyfile(rec/"restore_tree.py",k/"restore_tree.py")
proof={q:{"size":f.stat().st_size,"sha256":hashlib.file_digest(f.open("rb"),"sha256").hexdigest(),"local":str(f)} for q,f in
       [("runtime.tar.gz",native),("state.tar",k/"state.tar"),("index.json",k/"index.json"),("restore_tree.py",k/"restore_tree.py")]}
proof.update(runtime_files=len(runtime_files),native_sha256=runtime_files["game-v0.114.0/engine/Sts2Headless/bin/Release/net9.0/Sts2Headless.dll"][0],version=a["version"],total_steps=a["total_steps"],checkpoint_sha256=a["checkpoint_sha256"])
(k/"kit.json").write_text(json.dumps(proof,indent=2))
print("Frozen verified G4 starting generation",a["version"],a["total_steps"],a["checkpoint_sha256"])
