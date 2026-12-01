"""Stage a checksummed TPU-only release while preserving the running G4 and the original field image."""
import copy,fcntl,gzip,hashlib,importlib,io,json,os,shutil,sys,tarfile,tempfile
from pathlib import Path
m=importlib.import_module("tpu-control")
base_info=m.read(m.g/"memory-runtime.json");original=Path(base_info["directory"]);parent=base_info["manifest"]["bundle"]
changed=("python/sts2rl/model.py","python/sts2rl/tpu_actor.py","python/tests/test_forestcraft.py")
folder=m.w/"field-release";folder.mkdir(exist_ok=True)
def link(a,b):
 stage=b.with_suffix(".stage-link");stage.unlink(missing_ok=True);os.link(a,stage);os.replace(stage,b)
def build(original=original, folder=folder, parent=parent, changed=changed, archive="forestcraft-g4.tar.gz"):
 prior=m.read(original/"file-hashes.json");index=prior.copy();overlay={}
 for path in changed:
  n="game-v0.114.0/"+path;body=(m.root/path).read_bytes();digest=hashlib.sha256(body).hexdigest()
  assert digest!=prior[n][0];overlay[n]=body;index[n]=[digest,prior[n][1]]
 tar=folder/"tpu-collector.tar.gz";src=original/archive
 assert m.sha(src)==parent
 with tar.with_suffix(".pending").open("wb") as raw,gzip.GzipFile(fileobj=raw,filename="",mode="wb",compresslevel=3,mtime=0) as zipped:
  with tarfile.open(src,"r|gz") as old,tarfile.open(fileobj=zipped,mode="w|") as new:
   for item in old:
    if item.name in overlay:
     item=copy.copy(item);data=overlay[item.name];item.size=len(data);new.addfile(item,io.BytesIO(data))
    else:new.addfile(item,old.extractfile(item) if item.isfile() else None)
 os.replace(tar.with_suffix(".pending"),tar)
 with tarfile.open(tar,"r|gz") as tf:
  found={memb.name:[hashlib.file_digest(tf.extractfile(memb),"sha256").hexdigest(),memb.mode&0o777] for memb in tf if memb.isfile()}
 assert found==index
 manifest=dict(bundle=m.sha(tar),parent=parent,size=tar.stat().st_size,files=len(index),changed={n:index[n][0] for n in overlay},
               native=index["game-v0.114.0/engine/Sts2Headless/bin/Release/net9.0/Sts2Headless.dll"][0])
 m.save(folder/"file-hashes.json",index);m.save(folder/"release.json",manifest)
 dest=folder/"verified"/manifest["bundle"][:12]
 if not dest.exists():
  dest.mkdir(parents=True)
  with tarfile.open(tar) as tf:tf.extractall(dest,filter="data")
 print(str(dest),flush=True)
def stage():
 manifest=m.read(folder/"release.json");digest=manifest["bundle"]
 assert manifest["parent"]==parent and m.sha(folder/"tpu-collector.tar.gz")==digest
 candidate=m.call('print((w/"candidate-parity.json").read_text())')
 assert len(candidate["rows"])==8 and candidate["native_policy_preflight"]["real_frames"]==32 and not candidate["aten_fallbacks"]
 m.record("device-candidate-parity",candidate)
 for member in ("tpu-collector.tar.gz","file-hashes.json","release.json"):m.transfer("encounter-"+member,folder/member)
 certificate=m.call('''
import tarfile,tempfile
manifest=json.loads((w/"encounter-release.json").read_text());index=json.loads((w/"encounter-file-hashes.json").read_text());archive=w/"encounter-tpu-collector.tar.gz"
assert manifest["bundle"]==digest and manifest["parent"]==parent and sha(archive)==digest
receipt=json.loads((w/"installed.json").read_text());assert receipt["bundle"] in (parent,digest)
assert not (w/"collector-start.json").exists() and not (w/"ready.json").exists()
rt=w/"release";backup=w/("release-"+parent[:12]);staged=w/("verified-"+digest[:12])
def check(path):
 for n,(h,mode) in index.items():
  f=path/n;assert f.is_file() and sha(f)==h and f.stat().st_mode&0o111==mode&0o111,n
if not backup.exists():
 if not staged.exists():
  with tempfile.TemporaryDirectory(dir=w) as t:
   dst=Path(t)/"payload";dst.mkdir()
   with tarfile.open(archive,"r:gz") as tf:tf.extractall(dst,filter="data")
   check(dst);dst.rename(staged)
 assert sha(w/"tpu-collector.tar.gz")==parent
 rt.rename(backup)
if not rt.exists():staged.rename(rt)
check(rt)
previous=w/("package-"+parent[:12]);previous.mkdir(exist_ok=True)
for n in ("tpu-collector.tar.gz","file-hashes.json","release.json"):
 if not (previous/n).exists():os.link(w/n,previous/n)
 tmp=w/(n+".new");tmp.unlink(missing_ok=True);os.link(w/("encounter-"+n),tmp);os.replace(tmp,w/n)
assert sha(w/"tpu-collector.tar.gz")==digest
print(json.dumps(dict(boot=expected_boot,parent=parent,bundle=digest,native=manifest["native"],verified_files=len(index),changed=sorted(manifest["changed"]),time=time.time())))
''',parent=parent,digest=digest)
 local=m.w/("package-"+parent[:12]);local.mkdir(exist_ok=True)
 for member in ("tpu-collector.tar.gz","file-hashes.json","release.json"):
  if not (local/member).exists():os.link(m.w/member,local/member)
  link(folder/member,m.w/member)
 own=m.read(m.c/"campaign-ownership.json")
 entry=own["colab"][m.name];assert entry["release"] in (parent,digest) and entry["boot"]==certificate["boot"] and entry["rank"]==900
 entry["release"]=digest;m.save(m.c/"campaign-ownership.json",own)
 m.record("encounter-field-stage",certificate);m.save(m.report/"collector-release.json",manifest)
 print("Staged",certificate,flush=True)
if __name__=="__main__":
 lock=(m.w/"field-stage.lock").open("a");fcntl.flock(lock,fcntl.LOCK_EX)
 {"build":build,"stage":stage}[sys.argv[1]]()
