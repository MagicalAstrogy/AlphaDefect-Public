"""Stage the measured 8–64 row TPU actor as a second generation with identical native engines."""
import fcntl,hashlib,importlib,json,os,shlex,subprocess,sys,time
from pathlib import Path
m=importlib.import_module("tpu-control")
build=importlib.import_module("stage-encounter-release").build
old=m.w/"field-release";new=m.w/"adaptive-release";new.mkdir(exist_ok=True)
def prepare():
 parent=m.read(old/"release.json")["bundle"]
 build(original=old,folder=new,parent=parent,changed=("python/sts2rl/tpu_actor.py",),archive="tpu-collector.tar.gz")
 spec=m.read(new/"release.json");digest=spec["bundle"]
 # Transfer only the verified new Python module and the new index. Keep the complete archive on the restore host.
 # The guest full-file digest check gives the staged runtime the same 761 files as the archive.
 for member,source in (("adaptive-tpu-actor.py",m.root/"python/sts2rl/tpu_actor.py"),("adaptive-index.json",new/"file-hashes.json"),("adaptive-release.json",new/"release.json")):
  m.transfer(member,source)
 rec=m.call('''
import tempfile
manifest=json.loads((w/"adaptive-release.json").read_text());index=json.loads((w/"adaptive-index.json").read_text())
rt=w/"release";dst=w/("standby-"+digest[:12]);previous=json.loads((w/"installed.json").read_text())
assert previous["bundle"]==parent and manifest["bundle"]==digest and manifest["parent"]==parent
n="game-v0.114.0/python/sts2rl/tpu_actor.py";assert set(manifest["changed"])=={n} and sha(w/"adaptive-tpu-actor.py")==index[n][0]
if not dst.is_dir():
 with tempfile.TemporaryDirectory(dir=w) as t:
  temp=Path(t)/"field";shutil.copytree(rt,temp,copy_function=os.link,symlinks=True,ignore=shutil.ignore_patterns("__pycache__","*.pyc"))
  file=temp/n;file.unlink();shutil.copyfile(w/"adaptive-tpu-actor.py",file)
  for k,(digest_file,mode) in index.items():assert sha(temp/k)==digest_file and (temp/k).stat().st_mode&0o111==mode&0o111,k
  temp.rename(dst)
assert sha(dst/n)==manifest["changed"][n]
print(json.dumps(dict(boot=expected_boot,bundle=digest,parent=parent,directory=str(dst),files=len(index),native=manifest["native"],at=time.time())))
''',digest=digest,parent=parent)
 m.record("adaptive-staged",rec)
if __name__=="__main__":prepare()
