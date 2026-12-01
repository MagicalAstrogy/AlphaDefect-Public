"""Create the isolated prospective TPU runtime from the complete local archive and its identical deployed parent."""
import gzip,hashlib,importlib,io,json,os,subprocess,sys,tarfile
from pathlib import Path
m=importlib.import_module("tpu-control")
def stage(label="pipeline",base_label="adaptive"):
 assert (label,base_label) in (("pipeline","adaptive"),("compiled","pipeline"))
 root=m.w/(label+"-release");spec=m.read(root/"release.json");index=m.read(root/"file-hashes.json")
 base_folder=m.w/(base_label+"-release");prior=m.read(base_folder/"file-hashes.json");assert spec["parent"]==m.read(base_folder/"release.json")["bundle"] and m.sha(root/"tpu-collector.tar.gz")==spec["bundle"]
 changed={n:h[0] for n,h in index.items() if h!=prior[n]};assert changed==spec["changed"] and set(index)==set(prior)
 data=io.BytesIO()
 with tarfile.open(fileobj=data,mode="w:gz") as tf:
  for n in changed:tf.add(root/"verified"/spec["bundle"][:12]/n,arcname=n)
  tf.add(root/"file-hashes.json",arcname="file-hashes.json");tf.add(root/"release.json",arcname="release.json")
 code=m.code('''
import io,tarfile,tempfile
payload=sys.stdin.buffer.read();assert hashlib.sha256(payload).hexdigest()==delta
base=w/("standby-"+parent[:12]);target=w/("standby-"+digest[:12])
with tarfile.open(fileobj=io.BytesIO(payload),mode="r:gz") as archive:
 spec=json.load(archive.extractfile("release.json"));index=json.load(archive.extractfile("file-hashes.json"))
 assert set(archive.getnames())==set(spec["changed"])|{"release.json","file-hashes.json"} and spec["bundle"]==digest and spec["parent"]==parent
 if not target.exists():
  with tempfile.TemporaryDirectory(dir=w) as temporary:
   dest=Path(temporary)/"verified";dest.mkdir()
   for n,(h,mode) in index.items():
    assert n and not Path(n).is_absolute() and ".." not in Path(n).parts
    path=dest/n;path.parent.mkdir(exist_ok=True,parents=True)
    if n in spec["changed"]:
     body=archive.extractfile(n).read();assert hashlib.sha256(body).hexdigest()==h;path.write_bytes(body);path.chmod(mode)
    else:os.link(base/n,path)
   for n,(h,mode) in index.items():assert sha(dest/n)==h and (dest/n).stat().st_mode&0o111==mode&0o111,n
   dest.rename(target)
 for n,(h,mode) in index.items():assert sha(target/n)==h and (target/n).stat().st_mode&0o111==mode&0o111,n
 tmp=w/(label+"-release.pending");tmp.write_text(json.dumps(spec));os.replace(tmp,w/(label+"-release.json"))
 print(json.dumps(dict(bundle=digest,parent=parent,boot=expected_boot,directory=str(target),files=len(index),native=spec["native"],at=time.time())))
''',digest=spec["bundle"],parent=spec["parent"],label=label,delta=hashlib.sha256(data.getvalue()).hexdigest())
 result=json.loads(m.remote(m.name,code,data.getvalue(),timeout=100))
 m.record(label+"-staged",result);print(result)
if __name__=="__main__":stage(*sys.argv[1:])
