"""Stage immutable role runtimes side by side and verify their entire contents before any serving change."""
import concurrent.futures,json,sys,time
from roll_common import *
def colab(role):
 g=meta(role);folder=Path(g["directory"]);spec=read(folder/("manifest.json" if role=="g4" else "release.json"));index=read(folder/"file-hashes.json")
 src_root=src(role);contents={n:(src_root/n).read_bytes() for n in g["changed"]};contents["member-index.json"]=json.dumps(index).encode()
 contents["candidate.json"]=json.dumps(spec).encode()
 body='''
import io,tarfile,tempfile
with tarfile.open(fileobj=io.BytesIO(sys.stdin.buffer.read()),mode="r:gz") as tf:
 spec=json.load(tf.extractfile("candidate.json"));index=json.load(tf.extractfile("member-index.json"));changed=spec["files"] if role=="g4" else spec["changed"]
 assert set(tf.getnames())==set(changed)|{"member-index.json","candidate.json"}
 if role=="g4":
  old=b/previous/"release";lab=b/stage;lab.mkdir(exist_ok=True);new=lab/"release";assert json.loads((old.parent/"manifest.json").read_text())["bundle"]==parent
 else:
  old=w/("standby-"+parent[:12]);lab=w;new=w/stage;assert json.loads((w/"adaptive-release.json").read_text())["bundle"]==parent
 assert spec["bundle"]==digest and len(index)==count
 if not new.exists():
  with tempfile.TemporaryDirectory(dir=lab) as temp:
   current=Path(temp)/"verified";current.mkdir()
   for name,(h,mode) in index.items():
    assert not Path(name).is_absolute() and ".." not in Path(name).parts
    dest=current/name;dest.parent.mkdir(parents=True,exist_ok=True)
    if name in changed:
     value=tf.extractfile(name).read();assert hashlib.sha256(value).hexdigest()==h;dest.write_bytes(value);dest.chmod(mode)
    else:os.link(old/name,dest)
   for name,(h,mode) in index.items():assert sha(current/name)==h and (current/name).stat().st_mode&0o111==mode&0o111,name
   current.rename(new)
 for name,(h,mode) in index.items():assert sha(new/name)==h and (new/name).stat().st_mode&0o111==mode&0o111,name
 if role=="g4":
  (lab/"manifest.json").write_text(json.dumps(spec));(lab/"file-hashes.json").write_text(json.dumps(index))
  oldaudit=old.parent/"ppo-audit.py";audit=lab/"ppo-audit.py"
  if not audit.exists():shutil.copy2(oldaudit,audit)
  assert sha(oldaudit)==sha(audit)
 else:
  (lab/"lycoris-release.json").write_text(json.dumps(spec))
 print(json.dumps(dict(role=role,boot=Path("/proc/sys/kernel/random/boot_id").read_text().strip(),parent=parent,bundle=digest,directory=str(new),files=len(index),native=sha(new/native_key),at=time.time())))
'''
 params=dict(role=role,parent=g["parent"],stage=g["runtime_stage"],digest=g["bundle"],count=g["files"],native_key=native_key,previous=read(m.g/"memory-runtime.json")["runtime_stage"])
 code=g4.remote_program(body,**params) if role=="g4" else m.code(body,**params)
 result=json.loads(m.remote(m.leader if role=="g4" else m.name,code,overlay(contents),timeout=140))
 assert result["native"]==g["native"] and result["files"]==g["files"];record(role+"-staged",result);print(role,result["native"][:12],flush=True)
def cloud(role):
 files={n:(w/"published"/n).read_bytes() for n in ("Sts2Headless.dll","Sts2Headless.pdb")}
 result=credit(role,'''
work.mkdir(exist_ok=True,parents=True,mode=0o700);old=Path(inc["env"]["STS2_DLL"]).parent;dest=work/"engine"
assert digest(old/"Sts2Headless.dll")==inc["sha"]
with tarfile.open(fileobj=io.BytesIO(sys.stdin.buffer.read()),mode="r:gz") as tf:
 assert set(tf.getnames())==set(digests)
 if not dest.exists():
  with tempfile.TemporaryDirectory(dir=work) as tmp:
   tree=Path(tmp)/"engine";shutil.copytree(old,tree,copy_function=os.link)
   for name,h in digests.items():
    data=tf.extractfile(name).read();assert hashlib.sha256(data).hexdigest()==h
    f=tree/name;stage=f.with_suffix(".candidate");stage.write_bytes(data);stage.chmod(f.stat().st_mode&0o777);os.replace(stage,f)
   tree.rename(dest)
for f in old.rglob("*"):
 if f.is_file():
  n=str(f.relative_to(old));assert digest(dest/n)==(digests[n] if n in digests else digest(f))
pid,args,env=state()
print(json.dumps(dict(boot=inc["boot"],pid=pid,original=str(old/"Sts2Headless.dll"),directory=str(dest),native=digest(dest/"Sts2Headless.dll"),files=sum(p.is_file() for p in dest.rglob("*")),at=time.time())))
''',overlay(files),timeout=120,digests={k:__import__("hashlib").sha256(v).hexdigest() for k,v in files.items()})
 assert result["native"]==meta("g4")["native"];record(role+"-staged",result);print(role,result["native"][:12],flush=True)
if __name__=="__main__":
 with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
  jobs=[pool.submit(colab if role in ("g4","tpu") else cloud,role) for role in ("g4","tpu","gce","aws")]
  for job in jobs:job.result()
