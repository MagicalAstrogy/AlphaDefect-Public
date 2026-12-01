"""Prepare an immutable G4 release beside the live one; the running process uses its current configuration."""
import sys,tarfile,io,hashlib
from continuation_release import *
sys.path.insert(0,str(l))
from roll_common import g4,m,overlay,native_key

def call(body,data=b"",timeout=60,**values):
    spec=read(w/"release.json");prior=read(l/"g4-started.json")
    prefix="""
assert Path('/proc/sys/kernel/random/boot_id').read_text().strip()==oldboot
src=b/source_stage;dst=b/target_stage;control=b/'throughput5000/step-continuation'
control.mkdir(mode=0o700,exist_ok=True)
def read(p):return json.loads(p.read_text())
def put(p,v):
 tmp=p.with_suffix('.next');tmp.write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\\n');os.replace(tmp,p)
"""
    program=g4.remote_program(prefix+body,oldboot=prior["boot"],source_stage=spec["source_stage"],target_stage=spec["stage"],**values)
    return json.loads(m.remote(m.leader,program,data,timeout=timeout))
def stage():
    release=read(w/"release.json");host=read(l/"g4-started.json");directory=Path(release["directory"])
    files={"manifest.json":(directory/"manifest.json").read_bytes(),"file-hashes.json":(directory/"file-hashes.json").read_bytes(),
           "train-config.json":(w/"train-config.json").read_bytes(),"resource_guard.py":(l/"resource_guard.py").read_bytes()}
    q=call("""
import io,tarfile,shutil,tempfile
assert read(src/'manifest.json')['bundle']==original and sha(b/'memory-update/train-config.json')==old_config
assert int((b/'forestcraft-job.pid').read_text())==source_pid and (Path('/proc')/str(source_pid)).is_dir()
with tarfile.open(fileobj=io.BytesIO(sys.stdin.buffer.read())) as tf:
 assert set(tf.getnames())==set(digests);parts={}
 for f,h in digests.items():
  parts[f]=tf.extractfile(f).read();assert hashlib.sha256(parts[f]).hexdigest()==h
index=json.loads(parts['file-hashes.json']);old_index=read(src/'file-hashes.json');assert set(index)==set(old_index)|{config_member}
assert all(index[n]==z for n,z in old_index.items()) and index[config_member][0]==new_cfg
current=read(b/'memory-update/train-config.json');new=json.loads(parts['train-config.json'])
assert current['total_steps']==prior_cap and new==dict(current,total_steps=next_cap)
origin=src/'release';dst.mkdir(exist_ok=True);tree=dst/'release'
if not tree.exists():
 with tempfile.TemporaryDirectory(dir=dst) as tmp:
  staging=Path(tmp)/'release';staging.mkdir()
  for n,(h,mode) in old_index.items():
   old=origin/n;assert sha(old)==h and (old.stat().st_mode&0o111)==(mode&0o111),n
   f=staging/n;f.parent.mkdir(exist_ok=True,parents=True);os.link(old,f)
  (staging/config_member).write_bytes(parts['train-config.json']);staging.rename(tree)
assert all(sha(tree/n)==z[0] for n,z in index.items())
for f in ('manifest.json','file-hashes.json'):
 target=dst/f
 if target.exists():assert target.read_bytes()==parts[f]
 else:target.write_bytes(parts[f])
audit=dst/'ppo-audit.py'
if not audit.exists():shutil.copy2(src/'ppo-audit.py',audit)
assert sha(audit)==sha(src/'ppo-audit.py')
guard=control/'resource_guard.py';guard.write_bytes(parts['resource_guard.py'])
rec=dict(boot=boot,source_pid=source_pid,source=original,release=read(dst/'manifest.json')['bundle'],native=sha(tree/native),
 files=len(index),same_native_files=len(old_index),cap=next_cap,prior_cap=prior_cap,cfg_sha=sha(tree/config_member),at=time.time())
put(dst/'staged.json',rec);print(json.dumps(rec))
""",overlay(files),timeout=120,original=release["source"],old_config=release["previous_config"],new_cfg=release["config_sha"],
        source_pid=host["pid"],prior_cap=release["prior_cap"],next_cap=release["next_cap"],config_member=release["config_path"],
        native=native_key,digests={n:hashlib.sha256(v).hexdigest() for n,v in files.items()})
    assert q["release"]==release["release"] and q["native"]==release["native"];record("staging",q)
    print("Prepared same-host continuation with current executable and matching account course",q["files"],flush=True)
if __name__=="__main__":stage()
