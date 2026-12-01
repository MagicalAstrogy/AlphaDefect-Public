"""Keep the selected, verified loopback source alive across the current learner and a cold Colab restore."""
import hashlib
import io
import json
import os
import subprocess
import sys
import tarfile
from pathlib import Path

d=Path(__file__).resolve().parent;c=d.parents[1];sys.path.insert(0,str(c/"ritsu-06161"))
from stage import remote,root,save
out=root/"python/runs/forestcraft_colab/performance_5000/weight-distribution"
frozen=d/"origin-recovery";manifest=json.loads((frozen/"manifest.json").read_text())
def packet():
    buf=io.BytesIO()
    with tarfile.open(fileobj=buf,mode="w") as tf:
        for name,h in manifest.items():
            raw=(frozen/name).read_bytes();assert hashlib.sha256(raw).hexdigest()==h
            item=tarfile.TarInfo(name);item.size=len(raw);tf.addfile(item,io.BytesIO(raw))
    return buf.getvalue()
query="""
import fcntl,hashlib,io,json,os,socket,subprocess,sys,tarfile,time,zipfile
from pathlib import Path
b=Path("/content/sv_rl");r=b/"runs/forestcraft"
assert Path("/proc/self/cgroup").read_text().strip()=="0::/"
st=json.loads((r/"status.json").read_text());cfg=json.loads((r/"config.json").read_text())
if st.get("mastered") or json.loads((r/"archetypes_state.json").read_text()).get("mastered"):
 print(json.dumps(dict(status="mastered")));sys.exit()
p=int((b/"forestcraft-job.pid").read_text());cmd=(Path("/proc")/str(p)/"cmdline").read_bytes().split(bytes(1))
assert any(x.endswith(b"/train_defect.py") for x in cmd) and cfg["character"].endswith("FORESTCRAFT_CHARACTER") and cfg["max_policy_lag"]==6
boot=Path("/proc/sys/kernel/random/boot_id").read_text().strip()
work=b/"throughput5000/weight-origin-recovery";work.mkdir(exist_ok=True,parents=True,mode=0o700)
lock=(work/"install.lock").open("a");fcntl.flock(lock,fcntl.LOCK_EX)
entry_rel="tools/remote/collector_relay.py";delta_rel="python/sts2rl/weight_delta.py"
sources=[work/"source.json",Path(previous["stats_dir"])/"source.json"]
def active(rec):
 if rec.get("boot")!=boot:return False
 proc=Path("/proc")/str(rec["pid"])/"cmdline";entry=Path(rec["entry"])
 if not proc.is_file() or not entry.is_relative_to(b) or not entry.is_file():return False
 words=proc.read_bytes().split(bytes(1))
 return os.fsencode(entry) in words and b"--listen-port" in words and words[words.index(b"--listen-port")+1]==b"47325" and hashlib.sha256(entry.read_bytes()).hexdigest()==expected[entry_rel]
for path in sources:
 if path.is_file():
  rec=json.loads(path.read_text())
  if active(rec):print(json.dumps(dict(status="active",pid=rec["pid"],boot=boot,entry=rec["entry"],learner=p)));sys.exit()
project=work/"project"
if not install:
 print(json.dumps(dict(status="requires_repair",boot=boot,learner=p)));sys.exit()
with socket.socket() as check:check.bind(("127.0.0.1",47325))
with tarfile.open(fileobj=io.BytesIO(sys.stdin.buffer.read())) as tf:
 assert set(tf.getnames())==set(expected)
 for name,h in expected.items():
  raw=tf.extractfile(name).read();assert hashlib.sha256(raw).hexdigest()==h
  if name.endswith(".whl"):
   tag="cp"+str(sys.version_info.major)+str(sys.version_info.minor)
   if ("-"+tag+"-"+tag+"-") not in name:continue
   with zipfile.ZipFile(io.BytesIO(raw)) as wheel:
    for part in wheel.namelist():
     assert not Path(part).is_absolute() and ".." not in Path(part).parts
     if part.endswith("/"):continue
     dst=project/"python"/part;dst.parent.mkdir(exist_ok=True,parents=True);tmp=dst.with_suffix(".incoming");tmp.write_bytes(wheel.read(part));os.replace(tmp,dst)
  else:
   out=project/name;out.parent.mkdir(parents=True,exist_ok=True);tmp=out.with_suffix(".incoming");tmp.write_bytes(raw);os.replace(tmp,out)
code="import sys;sys.path.insert(0,sys.argv[1]);from sts2rl.weight_delta import zstd_module;assert zstd_module() is not None"
subprocess.run([sys.executable,"-I","-c",code,str(project/"python")],check=True,timeout=10)
entry=project/entry_rel
args=["nice","-n","10",sys.executable,"-I","-u",str(entry),"--upstream-port","47321","--listen-port","47325","--token-file",str(b/".bridge-token"),"--cache-dir",str(work/"weights")]
with (work/"source.log").open("ab") as log:child=subprocess.Popen(args,stdin=subprocess.DEVNULL,stdout=log,stderr=log,start_new_session=True)
time.sleep(.4)
rec=dict(pid=child.pid,boot=boot,entry=str(entry),port=47325,learner=p,at=time.time())
assert child.poll() is None and active(rec)
tmp=work/"source.new";tmp.write_text(json.dumps(rec));os.replace(tmp,work/"source.json")
print(json.dumps(dict(status="restored",**rec)))
"""
def main():
    previous=json.loads((out/"zstd-origin-process.json").read_text())
    primary=json.loads((c/"campaign-ownership.json").read_text()).get("learner_session","sv-elf")
    def run(install):
        raw=remote(primary,"expected="+repr(manifest)+"\nprevious="+repr(previous)+"\ninstall="+repr(install)+"\n"+query,
                   packet() if install else b"",timeout=65)
        return json.loads(raw)
    result=run(False)
    if result["status"]=="requires_repair":result=run(True)
    enrol=out/"gce-serving-enrolment.json"
    if enrol.is_file() and result.get("status") in ("active","restored"):
        retained=json.loads(enrol.read_text())["proof"]
        if result["boot"]==retained["boot"]:
            check="verified="+repr(retained)+"\n"+"""
from pathlib import Path
import fcntl,json,os,subprocess,sys,time
b=Path("/content/sv_rl");w=b/"throughput5000/direct-weights-gce";cfg=json.loads((w/"link.json").read_text());pf=w/"supervisor.json";entry=w/"l4-channel.py"
assert Path("/proc/sys/kernel/random/boot_id").read_text().strip()==cfg["learner_boot"]==verified["boot"]
assert cfg["source_port"]==47325 and cfg["expires_at"]==verified["expires_at"]
if time.time()>=cfg["expires_at"]:print("expired");sys.exit()
lock=(w/"enqueue.lock").open("a");fcntl.flock(lock,fcntl.LOCK_EX)
if pf.is_file():
 old=json.loads(pf.read_text());cmd=Path("/proc")/str(old["pid"])/"cmdline"
 if cmd.is_file() and os.fsencode(entry) in cmd.read_bytes().split(bytes(1)):print("active");sys.exit()
with (w/"link.log").open("ab") as log:
 child=subprocess.Popen([sys.executable,"-I","-u",str(entry)],cwd=w,stdin=subprocess.DEVNULL,stdout=log,stderr=log,start_new_session=True)
tmp=pf.with_suffix(".recovered");tmp.write_text(json.dumps(dict(pid=child.pid,started=time.time(),source_port=47325)));os.replace(tmp,pf)
print("recovered")
"""
            result["gce_weight_link"]=remote(primary,check,timeout=30).decode().strip()
    save(d/"management/source-health.json",result)
    if result["status"]=="restored":save(out/"source-recovery"/(str(result["pid"])+".json"),result)
    print(result["status"],result.get("pid"),flush=True)
if __name__=="__main__":main()
