"""Restore the validated learner bundle on the new assignment through workstation-managed SSH."""
import fcntl
import hashlib
import importlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tarfile
import time
from prepare import here,t,c,old,kit,state,index,spec,origin,runtime,run,record,read,save,sha
from request import endpoint_identity,live_rates,list_now,name
sys.path.insert(0,str(t/"tpu-v6e1"));from verified_upload import transfer_file
sys.path.insert(0,str(c/"ritsu-06161"));from stage import remote,ssh

def unit(name,argv,log,extra=()):
    service=name+".service"
    active=subprocess.run(["systemctl","--user","is-active","--quiet",service])
    if active.returncode==0:return
    load=subprocess.check_output(["systemctl","--user","show",service,"-p","LoadState","--value"],text=True).strip()
    if load=="loaded":
        subprocess.run(["systemctl","--user","start",service],check=True)
    else:
        subprocess.run(["systemd-run","--user","--collect","--unit="+name,"-p","StandardOutput=append:"+str(log),
                         "-p","StandardError=inherit",*extra,*argv],check=True,capture_output=True)


def connect():
    a=read(here/"allocation.json")
    assert a["endpoint_sha"]==endpoint_identity() and name in list_now()
    current=live_rates();basis=read(old/"funding-at-checkpoint.json")
    seconds=(origin["cap"]-index["total_steps"])/basis["rate"]
    reserve=read(t/"learner-memory/field-restart.json")["seconds"]
    needed=(seconds+reserve)*current["rate"]/3600
    record("funding",dict(official=current,using_wall_sps=basis["rate"],steps_remaining=origin["cap"]-index["total_steps"],
             estimated_cu_including_last_restart=needed,within_balance=needed<=current["balance"],at=time.time()))
    save(c/("host-generation-"+name+".json"),dict(session=name,endpoint_sha=a["endpoint_sha"]))
    unit("forestcraft-g4-one-control",["/usr/bin/python3","-u",str(c/"tunnels.py"),name,"control-only"],here/"control.log")
    end=time.monotonic()+270
    while time.monotonic()<end:
        try:
            result=json.loads(remote(name,"""from pathlib import Path
import json,os,subprocess
def output(*args):return subprocess.check_output(args,text=True).strip()
g=output("nvidia-smi","--query-gpu=name,memory.total,driver_version","--format=csv,noheader,nounits").split(", ")
m={k:int(v.strip().split()[0]) for k,v in (l.split(":",1) for l in Path("/proc/meminfo").read_text().splitlines() if l.startswith(("MemTotal:","MemAvailable:")))}
print(json.dumps(dict(boot=Path("/proc/sys/kernel/random/boot_id").read_text().strip(),cgroup=Path("/proc/self/cgroup").read_text().strip(),
 gpu=g[0],vram_mib=int(g[1]),driver=g[2],cpus=sorted(os.sched_getaffinity(0)),ram_kib=m["MemTotal"],available_kib=m["MemAvailable"],
 cpu_max=Path("/sys/fs/cgroup/cpu.max").read_text().strip())))""",timeout=30))
            assert result["boot"]!=origin["boot"] and result["cgroup"]=="0::/" and "RTX PRO 6000" in result["gpu"]
            if (here/"hardware.json").exists():assert read(here/"hardware.json")["boot"]==result["boot"]
            else:record("hardware",dict(result,endpoint_sha=a["endpoint_sha"],at=time.time()))
            return result
        except (RuntimeError,OSError,subprocess.SubprocessError):time.sleep(7)
    raise RuntimeError("The official G4 management SSH connection has not returned")


def program(body,**kwargs):
    host=read(here/"hardware.json")
    return '\n'.join(k+'='+repr(v) for k,v in dict(boot=host["boot"],purpose=index["campaign"],**kwargs).items())+'''
from pathlib import Path
import fcntl,hashlib,json,os,shutil,subprocess,sys,tempfile,time
b=Path("/content/sv_rl");w=Path("/content/forestcraft-recover-"+boot[:12])
assert Path("/proc/sys/kernel/random/boot_id").read_text().strip()==boot and Path("/proc/self/cgroup").read_text().strip()=="0::/"
w.mkdir(mode=0o700,exist_ok=True)
own=w/"campaign"
if not own.exists():
 with own.open("x") as f:f.write(purpose)
assert own.read_text()==purpose
def sha(path):
 with path.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def read(path):return json.loads(path.read_text())
def save(path,data):
 tmp=path.with_suffix(".next");tmp.write_text(json.dumps(data,indent=2));os.replace(tmp,path)
'''+body

def call(body,data=b"",timeout=90,**kwargs):
    return json.loads(remote(name,program(body,**kwargs),data,timeout=timeout))


def generation_observer(folder, stage, mirror):
    member=Path(stage)/"ppo-audit.py"
    with tarfile.open(folder/"state.tar") as archive, archive.extractfile(member.as_posix()) as file:
        digest=hashlib.file_digest(file,"sha256").hexdigest()
    assert sha(mirror/"native_updates"/Path(stage).name/"ppo-audit.py")==digest
    return digest

def restore():
    connect()
    proof=read(here/"recovery-source.json")
    assert sha(kit/"index.json") and proof["checkpoint"]==index["checkpoint_sha256"] and proof["packed_sha"]==sha(here/"state.tar.gz")
    parts={"index.json":kit/"index.json","runtime.tar.gz":runtime,"state.tar.gz":here/"state.tar.gz",
           "restore_tree.py":c/"recover-primary/restore_tree.py","rank-prefix.jsonl":here/"rank-prefix.jsonl",
           "resource_guard.py":t/"lycoris-rewards/resource_guard.py"}
    best=read(here/"best-history.json")
    parts["best-history.tar.gz"]=here/"best-history.tar.gz"
    for member,path in parts.items():
        transfer_file(member,path,call=call,code=program,connection=ssh(name))
    readiness=call('''
import gzip,importlib.util
assert sha(w/"state.tar.gz")==packed_sha and read(w/"index.json")==idx
if not (w/"state.tar").is_file():
 temp=w/"state.tar.incoming"
 with gzip.open(w/"state.tar.gz","rb") as src,temp.open("wb") as dst:shutil.copyfileobj(src,dst,4<<20)
 assert sha(temp)==idx["state_sha256"];os.replace(temp,w/"state.tar")
module=importlib.util.spec_from_file_location("restore_tree",w/"restore_tree.py")
tree=importlib.util.module_from_spec(module);module.loader.exec_module(tree)
restored=tree.restore(w/"index.json",w/"runtime.tar.gz",w/"state.tar",b)
assert restored["generation"]==idx and restored["runtime"]["files"]==runtime_files
profile_path=b/"recovery/profile.json";p=read(profile_path)
assert p["tag"]==purpose and p["boot"] in (prior_boot,boot) and p["reserved_physical_cores"]==2
if p["boot"]!=boot:
 assert sha(profile_path)==prior_profile
 shutil.copy2(profile_path,w/"released-profile.json");p["boot"]=boot;save(profile_path,p)
best_dir=b/"runs/forestcraft/best"
if not best_dir.exists():
 import tarfile
 assert sha(w/"best-history.tar.gz")==historical["archive"]
 stage_best=Path(tempfile.mkdtemp(prefix=".best-restore-",dir=best_dir.parent))
 try:
  with tarfile.open(w/"best-history.tar.gz") as tar:
   assert set(tar.getnames())==set(historical["files"])
   tar.extractall(stage_best,filter="data")
  assert all(sha(stage_best/n)==digest for n,digest in historical["files"].items())
  os.rename(stage_best,best_dir)
 finally:
  if stage_best.exists():shutil.rmtree(stage_best)
if not (w/"launched.json").exists():assert all(sha(best_dir/n)==digest for n,digest in historical["files"].items())
stage=b/idx["runtime_stage"];checkpoint=b/"runs/forestcraft/latest.pt"
sw=read(stage/"learner-switch.json")
if not sw.get("replacement_boot") or sw.get("boot")!=boot:
 assert sw["release"]==idx["archive_sha256"] and sw["version"]==parent_version
 save(w/"released-switch.json",sw)
 sw.update(version=idx["version"],total_steps=idx["total_steps"],sha256=idx["checkpoint_sha256"],boot=boot,previous_boot=prior_boot,
           replacement_boot=True,cold_restore=True,restored_at=time.time());save(stage/"learner-switch.json",sw)
assert not (b/"forestcraft-job.pid").exists() or (w/"launched.json").exists()
audit=stage/"ppo-ranks.jsonl"
if not audit.exists():shutil.copyfile(w/"rank-prefix.jsonl",audit)
assert sha(stage/"ppo-audit.py")==observer
with audit.open("rb") as f:assert f.read((w/"rank-prefix.jsonl").stat().st_size)==(w/"rank-prefix.jsonl").read_bytes()
if not (w/"launched.json").exists():assert sha(checkpoint)==idx["checkpoint_sha256"]
# The restored archive intentionally contains no bridge credential.
print(json.dumps(dict(boot=boot,bundle=restored["runtime"]["bundle"],files=restored["runtime"]["files"],
 checkpoint=idx["checkpoint_sha256"],version=idx["version"],profile_sha=sha(profile_path),tag=purpose,at=time.time())))
''',packed_sha=proof["packed_sha"],idx=index,historical=best,runtime_files=spec["files"],prior_boot=origin["boot"],prior_profile=origin["profile_sha"],
                     parent_version=origin["version"],observer=generation_observer(kit,origin["stage"],run),timeout=315)
    cred=(c/"bridge-token").read_bytes()
    secret=call('''
data=sys.stdin.buffer.read()
assert len(bytes.fromhex(data.decode().strip()))==32
path=b/".bridge-token"
if path.is_file():assert path.read_bytes()==data and path.stat().st_mode&0o077==0
else:
 fd=os.open(path,os.O_CREAT|os.O_EXCL|os.O_WRONLY,0o600)
 with os.fdopen(fd,"wb") as f:f.write(data)
print(json.dumps(dict(private_file=path.stat().st_mode&0o777==0o600,matched=sha(path)==digest)))
''',cred,digest=hashlib.sha256(cred).hexdigest())
    assert secret["private_file"] and secret["matched"]
    record("restored",readiness)
    # Verify the local checkpoint against the new interpreter and physical CUDA device before starting any learner.
    probe=call('''
import importlib.util
for mod,package in (("xxhash","xxhash==4.0.2"),("pynvml","nvidia-ml-py"),("psutil","psutil")):
 if importlib.util.find_spec(mod) is None:subprocess.run([sys.executable,"-m","pip","-q","install",package],check=True,timeout=150)
if not shutil.which("numactl"):
 cmd=["apt-get","-o","Acquire::Retries=2","-y","--no-install-recommends","install","numactl"]
 env=dict(os.environ,DEBIAN_FRONTEND="noninteractive")
 result=subprocess.run(cmd,env=env,stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=120)
 if result.returncode:
  subprocess.run(["apt-get","update","-qq"],env=env,check=True,timeout=150)
  subprocess.run(cmd,env=env,check=True,timeout=150)
from importlib.metadata import version
import torch
assert torch.cuda.is_available() and "RTX PRO 6000" in torch.cuda.get_device_name(0)
p=read(b/"recovery/profile.json");os.environ.update(p["env"])
project=b/stage/"release/game-v0.114.0"
sys.path.insert(0,str(project/"python"))
from sts2rl.train import _limit_cuda_memory
budget=_limit_cuda_memory(torch.device("cuda"),8192)
assert budget==8192*2**20 and torch.ones(1,device="cuda").item()==1.0
print(json.dumps(dict(boot=boot,gpu=torch.cuda.get_device_name(),torch=torch.__version__,cuda=torch.version.cuda,xxhash=version("xxhash"),
 numpy=version("numpy"),budget=budget,physical_g4=True,at=time.time())))
''',stage=origin["stage"],timeout=530)
    record("device",probe)


def launch(*, live_source=None):
    prior=read(here/"restored.json");host=read(here/"hardware.json")
    assert read(here/"device.json")["physical_g4"]
    if live_source is None:
        assert all((here/(k+"-held.json")).is_file() for k in ("gce","aws","tpu"))
    else:
        assert (live_source["boot"],live_source["pid"],live_source["version"],live_source["sha"])==(
            origin["boot"],origin["pid"],index["version"],index["checkpoint_sha256"])

    p=call('''
lock=(w/"launch.lock").open("a");fcntl.flock(lock,fcntl.LOCK_EX)
stage=b/idx["runtime_stage"]
if (w/"launched.json").is_file():
 result=read(w/"launched.json")
else:
 pid_file=b/"forestcraft-job.pid"
 assert not pid_file.exists() and not read(b/"runs/forestcraft/archetypes_state.json")["mastered"]
 assert sha(b/"runs/forestcraft/latest.pt")==idx["checkpoint_sha256"] and sha(b/"recovery/profile.json")==profile_sha
 log=b/"runs/forestcraft/train.log";(stage/"memory-log-offset").write_text(str(log.stat().st_size if log.exists() else 0))
 with (w/"resume.log").open("ab") as output:
  proc=subprocess.Popen([sys.executable,"-I","-u",str(b/"recovery/resume.py")],cwd=b,stdin=subprocess.DEVNULL,
     stdout=output,stderr=output,start_new_session=True)
 result=dict(pid=proc.pid,boot=boot,source_boot=old["boot"],source_pid=old["pid"],version=idx["version"],
     steps=idx["total_steps"],at=time.time(),sha=idx["checkpoint_sha256"],stage=idx["runtime_stage"],release=idx["archive_sha256"],
     native=old["native"],recycle_mib=old["recycle_mib"],cores=old["cores"],worlds=old["worlds"],cap=old["cap"],
     write_ahead=old["write_ahead"],config_sha=old["config_sha"],profile_sha=profile_sha,restored_assignment=True)
 save(w/"launched.json",result)
print(json.dumps(result))
''',idx=index,profile_sha=prior["profile_sha"],old=origin)
    if not (here/"g4-started.json").is_file():record("g4-started",p)
    assert p["boot"]==host["boot"] and p["version"]==index["version"]
    return p


def main():
    with (here/"bootstrap.lock").open("a") as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        while not ((here/"allocation.json").exists() and (here/"recovery-source.json").exists()):time.sleep(8)
        if not (here/"g4-started.json").is_file():
            restore()
            while not all((here/(k+"-held.json")).is_file() for k in ("gce","aws","tpu")):time.sleep(5)
            launch()

if __name__=="__main__":main()
