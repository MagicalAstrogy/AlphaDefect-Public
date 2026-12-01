"""Operate one isolated, credit-funded trainer hardware benchmark alongside the single live learner."""
import argparse
import fcntl
import hashlib
import json
import os
import re
import shlex
import statistics
import subprocess
import sys
import time
from pathlib import Path

d=Path(__file__).resolve().parent;w=d.parent;c=w.parent
sys.path[:0]=[str(w/"hardware"),str(c/"ritsu-06161")]
from provider import cli_python,env,inventory,official
from stage import remote,root,save,ssh
p=root/"python/runs/forestcraft_colab/performance_5000";out=p/"trainer-hardware";name="sv-elf-trainer-test"
base="/content/forestcraft_trainer_benchmark"
unit="forestcraft-colab-control-trainer-test"
def read(f):return json.loads(f.read_text())
def digest(f):
    with f.open("rb") as stream:return hashlib.file_digest(stream,"sha256").hexdigest()

def gate():
    assert read(p/"hardware/retention-decision.json")['decision']=='retain'
    assert read(p/'learning-decision.json')['selected']=='16384-e3'
    baseline=read(p/'hardware/baseline-time-budget.json')
    assert baseline['rates']['optimizer_loop_only']<5000 and not read(p.parent/'archetypes_state.json')['mastered']
    assert read(d/"kit-proof.json")["sha256"]==digest(d/"matched-kit.tar")

def request(variant):
    gate();out.mkdir(exist_ok=True)
    lock=(d/"allocation.lock").open("a");fcntl.flock(lock,fcntl.LOCK_EX)
    seen=inventory();pending=d/"intent.json"
    if name in seen["active_names"]:
        assert pending.is_file() and name not in read(pending)["before"]["active_names"]
        if (d/"allocation.json").is_file():return read(d/"allocation.json")
        intent=read(pending);before=intent["before"];variant=intent["variant"];rc=None;error=None
    else:
        before=seen;assert before["balance"]>0 and variant in ("A100","H100","G4")
        assert not (d/"allocation.json").exists(),"The previous benchmark receipt must be reviewed before a new allocation"
        save(pending,dict(before=before,variant=variant,request_time=time.time()))
        try:
            result=subprocess.run([cli_python,str(c/"allocate.py"),"--auth=adc","new","-s",name,"--gpu",variant],
                                  env=env,capture_output=True,text=True,timeout=160)
            errors=[line.strip() for line in (result.stdout+"\n"+result.stderr).splitlines() if re.match(r"HTTP \d{3}:",line.strip())]
            error=errors[-1][:300] if errors else None;rc=result.returncode
        except subprocess.TimeoutExpired:error="Request response timed out";rc=124
        seen=inventory()
    success=name in seen["active_names"]
    v=dict(session=name,variant=variant,successful=success,exit=rc,service_error=error,before=before,after=seen,
           incremental_cu_per_hour=seen["rate_cu_per_hour"]-before["rate_cu_per_hour"],at=time.time())
    with (out/"requests.jsonl").open("a") as f:f.write(json.dumps(v)+"\n")
    if success:save(d/"allocation.json",v);save(out/"allocation.json",v)
    return v

def bootstrap():
    alloc=read(d/"allocation.json");assert alloc["successful"] and name in inventory()["active_names"]
    if subprocess.run(["systemctl","--user","is-active","--quiet",unit]).returncode:
        subprocess.run(["systemd-run","--user","--unit="+unit,"--property=Restart=on-failure","--property=RestartSec=8",
                        sys.executable,str(c/"tunnels.py"),name,"control-only"],check=True)
    for n in range(20):
        if subprocess.run(ssh(name)+["true"],capture_output=True,timeout=12).returncode==0:break
        time.sleep(4)
    else:raise RuntimeError("Authorized trainer assignment has not established its single SSH control connection")
    owners=read(c/"campaign-ownership.json");tag=owners["tag"]
    hw=json.loads(remote(name,"tag="+repr(tag)+"\n"+r"""
from pathlib import Path
import json,os,subprocess
b=Path('/content/sv_rl');t=b/'.forestcraft-campaign-id'
assert Path('/proc/self/cgroup').read_text().strip()=='0::/'
assert not b.exists() or not any(b.iterdir()) or t.read_text().strip()==tag
b.mkdir(exist_ok=True);t.write_text(tag+'\n')
assert not (b/'forestcraft-job.pid').exists()
v=subprocess.check_output(['nvidia-smi','--query-gpu=name,memory.total,driver_version','--format=csv,noheader,nounits'],text=True).strip().split(',')
assert len(v)==3
print(json.dumps(dict(boot=Path('/proc/sys/kernel/random/boot_id').read_text().strip(),gpu=v[0].strip(),gpu_mib=int(v[1]),driver=v[2].strip(),
 vcpu=os.cpu_count(),affinity_cpus=len(os.sched_getaffinity(0)),ram_bytes=int(Path('/proc/meminfo').read_text().split('MemTotal:')[1].split()[0])*1024)))
"""))
    if name in owners["colab"]:assert owners["colab"][name]["boot"]==hw["boot"]
    kit=read(d/"kit-proof.json");owners["colab"][name]=dict(boot=hw["boot"],release=kit["runtime_sha256"]);save(c/"campaign-ownership.json",owners)
    save(out/"hardware.json",dict(**hw,requested=alloc["variant"],additional_rate=alloc["incremental_cu_per_hour"],provider=inventory()))
    assert alloc["incremental_cu_per_hour"]<alloc["after"]["balance"],"One hour of testing exceeds the available CU"
    script="""
from pathlib import Path
import hashlib,os,shutil,sys
w=Path('/content/forestcraft_trainer_benchmark');w.mkdir(exist_ok=True);archive=w/'kit.tar'
def sha(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
"""
    staged=remote(name,script+"print(archive.is_file() and sha(archive)=="+repr(kit["sha256"])+")",timeout=90).strip()==b"True"
    if not staged:
        part=json.loads(remote(name,script+"""
import json
tmp=w/'kit.part'
print(json.dumps(dict(size=tmp.stat().st_size,sha=sha(tmp)) if tmp.exists() else dict(size=0,sha=None)))
""",timeout=100))
        offset=part["size"] if part["size"]<=kit["size"] else 0
        if offset:
            local=hashlib.sha256()
            with (d/"matched-kit.tar").open("rb") as f:
                left=offset
                while left:
                    blob=f.read(min(1<<20,left));assert blob;local.update(blob);left-=len(blob)
            if local.hexdigest()!=part["sha"]:offset=0
        upload=script+"""
import fcntl
tmp=w/'kit.part'
guard=(w/'kit-upload.lock').open('a');fcntl.flock(guard,fcntl.LOCK_EX)
if offset:assert tmp.stat().st_size==offset and sha(tmp)==prefix
with tmp.open('ab' if offset else 'wb') as f:shutil.copyfileobj(sys.stdin.buffer,f,length=1<<20)
assert sha(tmp)==expected
os.replace(tmp,archive)
"""
        with (d/"matched-kit.tar").open("rb") as f:
            f.seek(offset)
            arguments="expected="+repr(kit["sha256"])+"\noffset="+str(offset)+"\nprefix="+repr(part["sha"])+"\n"+upload
            result=subprocess.run(ssh(name)+[shlex.join(["python3","-c",arguments])],stdin=f,capture_output=True,timeout=900)
        if result.returncode:raise RuntimeError("Matched training kit transfer failed")
    job=(d/"job.py").read_bytes()
    enact=r"""
from pathlib import Path
import fcntl,hashlib,json,os,subprocess,sys,time
w=Path('/content/forestcraft_trainer_benchmark')
assert Path('/proc/self/cgroup').read_text().strip()=='0::/'
lock=(w/'launch.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX);rec=w/'enqueued.json'
if rec.exists():
 r=json.loads(rec.read_text())
 assert r['kit']==proof['sha256'] and r['script']==job_sha
 print(json.dumps(r));sys.exit()
raw=sys.stdin.buffer.read();assert hashlib.sha256(raw).hexdigest()==job_sha
(w/'job.py').write_bytes(raw);(w/'kit-proof.json').write_text(json.dumps(proof))
with (w/'benchmark.log').open('ab') as f:
 proc=subprocess.Popen(['timeout','--kill-after=30s','45m',sys.executable,'-I','-u',str(w/'job.py')],stdin=subprocess.DEVNULL,stdout=f,stderr=f,cwd=w,start_new_session=True)
value=dict(pid=proc.pid,kit=proof['sha256'],script=job_sha,time=time.time())
tmp=w/'enqueued.next';tmp.write_text(json.dumps(value));os.replace(tmp,rec);print(json.dumps(value))
"""
    v=json.loads(remote(name,"proof="+repr(kit)+"\njob_sha="+repr(hashlib.sha256(job).hexdigest())+"\n"+enact,job,timeout=60))
    save(out/"enqueued.json",v);return hw,v

def status():
    a=read(d/"allocation.json");v=json.loads(remote(name,r"""
from pathlib import Path
import json,time
w=Path('/content/forestcraft_trainer_benchmark')
def doc(n):
 f=w/n;return json.loads(f.read_text()) if f.is_file() else None
rec=doc('enqueued.json');p=Path('/proc')/str(rec['pid'])/'cmdline'
print(json.dumps(dict(intent=rec,live=p.is_file() and str(w/'job.py').encode() in p.read_bytes().split(bytes(1)),
 result=doc('timing.json'),runtime=doc('runtime.json'),log_bytes=(w/'benchmark.log').stat().st_size,now=time.time())))
""",timeout=30))
    if v["result"]:
        x=v["result"];l4=read(p/"matched-ppo.json")["raw"]["16384-e3"]
        for k in ("checkpoint_sha256","cohort_sha256","native_train_sha256","sources","effective_decisions","config","minibatch","grad_accum","adam_entries","muon_buffers","controlled_passes"):
            assert x[k]==l4[k],k
        rows=[s for s in x["trials"] if not s["warmup"]];base_rows=[s for s in l4["trials"] if not s["warmup"]]
        assert len(rows)==len(base_rows)==3 and sum(s["warmup"] for s in x["trials"])==1
        assert all(all(n==3 for n in s["epochs"]) and s["board_bound_bytes"]<19_000_000_000 for s in x["trials"])
        b=statistics.median(s["seconds_per_10000"] for s in base_rows);h=statistics.median(s["seconds_per_10000"] for s in rows)
        result=dict(hardware=read(out/"hardware.json"),base_gpu="NVIDIA L4",l4_median_seconds_per_10000=b,median_seconds_per_10000=h,ppo_speedup=b/h,
            compute_only_rows_per_second=10000/h,actual_ppo_time_per_10000=[s["seconds_per_10000"] for s in rows],
            peak_board_bound_bytes=max(s["board_bound_bytes"] for s in x["trials"]),torch=v["runtime"]["torch"],result=x,provider=a)
        save(out/"matched-training-hardware.json",result)
    return v

def release(reason):
    alloc=read(d/"allocation.json");owners=read(c/"campaign-ownership.json");already=d/"released.json"
    if already.is_file():return read(already)
    before=inventory()
    if name in before["active_names"]:
        assert name in owners["colab"] and owners.get("learner_session","sv-elf")!=name
        expected=owners["colab"][name]
        remote(name,"expected="+repr(expected["boot"])+"\ntag="+repr(owners["tag"])+"\n"+r"""
from pathlib import Path
b=Path('/content/sv_rl');assert (b/'.forestcraft-campaign-id').read_text().strip()==tag
assert Path('/proc/sys/kernel/random/boot_id').read_text().strip()==expected
assert not (b/'forestcraft-job.pid').exists() and not (b/'runs/forestcraft/latest.pt').exists()
""")
        try:
            official(["stop","-s",name],timeout=120)
        except (RuntimeError,subprocess.TimeoutExpired):
            if name in inventory()["active_names"]:raise
    end=time.monotonic()+80
    while name in (after:=inventory())["active_names"]:
        if time.monotonic()>end:raise RuntimeError("Provider release is still pending")
        time.sleep(5)
    if name in owners["colab"]:del owners["colab"][name];save(c/"campaign-ownership.json",owners)
    subprocess.run(["systemctl","--user","stop",unit],capture_output=True)
    receipt=dict(session=name,reason=reason,allocated=alloc["at"],released=time.time(),before=before,after=after)
    save(already,receipt);save(out/"released.json",receipt)
    subprocess.run(["systemctl","--user","stop","--no-block","forestcraft-trainer-probe-expiry.timer"],capture_output=True)
    return receipt

if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("action",choices=["request","bootstrap","status","release"]);ap.add_argument("--gpu",choices=["A100","H100","G4"]);ap.add_argument("--reason");a=ap.parse_args()
    if a.action=="request":
        if not a.gpu:ap.error("GPU variant required")
        print(json.dumps(request(a.gpu)),flush=True)
    elif a.action=="bootstrap":print(bootstrap(),flush=True)
    elif a.action=="status":
        v=status();print(v["live"],v["runtime"],bool(v["result"]),v["log_bytes"])
    else:
        if not a.reason:ap.error("Release reason required")
        print(release(a.reason)["session"],"released",flush=True)
