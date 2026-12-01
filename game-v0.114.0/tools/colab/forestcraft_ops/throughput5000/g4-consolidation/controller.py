"""Install the frozen runtime on a newly verified G4 and collect isolated all-local PPO measurements."""
import concurrent.futures
import fcntl
import hashlib
import json
import os
import secrets
import shlex
import subprocess
import sys
import time
from pathlib import Path

from provision import c,d,t,out,name,read,live_rates,list_now,release,save
sys.path.insert(0,str(c/"ritsu-06161"))
from stage import remote,ssh,root
base="/content/forestcraft_combined_g4"
unit="forestcraft-g4-one-control.service"
def start_control():
    if subprocess.run(["systemctl","--user","is-active","--quiet",unit]).returncode:
        subprocess.run(["systemd-run","--user","--unit="+unit,"--collect","-p","Restart=on-failure","-p","RestartSec=4s",
            "-p","StandardOutput=append:"+str(d/"ssh-supervisor.log"),"-p","StandardError=append:"+str(d/"ssh-supervisor.log"),
            "/usr/bin/python3","-u",str(c/"tunnels.py"),name,"control-only"],check=True,capture_output=True)
    end=time.monotonic()+210
    while time.monotonic()<end:
        try:
            ok=remote(name,"from pathlib import Path;print(Path('/proc/self/cgroup').read_text().strip())",timeout=12)
            if ok.strip()==b"0::/":return
        except (OSError,RuntimeError,subprocess.SubprocessError):pass
        time.sleep(4)
    raise RuntimeError("The allocated G4 has not yet opened its authenticated SSH root cgroup")
def claim():
    keyfile=d/"owner-tag"
    if not keyfile.is_file():
        keyfile.write_text(secrets.token_hex(16));keyfile.chmod(0o600)
    tag=keyfile.read_text()
    program="base="+repr(base)+"\ntag="+repr(tag)+"\n"+'''
from pathlib import Path
import hashlib,json,os,subprocess,sys,time
w=Path(base);w.mkdir(exist_ok=True,mode=0o700)
owner=w/"owner-id"
if owner.is_file():assert owner.read_text().strip()==tag
else:
 with owner.open("x") as f:f.write(tag+"\\n")
assert Path("/proc/self/cgroup").read_text().strip()=="0::/"
gpu=subprocess.check_output(["nvidia-smi","--query-gpu=name,memory.total,driver_version","--format=csv,noheader,nounits"],text=True).strip().split(", ")
mem={x.split(":")[0]:x.split(":")[1].strip() for x in Path("/proc/meminfo").read_text().splitlines()}
print(json.dumps(dict(boot=Path("/proc/sys/kernel/random/boot_id").read_text().strip(),gpu=gpu[0],gpu_mib=int(gpu[1]),driver=gpu[2],vcpu=os.cpu_count(),
 affinity=len(os.sched_getaffinity(0)),cpu_max=Path("/sys/fs/cgroup/cpu.max").read_text().strip() if Path("/sys/fs/cgroup/cpu.max").is_file() else None,
 ram_gib=int(mem["MemTotal"].split()[0])/2**20,python=sys.version.split()[0],claimed_at=time.time(),tag_sha256=hashlib.sha256(tag.encode()).hexdigest())))
'''
    h=json.loads(remote(name,program,timeout=40));h["requested"]="G4"
    try:
        now=list_now();price=live_rates();old=read(d/"allocation.json")
        if set(now)-{name}==set(old["before_names"]):
            h["account_rate"]=price;h["marginal_cu_per_hour"]=price["rate"]-old["before"]["rate"]
    except (OSError,RuntimeError,subprocess.SubprocessError):pass
    if "marginal_cu_per_hour" not in h:
        allocation = read(d/"allocation.json")
        if allocation.get("after") and allocation.get("marginal_cu_h"):
            h.update(marginal_cu_per_hour=allocation["marginal_cu_h"], account_rate=allocation["after"],
                     pricing_source="official before/after readings for this assignment")
    save(out/"hardware.json",h);save(d/"hardware.json",h)
    if not ("Blackwell" in h["gpu"] and "6000" in h["gpu"]):raise RuntimeError("The provider hardware name differs from the requested G4")
    print("Owned G4",h["gpu"],h["gpu_mib"],h["vcpu"],h["ram_gib"],h.get("marginal_cu_per_hour"),flush=True)
    return h
def remote_program(code,*,assignment_boot=None,**opts):
    # A live direct connection keeps its original boot through cleanup, even when
    # the campaign has already switched its learner registration to a successor.
    if assignment_boot is None:
        h=read(d/"hardware.json")
        current=t/"g4-replacement"
        if (current/"g4-loaded.json").is_file():
            replacement=read(current/"hardware.json");admitted=read(current/"g4-loaded.json")
            owner=read(c/"campaign-ownership.json")
            if owner["colab"].get(name,{}).get("boot")==replacement["boot"]==admitted["boot"]:
                h=replacement
        zone=t/"tpu-zone-replacement";owner=read(c/"campaign-ownership.json")
        live=owner.get("learner_session")
        if live=="sv-elf-g4-zone":
            replacement=read(zone/"g4-hardware.json");admitted=read(zone/"g4-loaded.json")
            assert owner["colab"][live]["boot"]==replacement["boot"]==admitted["boot"]
            h=replacement
        assignment_boot=h["boot"]
    params=dict(base=base,tag=(d/"owner-tag").read_text(),boot=assignment_boot,**opts)
    return "\n".join(k+"="+repr(v) for k,v in params.items())+"\n"+'''
from pathlib import Path
import fcntl,hashlib,json,os,shutil,subprocess,sys,time
w=Path(base);b=Path("/content/sv_rl")
assert (w/"owner-id").read_text().strip()==tag and Path("/proc/sys/kernel/random/boot_id").read_text().strip()==boot
def sha(path):
 with path.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
'''+code
def upload(member,path,h):
    size=path.stat().st_size
    for attempt in range(4):
        query=remote_program("""
final=w/member;tmp=w/(member+".part")
print(json.dumps(dict(done=final.is_file() and sha(final)==digest,partial=tmp.stat().st_size if tmp.is_file() else 0,partial_sha=sha(tmp) if tmp.is_file() else None)))
""",member=member,digest=h)
        state=json.loads(remote(name,query,timeout=50))
        if state["done"]:return
        offset=state["partial"];valid=0<=offset<=size
        if valid and offset:
            s=hashlib.sha256();left=offset
            with path.open("rb") as f:
                while left:
                    buf=f.read(min(left,1<<20));s.update(buf);left-=len(buf)
            valid=s.hexdigest()==state["partial_sha"]
        if not valid:offset=0
        code=remote_program("""
lock=(w/(member+".transfer.lock")).open("a");fcntl.flock(lock,fcntl.LOCK_EX);partial=w/(member+".part");finished=w/member
if offset:assert partial.stat().st_size==offset and sha(partial)==partial_sha
with partial.open("ab" if offset else "wb") as target:shutil.copyfileobj(sys.stdin.buffer,target,length=1<<20)
assert partial.stat().st_size==size and sha(partial)==digest
os.replace(partial,finished)
""",member=member,size=size,digest=h,offset=offset,partial_sha=state["partial_sha"])
        with path.open("rb") as f:
            f.seek(offset)
            try:
                q=subprocess.run(ssh(name)+[shlex.join(["python3","-c",code])],stdin=f,stdout=subprocess.DEVNULL,stderr=subprocess.PIPE,timeout=780)
                if q.returncode==0:return
            except subprocess.TimeoutExpired:pass
        time.sleep(3)
    raise RuntimeError("Verified G4 file transfer failed for "+member)
def install():
    k=d/"kit";m=read(k/"kit.json")
    for n in ("restore_tree.py","index.json","runtime.tar.gz","state.tar"):
        info=m[n];upload(n,Path(info["local"]),info["sha256"])
    for filename in ("combined-job.py", "pilot-ppo-audit.py"):
        script = d/filename
        upload(filename, script, hashlib.sha256(script.read_bytes()).hexdigest())
    code=remote_program('''
lock=(w/"bootstrap.lock").open("a");fcntl.flock(lock,fcntl.LOCK_EX)
if not (b/"recovery/restored.json").is_file():
 subprocess.run([sys.executable,"-I",str(w/"restore_tree.py"),str(w/"index.json"),str(w/"runtime.tar.gz"),str(w/"state.tar"),str(b)],check=True,timeout=300,stdout=subprocess.DEVNULL)
rec=json.loads((b/"recovery/restored.json").read_text());meta=rec["generation"]
assert meta["checkpoint_sha256"]==expected and meta["version"]==version and rec["runtime"]["files"]==expected_file_count
import importlib.util
missing=[pkg for mod,pkg in (("xxhash","xxhash==4.0.2"),("pynvml","nvidia-ml-py"),("psutil","psutil")) if importlib.util.find_spec(mod) is None]
if missing:subprocess.run([sys.executable,"-m","pip","install","--disable-pip-version-check","-q",*missing],check=True,timeout=150,stdout=subprocess.DEVNULL)
subprocess.run([sys.executable,"-I","-c","import torch;assert torch.cuda.is_available() and int((torch.tensor(2,device='cuda')+3).cpu())==5"],check=True,timeout=75)
pfile=w/"job.json"
if pfile.is_file():
 q=json.loads(pfile.read_text());pr=Path("/proc")/str(q["pid"])/"cmdline"
 if (w/"result.json").is_file() or pr.is_file() and os.fsencode(w/"combined-job.py") in pr.read_bytes().split(bytes(1)):print(json.dumps(q));sys.exit()
 raise RuntimeError("Prior G4 benchmark ended, inspect its last confirmed point")
# A new VM and separate pilot directories keep this branch isolated from the canonical learner.
assert not (b/"forestcraft-job.pid").exists() and not (b/".bridge-token").exists()
with (w/"job.log").open("ab") as log:
 child=subprocess.Popen([sys.executable,"-I","-u",str(w/"combined-job.py")],cwd=w,stdout=log,stderr=log,stdin=subprocess.DEVNULL,start_new_session=True)
q=dict(pid=child.pid,boot=boot,at=time.time(),checkpoint=expected,version=version,verified_runtime_files=rec["runtime"]["files"])
tmp=w/"job.tmp";tmp.write_text(json.dumps(q));os.replace(tmp,pfile);print(json.dumps(q))
''',expected=m["checkpoint_sha256"],version=m["version"],expected_file_count=m["runtime_files"])
    q=json.loads(remote(name,code,timeout=520));save(out/"job.json",q);print("Coupled G4 training and simulation started",q["pid"],q["version"],flush=True)
def status():
    code=remote_program('''
def read(p):return json.loads(p.read_text()) if p.is_file() else None
job=read(w/"job.json");proc=Path("/proc")/str(job["pid"])/"cmdline" if job else None
name=["layout-1","layout-2","steady"];print(json.dumps(dict(observer=job,live=bool(proc and proc.is_file() and os.fsencode(w/"combined-job.py") in proc.read_bytes().split(bytes(1))),
 plan=read(w/"plan.json"),points={n:read(w/n/"result.json") for n in name},progress={n:read(w/n/"progress.json") for n in name},result=read(w/"result.json"),failure=read(w/"failure.json"),at=time.time())))
''')
    return json.loads(remote(name,code,timeout=40))
def main():
    lock=(d/"combined-controller.lock").open("a");fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    while not (d/"allocation.json").is_file():
        if read(root/"python/runs/forestcraft_colab/archetypes_state.json")["mastered"]:return
        if (out/"availability-requires-review.json").is_file():raise RuntimeError("The G4 availability answer requires review")
        time.sleep(8)
    if (d/"released.json").is_file():return
    start_control();h=claim()
    if not (out/"job.json").is_file():
        subprocess.run([sys.executable,str(d/"prepare-kit.py"),"--refresh"],cwd=d,check=True,timeout=150)
    install()
    while True:
        try:state=status()
        except (OSError,RuntimeError,subprocess.SubprocessError) as exc:
            print("Rechecking G4 job transport",type(exc).__name__,flush=True);time.sleep(16);continue
        save(out/"latest.json",state)
        if state["result"]:
            save(out/"combined-result.json",state["result"])
            x=state["result"]["steady"];baseline=read(out/"current-comparison.json")
            price=h.get("marginal_cu_per_hour") or read(d/"allocation.json").get("marginal_cu_h")
            if not price:
                now=live_rates();initial=read(d/"allocation.json")
                assert set(list_now())-{name}==set(initial["before_names"])
                price=now["rate"]-initial["before"]["rate"]
            cost=price*1e6/(3600*x["committed_sps"])
            econ=dict(g4_measured_CU_per_h=price,g4_all_local_steps_s=x["committed_sps"],g4_CU_per_million_local=cost,
                current_global=baseline["steps_per_s"],current_colab_attributed=baseline["colab_source_rows_per_s"],
                current_colab_CU_per_million_global=baseline["colab_CU_per_million_total"],current_colab_CU_per_million_local=baseline["colab_CU_per_million_local"],
                external_donors_in_g4_trial=False,wall_s=x["wall_s"],actual_rows=x["committed_steps"],partial_updates=x["partial_updates"])
            save(out/"economics.json",econ);print("Measured",x["committed_sps"],cost,flush=True);break
        if state["failure"] or not state["live"]:
            raise RuntimeError("Inspect G4 coupled trainer failure: "+str(state["failure"]))
        time.sleep(20)
if __name__=="__main__":main()
