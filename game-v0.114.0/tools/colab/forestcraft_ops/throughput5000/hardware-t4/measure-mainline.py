"""Measure the marginal optimizer throughput of the T4 after the independent AWS trial."""
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import time
from pathlib import Path

d = Path(__file__).resolve().parent
t = d.parent
c = t.parent
sys.path[:0] = [str(t/"hardware"), str(c/"ritsu-06161")]
from stage import root, remote, save
from window import analyze, native, read
from provider import inventory

os.environ["FORESTCRAFT_TRIAL_GPU"] = "T4"
spec = importlib.util.spec_from_file_location("t4_hardware", t/"hardware-g4/study.py")
study = importlib.util.module_from_spec(spec)
spec.loader.exec_module(study)
node = study.name
run = root/"python/runs/forestcraft_colab"
perf = run/"performance_5000"
out = perf/"collector-t4"
hw = perf/"hardware"
group = perf/"cpu-collectors/aws-live-groups"


def wait_until(predicate, seconds, description):
    end = time.monotonic()+seconds
    while time.monotonic()<end:
        if (out/"candidate-release.json").is_file() or read(run/"archetypes_state.json")["mastered"]:
            raise SystemExit("The trial ended or verified mastery was reached")
        value = predicate()
        if value:
            return value
        time.sleep(14)
    raise TimeoutError(description)


def window(label, ranks, cutoff):
    def tick():
        try:
            response=analyze(label,ranks,cutoff,600)
        except (subprocess.SubprocessError,OSError,RuntimeError):
            return
        return read(hw/(label+".json")) if response.startswith("COMPLETE") else None
    return wait_until(tick, 1700, label)


def send(plan):
    data=(d/"serve-current.py").read_bytes()
    packed=dict(plan=plan,hashlib_script=hashlib.sha256(data).hexdigest())
    script = '''
import fcntl,hashlib,json,os,subprocess,sys,time
from pathlib import Path
b=Path("/content/sv_rl");w=b/"throughput5000"/("native-"+plan["bundle"][:12]);recd=w/"production-start.json"
assert Path("/proc/sys/kernel/random/boot_id").read_text().strip()==plan["boot"]
assert (b/".forestcraft-campaign-id").read_text().strip()==plan["campaign"] and Path("/proc/self/cgroup").read_text().strip()=="0::/"
def put(path,data):
 tmp=path.with_suffix(".next");tmp.write_bytes(data);os.replace(tmp,path)
def args(pid):
 cp=Path("/proc")/str(pid)/"cmdline"
 return [os.fsdecode(x) for x in cp.read_bytes().split(bytes(1)) if x] if cp.is_file() else []
with (w/"launch.lock").open("a") as f:
 fcntl.flock(f,fcntl.LOCK_EX)
 if recd.exists():
  existing=json.loads(recd.read_text());assert existing["cutoff"]==plan["cutoff"] and existing["rank0"]==plan["rank0"] and args(existing["pid"])
  print(recd.read_text());sys.exit()
 for p in Path("/proc").glob("[0-9]*"):
  try: argv=args(p.name)
  except (FileNotFoundError,PermissionError):continue
  assert not any(x.endswith(("/remote_actors.py","/train_defect.py","/calibrate-collector.py")) for x in argv), "a worker still owns this machine"
 data=sys.stdin.buffer.read();assert hashlib.sha256(data).hexdigest()==hashlib_script
 put(w/"serve-current.py",data);put(w/"production-intent.json",json.dumps(plan).encode())
 with (w/"serve.log").open("ab") as log:
  child=subprocess.Popen([sys.executable,"-I","-u",str(w/"serve-current.py")],cwd=b,start_new_session=True,stdin=subprocess.DEVNULL,stdout=log,stderr=log)
 rec=dict(pid=child.pid,boot=plan["boot"],rank0=plan["rank0"],cutoff=plan["cutoff"],bundle=plan["bundle"],started=time.time())
 put(recd,json.dumps(rec).encode());put(b/"collector.pid",(str(child.pid)+"\\n").encode());print(json.dumps(rec))
'''
    value=json.loads(remote(node,"\n".join(k+"="+repr(v) for k,v in packed.items())+"\n"+script,data,timeout=65))
    save(out/"production-start.json",value)
    return value


def actual(plan, start):
    code = '''
import json,os,psutil,time
from pathlib import Path
b=Path("/content/sv_rl");w=b/"throughput5000"/("native-"+plan["bundle"][:12]);p=psutil.Process(start["pid"])
expected=w/"release/game-v0.114.0"
assert Path("/proc/sys/kernel/random/boot_id").read_text().strip()==plan["boot"]
st=b/"runs/collector/collector.json";proof=w/"production-preflight.json"
if not st.exists() or not proof.exists():print("null");raise SystemExit
state=json.loads(st.read_text());args=p.cmdline();check=lambda k:args[args.index("--"+k)+1]
assert str(expected/"tools/remote/remote_actors.py") in args and check("rank0")==str(plan["rank0"]) and check("device")=="cuda"
if state.get("version",-1)<=plan["cutoff"] or state.get("alive")!=2 or state.get("restarts") or time.time()-state["time"]>75:print("null");raise SystemExit
native=expected/"engine/Sts2Headless/bin/Release/net9.0/Sts2Headless.dll";game=expected/"game/v0.114.0"
lib=game/"mods/STS2-RitsuLib/compat/0.114.0/STS2-RitsuLib.Runtime.dll"
def mapped(lines,file):
 return any(l.endswith(" "+str(file)) and l.split()[4]==str(file.stat().st_ino) for l in lines)
engines=[]
for q in p.children(recursive=True):
 try:
  argv=q.cmdline()
  if str(native) not in argv or "serve" not in argv:continue
  rq=Path("/proc")/str(q.pid);env=(rq/"environ").read_bytes().split(bytes(1));maps=(rq/"maps").read_text().splitlines()
  assert os.fsencode("STS2_GAME_DIR="+str(game)) in env and mapped(maps,lib) and mapped(maps,native);engines.append(q.pid)
 except psutil.NoSuchProcess:pass
if len(engines)!=2*plan["envs"]:print("null");raise SystemExit
import pynvml
pynvml.nvmlInit();h=pynvml.nvmlDeviceGetHandleByIndex(0);pids={x.pid for x in pynvml.nvmlDeviceGetComputeRunningProcesses(h)}
cuda=sorted(q.pid for q in p.children() if q.pid in pids)
assert len(cuda)==2
print(json.dumps(dict(engines=sorted(engines),cuda=cuda,pid=p.pid,preflight=json.loads(proof.read_text()),state=state,observed=time.time())))
'''
    return json.loads(remote(node,"plan="+repr(plan)+"\nstart="+repr(start)+"\n"+code,timeout=45))


def start_monitor():
    unit="forestcraft-colab-monitor-gpu2"
    if subprocess.run(["systemctl","--user","is-active","--quiet",unit]).returncode:
        subprocess.run(["systemd-run","--user","--unit="+unit,"--property=Restart=on-failure","--property=RestartSec=15",
                        sys.executable,str(c/"collector-monitor.py"),node],check=True)


def main():
    stable=wait_until(lambda: next((p for p in (group/"both-selected.json",group/"reverted.json",group/"reverted-on-failure.json") if p.exists()),None),2300,"AWS paired outcome")
    print("Current AWS settings settled",stable.name,flush=True)
    bound=native(2**31)["version"]
    before=window("t4-before",["600","601"],bound)
    wait_until(lambda:(out/"isolated-comparison.json").is_file(),1500,"private T4 qualification")
    pilot=read(out/"isolated-comparison.json")
    bw=before["window"];ranks=before["confirmed_ppo_by_rank"]
    min_cpu=min(sum(ranks[str(k+j)] for j in (0,1))/bw["elapsed_s"] for k in (100,300))
    if bw["steps_per_second"]>=5000 or pilot["candidate_best_per_s"]<=min_cpu:
        study.release("The same-run evidence did not justify a live GPU admission.");return
    owner=read(c/"campaign-ownership.json")
    staged=read(out/"training-runtime-staged.json");boot=owner["colab"][node]["boot"]
    canonical=native(2**31);release=staged["bundle"]
    assert staged["boot"]==boot and staged["verified_files"]==757 and "native-"+release[:12] in canonical["entry"]
    used=set()
    with (run/"log.jsonl").open("rb") as logs:
        for line in logs:
            if line.endswith(b"\n"):used.update(map(int,json.loads(line)["rank_lag"]))
    for a in native(canonical["version"]-75)["records"]:used.update(map(int,a["ranks"]))
    rank0=next(r for r in range(700,797,2) if r not in used and r+1 not in used)
    keys=[str(rank0),str(rank0+1)];chosen=read(out/"calibration.json")["chosen"]
    assert canonical["config_sha"]==read(d/"collector-config-proof.json")["sha256"]
    alignment=json.loads(remote("sv-elf",'''import hashlib,json,os
from pathlib import Path
b=Path("/content/sv_rl");pid=(b/"forestcraft-job.pid").read_text().strip();args=[os.fsdecode(v) for v in Path("/proc",pid,"cmdline").read_bytes().split(bytes(1)) if v]
a=Path(args[args.index("--config")+1]).read_bytes();e=(b/"runs/forestcraft/config.json").read_bytes()
print(json.dumps(dict(equal=json.loads(a)==json.loads(e),startup_sha256=hashlib.sha256(a).hexdigest(),effective_sha256=hashlib.sha256(e).hexdigest(),pid=int(pid))))'''))
    assert alignment["equal"] and alignment["pid"]==canonical["pid"] and alignment["effective_sha256"]==canonical["config_sha"]
    save(out/"course-config-alignment.json",alignment)
    n="game-v0.114.0/engine/Sts2Headless/bin/Release/net9.0/Sts2Headless.dll"
    native_file=(n,read(t/"cpu-profile/release-identity/file-hashes.json")[n][0])
    plan=dict(rank0=rank0,cutoff=canonical["version"],primary_pid=canonical["pid"],boot=boot,campaign=owner["tag"],bundle=release,native=native_file[1],
              config_sha=canonical["config_sha"],envs=chosen["envs_per_actor"],probe_source_hash=hashlib.sha256((d/"candidate-job.py").read_bytes()).hexdigest())
    save(d/"production-intent.json",plan)
    start=send(plan);print("New serving collector",start["pid"],keys,plan["cutoff"],flush=True)
    # The field trial has its own bound once the frozen pilot gives way to real training.
    subprocess.run(["systemd-run","--user","--unit=forestcraft-t4-field-expiry","--on-active=31m","--setenv=FORESTCRAFT_TRIAL_GPU=T4",
                    sys.executable,str(t/"hardware-g4/study.py"),"expire"],check=True)
    subprocess.run(["systemctl","--user","stop","forestcraft-t4-probe-expiry.timer"],check=True)
    proof=wait_until(lambda:actual(plan,start),420,"fresh current-policy T4 actors")
    save(out/"production-native.json",proof);start_monitor()
    post=window("t4-added",keys,plan["cutoff"])
    summarize(before,post,keys,stable.name)


def summarize(before,post,keys,aws_setting):
    bw=before["window"];ranks=before["confirmed_ppo_by_rank"]
    w=post["window"];contrib=post["confirmed_ppo_by_rank"]
    assert all(contrib.get(k,0)>0 for k in ranks) and min(contrib[k] for k in keys)>0
    before_rate=bw["steps"]/bw["elapsed_s"];after_rate=w["steps"]/w["elapsed_s"]
    cost=read(out/"allocated-hardware.json")["cost_delta_from_preallocation"];diff=(after_rate-before_rate)*3600
    comparison=dict(before=bw,after=w,contributions=contrib,new_ranks=keys,first_fresh=post["first_eligible_ppo"],
                    added_effective_steps_per_hour=diff,incremental_cu_per_hour=cost,additional_effective_steps_per_CU=diff/cost,
                    incumbent_cpu_rates={str(k):sum(contrib[str(k+i)] for i in (0,1))/w["elapsed_s"] for k in (100,300)},
                    prior_l4_replacement_steps_per_CU=read(hw/"retention-decision.json")["incremental_steps_per_CU"],
                    aws_trial_settled=aws_setting,baseline_was_private_pilot=True,source=post["source"],
                    partially_skipped_versions=post["unconfirmed_partial_updates"],
                    fully_verified_steps=sum(contrib.values()),fully_verified_steps_per_second=sum(contrib.values())/w["elapsed_s"],
                    primary_metric="Increment in the learner's committed total_steps divided by the full wall-clock interval. Source totals conservatively exclude entire updates containing any skipped optimizer step.")
    save(out/"mainline-comparison.json",comparison)
    print("Measured existing fleet and with T4",before_rate,after_rate,diff/cost,flush=True)
    # Leave an explicit evidence-based retention decision to the owner, with the expiry armed.


if __name__=="__main__":
    if (out/"production-start.json").is_file():
        plan=read(d/"production-intent.json");keys=[str(plan["rank0"]),str(plan["rank0"]+1)]
        if not (out/"production-native.json").is_file():
            start=read(out/"production-start.json")
            save(out/"production-native.json",wait_until(lambda:actual(plan,start),420,"fresh current-policy T4 actors"))
            start_monitor()
        result=window("t4-added",keys,plan["cutoff"])
        settled=next(q for q in ("both-selected.json","reverted.json","reverted-on-failure.json") if (group/q).is_file())
        summarize(read(hw/"t4-before.json"),result,keys,settled)
    else:main()
