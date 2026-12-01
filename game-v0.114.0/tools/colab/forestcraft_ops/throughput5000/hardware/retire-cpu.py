"""Release the one verified CPU collector selected for the authorized GPU replacement study."""
import argparse
import fcntl
import json
import subprocess
import sys
import time
from pathlib import Path

h=Path(__file__).resolve().parent;c=h.parent.parent
sys.path.insert(0,str(c/"ritsu-06161"))
from stage import root,remote,save
from provider import gate,inventory,official

def read(p):return json.loads(p.read_text())
def retire(member):
    gate()
    ranks={"sv-elf-cpu":100,"sv-elf-cpu2":200,"sv-elf-cpu3":300}
    if member not in ranks:raise ValueError("Expected an existing CPU rollout node")
    lock=(h/"retire.lock").open("a");fcntl.flock(lock,fcntl.LOCK_EX)
    record=h/"cpu-retirement.json"
    if record.exists():
        previous=read(record);assert previous["session"]==member
        if previous.get("confirmed_absent"):return previous
    owners=read(c/"campaign-ownership.json")
    original=owners["colab"][member]
    before=inventory()
    if member not in before["active_names"]:
        if not record.exists():raise RuntimeError("CPU session disappeared before its ownership could be verified")
        report=read(record)
    else:
        code=r"""
from pathlib import Path
import hashlib,json,os
b=Path('/content/sv_rl');p=(b/'collector.pid').read_text().strip();proc=Path('/proc')/p
assert (b/'.forestcraft-campaign-id').read_text().strip()==tag
assert Path('/proc/sys/kernel/random/boot_id').read_text().strip()==boot
a=[os.fsdecode(x) for x in (proc/'cmdline').read_bytes().split(bytes(1)) if x]
assert any(x.endswith('/remote_actors.py') for x in a)
flag=lambda v:a[a.index(v)+1]
assert flag('--device')=='cpu' and int(flag('--rank0'))==rank
cfg=Path(flag('--config'))
entry=next(Path(x) for x in a if x.endswith('/remote_actors.py'))
release=entry.parents[3]
bundle=json.loads((release.parent/'staged.json').read_text())['bundle']
env=dict(os.fsdecode(x).split('=',1) for x in (proc/'environ').read_bytes().split(bytes(1)) if b'=' in x)
managed={k:v for k,v in env.items() if k in ('DOTNET_ROOT','DOTNET_TieredPGO','DOTNET_EnableWriteXorExecute',
        'STS2_DOTNET','STS2_GAME_DIR','STS2_VOCAB','STS2_NO_DOWNSIDE_RELICS','OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS')}
st=json.loads((b/'runs/collector/collector.json').read_text())
print(json.dumps(dict(boot=boot,pid=int(p),actors=int(flag('--actors')),envs=int(flag('--envs')),rank0=rank,
 actor_threads=int(flag('--actor-threads')),entry=str(entry),release_root=str(release),runtime_sha256=bundle,managed_env=managed,
 config_sha256=hashlib.sha256(cfg.read_bytes()).hexdigest(),config=json.loads(cfg.read_text()),last_version=st['version'],sent=st['sent'])))
"""
        proof=json.loads(remote(member,"tag="+repr(owners["tag"])+"\nboot="+repr(original["boot"])+"\nrank="+str(ranks[member])+"\n"+code))
        config=proof.pop("config");save(h/"retired-cpu-config.json",config)
        report=dict(session=member,ownership=original,proof=proof,before=before,issued=time.time())
        save(record,report)
        try:official(["stop","-s",member],timeout=120)
        except (RuntimeError,subprocess.TimeoutExpired):
            if member in inventory()["active_names"]:raise
    deadline=time.monotonic()+70
    while True:
        after=inventory()
        if member not in after["active_names"]:break
        if time.monotonic()>deadline:raise RuntimeError("Provider still lists the intended CPU collector")
        time.sleep(5)
    report.update(confirmed_absent=True,after=after,observed_rate_change=after["rate_cu_per_hour"]-report["before"]["rate_cu_per_hour"])
    save(record,report);save(root/"python/runs/forestcraft_colab/performance_5000/hardware/cpu-retirement.json",report)
    if owners["colab"].get(member)==original:
        del owners["colab"][member];save(c/"campaign-ownership.json",owners)
    suffix={"sv-elf-cpu":"cpu","sv-elf-cpu2":"cpu2","sv-elf-cpu3":"cpu3"}[member]
    subprocess.run(["systemctl","--user","stop","forestcraft-colab-monitor-"+suffix],check=False,capture_output=True)
    if member!="sv-elf-cpu":
        subprocess.run(["systemctl","--user","stop","forestcraft-colab-tunnels-"+suffix],check=False,capture_output=True)
    return report


if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("session");a=ap.parse_args()
    r=retire(a.session);print(r["session"],r["confirmed_absent"],r["before"]["rate_cu_per_hour"],r["after"]["rate_cu_per_hour"])
