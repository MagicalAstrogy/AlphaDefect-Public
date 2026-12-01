"""Install the exact accepted runtime on a verified, campaign-owned GPU collector."""
import hashlib
import io
import json
import os
import shlex
import subprocess
import sys
import tarfile
import time
from pathlib import Path

h=Path(__file__).resolve().parent;c=h.parent.parent
sys.path.insert(0,str(c/"ritsu-06161"))
from stage import root,remote,ssh,save
from provider import gate,inventory,name
def load(p):return json.loads(p.read_text())
def sha(p):
    with p.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()


def main(*, name=name, h=h, report=None, unit="forestcraft-colab-tunnels-gpu1"):
    gate()
    alloc=load(h/"allocation.json")
    assert alloc["successful"] and name in inventory()["active_names"]
    compile_choice=load(root/"python/runs/forestcraft_colab/performance_5000/compiler-comparison.json")
    stage=Path(compile_choice["production_entry"]).parents[3].name
    release=h.parent/stage;manifest=load(release/"manifest.json");archive=release/"forestcraft-ppo.tar.gz"
    assert sha(archive)==compile_choice["runtime_release"]==manifest["bundle"]
    if subprocess.run(["systemctl","--user","is-active","--quiet",unit]).returncode:
        subprocess.run(["systemd-run","--user","--unit="+unit,"--property=Restart=on-failure","--property=RestartSec=10",
                        sys.executable,str(c/"tunnels.py"),name],check=True)
    for _ in range(16):
        ready=subprocess.run(ssh(name)+["true"],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,timeout=12)
        if not ready.returncode:break
        time.sleep(6)
    else:raise RuntimeError("Candidate exists but its authenticated SSH transport is not yet ready")
    owners=load(c/"campaign-ownership.json")
    probe=r"""
import json,os,subprocess
from pathlib import Path
b=Path('/content/sv_rl')
assert Path('/proc/self/cgroup').read_text().strip()=='0::/'
if b.exists() and any(b.iterdir()):
 assert (b/'.forestcraft-campaign-id').read_text().strip()==tag
b.mkdir(exist_ok=True)
(b/'.forestcraft-campaign-id').write_text(tag+'\n')
cpu=os.cpu_count();ram=int(Path('/proc/meminfo').read_text().split('MemTotal:')[1].split()[0])*1024
cg=Path('/sys/fs/cgroup')
quota,period=(cg/'cpu.max').read_text().split() if (cg/'cpu.max').is_file() else ('max','100000')
limit=(cg/'memory.max').read_text().strip() if (cg/'memory.max').is_file() else 'max'
affinity=len(os.sched_getaffinity(0))
board=subprocess.check_output(['nvidia-smi','--query-gpu=name,memory.total,driver_version','--format=csv,noheader,nounits'],text=True).strip().split(',')
assert len(board)==3
model=next((line.split(":",1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines() if line.startswith("model name")),None)
print(json.dumps(dict(cpu_model=model,vcpu=cpu,affinity_cpus=affinity,effective_cpus=affinity if quota=='max' else min(affinity,int(quota)/int(period)),
 mem_bytes=ram,effective_mem_bytes=ram if limit=='max' else min(ram,int(limit)),name=board[0].strip(),
 gpu_mib=int(board[1].strip()),driver=board[2].strip(),boot=Path('/proc/sys/kernel/random/boot_id').read_text().strip())))
"""
    actual=json.loads(remote(name,"tag="+repr(owners["tag"])+"\n"+probe))
    if name in owners["colab"]:assert owners["colab"][name]["boot"]==actual["boot"]
    owners["colab"][name]=dict(boot=actual["boot"],release=manifest["bundle"])
    save(c/"campaign-ownership.json",owners)
    prices=inventory()
    report=report or root/"python/runs/forestcraft_colab/performance_5000/hardware"
    save(report/"allocated-hardware.json",dict(**actual,requested=alloc["variant_requested"],provider=prices,
                                             cost_delta_from_preallocation=prices["rate_cu_per_hour"]-alloc["before"]["rate_cu_per_hour"]))
    config=remote("sv-elf",r"""
from pathlib import Path
import json,os,sys
b=Path('/content/sv_rl');p=(b/'forestcraft-job.pid').read_text().strip()
args=[os.fsdecode(a) for a in Path('/proc',p,'cmdline').read_bytes().split(bytes(1)) if a]
assert any(a.endswith('/train_defect.py') for a in args)
assert Path(args[args.index('--config')+1]).is_file()
cfg=b/'runs/forestcraft/config.json';j=json.loads(cfg.read_text());assert j['rolling_archetypes'] and j['full_card_pool'] and j['nostalgic_cards']
sys.stdout.buffer.write(cfg.read_bytes())
""")
    save(h/"collector-config-proof.json",dict(sha256=hashlib.sha256(config).hexdigest(),release=manifest["bundle"]))
    transfer=r"""
import hashlib,os,shutil,sys
from pathlib import Path
w=Path('/content/sv_rl/candidate');w.mkdir(exist_ok=True);target=w/'runtime.tar.gz'
with target.with_suffix('.part').open('wb') as f:shutil.copyfileobj(sys.stdin.buffer,f,length=1<<20)
with target.with_suffix('.part').open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==digest
os.replace(target.with_suffix('.part'),target);print('Archive verified')
"""
    check_archive="""
import hashlib
from pathlib import Path
p=Path('/content/sv_rl/candidate/runtime.tar.gz')
if p.is_file():
 with p.open('rb') as f:print(hashlib.file_digest(f,'sha256').hexdigest())
"""
    staged=remote(name,check_archive,timeout=90).decode().strip()==manifest["bundle"]
    if not staged:
        with archive.open("rb") as f:
            result=subprocess.run(ssh(name)+[shlex.join(["python3","-c","digest="+repr(manifest["bundle"])+"\n"+transfer])],
                                  stdin=f,capture_output=True,timeout=360)
        if result.returncode:raise RuntimeError("Candidate runtime archive transfer failed")
    token=(c/"bridge-token").read_bytes().strip();assert len(token)==64
    files={"file-hashes.json":(release/"file-hashes.json").read_bytes(),"manifest.json":(release/"manifest.json").read_bytes(),
           "train-config.json":config,"calibrate-collector.py":(h/"calibrate-collector.py").read_bytes(),
           "candidate-job.py":(h/"candidate-job.py").read_bytes()}
    rundown=c/"ritsu-06161/rundown/bin/Release/net9.0"
    for component in [*rundown.glob("*.dll"),rundown/"Rundown.runtimeconfig.json",rundown/"Rundown.deps.json"]:
        files["rundown/"+component.name]=component.read_bytes()
    stream=io.BytesIO()
    with tarfile.open(fileobj=stream,mode="w:gz") as tar:
        for n,raw in files.items():
            info=tarfile.TarInfo(n);info.size=len(raw);tar.addfile(info,io.BytesIO(raw))
    install=r"""
import hashlib,io,json,os,sys,tarfile,time,tempfile
from pathlib import Path
b=Path('/content/sv_rl');w=b/'candidate';arc=w/'runtime.tar.gz';runtime=w/'release'
with arc.open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==digest
raw=sys.stdin.buffer.read(64);assert len(bytes.fromhex(raw.decode()))==32
secret=b/'.bridge-token';tmp=secret.with_suffix('.private-next')
with os.fdopen(os.open(tmp,os.O_WRONLY|os.O_CREAT|os.O_TRUNC,0o600),'wb') as f:f.write(raw)
os.chmod(tmp,0o600);os.replace(tmp,secret)
with tarfile.open(fileobj=io.BytesIO(sys.stdin.buffer.read())) as tf:
 assert set(tf.getnames())==set(hashes)
 for n,expected in hashes.items():
  data=tf.extractfile(n).read();assert hashlib.sha256(data).hexdigest()==expected
  target=w/n;target.parent.mkdir(exist_ok=True,parents=True)
  tmp=target.with_suffix(target.suffix+'.next');tmp.write_bytes(data);os.replace(tmp,target)
members=json.loads((w/'file-hashes.json').read_text())
if not runtime.exists():
 stage=Path(tempfile.mkdtemp(dir=w,prefix='staging-'))
 with tarfile.open(arc) as tf:tf.extractall(stage,filter='data')
 for n,(h,mode) in members.items():
  p=stage/n
  with p.open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==h,n
  assert p.stat().st_mode&0o111==mode&0o111,n
 stage.rename(runtime)
else:
 for n,(h,mode) in members.items():
  with (runtime/n).open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==h,n
m=json.loads((w/'manifest.json').read_text());assert m['bundle']==digest
(b/'.forestcraft-weight-revision').write_text(digest+'\n')
print(json.dumps(dict(bundle=digest,files=len(members),verified_at=time.time())))
"""
    result=json.loads(remote(name,"digest="+repr(manifest["bundle"])+"\nhashes="+repr({n:hashlib.sha256(v).hexdigest() for n,v in files.items()})+"\n"+install,
                             token+stream.getvalue(),timeout=220))
    save(report/"candidate-runtime.json",result);print(actual["name"],actual["vcpu"],actual["mem_bytes"],result["bundle"],flush=True)


if __name__=="__main__":
    main()
