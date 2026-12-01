"""Restore the one former Colab CPU node if the GPU replacement study cannot retain its candidate."""
import argparse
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
from stage import remote,root,save,ssh
from provider import cli_python,env,gate,inventory,name as gpu
out=root/"python/runs/forestcraft_colab/performance_5000/hardware"

def read(p):return json.loads(p.read_text())
def hashfile(p):
    with p.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()

def plan():
    gate()
    old=read(h/"cpu-retirement.json");name=old["session"];proof=old["proof"]
    assert old["confirmed_absent"] and name in ("sv-elf-cpu","sv-elf-cpu2","sv-elf-cpu3")
    assert proof["boot"]==old["ownership"]["boot"] and proof["runtime_sha256"]==read(c/"ritsu-06161/manifest.json")["bundle"]
    assert proof["release_root"]=="/content/sv_rl/ritsu-06161/release"
    assert proof["rank0"]=={"sv-elf-cpu":100,"sv-elf-cpu2":200,"sv-elf-cpu3":300}[name]
    assert hashfile(c/"ritsu-06161/forestcraft-ritsu-06161.tar.gz")==proof["runtime_sha256"]
    return name,proof

def run():
    name,proof=plan();previous=inventory()
    assert gpu not in previous["active_names"],"The replacement is still allocated"
    intent=h/"cpu-restore-intent.json"
    if name not in previous["active_names"]:
        save(intent,dict(session=name,previous=previous,old_boot=proof["boot"],started=time.time()))
        result=subprocess.run([cli_python,str(c/"allocate.py"),"--auth=adc","new","-s",name,"--high-mem"],env=env,capture_output=True,timeout=150)
        if name not in inventory()["active_names"]:raise RuntimeError("Colab has not allocated the former high-memory CPU session")
    elif not intent.is_file() or read(intent)["old_boot"]!=proof["boot"]:
        raise RuntimeError("An existing named CPU session has a different allocation history")
    suffix={"sv-elf-cpu":"cpu","sv-elf-cpu2":"cpu2","sv-elf-cpu3":"cpu3"}[name]
    unit="forestcraft-colab-tunnels" if suffix=="cpu" else "forestcraft-colab-tunnels-"+suffix
    if subprocess.run(["systemctl","--user","is-active","--quiet",unit]).returncode:
        cmd=["systemd-run","--user","--unit="+unit,"--property=Restart=on-failure","--property=RestartSec=10",
             sys.executable,str(c/"tunnels.py")]
        if suffix!="cpu":cmd.append(name)
        subprocess.run(cmd,check=True)
    for i in range(15):
        if subprocess.run(ssh(name)+["true"],capture_output=True,timeout=12).returncode==0:break
        time.sleep(5)
    else:raise RuntimeError("Named CPU is allocated but its verified reverse tunnel is unavailable")
    owners=read(c/"campaign-ownership.json")
    boot=json.loads(remote(name,"tag="+repr(owners["tag"])+"\n"+r"""
from pathlib import Path
import json,os,subprocess
b=Path('/content/sv_rl');t=b/'.forestcraft-campaign-id'
assert Path('/proc/self/cgroup').read_text().strip()=='0::/'
assert not b.exists() or not any(b.iterdir()) or t.read_text().strip()==tag
b.mkdir(exist_ok=True);t.write_text(tag+'\n')
print(json.dumps(dict(boot=Path('/proc/sys/kernel/random/boot_id').read_text().strip(),vcpu=os.cpu_count(),
 ram_bytes=int(Path('/proc/meminfo').read_text().split('MemTotal:')[1].split()[0])*1024)))
"""))
    assert boot["boot"]!=proof["boot"]
    if name in owners["colab"]:assert owners["colab"][name]["boot"]==boot["boot"]
    owners["colab"][name]=dict(boot=boot["boot"],release=proof["runtime_sha256"]);save(c/"campaign-ownership.json",owners)
    pre=r"""
import hashlib,os,sys,shutil,tarfile,tempfile,json
from pathlib import Path
b=Path('/content/sv_rl');w=b/'ritsu-06161';w.mkdir(exist_ok=True)
arc=w/'restore.tar.gz'
def sha(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
"""
    staged=remote(name,pre+"print(arc.is_file() and sha(arc)=="+repr(proof["runtime_sha256"])+")").strip()==b"True"
    if not staged:
        transfer=pre+r"""
tmp=arc.with_suffix('.part')
with tmp.open('wb') as f:shutil.copyfileobj(sys.stdin.buffer,f,length=1<<20)
assert sha(tmp)==digest;os.replace(tmp,arc)
"""
        with (c/"ritsu-06161/forestcraft-ritsu-06161.tar.gz").open("rb") as f:
            p=subprocess.run(ssh(name)+[shlex.join(["python3","-c","digest="+repr(proof["runtime_sha256"])+"\n"+transfer])],stdin=f,capture_output=True,timeout=360)
        if p.returncode:raise RuntimeError("Former CPU runtime transfer failed")
    cfg=remote("sv-elf",r"""
from pathlib import Path
import os,sys,json
b=Path('/content/sv_rl');p=(b/'forestcraft-job.pid').read_text().strip()
args=[os.fsdecode(x) for x in Path('/proc',p,'cmdline').read_bytes().split(bytes(1)) if x]
assert any(x.endswith('/train_defect.py') for x in args)
assert Path(args[args.index('--config')+1]).is_file()
f=b/'runs/forestcraft/config.json';j=json.loads(f.read_text());assert j['rolling_archetypes'] and j['nostalgic_cards'] and j['full_card_pool']
sys.stdout.buffer.write(f.read_bytes())
""")
    probe=c/"ritsu-06161/rundown/bin/Release/net9.0"
    files={"train-config.json":cfg,"file-hashes.json":(c/"ritsu-06161/file-hashes.json").read_bytes(),"candidate-job.py":(h/"candidate-job.py").read_bytes()}
    for f in [*probe.glob("*.dll"),probe/"Rundown.runtimeconfig.json",probe/"Rundown.deps.json"]:files["rundown/"+f.name]=f.read_bytes()
    buf=io.BytesIO()
    with tarfile.open(fileobj=buf,mode="w:gz") as tar:
        for n,v in files.items():
            i=tarfile.TarInfo(n);i.size=len(v);tar.addfile(i,io.BytesIO(v))
    private=(c/"bridge-token").read_bytes().strip();assert len(private)==64
    setup=pre+r"""
import fcntl,importlib.util,io,subprocess,time
assert sha(arc)==digest
lock=(w/'restore.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX)
secret=sys.stdin.buffer.read(64);assert len(bytes.fromhex(secret.decode()))==32
with os.fdopen(os.open(b/'.bridge-token',os.O_WRONLY|os.O_CREAT|os.O_TRUNC,0o600),'wb') as f:f.write(secret)
with tarfile.open(fileobj=io.BytesIO(sys.stdin.buffer.read())) as tar:
 assert set(tar.getnames())==set(hashes)
 for n,h in hashes.items():
  data=tar.extractfile(n).read();assert hashlib.sha256(data).hexdigest()==h
  f=w/n;f.parent.mkdir(exist_ok=True);tmp=f.with_suffix(f.suffix+'.next');tmp.write_bytes(data);os.replace(tmp,f)
release=w/'release';members=json.loads((w/'file-hashes.json').read_text())
target=release if release.is_dir() else Path(tempfile.mkdtemp(dir=w,prefix='restore-'))
if target!=release:
 with tarfile.open(arc) as tar:tar.extractall(target,filter='data')
for n,(h,mode) in members.items():
 f=target/n;assert sha(f)==h and f.stat().st_mode&0o111==mode&0o111,n
if target!=release:target.rename(release)
(w/'staged.json').write_text(json.dumps(dict(bundle=digest,files=len(members))))
(b/'.forestcraft-weight-revision').write_text(digest+'\n')
if not importlib.util.find_spec('xxhash'):subprocess.run([sys.executable,'-m','pip','install','--quiet','xxhash'],check=True,timeout=150)
spec=importlib.util.spec_from_file_location('candidate_job',w/'candidate-job.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);game=m.runtime(release);native=m.probe(release,w/'rundown/Rundown.dll')
pidfile=b/'collector.pid';entry=str(game/'tools/remote/remote_actors.py')
if pidfile.exists():
 p=Path('/proc')/pidfile.read_text().strip()/'cmdline'
 if p.exists() and os.fsencode(entry) in p.read_bytes().split(bytes(1)):
  print(json.dumps(dict(pid=int(pidfile.read_text()),native=native,rank0=rank0,reused=True)));sys.exit(0)
dest=b/'runs/collector';dest.mkdir(exist_ok=True,parents=True)
args=[sys.executable,'-I','-u',entry,'--config',str(w/'train-config.json'),'--run-dir',str(dest),'--host','127.0.0.1','--port','47321',
 '--token-file',str(b/'.bridge-token'),'--rank0',str(rank0),'--actors',str(actors),'--envs',str(envs),'--weight-deltas','--device','cpu','--actor-threads',str(threads)]
with (b/'collector.log').open('ab') as f:
 worker=subprocess.Popen(args,stdin=subprocess.DEVNULL,stdout=f,stderr=f,env=os.environ.copy(),cwd=b,start_new_session=True)
temp=b/'collector.pid.next';temp.write_text(str(worker.pid)+'\n');os.replace(temp,pidfile)
print(json.dumps(dict(pid=worker.pid,native=native,rank0=rank0,actors=actors,envs=envs)))
"""
    args=dict(digest=proof["runtime_sha256"],hashes={n:hashlib.sha256(v).hexdigest() for n,v in files.items()},
              rank0=proof["rank0"],actors=proof["actors"],envs=proof["envs"],threads=proof["actor_threads"])
    result=json.loads(remote(name,"\n".join(k+"="+repr(v) for k,v in args.items())+"\n"+setup,private+buf.getvalue(),timeout=260))
    mon="forestcraft-colab-monitor-"+suffix
    if subprocess.run(["systemctl","--user","is-active","--quiet",mon]).returncode:
        subprocess.run(["systemd-run","--user","--unit="+mon,"--property=Restart=on-failure","--property=RestartSec=15",sys.executable,str(c/"collector-monitor.py"),name],check=True)
    save(out/"cpu-restored.json",dict(session=name,boot=boot,restore=result,provider=inventory(),old_boot=proof["boot"]))

if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("--execute",action="store_true");a=ap.parse_args()
    if a.execute:run()
    else:
        member,proof=plan();print(member,proof['rank0'],proof['runtime_sha256'])
