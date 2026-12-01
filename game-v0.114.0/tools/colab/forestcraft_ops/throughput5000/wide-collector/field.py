"""Qualify a wide Colab host and run its actual Forestcraft CUDA collector on the G4 learner."""
import hashlib,importlib,json,os,shlex,subprocess,sys,time
from pathlib import Path
import wide as m
from verified_upload import transfer_file
w=m.w;out=m.out;name=m.name
def code(src,**params):
 owner=m.read(m.c/"campaign-ownership.json")
 known=m.read(w/"host.json")["boot"] if (w/"host.json").is_file() else None
 opts=dict(tag=owner["tag"],expected_boot=known,**params)
 return "\n".join(k+"="+repr(v) for k,v in opts.items())+"\n"+'''
from pathlib import Path
import hashlib,json,os,shutil,subprocess,sys,time
b=Path("/content/sv_rl");w=b/"wide-collector"
boot=Path("/proc/sys/kernel/random/boot_id").read_text().strip()
assert expected_boot is None or boot==expected_boot
assert (b/".forestcraft-campaign-id").read_text().strip()==tag and Path("/proc/self/cgroup").read_text().strip()=="0::/"
def sha(p):
 with p.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def read(p):return json.loads(p.read_text())
def write(p,v):
 t=p.with_suffix(".pending");t.write_text(json.dumps(v,indent=2)+"\\n");os.replace(t,p)
'''+src
def call(src,**params):return json.loads(m.remote(name,code(src,**params),timeout=100))
def put(n,p):return transfer_file(n,p,call=call,code=code,connection=m.ssh(name))
def peripheral():
 unit="forestcraft-colab-tunnels-wide.service"
 if subprocess.run(["systemctl","--user","is-active","--quiet",unit]).returncode:
  subprocess.run(["systemd-run","--user","--unit="+unit,"--collect","-p","Restart=on-failure","-p","RestartSec=8s","/usr/bin/python3","-u",str(m.c/"tunnels.py"),name],check=True,capture_output=True)
 deadline=time.monotonic()+300
 while time.monotonic()<deadline:
  try:
   if m.remote(name,'from pathlib import Path;print(Path("/proc/self/cgroup").read_text().strip())',timeout=12).strip()==b"0::/":return
  except (RuntimeError,OSError,subprocess.SubprocessError):pass
  time.sleep(4)
 raise RuntimeError("The wide sampler did not open its SSH workload session")
def qualify():
 a=m.read(w/"allocation.json");assert m.client_identity()["endpoint"]==a["endpoint"] and a["cu_h"]>0
 peripheral()
 program='''
from pathlib import Path
b=Path("/content/sv_rl");owner=b/".forestcraft-campaign-id"
assert Path("/proc/self/cgroup").read_text().strip()=="0::/"
if b.exists():assert owner.is_file() and owner.read_text().strip()==tag
else:
 b.mkdir(mode=0o700)
 with owner.open("x") as f:f.write(tag+"\\n")
(b/"wide-collector").mkdir(mode=0o700,exist_ok=True)
'''
 m.remote(name,"tag="+repr(m.read(m.c/"campaign-ownership.json")["tag"])+"\n"+program,timeout=35)
 q=call(r'''
import platform
cpus=sorted(os.sched_getaffinity(0));groups=set()
for i in cpus:
 d=Path(f"/sys/devices/system/cpu/cpu{i}/topology")
 groups.add(((d/"physical_package_id").read_text().strip(),(d/"core_id").read_text().strip()))
limits=[]
root=Path("/sys/fs/cgroup")
if (root/"cpu.max").is_file():
 quota=(root/"cpu.max").read_text().split()
 if quota[0]!="max":limits.append(int(quota[0])/int(quota[1]))
else:
 q=root/"cpu/cpu.cfs_quota_us";period=root/"cpu/cpu.cfs_period_us"
 if q.is_file() and int(q.read_text())>0:limits.append(int(q.read_text())/int(period.read_text()))
mem={l.split(":")[0]:int(l.split()[1]) for l in Path("/proc/meminfo").read_text().splitlines() if len(l.split())>=2 and l.split()[1].isdigit()}
ml=root/"memory.max";memory_limit=ml.read_text().strip() if ml.is_file() else "max"
usable=mem["MemTotal"]/2**20
if memory_limit!="max":usable=min(usable,int(memory_limit)/2**30)
cpu=next(l.split(":",1)[1].strip() for l in Path("/proc/cpuinfo").read_text().splitlines() if l.startswith("model name"))
gpu=subprocess.check_output(["nvidia-smi","--query-gpu=name,memory.total,uuid,driver_version","--format=csv,noheader,nounits"],text=True).strip().split(", ")
print(json.dumps(dict(boot=boot,cpu_model=cpu,kernel_vcpus=os.cpu_count(),affinity_vcpus=len(cpus),usable_vcpus=min([len(cpus),*limits]),
 kernel_cpu_quota=limits,physical_cores=len(groups),cpus=cpus,ram_gib=mem["MemTotal"]/2**20,usable_ram_gib=usable,
 available_gib=mem["MemAvailable"]/2**20,gpu=gpu[0],gpu_mib=int(gpu[1]),gpu_uuid=gpu[2],driver=gpu[3],arch=platform.machine(),root_cgroup="0::/",at=time.time())))
''')
 q.update(actual_assignment=a["accelerator"],cu_per_hour=a["cu_h"],qualified=q["usable_vcpus"]>=40)
 m.record("host",q)
 if not q["qualified"]:m.release("Measured usable CPU allocation was below the requested 40 vCPU");raise RuntimeError("Assigned host has fewer than 40 usable vCPUs")
 print("Qualified",q["usable_vcpus"],"vCPUs,",q["physical_cores"],"physical cores,",q["usable_ram_gib"],"GiB,",q["gpu"],q["cu_per_hour"],"CU/h",flush=True)
 return q
def setup():
 h=qualify();assert h["arch"]=="x86_64"
 base=m.read(m.g/"memory-runtime.json");folder=Path(base["directory"]);archive=folder/"forestcraft-g4.tar.gz";v=base["manifest"]
 assert m.read(m.g.parent/"tpu-v6e1/release.json")["bundle"]==v["bundle"]
 for n,p in (("runtime.tar.gz",archive),("file-hashes.json",folder/"file-hashes.json"),("manifest.json",folder/"manifest.json"),
             ("train-config.json",m.c/"recover-primary/train-config.json"),("host-collector.py",w/"host-collector.py"),
             ("preflight.py",w/"preflight.py"),("parity-corpus.pkl",m.t/"corpus/parity-corpus.pkl"),("actor-weights.pt",m.t/"corpus/actor-1306.pt")):
  put(n,p)
 token=(m.c/"bridge-token").read_bytes();assert len(bytes.fromhex(token.decode().strip()))==32
 m.remote(name,code('''
p=b/".bridge-token";raw=sys.stdin.buffer.read();assert len(bytes.fromhex(raw.decode().strip()))==32
if not p.exists():
 fd=os.open(p,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600)
 with os.fdopen(fd,"wb") as f:f.write(raw)
else:assert bytes.fromhex(p.read_text().strip())==bytes.fromhex(raw.decode().strip())
assert p.stat().st_mode&0o077==0
'''),token,timeout=40)
 del token
 result=launch("setup");m.record("setup-start",result)
def launch(role):
 return call('''
entry=w/"host-collector.py";f=w/(role+"-process.json");prior=read(f) if f.is_file() else {}
pr=Path("/proc")/str(prior.get("pid",-1))/"cmdline";args=pr.read_bytes().split(bytes(1)) if pr.is_file() else []
if role=="setup" and (w/"ready.json").is_file() or (os.fsencode(entry) in args and os.fsencode(role) in args) or (role=="collect" and any(v.endswith(b"/remote_actors.py") for v in args)):
 print(json.dumps(prior))
else:
 with (w/(role+".log")).open("ab") as f_log:
  child=subprocess.Popen([sys.executable,"-I","-u",str(entry),role],cwd=w,stdin=subprocess.DEVNULL,stdout=f_log,stderr=f_log,start_new_session=True)
 val=dict(pid=child.pid,boot=boot,time=time.time());write(f,val);print(json.dumps(val))
''',role=role)
def status():
 return call('''
def get(n):return read(w/n) if (w/n).exists() else None
s=get("setup-process.json") or {};p=Path("/proc")/str(s.get("pid",-1))/"cmdline"
print(json.dumps(dict(ready=get("ready.json"),installed=get("installed.json"),validation=get("preflight.json"),
 live=p.is_file() and os.fsencode(w/"host-collector.py") in p.read_bytes().split(bytes(1)))))
''')
def collect():
 q=status();assert q["ready"] and q["validation"]["device"]=="cuda" and q["validation"]["native_v30"]
 m.record("preflight",q)
 h=m.read(w/"host.json");v=m.native(2**31,node=m.primary)
 assert v["native"] and v["pid"]==m.read(m.out.parent/"g4-consolidation/bounded-engine-start.json")["pid"]
 actors=min(8,int(h["usable_vcpus"]//5));envs=min(26,int(max(1,(h["available_gib"]-18)/.64))//actors)
 assert actors>0 and envs>0
 plan=m.read(w/"shape.json") if (w/"shape.json").is_file() else dict(actors=actors,envs=envs,rank0=910,cutoff=v["version"],at=time.time())
 m.record("shape",plan);put("shape.json",w/"shape.json");result=launch("collect");m.record("collector-start",result);print("Actual sampler starting",plan,flush=True)
if __name__=="__main__":
 {"qualify":qualify,"setup":setup,"status":lambda:print(status()),"collect":collect}[sys.argv[1]]()
