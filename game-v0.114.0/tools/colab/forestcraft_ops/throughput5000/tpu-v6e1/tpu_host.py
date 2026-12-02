"""On the allocated TPU VM, inventory the host and run the actor only after a genuine TPU parity check."""
from pathlib import Path
import hashlib
import importlib.metadata
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
import urllib.request

b=Path("/content/sv_rl")
w=b/"tpu-v6e1"
rt=w/"release"
game=rt/"game-v0.114.0"
run=b/"runs/collector"
def read(p):return json.loads(p.read_text())
def save(p,obj):
 tmp=p.with_suffix(".writing");tmp.write_text(json.dumps(obj,indent=2)+"\n");os.replace(tmp,p)
def sha(path):
 with path.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def hardware():
 pci=[]
 for p in Path("/sys/bus/pci/devices").glob("*"):
  if (p/"vendor").read_text().strip()=="0x1ae0" and (p/"device").read_text().strip()=="0x006f":
   pci.append(p.name)
 machine=None
 try:
  request=urllib.request.Request("http://metadata.google.internal/computeMetadata/v1/instance/machine-type",headers={"Metadata-Flavor":"Google"})
  with urllib.request.urlopen(request,timeout=2) as reply:machine=reply.read(1024).decode().strip().split("/")[-1]
 except OSError:pass
 info=dict(line.split(":",1) for line in Path("/proc/meminfo").read_text().splitlines())
 model=next((s.split(":",1)[1].strip() for s in Path("/proc/cpuinfo").read_text().splitlines() if s.startswith(("model name","Hardware"))),platform.processor())
 groups=set()
 for i in os.sched_getaffinity(0):
  topo=Path(f"/sys/devices/system/cpu/cpu{i}/topology")
  groups.add(((topo/"physical_package_id").read_text().strip(),(topo/"core_id").read_text().strip()))
 def limit(name):
  f=Path("/sys/fs/cgroup")/name;return f.read_text().strip() if f.is_file() else None
 doc=dict(boot=Path("/proc/sys/kernel/random/boot_id").read_text().strip(),cpu=model,architecture=platform.machine(),machine_type=machine,
          cpu_affinity=sorted(os.sched_getaffinity(0)),affinity_count=len(os.sched_getaffinity(0)),physical_cores=len(groups),
          host_mem_gib=int(info["MemTotal"].split()[0])/2**20,available_gib=int(info["MemAvailable"].split()[0])/2**20,
          cpu_quota=limit("cpu.max"),memory_quota=limit("memory.max"),tpu_v6e_pci=pci,visible_accel_devices=[p.name for p in Path("/dev").glob("accel*")],
          python=platform.python_version(),root_cgroup=Path("/proc/self/cgroup").read_text().strip(),time=time.time())
 save(w/"host.json",doc);print(json.dumps(doc))
def install_runtime():
 manifest=read(w/"release.json");index=read(w/"file-hashes.json");bundle=w/"tpu-collector.tar.gz"
 assert sha(bundle)==manifest["bundle"]
 if not rt.exists():
  temp=Path(tempfile.mkdtemp(dir=w,prefix="install-"))
  with tarfile.open(bundle,"r:gz") as tf:tf.extractall(temp,filter="data")
  for n,(digest,mode) in index.items():
   f=temp/n;assert f.is_file() and sha(f)==digest and f.stat().st_mode&0o111==mode&0o111,n
  temp.rename(rt)
 assert sha(game/"engine/Sts2Headless/bin/Release/net9.0/Sts2Headless.dll")==manifest["native"]
 for n,digest in manifest["changed"].items():assert sha(rt/n)==digest
 receipt=dict(bundle=manifest["bundle"],native=manifest["native"],files=len(index),at=time.time())
 save(w/"installed.json",receipt);save(w/"staged.json",receipt)
 stamp=b/".forestcraft-distributed-revision";tmp=stamp.with_suffix(".new");tmp.write_text(manifest["bundle"]+"\n");os.replace(tmp,stamp)
def env_base(recycle_mib=520):
 if type(recycle_mib) is not int or recycle_mib<=0:
  raise ValueError("The simulator memory limit must be a positive integer in MiB")
 result=dict(os.environ,PJRT_DEVICE="TPU",OMP_NUM_THREADS="2",MKL_NUM_THREADS="2",OPENBLAS_NUM_THREADS="1",
             DOTNET_EnableWriteXorExecute="0",DOTNET_TieredPGO="1",STS2_ACTOR_ENGINE_RECYCLE_MIB=str(recycle_mib),STS2_DOTNET=str(rt/"dotnet/dotnet"),
             STS2_GAME_DIR=str(game/"game/v0.114.0"),STS2_VOCAB=str(game/"engine/catalog/vocab.txt"),
             STS2_NO_DOWNSIDE_RELICS=str(game/"engine/catalog/no_downside_relics.txt"),
             PYTHONUNBUFFERED="1",TOKENIZERS_PARALLELISM="false")
 # Colab's TPU VM exposes the chip over PCI but its SSH workload cannot read the GCE TPU metadata route.
 # Use PyTorch/XLA's supported single-host topology for the independently identified one-chip v6e.
 host=read(w/"host.json")
 public_runtime_keys={"VBAR_CONTROL_SERVICE_URL","TBE_RUNTIME_ADDR","TPU_SKIP_MDS_QUERY","TPU_ACCELERATOR_TYPE",
                      "TPU_HOST_BOUNDS","TPU_CHIPS_PER_HOST_BOUNDS","TPU_WORKER_ID","TPU_WORKER_HOSTNAMES",
                      "TPU_RUNTIME_METRICS_PORTS","XRT_TPU_CONFIG"}
 provider={}
 for record in Path("/proc/1/environ").read_bytes().split(bytes(1)):
  k,sep,v=record.partition(b"=")
  if sep and os.fsdecode(k) in public_runtime_keys:provider[os.fsdecode(k)]=os.fsdecode(v)
 if len(host["tpu_v6e_pci"])==1:
  assert provider["TPU_ACCELERATOR_TYPE"]=="v6e-1" and provider.get("VBAR_CONTROL_SERVICE_URL")
  result.update(provider)
  result.update(TPU_SKIP_MDS_QUERY="1",TPU_ACCELERATOR_TYPE="v6e-1",TPU_VISIBLE_CHIPS="0",
                TPU_CHIPS_PER_PROCESS_BOUNDS="1,1,1",TPU_PROCESS_BOUNDS="1,1,1",CLOUD_TPU_TASK_ID="0",
                TPU_WORKER_HOSTNAMES="localhost",TPU_PROCESS_ADDRESSES="localhost:8476",TPU_PROCESS_PORT="8476")
 return result
def python_environment():
 bench=w/"runtime-probe.json"
 probe=(w/"runtime-probe.py").read_text()
 env=env_base()
 def verify(exe):
  try:result=subprocess.run([str(exe),"-I","-c",probe,str(bench)],env=env,capture_output=True,text=True,timeout=135)
  except subprocess.TimeoutExpired:
   print("XLA probe timed out on",exe,flush=True);return False
  if result.returncode:
   print("XLA probe failed:",result.stderr[-1400:],flush=True);return False
  return bench.is_file() and read(bench)["backend"]=="TPU"
 # A child owns PJRT exclusively. Release it before starting the collector process with the same device.
 existing=w/"xla-env312/bin/python"
 if existing.is_file() and verify(existing):return existing
 if importlib.util.find_spec("torch_xla") is not None and verify(sys.executable):return Path(sys.executable)
 # The XLA 2.9 TPU runtime pins libtpu 0.0.21, whose Linux wheels support Python 3.10–3.12.
 # Colab's system Python can be newer; keep its TORCH/TPU stack intact and isolate the matched pair.
 interpreter=shutil.which("python3.12") if sys.version_info[:2]>(3,12) else sys.executable
 if not interpreter:raise RuntimeError("A Python 3.12 interpreter is required for the pinned PyTorch/XLA TPU stack")
 venv=w/"xla-env312";py=venv/"bin/python"
 if not py.is_file() or subprocess.run([str(py),"-m","pip","--version"],capture_output=True).returncode:
  uv=shutil.which("uv")
  if uv:
   subprocess.run([uv,"venv","--seed","--allow-existing","--python",interpreter,str(venv)],check=True,timeout=150)
  else:
   attempted=subprocess.run([interpreter,"-m","venv",str(venv)],capture_output=True,timeout=90)
   if attempted.returncode:
    local_tools=w/"venv-tools"
    subprocess.run([sys.executable,"-m","pip","--disable-pip-version-check","install","--target",str(local_tools),"virtualenv"],check=True,timeout=180)
    subprocess.run([sys.executable,"-m","virtualenv","--python",interpreter,str(venv)],env=dict(env,PYTHONPATH=str(local_tools)),check=True,timeout=180)
 def install(*pkgs,index=None):
  args=[str(py),"-m","pip","--disable-pip-version-check","install",*pkgs]
  if index:args.extend(["--index-url",index])
  subprocess.run(args,env=env,check=True,timeout=650)
 install("torch==2.9.0+cpu",index="https://download.pytorch.org/whl/cpu")
 install("torch-xla[tpu]==2.9.0","numpy>=1.26,<2.4","xxhash","psutil","backports.zstd")
 assert verify(py),"The TPU did not pass PyTorch/XLA execution and runtime identity verification"
 return py
def setup():
 host=read(w/"host.json")
 assert host["root_cgroup"]=="0::/" and host["architecture"]=="x86_64"
 install_runtime()
 py=python_environment()
 h=read(w/"runtime-probe.json")
 assert h["backend"]=="TPU" and h["local_devices"]==1 and h["addressable_runtime_devices"]==1
 assert len(host["tpu_v6e_pci"])==1 or host.get("machine_type")=="ct6e-standard-1t" or re.search(r"v6e|v6\s*lite|Trillium",str(h["attributes"]),re.I)
 env=env_base()
 cfg=w/"train-config.json";args=[str(py),"-I","-u",str(w/"parity.py"),"--backend","TPU","--native-smoke","--collector-cache",str(run),"--source",str(game/"python"),"--config",str(cfg),
  "--corpus",str(w/"parity-corpus.pkl"),"--weights",str(w/"parity-weight-1305.pt"),str(w/"parity-weight.pt"),"--report",str(w/"device-parity.json")]
 subprocess.run(args,check=True,env=env,timeout=590)
 parity=read(w/"device-parity.json");assert len(parity["rows"])==8 and parity["backend"]=="TPU" and parity["native_policy_preflight"]["real_frames"]==32
 assert not parity["aten_fallbacks"],parity["aten_fallbacks"]
 save(w/"ready.json",dict(boot=host["boot"],python=str(py),parity_weight_sha=sha(w/"parity-weight.pt"),native=read(w/"installed.json")["native"],time=time.time()))
def verify_lesson(spec, runtime, original, proposed):
 fields={"run_start_probs","boss_act_probs","boss_chain_share","second_boss_share"}
 if "reward_overrides" in spec:
  rewards=spec["reward_overrides"]
  assert set(rewards)=={"run_hp_shaping","combat_dmg_coef"} and all(proposed[k]==v for k,v in rewards.items())
  original=dict(original,**rewards)
 reference=proposed
 if "training_bank_sha256" in spec:
  bank=spec["bank_member"]
  assert bank=="forestcraft-paired-training.jsonl" and sha(runtime/bank)==spec["training_bank_sha256"]
  assert sha(run/"solver/labeled.jsonl")==spec["training_bank_sha256"]
  parent=spec["parent"];assert len(parent)==64 and all(c in "0123456789abcdef" for c in parent)
  reference=read(w/("standby-"+parent[:12])/"forestcraft-lesson-config.json")
  assert reference.keys()==proposed.keys()
  assert {k for k in reference if reference[k]!=proposed[k]}=={"solver_share","solver_same_seed"}
  assert reference["solver_share"]==0 and reference["solver_same_seed"]==.5
  assert proposed["solver_share"]==.3 and proposed["solver_same_seed"]==0
 assert original.keys()==reference.keys() and {k for k in original if original[k]!=reference[k]}==fields

def collect():
 global rt,game
 ready=read(w/"ready.json");assert ready["boot"]==Path("/proc/sys/kernel/random/boot_id").read_text().strip()
 assert Path("/proc/self/cgroup").read_text().strip()=="0::/"
 py=ready["python"];cfg=w/"train-config.json";plan=read(w/"shape.json")
 rank=int(plan.get("rank",900));assert rank in (900,901)
 if plan.get("release_field"):
  spec=read(w/"adaptive-release.json");assert spec["bundle"]==plan["release_field"]
  rt=w/("standby-"+spec["bundle"][:12]);game=rt/"game-v0.114.0"
  for n,digest in spec["changed"].items():assert sha(rt/n)==digest
  assert sha(game/"engine/Sts2Headless/bin/Release/net9.0/Sts2Headless.dll")==spec["native"]
  if spec.get("lesson_config_sha256") and plan.get("lesson_enabled", True):
   cfg=rt/"forestcraft-lesson-config.json"
   assert sha(cfg)==spec["lesson_config_sha256"]
   previous=read(w/"train-config.json");proposed=read(cfg)
   verify_lesson(spec,rt,previous,proposed)
 environment=env_base(plan.get("engine_recycle_mib",520))
 run.mkdir(parents=True,exist_ok=True);entry=game/"tools/remote/remote_actors.py"
 cmd=[py,"-I","-u",str(entry),"--config",str(cfg),"--run-dir",str(run),"--host","127.0.0.1","--port","47321","--token-file",str(b/".bridge-token"),
      "--actors","1","--envs",str(plan["envs"]),"--rank0",str(rank),"--device","tpu","--actor-threads","2","--weight-deltas","--weight-codec","zstd","--trajectory-compression-level",str(plan.get("trajectory_compression_level",1))]
 token=bytes.fromhex((b/".bridge-token").read_text().strip());assert len(token)==32 and (b/".bridge-token").stat().st_mode&0o077==0
 pid=b/"collector.pid"
 if pid.is_file():
  live=Path("/proc")/pid.read_text().strip()/"cmdline"
  assert not(live.is_file() and any(a.startswith(os.fsencode(w)+b"/") and a.endswith(b"/remote_actors.py") for a in live.read_bytes().split(bytes(1))))
 assert os.getsid(0)==os.getpid()
 tmp=b/"collector.pid.pending";tmp.write_text(str(os.getpid())+"\n");os.replace(tmp,pid)
 release=plan.get("release_field") or read(w/"installed.json")["bundle"]
 stamp=b/".forestcraft-distributed-revision";tmp=stamp.with_suffix(".new");tmp.write_text(release+"\n");os.replace(tmp,stamp)
 save(w/"collector-start.json",dict(pid=os.getpid(),rank=rank,envs=plan["envs"],device="tpu",time=time.time(),boot=ready["boot"],
     release=release,config_sha256=sha(cfg),log_offset=(w/"collect.log").stat().st_size))
 os.chdir(b);os.execve(py,cmd,environment)
if __name__=="__main__":
 {"hardware":hardware,"setup":setup,"collect":collect}[sys.argv[1]]()
