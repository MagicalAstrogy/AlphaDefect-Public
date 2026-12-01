"""Verify the hardware-test kit and run the same production PPO kernel on one exclusive GPU."""
import fcntl
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import tarfile
import tempfile
import time
from pathlib import Path

w=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_text())
def sha(p):
    with p.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def put(p,x):
    t=p.with_suffix(".next");t.write_text(json.dumps(x,indent=2)+"\n");os.replace(t,p)

def main():
    assert Path("/proc/self/cgroup").read_text().strip()=="0::/"
    lock=(w/"benchmark.lock").open("a");fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    proof=read(w/"kit-proof.json");arc=w/"kit.tar"
    assert sha(arc)==proof["sha256"]
    payload=w/"payload"
    if not payload.exists():
        temp=Path(tempfile.mkdtemp(dir=w,prefix="payload-"))
        with tarfile.open(arc) as tf:
            assert set(tf.getnames())==set(proof["files"])|{"kit.json"}
            tf.extractall(temp,filter="data")
        for n,digest in proof["files"].items():assert sha(temp/n)==digest,n
        temp.rename(payload)
    else:
        for n,digest in proof["files"].items():assert sha(payload/n)==digest,n
    meta=read(payload/"kit.json");assert meta["files"]==proof["files"] and meta["cohort_sha256"]==proof["cohort_sha256"]
    release=w/"release"
    if not release.exists():
        temp=Path(tempfile.mkdtemp(dir=w,prefix="release-"))
        with tarfile.open(payload/"runtime.tar.gz") as tf:tf.extractall(temp,filter="data")
        for n,(digest,mode) in read(payload/"file-hashes.json").items():
            p=temp/n;assert sha(p)==digest and p.stat().st_mode&0o111==mode&0o111,n
        temp.rename(release)
    data=w/"batches";data.mkdir(exist_ok=True)
    with tarfile.open(payload/"v30-batches.tar.gz") as tf:
        assert set(tf.getnames())==set(meta["batches"]);tf.extractall(data,filter="data")
    for n,digest in meta["batches"].items():assert sha(data/n)==digest,n
    missing=[pkg for module,pkg in (("xxhash","xxhash"),("pynvml","nvidia-ml-py")) if importlib.util.find_spec(module) is None]
    if missing:subprocess.run([sys.executable,"-m","pip","install","--quiet","--disable-pip-version-check",*missing],check=True,timeout=180)
    import torch
    import pynvml
    assert torch.cuda.is_available() and int((torch.tensor(3,device="cuda")*2).cpu())==6
    pynvml.nvmlInit()
    hw=dict(torch=torch.__version__,device=torch.cuda.get_device_name(),gpu_bytes=pynvml.nvmlDeviceGetMemoryInfo(pynvml.nvmlDeviceGetHandleByIndex(0)).total,
            vcpu=os.cpu_count(),affinity_cpus=len(os.sched_getaffinity(0)),pid=os.getpid(),started=time.time())
    put(w/"runtime.json",hw)
    g=release/"game-v0.114.0";d=release/"dotnet";out=w/"timing.json"
    env=dict(os.environ,DOTNET_ROOT=str(d),STS2_DOTNET=str(d/"dotnet"),STS2_GAME_DIR=str(g/"game/v0.114.0"),STS2_VOCAB=str(g/"engine/catalog/vocab.txt"),
             STS2_NO_DOWNSIDE_RELICS=str(g/"engine/catalog/no_downside_relics.txt"),DOTNET_TieredPGO="1",DOTNET_EnableWriteXorExecute="0",
             OMP_NUM_THREADS="1",MKL_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",TORCHINDUCTOR_COMPILE_THREADS="2",TORCHINDUCTOR_CACHE_DIR=str(w/"inductor"))
    # Use a clean Python process for the benchmark so the setup's CUDA smoke context does not remain allocated.
    args=[sys.executable,"-I","-u",str(payload/"replay-native.py"),"--python-dir",str(g/"python"),"--checkpoint",str(payload/"checkpoint.pt"),
          "--batches",*[str(data/n) for n in sorted(meta["batches"])],"--output",str(out),"--batch-steps","16384","--epochs","3","--fixed-passes"]
    os.set_inheritable(lock.fileno(),True);os.execve(sys.executable,args,env)
if __name__=="__main__":
    main()
