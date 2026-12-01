"""Prepare the same-zone G4 and verify exact production artifacts while the incumbent is still training."""
import fcntl
import json
import subprocess
import sys
import time
from pathlib import Path
from guest import identify,call,transfer,c,sha
from locate import t,here,read,record,save,ident,leader,active,gpu_candidate
def current_source():
    sys.path.insert(0,str(t/"finite-continuation"))
    from package_limit import incumbent
    start, release = incumbent()
    owner=read(c/"campaign-ownership.json")
    assert owner["learner_session"]==leader and owner["colab"][leader]["boot"]==start["boot"]
    return start,release

def main():
    with (here/"primary-stage.lock").open("a") as lock, (here/"runtime-handoff.lock").open("a") as handoff:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        while not (here/"matched-g4.json").is_file():
            time.sleep(12)
        # Pin the learner after any already-started native checkpoint handoff finishes.
        updates = [t/"saved-property-registration", t/"shadowverse-bosses", t/"boss-panel-parity", t/"alberta-action", t/"alberta-additional-hooks", t/"fragrantwood-selection"]
        while True:
            fcntl.flock(handoff, fcntl.LOCK_EX)
            if all(not (update/"roll-claim.json").is_file() or (update/"g4-cold-restore.json").is_file() for update in updates):
                break
            fcntl.flock(handoff, fcntl.LOCK_UN)
            time.sleep(10)
        allocation=read(here/"matched-g4.json")
        target=identify(gpu_candidate,allocation,collector=False)
        collector_name=allocation.get("matched_collector",active)
        expected=ident(collector_name)
        target_zone=target.get("metadata_zone") or target["zone_from_backend"]
        peer_zone=expected["zone_from_backend"] or allocation.get("confirmed_zones",[None,None])[1]
        assert target["region"]==expected["region"] and target_zone and target_zone==peer_zone
        incumbent,release=current_source()
        assert target["boot"]!=incumbent["boot"]
        package=Path(release["directory"])
        source={ "runtime.tar.gz":package/release["source_archive"], "restore_tree.py":c/"recover-primary/restore_tree.py",
                 "resource_guard.py":t/"lycoris-rewards/resource_guard.py" }
        assert sha(source["runtime.tar.gz"])==incumbent["release"]==release["bundle"]
        for n,p in source.items():transfer(target,n,p)
        ready=call(target,r"""
import importlib.util,tarfile,tempfile
for module,dist in (("xxhash","xxhash==4.0.2"),("pynvml","nvidia-ml-py"),("psutil","psutil")):
 if importlib.util.find_spec(module) is None:subprocess.run([sys.executable,"-m","pip","-q","install",dist],check=True,timeout=190)
if not shutil.which("numactl"):
 env=dict(os.environ,DEBIAN_FRONTEND="noninteractive")
 cmd=["apt-get","-o","Acquire::Retries=2","-y","--no-install-recommends","install","numactl"]
 rc=subprocess.run(cmd,env=env,capture_output=True,timeout=130).returncode
 if rc:
  subprocess.run(["apt-get","update","-qq"],env=env,check=True,timeout=200)
  subprocess.run(cmd,env=env,check=True,timeout=200)
assert sha(w/"runtime.tar.gz")==bundle
rt=w/("runtime-probe-"+bundle[:16])
if not rt.exists():
 tmp=Path(tempfile.mkdtemp(prefix="runtime-",dir=w))
 try:
  with tarfile.open(w/"runtime.tar.gz") as tf:tf.extractall(tmp,filter="data")
  os.rename(tmp,rt)
 finally:
  if tmp.exists():shutil.rmtree(tmp)
assert sha(rt/"game-v0.114.0/engine/Sts2Headless/bin/Release/net9.0/Sts2Headless.dll")==native
sys.path.insert(0,str(rt/"game-v0.114.0/python"))
import torch
from sts2rl.train import _limit_cuda_memory
budget=_limit_cuda_memory(torch.device("cuda"),8192)
assert budget==8192*2**20 and torch.ones(1,device="cuda").item()==1 and "RTX PRO 6000" in torch.cuda.get_device_name()
base=rt/"game-v0.114.0/game/v0.114.0/mods/STS2-RitsuLib"
file=base/"compat/0.114.0/STS2-RitsuLib.Runtime.dll"
assert sha(file)==ritsu
cfg=rt/config
assert sha(cfg)==config_sha
print(json.dumps(dict(cuda=torch.version.cuda,torch=torch.__version__,gpu=torch.cuda.get_device_name(),budget=budget,
 boot=expected_boot,bundle=bundle,native=native,ritsu=ritsu,config=config_sha,at=time.time())))
""",timeout=650,bundle=release["bundle"],native=release["native"],ritsu=read(t/"closed-hand/gce-admission.json")["ritsu"],
                  config=release["config_member"],config_sha=release["config_sha"])
        record("g4-staged",dict(ready,peer=expected["endpoint_sha"],peer_session=collector_name,source=incumbent,release_spec=release,
                 same_region=target["region"],matching_backend_zone=target["label"]))
if __name__=="__main__":main()
