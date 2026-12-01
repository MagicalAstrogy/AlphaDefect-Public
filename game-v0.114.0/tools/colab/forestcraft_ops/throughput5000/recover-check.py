"""Exercise a real post-rollout generation on a clean local disk without changing a live job."""
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

w=Path(__file__).resolve().parent;c=w.parent;r=c/"recover-primary"
sys.path.insert(0,str(c/"ritsu-06161"))
from stage import root,remote,save

out=root/"python/runs/forestcraft_colab/performance_5000"
native=c/"local-tools/forest-rl-venv/bin/python"
label=sys.argv[1] if len(sys.argv)>1 else "candidate2"
assert label in ("candidate2","candidate3")
stage="optimized-v"+label[-1]
release_evidence="ppo_compile" if label=="candidate2" else "ppo_compile_tail"
def load(p):return json.loads(p.read_text())
def sha(p):
    with p.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()

while True:
    state=json.loads(remote("sv-elf","label="+repr(label)+"\nfrom pathlib import Path;import json\nb=Path('/content/sv_rl');w=b/'throughput5000'/label;r=b/'runs/forestcraft';p=(b/'forestcraft-job.pid').read_text().strip();print(json.dumps(dict(pid=p,live=Path('/proc',p,'cmdline').is_file(),failed=(w/'validation-failed').exists(),v=json.loads((r/'status.json').read_text())['version'],start=json.loads((w/'learner-switch.json').read_text())['version'])))"))
    assert state["live"] and not state["failed"]
    if state["v"]>=state["start"]+5:break
    time.sleep(7)
if state["v"]>state["start"]+9:
    while not (out/(label+"-window.json")).is_file():
        state=json.loads(remote("sv-elf","from pathlib import Path;import json\nb=Path('/content/sv_rl');p=(b/'forestcraft-job.pid').read_text().strip();print(json.dumps({'pid':p,'live':Path('/proc',p,'cmdline').is_file()}))"))
        assert state["live"];time.sleep(35)
subprocess.run(["python3",str(root/"tools/colab/sync_forestcraft.py"),"--control-socket",str(c/"sv-elf.sock"),"--force-checkpoint"],check=True)
subprocess.run([str(native),str(c/"freeze-recovery.py")],check=True)
subprocess.run(["python3",str(r/"prepare.py")],check=True)
idx=load(r/"index.json")
assert idx["runtime_stage"]=="throughput5000/"+stage and idx["version"]>load(out.parent/release_evidence/"switch.json")["version"]
with tempfile.TemporaryDirectory(dir=w,prefix="restore-") as td:
    dest=Path(td)/"campaign"
    subprocess.run(["python3",str(r/"restore_tree.py"),str(r/"index.json"),str(w/stage/"forestcraft-ppo.tar.gz"),str(r/"state.tar"),str(dest)],check=True)
    profile=load(dest/"recovery/profile.json")
    rel=lambda x:dest/Path(x).relative_to("/content/sv_rl")
    entry=rel(profile["argv"][3]);game=rel(profile["env"]["STS2_GAME_DIR"])
    assert entry.is_file() and game.is_dir()
    assert game.samefile(entry.parent.parent/"game/v0.114.0")
    code="""
from pathlib import Path
import os,sys,json,torch
sys.path.insert(0,sys.argv[1])
from sts2rl.config import TrainConfig
from sts2rl.model import PolicyValueNet
from sts2rl.archetypes import FORESTCRAFT_ID,FORESTCRAFT_INITIAL_4
from sts2env import Sts2Env
ck=torch.load(sys.argv[2],map_location='cpu',weights_only=False,mmap=True)
cfg=TrainConfig.from_args(['--config',sys.argv[3]])
net=PolicyValueNet(cfg.model);net.load_state_dict(ck['state'],strict=True);assert ck['opt']['state'] and ck['ema'] and ck['obs_format']==30
assert cfg.full_card_pool and cfg.nostalgic_cards and cfg.rolling_archetypes
with Sts2Env() as e:
 s=e.reset_run(FORESTCRAFT_ID,10,'RECOVERY-FOREST',archetypes=FORESTCRAFT_INITIAL_4,oracle=True)
 assert not s.stuck and s.num_actions>0 and s.header[0]==30
print(json.dumps(dict(version=ck['version'],steps=ck['total_steps'],parameters=sum(v.numel() for v in net.parameters()),optimizer_entries=len(ck['opt']['state']),ema=len(ck['ema']),observation=int(s.header[0]))))
"""
    env=dict(os.environ,STS2_DOTNET=str(dest/"dotnet/dotnet"),STS2_GAME_DIR=str(game),OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1",OMP_NUM_THREADS="1")
    proc=subprocess.run([str(native),"-I","-c",code,str(entry.parent),str(dest/"runs/forestcraft/latest.pt"),str(dest/"memory-update/train-config.json")],env=env,capture_output=True,timeout=120)
    if proc.returncode:raise RuntimeError(proc.stderr.decode()[-900:])
    proof=json.loads(proc.stdout.decode().splitlines()[-1])
    assert proof["version"]==idx["version"] and proof["steps"]==idx["total_steps"]
    proof.update(runtime=idx["archive_sha256"],checkpoint=idx["checkpoint_sha256"],
                 native_game_alias=idx["native_game_alias"],files=load(dest/"recovery/restored.json")["runtime"]["files"])
    save(out/("cold-recovery.json" if label=="candidate2" else "cold-recovery-v3.json"),proof)
    print(proof,flush=True)
