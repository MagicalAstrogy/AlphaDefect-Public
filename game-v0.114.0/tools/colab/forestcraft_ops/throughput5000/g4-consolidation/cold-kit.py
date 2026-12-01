"""Rehearse the exact combined-machine restore with the native v30 engine and the preserved policy."""
import ast
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from provision import d,t,out,read,save

TRAINING_PYTHON = os.path.expanduser(os.environ.get("FORESTCRAFT_PYTHON") or sys.executable)

k=d/"kit";kit=read(k/"kit.json");meta=read(k/"index.json")
probe_source=(t/"cpu-profile/verify-identity-recovery.py").read_text()
tree=ast.parse(probe_source)
code,=[x.value.value for x in ast.walk(tree) if isinstance(x,ast.Assign) and any(isinstance(y,ast.Name) and y.id=="code" for y in x.targets) and isinstance(x.value,ast.Constant)]
with tempfile.TemporaryDirectory(dir=d,prefix="cold-test-") as tmp:
    b=Path(tmp)/"campaign"
    subprocess.run([sys.executable,str(k/"restore_tree.py"),str(k/"index.json"),kit["runtime.tar.gz"]["local"],str(k/"state.tar"),str(b)],check=True,timeout=200)
    pr=read(b/"recovery/profile.json");env=dict(os.environ,OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1",DOTNET_EnableWriteXorExecute="0",DOTNET_TieredPGO="1",DOTNET_ROOT=str(b/"dotnet"))
    for key in ("STS2_DOTNET","STS2_GAME_DIR","STS2_VOCAB","STS2_NO_DOWNSIDE_RELICS"):env[key]=str(b/Path(pr["env"][key]).relative_to("/content/sv_rl"))
    folder=b/meta["runtime_stage"]/"release/game-v0.114.0/python"
    proc=subprocess.run([TRAINING_PYTHON,"-I","-c",code,str(folder),str(b/"runs/forestcraft"),str(b/"memory-update/train-config.json")],
                        env=env,capture_output=True,timeout=130)
    if proc.returncode:raise RuntimeError(proc.stderr.decode(errors="replace")[-500:])
    result=json.loads(proc.stdout.decode().splitlines()[-1])
    assert result["version"]==kit["version"] and result["steps"]==kit["total_steps"]
    result.update(verified_files=read(b/"recovery/restored.json")["runtime"]["files"],checkpoint=meta["checkpoint_sha256"],archive=meta["archive_sha256"],compute="local CPU preflight")
    save(out/"cold-kit-preflight.json",result);print(result,flush=True)
