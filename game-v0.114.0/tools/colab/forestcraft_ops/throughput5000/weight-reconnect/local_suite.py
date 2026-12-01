"""Check the local source with the deployed Forestcraft native and verify both codec recovery cases."""
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

from gce_client import here,t,m,read,record,bridge,test,design

plan=design()
rel=read(t/"macro-cuts/g4-release.json")
img=Path(rel["directory"])/"extracted"
game=img/"game-v0.114.0"
env=dict(os.environ,PYTHONPATH=str(m.root/"python"),STS2_DLL=str(game/"engine/Sts2Headless/bin/Release/net9.0/Sts2Headless.dll"),
         STS2_DOTNET=str(img/"dotnet/dotnet"),STS2_GAME_DIR=str(game/"game/v0.114.0"),STS2_VOCAB=str(game/"engine/catalog/vocab.txt"),
         STS2_NO_DOWNSIDE_RELICS=str(game/"engine/catalog/no_downside_relics.txt"),OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1",
         DOTNET_TieredPGO="1",DOTNET_EnableWriteXorExecute="0",PYTHONDONTWRITEBYTECODE="1")
focus="python/tests/test_forestcraft.py::test_evaluator_commits_real_fixed_seed_results"
groups=[[focus],["python/tests","tools/remote/test_collector_relay.py","tools/colab/test_sync_forestcraft.py",
                 "tools/test_value_probe.py","tools/test_sim_pimc.py","--deselect",focus]]
summaries=[]
for i,group in enumerate(groups):
    log=here/f"complete-suite-{i}.log"
    with log.open("wb") as f:
        subprocess.run([sys.executable,"-m","pytest","-q","-p","no:cacheprovider",*group],cwd=m.root,env=env,
                       stdout=f,stderr=subprocess.STDOUT,check=True,timeout=750)
    summaries.append(log.read_text().strip().splitlines()[-1])
passed=sum(int(re.search(r"(\d+) passed",line)[1]) for line in summaries)
assert passed==read(t/"macro-cuts/public-suite.json")["passed"]+2
record("local-verified",dict(bridge=m.sha(m.root/bridge),source_before=plan["old_bridge"],test=m.sha(m.root/test),
                             native=m.sha(Path(env["STS2_DLL"])),passed=passed,summaries=summaries,at=time.time()))
