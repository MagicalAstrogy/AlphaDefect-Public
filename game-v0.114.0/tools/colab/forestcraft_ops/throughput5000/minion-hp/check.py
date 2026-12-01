"""Validate enemy HP in training labels and search using the accepted Forestcraft native simulator."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent/"arrow-release"))
from package_arrow import root,run,read,save,sha,tree

spec=read(here.parent/"arrow-release/g4-release.json")
img=tree("g4",spec);game=img/"game-v0.114.0"
test="python/tests/test_forestcraft_enemy_hp.py"
env=dict(os.environ,STS2_DLL=str(game/"engine/Sts2Headless/bin/Release/net9.0/Sts2Headless.dll"),STS2_DOTNET=str(img/"dotnet/dotnet"),
         STS2_GAME_DIR=str(game/"game/v0.114.0"),STS2_VOCAB=str(game/"engine/catalog/vocab.txt"),STS2_NO_DOWNSIDE_RELICS=str(game/"engine/catalog/no_downside_relics.txt"),
         DOTNET_TieredPGO="1",DOTNET_EnableWriteXorExecute="0",PYTHONPATH=str(root/"python"),OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1")


def check(tag,args,success=True):
    log=here/(tag+".log")
    with log.open("wb") as f:
        proc=subprocess.run([sys.executable,"-m","pytest","-p","no:cacheprovider","-q",*args],cwd=root,env=env,stdout=f,stderr=subprocess.STDOUT,timeout=1300)
    row=log.read_text().strip().splitlines()[-1]
    assert (proc.returncode==0)==success and ("passed" if success else "failed") in row,row
    print(tag,row,flush=True)
    return row


def main():
    if sys.argv[-1]=="reference":
        assert all(sha(root/n)==v for n,v in read(here/"before.json").items())
        check("reference",[test],False);return
    assert "1 failed" in (here/"reference.log").read_text()
    eval_test="python/tests/test_forestcraft.py::test_evaluator_commits_real_fixed_seed_results"
    if sys.argv[-1]=="remaining":
        for n in (*read(here/"before.json"),test):
            assert (root/n).stat().st_mtime < (here/"candidate.log").stat().st_mtime
        focused,evaluator,tests=[(here/(s+".log")).read_text().strip().splitlines()[-1] for s in ("candidate","evaluator","suite")]
    else:
        focused=check("candidate",[test])
        evaluator=check("evaluator",[eval_test])
        tests=check("suite",["python/tests","tools/remote/test_collector_relay.py","--deselect",eval_test])
    assert focused.startswith("1 passed") and tests.startswith("65 passed, 1 skipped") and evaluator.startswith("1 passed")
    other=check("tools",["tools/colab/test_sync_forestcraft.py","tools/test_value_probe.py","tools/test_sim_pimc.py"])
    assert other.startswith("13 passed")
    before=read(here/"before.json")
    proof=dict(native=spec["native"],bundle=spec["bundle"],before=before,after={n:sha(root/n) for n in before},
               test={test:sha(root/test)},actual_reference=read(here/"stock-frames.json"),reference=(here/"reference.log").read_text().strip().splitlines()[-1],
               focused=focused,public_tests=79,full_suite=[evaluator,tests,other],at=time.time())
    save(here/"verified.json",proof);save(run/"performance_5000/learning-diagnostics/minion-enemy-hp.json",proof)


if __name__=="__main__":main()
