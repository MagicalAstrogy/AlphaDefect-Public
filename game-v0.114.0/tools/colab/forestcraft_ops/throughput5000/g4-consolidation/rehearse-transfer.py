"""Exercise the G4 handoff installer and launch profile on an actual newer frozen checkpoint locally."""
import ast
import fcntl
import hashlib
import importlib
import io
import json
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
from pathlib import Path

from controller import c,d,out,read,root,save

TRAINING_PYTHON = os.path.expanduser(os.environ.get("FORESTCRAFT_PYTHON") or sys.executable)

def sha(path):
    with path.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()

def main():
    m=importlib.import_module("canonical-handoff-job");kit=read(d/"kit/kit.json");release=read(d/"production-runtime.json")
    generations=root/"python/runs/.forestcraft_recovery";src=(generations/"current").resolve()
    with (generations/".freeze.lock").open("a") as lock,tempfile.TemporaryDirectory(dir=d,prefix="dry-handoff-") as td:
        fcntl.flock(lock,fcntl.LOCK_SH);src=(generations/"current").resolve()
        temp=Path(td);m.b=temp/"base";m.w=temp/"transfer";m.w.mkdir()
        subprocess.run([sys.executable,str(d/"kit/restore_tree.py"),str(d/"kit/index.json"),kit["runtime.tar.gz"]["local"],
                        str(d/"kit/state.tar"),str(m.b)],check=True,timeout=155,stdout=subprocess.DEVNULL)
        m.work=m.b/release["runtime_stage"];m.work.mkdir(parents=True,exist_ok=True)
        (m.work/"release").symlink_to(Path(release["directory"])/"extracted",target_is_directory=True)
        save(m.work/"manifest.json",release["manifest"])
        cfgfile=m.b/"memory-update/train-config.json";cfg=read(cfgfile);cfg["bridge_token_file"]=str(m.b/".bridge-token");save(cfgfile,cfg)
        baseline=read(src/"recovery.json");actual=src/"forestcraft"
        proof=dict(version=baseline["version"],total_steps=baseline["total_steps"],sha256=baseline["sha256"],boot="test-source",pid=0,
                   model=163,optimizer=124,muon=38,ema=162,obs_format=30,course=read(actual/"archetypes_state.json"),last_eval=m.tail(actual/"eval.jsonl")["version"])
        req=dict(history="test-history",source_boot=proof["boot"],target_boot="test-target",cfg_sha=sha(cfgfile),pilot_checkpoint=kit["checkpoint_sha256"],
                 shape=[8,30],cpu_ranks=[6,7],reserve_cores=4,gpu="RTX PRO 6000",native_sha=kit["native_sha256"],
                 runtime_stage=release["runtime_stage"],release=release["manifest"]["bundle"])
        hist=m.w/"migration-history"/req["history"];(hist/"objects").mkdir(parents=True);save(hist/"receipt.json",dict(tag=req["history"]))
        values={};members={}
        for name in ("latest.pt","log.jsonl","eval.jsonl","archetypes_state.json","status.json","config.json"):
            file=actual/name;h=sha(file);storage="prepositioned" if name=="config.json" else "payload"
            values[name]=dict(sha256=h,bytes=file.stat().st_size,storage=storage)
            if storage=="prepositioned":shutil.copyfile(file,hist/"objects"/h)
            else:members[h]=file
        arc=m.w/"test-generation.tar.gz"
        with tarfile.open(arc,"w:gz",compresslevel=1) as tf:
            for h,path in members.items():tf.add(path,arcname="objects/"+h,recursive=False)
            raw=json.dumps(dict(proof=proof,files=values,config_sha=req["cfg_sha"],history=req["history"])).encode()
            info=tarfile.TarInfo("run-index.json");info.size=len(raw);tf.addfile(info,io.BytesIO(raw))
        trans=dict(version=proof["version"],sha256=sha(arc),checkpoint=proof["sha256"],bytes=arc.stat().st_size,filename=arc.name)
        save(m.w/"source-ready.json",trans)
        shutil.copyfile(c/"recover-primary/resume.py",m.w/"canonical-resume.py");shutil.copyfile(d/"g4-gpu-sampler.py",m.w/"canonical-gpu-sampler.py")
        applied=m.install_run(req,trans);profile=m.setup(req,applied);cc=read(cfgfile)
        assert profile["config_sha256"]==sha(cfgfile) and (cc["actors"],cc["envs_per_actor"],cc["local_cpu_actors"])==(8,30,2)
        assert profile["reserved_physical_cores"]==4 and Path(profile["argv"][3]).is_file() and Path(profile["argv"][4]).is_file()
        source=(d.parent/"cpu-profile/verify-identity-recovery.py").read_text()
        code,=[n.value.value for n in ast.walk(ast.parse(source)) if isinstance(n,ast.Assign) and any(isinstance(k,ast.Name) and k.id=="code" for k in n.targets) and isinstance(n.value,ast.Constant)]
        rt=m.work/"release";game=rt/"game-v0.114.0"
        env=dict(os.environ,STS2_DOTNET=str(rt/"dotnet/dotnet"),STS2_GAME_DIR=str(game/"game/v0.114.0"),STS2_VOCAB=str(game/"engine/catalog/vocab.txt"),
                 STS2_NO_DOWNSIDE_RELICS=str(game/"engine/catalog/no_downside_relics.txt"),DOTNET_TieredPGO="1",DOTNET_EnableWriteXorExecute="0",
                 OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1")
        tested=subprocess.run([TRAINING_PYTHON,"-I","-c",code,str(game/"python"),str(m.b/"runs/forestcraft"),str(cfgfile)],env=env,capture_output=True,timeout=150)
        if tested.returncode:raise RuntimeError(tested.stderr.decode(errors="replace")[-600:])
        v=json.loads(tested.stdout.decode().splitlines()[-1]);assert v["version"]==proof["version"] and v["v30_frames"]==13
        save(out/"handoff-rehearsal.json",dict(actual=v,checkpoint=proof["sha256"],full_runtime=req["release"],test_profile=[8,30,2,4],
             prepositioned=1,restored_on="local CPU",at=time.time()))
        print(v)

if __name__=="__main__":main()
