"""Run the native package preflight, matched calibration, or real remote actors on the candidate."""
import argparse
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path


def read(path):
    return json.loads(path.read_text())


def save(path, data):
    temp=path.with_suffix(".pending")
    temp.write_text(json.dumps(data,indent=2)+"\n")
    os.replace(temp,path)


def runtime(release):
    game=release/"game-v0.114.0"
    dotnet=release/"dotnet"
    envs={"DOTNET_ROOT":dotnet,"STS2_DOTNET":dotnet/"dotnet","DOTNET_TieredPGO":"1","DOTNET_EnableWriteXorExecute":"0",
          "STS2_ENGINE":"csharp","STS2_GAME_DIR":game/"game/v0.114.0","STS2_VOCAB":game/"engine/catalog/vocab.txt",
          "STS2_NO_DOWNSIDE_RELICS":game/"engine/catalog/no_downside_relics.txt","OMP_NUM_THREADS":"1","OPENBLAS_NUM_THREADS":"1","MKL_NUM_THREADS":"1"}
    os.environ.update({k:str(v) for k,v in envs.items()})
    sys.path.insert(0,str(game/"python"))
    return game


def probe(release,rundown):
    from sts2env import Sts2Env
    from sts2rl.archetypes import FORESTCRAFT_ID,FORESTCRAFT_INITIAL_4
    game=Path(os.environ["STS2_GAME_DIR"])
    assert game==release/"game-v0.114.0/game/v0.114.0"
    base=game/"mods/STS2-RitsuLib"
    expected=base/"compat/0.114.0/STS2-RitsuLib.Runtime.dll"
    assert read(base/"mod_manifest.json")["version"]=="0.6.16+1"
    variants=read(base/"ritsulib-variants.manifest")
    assert [v["compatTarget"] for v in variants["variants"]]==["0.114.0"]
    with Sts2Env() as engine:
        o=engine.reset_run(FORESTCRAFT_ID,10,"FORESTHARDWARE",archetypes=FORESTCRAFT_INITIAL_4)
        frames=[int(o.header[0])]
        assert not o.stuck and o.num_actions>0
        proc=Path("/proc")/str(engine._proc.p.pid)
        assert os.fsencode("STS2_GAME_DIR="+str(game)) in (proc/"environ").read_bytes().split(bytes(1))
        assert any(l.endswith(" "+str(expected)) and l.split()[4]==str(expected.stat().st_ino) for l in (proc/"maps").read_text().splitlines())
        identity=json.loads(subprocess.check_output([os.environ["STS2_DOTNET"],str(rundown),proc.name],text=True,timeout=30))
        assert identity["identities"]==["STS2-RitsuLib.Runtime, Version=0.6.16.1, Culture=neutral, PublicKeyToken=null"]
        for i in range(12):
            if o.done:break
            o=engine.step(0);frames.append(int(o.header[0]));assert not o.stuck
        assert len(frames)>1 and set(frames)=={30}
    return dict(game_dir=str(game),library=identity["identities"][0],live_pid=identity["pid"],rundown_sha256=identity["sha256"],
                runtime_sha256=hashlib.sha256(expected.read_bytes()).hexdigest(),frames=len(frames),obs_format=30,seed="FORESTHARDWARE")


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("task",choices=["calibrate","collect"])
    ap.add_argument("--rank0",type=int)
    args=ap.parse_args()
    work=Path(__file__).resolve().parent;base=work.parent
    assert Path("/proc/self/cgroup").read_text().strip()=="0::/"
    release=work/"release";game=runtime(release)
    missing=[p for key,p in [("xxhash","xxhash"),("pynvml","nvidia-ml-py")] if importlib.util.find_spec(key) is None]
    if missing:
        subprocess.run([sys.executable,"-m","pip","install","--disable-pip-version-check","--quiet",*missing],check=True,timeout=150)
    import torch
    import psutil
    assert torch.cuda.is_available()
    # A real kernel verifies driver compatibility before starting a costly pilot.
    assert int((torch.tensor(2,device="cuda")*3).cpu())==6
    report=probe(release,work/"rundown"/"Rundown.dll")
    report.update(device=torch.cuda.get_device_name(0),torch=torch.__version__,num_cpus=psutil.cpu_count(),ram_bytes=psutil.virtual_memory().total)
    save(work/"preflight.json",report)
    config=work/"train-config.json"
    if args.task=="calibrate":
        cmd=[str(work/"calibrate-collector.py"),"--release",str(game),"--config",str(config),"--token-file",str(base/".bridge-token"),
             "--output",str(work/"pilot")]
    else:
        chosen=read(work/"pilot/calibration.json")["chosen"]
        assert args.rank0 is not None and 700<=args.rank0<797 and chosen["invalid_frames"]==0
        assert chosen["gpu_peak_bytes"]<19_000_000_000
        destination=base/"runs/collector";destination.mkdir(parents=True,exist_ok=True)
        cmd=[str(game/"tools/remote/remote_actors.py"),"--config",str(config),"--run-dir",str(destination),"--host","127.0.0.1",
             "--port","47321","--token-file",str(base/".bridge-token"),"--weight-deltas","--rank0",str(args.rank0),
             "--actors",str(chosen["actors"]),"--envs",str(chosen["envs_per_actor"]),"--actor-threads","2","--device",chosen["device"]]
    os.execv(sys.executable,[sys.executable,"-I","-u",*cmd])


if __name__=="__main__":
    main()
