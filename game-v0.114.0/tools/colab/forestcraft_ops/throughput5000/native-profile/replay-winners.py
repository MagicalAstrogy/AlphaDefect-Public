"""Replay saved decisions from actual native EMA victories and measure the headless server in isolation."""
import argparse
import gzip
import hashlib
import json
import os
import re
import struct
import sys
import time
from pathlib import Path


def main():
    w=Path(__file__).resolve().parents[1]
    ap=argparse.ArgumentParser();ap.add_argument("--release",type=Path,default=w/"optimized-v2/extracted")
    ap.add_argument("--dll",type=Path);ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--passes",type=int,default=2);args=ap.parse_args()
    game=args.release/"game-v0.114.0";dotnet=args.release/"dotnet"
    os.environ.update(STS2_TIMING="1",STS2_DOTNET=str(dotnet/"dotnet"),STS2_GAME_DIR=str(game/"game/v0.114.0"),
                      STS2_VOCAB=str(game/"engine/catalog/vocab.txt"),STS2_NO_DOWNSIDE_RELICS=str(game/"engine/catalog/no_downside_relics.txt"))
    sys.path.insert(0,str(game/"python"))
    from sts2env import Sts2Env
    from sts2env.protocol import parse
    from sts2rl.config import TrainConfig
    source=w/"quality-backups/native-winning-replays";manifest=json.loads((source/"manifest.json").read_text())
    archive=w/"quality-backups";args.out.mkdir(parents=True,exist_ok=True)
    dll=args.dll or game/"engine/Sts2Headless/bin/Release/net9.0/Sts2Headless.dll"
    baselines={};runs=[]
    for iteration in range(args.passes):
        log=args.out/f"pass-{iteration}.log";all_games=[]
        initial_cpu=os.times();python_start=time.process_time()
        with log.open("wb") as f,Sts2Env(dll,log=f) as env:
            for n,receipt in manifest.items():
                data=(source/n).read_bytes();assert hashlib.sha256(data).hexdigest()==receipt["sha256"]
                header,*steps=[json.loads(l) for l in gzip.decompress(data).splitlines()]
                case=n.split("/")[0]
                cfg=TrainConfig.from_args(["--config",str(archive/(case+"-evidence")/"exam-config.json")])
                req=dict(op="reset",mode="run",character=cfg.character,ascension=10,seed=header["seed"],snapshots=True,
                         route_summary=cfg.route_summary,archetypes=cfg.active_archetypes,**cfg.cut_flags(evaluating=True))
                if cfg.manual_gold_start is not None and header["version"]>=cfg.manual_gold_start+cfg.manual_gold_span:req["auto_gold"]=False
                digest=hashlib.sha256();wire=0;begin=time.monotonic();formats=set()
                for step in [*steps,None]:
                    env._proc.send(req);raw=env._proc.recv();o=parse(raw);formats.add(int(o.header[0]))
                    digest.update(struct.pack("<Q",len(raw)));digest.update(raw);wire+=len(raw)
                    if step is None:
                        assert o.done and o.victory and not o.stuck and o.floor==header["floor"]
                    else:
                        assert not o.done and not o.stuck and int(o.decision)==step["d"] and 0<=step["a"]<o.num_actions
                        req=dict(op="step",action=step["a"])
                assert formats=={30}
                signature=digest.hexdigest()
                if n in baselines:assert signature==baselines[n],(n,"Frame mismatch on a later pass")
                baselines[n]=signature
                all_games.append(dict(seed=header["seed"],phase=case,version=header["version"],decisions=len(steps),floor=int(o.floor),
                                      victory=bool(o.victory),frame_sha256=signature,wire_bytes=wire,wall_seconds=time.monotonic()-begin))
        readings={}
        for line in log.read_text(errors="replace").splitlines():
            m=re.search(r"\[timing\]\s+(\w+)\s+(\d+)\s+次\s+平均 ([\d.]+) ms\s+共 ([\d.]+) s",line)
            if m:readings[m[1]]=dict(count=int(m[2]),mean_ms=float(m[3]),overall_seconds=float(m[4]))
        assert "step" in readings and "encode" in readings and readings["step"]["count"]==sum(g["decisions"] for g in all_games)
        final_cpu=os.times()
        runs.append(dict(iteration=iteration,games=all_games,server=readings,python_cpu_seconds=time.process_time()-python_start,
                         engine_cpu_seconds=(final_cpu.children_user-initial_cpu.children_user)+(final_cpu.children_system-initial_cpu.children_system)))
    result=dict(runtime_dll_sha256=hashlib.sha256(dll.read_bytes()).hexdigest(),runs=runs)
    dest=args.out/"result.json";temp=dest.with_suffix(".pending");temp.write_text(json.dumps(result,indent=2)+"\n");os.replace(temp,dest)
    print([(g["seed"],g["decisions"],g["floor"]) for g in runs[-1]["games"]],runs[-1]["server"],flush=True)


if __name__=="__main__":
    main()
