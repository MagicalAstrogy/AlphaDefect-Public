"""Replay the same field action under the stock noninteractive and interactive executor branches."""
import hashlib
import json
import os
from pathlib import Path
import resource
import sys
import time

PROJECT_ROOT = Path(
    os.environ.get("FORESTCRAFT_PROJECT_ROOT") or Path(__file__).resolve().parents[6]
).expanduser().resolve()

here=Path(__file__).resolve().parent
t=here.parents[1]
image=t/"native-85dcb701efcd/extracted"
game=image/"game-v0.114.0"
os.environ.update(STS2_GAME_DIR=str(game/"game/v0.114.0"),STS2_DOTNET=str(image/"dotnet/dotnet"),
                  STS2_VOCAB=str(game/"engine/catalog/vocab.txt"),DOTNET_EnableWriteXorExecute="0",DOTNET_TieredPGO="1")
sys.path.insert(0,str(game/"python"))
from sts2env import Sts2Env
from sts2env.protocol import ActionKind,parse

dll=here/"trace/engine/Sts2Headless/bin/Release/net9.0/Sts2Headless.dll"
run=PROJECT_ROOT / "python/runs/forestcraft_colab"
resource.setrlimit(resource.RLIMIT_CORE,(0,0))


def trace(row,mode):
    log=here/f"{row['version']}-{mode}.log"
    receipt=dict(version=row["version"],mode=mode)
    digest=hashlib.sha256()
    with log.open("wb") as output,Sts2Env(dll,log=output) as engine:
        p=engine._proc
        p.send(row["req"]);raw=p.recv()
        for index,action in enumerate(row["actions"]):
            obs=parse(raw)
            assert not obs.done and not obs.stuck and 0<=action<obs.num_actions
            digest.update(raw)
            req=dict(op="step",action=action)
            if index+1==len(row["actions"]):
                req["fault_reference"]=mode
                receipt.update(actions=index+1,before_kind=int(obs.cand_ints[action,0]),before_hp=int(obs.hp),before_floor=int(obs.floor),
                               prefix=digest.hexdigest())
            p.send(req)
            try:
                raw=p.recv()
            except Exception as e:
                receipt["read_error"]=str(e)[:220]
                break
        else:
            obs=parse(raw);later=[]
            receipt["after"]=dict(stuck=obs.stuck,done=obs.done,hp=int(obs.hp),floor=int(obs.floor),legal=obs.num_actions,
                                  kinds=sorted(set(map(int,obs.cand_ints[:,0]))))
            for _ in range(10):
                if obs.done or obs.stuck or not obs.num_actions:break
                ends=[i for i,ci in enumerate(obs.cand_ints) if ci[0]==ActionKind.END_TURN]
                action=ends[0] if ends else 0
                kind=int(obs.cand_ints[action,0])
                p.send(dict(op="step",action=action));obs=parse(p.recv())
                later.append(dict(action=action,kind=kind,stuck=obs.stuck,done=obs.done,hp=int(obs.hp),floor=int(obs.floor),legal=obs.num_actions))
            receipt["following"]=later
    receipt["native"]=[json.loads(l[len("[fault-reference] "):]) for l in log.read_text(errors="replace").splitlines() if l.startswith("[fault-reference] ")]
    return receipt


if __name__=="__main__":
    rows=[json.loads(l) for l in (run/"stuck.jsonl").open() if l.strip()]
    for number in map(int,sys.argv[1:]):
        row=next(r for r in rows if r["version"]==number and r.get("reason")=="引擎判卡住")
        pair=[trace(row,mode) for mode in ("baseline","retail")]
        assert pair[0]["prefix"]==pair[1]["prefix"]
        (here/f"compare-{number}.json").write_text(json.dumps(pair,indent=2,ensure_ascii=False)+"\n")
        print(number,[(p.get("after"),p.get("read_error"),p.get("native")) for p in pair],flush=True)
