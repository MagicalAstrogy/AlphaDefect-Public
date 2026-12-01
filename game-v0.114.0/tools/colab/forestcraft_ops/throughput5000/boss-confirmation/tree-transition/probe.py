"""Replay the observed Tree of Wonders failure and inspect the native combat transition."""
import gzip
import hashlib
import json
import os
from pathlib import Path
import sys

here=Path(__file__).resolve().parent
t=here.parents[1]
sys.path.insert(0,str(t/"pair-practice"))
from prepare import read, run, save, sha, tree
release=read(t/"arrow-release/g4-release.json")
image=tree("g4",release)
game=image/"game-v0.114.0"
native=game/"engine/Sts2Headless/bin/Release/net9.0/Sts2Headless.dll"
os.environ.update(STS2_GAME_DIR=str(game/"game/v0.114.0"),STS2_DOTNET=str(image/"dotnet/dotnet"),
                  STS2_VOCAB=str(game/"engine/catalog/vocab.txt"),STS2_NO_DOWNSIDE_RELICS=str(game/"engine/catalog/no_downside_relics.txt"),
                  DOTNET_TieredPGO="1",DOTNET_EnableWriteXorExecute="0")
sys.path.insert(0,str(game/"python"))
from sts2env import Sts2Env
from sts2env.protocol import parse


def observed():
    out=run/"performance_5000/learning-diagnostics/boss-potions"
    assert sha(out/"pairs.jsonl")==read(out/"result.json")["evidence"]
    row,=[r for l in (out/"pairs.jsonl").open() if (r:=json.loads(l))["greedy"]["stuck"]]
    bank=json.loads(gzip.decompress((run/"solver/act3-chain-training-tickets.json.gz").read_bytes()))
    spec,=[r["spec"] for r in bank if r["id"]==row["id"]]
    return dict(op="reset",mode="combat",spec=dict(spec,seed=row["seed"]),obs_format=30,privileged=False,loop_cut=True,stall_turns=25), row["greedy"]["actions"]


def replay(dll,tag):
    req,actions=observed()
    log=here/(tag+".log"); hashes=[]
    with log.open("w") as stream, Sts2Env(dll,log=stream) as env:
        env._proc.send(req);raw=env._proc.recv();o=parse(raw)
        for a in actions:
            assert not o.stuck and not o.done and 0<=a<o.num_actions
            hashes.append(hashlib.sha256(raw).hexdigest())
            env._proc.send(dict(op="step",action=a));raw=env._proc.recv();o=parse(raw)
    states=[json.loads(l.partition("] ")[2]) for l in log.open() if l.startswith("[arrow-state]")]
    return dict(native=sha(dll),prefix=hashlib.sha256("".join(hashes).encode()).hexdigest(),hp=o.hp,stage=int(o.header[23]),
                stuck=o.stuck,win=o.victory,done=o.done,won=o.combats_won,states=states)


if __name__=="__main__":
    a=replay(native,"stock")
    b=replay(here.parent/"arrow-branches/diagnostic/published/Sts2Headless.dll","diagnostic")
    assert a["prefix"]==b["prefix"] and a["hp"]==b["hp"]==73 and a["stuck"] and b["stuck"]
    save(here/"observed.json",dict(stock=a,diagnostic=b))
    print(b)
