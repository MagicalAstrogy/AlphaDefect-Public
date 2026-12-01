"""Follow the native reward and map interfaces after the recorded last card-selection action."""
import argparse
import json
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(
    os.environ.get("FORESTCRAFT_PROJECT_ROOT") or Path(__file__).resolve().parents[5]
).expanduser().resolve()

d=Path(__file__).resolve().parent;c=d.parents[1];root=PROJECT_ROOT
ap=argparse.ArgumentParser();ap.add_argument("--dll",type=Path,default=root/"engine/Sts2Headless/bin/Release/net9.0/Sts2Headless.dll")
ap.add_argument("--out",type=Path,default=d/"eval3273-follow.json");options=ap.parse_args()
pkg=c/"throughput5000/cpu-profile/release-identity/extracted";game=pkg/"game-v0.114.0"
os.environ.update(STS2_DOTNET=str(pkg/"dotnet/dotnet"),STS2_GAME_DIR=str(game/"game/v0.114.0"),STS2_VOCAB=str(game/"engine/catalog/vocab.txt"),STS2_NO_DOWNSIDE_RELICS=str(game/"engine/catalog/no_downside_relics.txt"))
sys.path.insert(0,str(root/"python"));from sts2env import Sts2Env
from sts2env.protocol import ActionKind as A,parse
rows=[json.loads(l) for l in (root/"python/runs/forestcraft_colab/stuck.jsonl").open() if l.endswith("\n")]
x=next(v for v in rows if v.get("version")==3273 and v["req"]["seed"]=="EVAL002")
def state(o):
 return dict(floor=o.floor,act=o.act,hp=o.hp,decision=int(o.decision),actions=o.cand_ints[:,0].tolist(),labels=o.labels,
             in_combat=bool(o.in_combat),done=bool(o.done),win=bool(o.victory),stuck=bool(o.stuck),fights_won=int(o.header[12]))
with options.out.with_suffix(".stderr").open("wb") as log,Sts2Env(options.dll,labels=True,log=log) as env:
 req=dict(x["req"],labels=True,replay=x["actions"][:-1]);env._proc.send(req);o=parse(env._proc.recv());states=[state(o)]
 action=x["actions"][-1];assert not o.stuck and 0<=action<o.num_actions
 o=env.step(action);states.append(state(o))
 for _ in range(4):
  if o.done or o.stuck or o.in_combat:break
  choices=[i for i,v in enumerate(o.cand_ints[:,0]) if int(v)==A.LEAVE]
  if len(choices)!=1:
   if o.num_actions!=1:break
   choices=[0]
  o=env.step(choices[0]);states.append(state(o))
options.out.write_text(json.dumps(states,indent=2,ensure_ascii=False)+"\n")
print([{k:v for k,v in row.items() if k not in ("actions","labels")} for row in states],flush=True)
