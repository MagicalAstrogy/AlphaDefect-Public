"""Replay the exact two post-upgrade floor-33 incidents and retain the engine's terminal diagnostics."""
import argparse
import collections
import json
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(
    os.environ.get("FORESTCRAFT_PROJECT_ROOT") or Path(__file__).resolve().parents[5]
).expanduser().resolve()

d=Path(__file__).resolve().parent;w=d.parent
r=PROJECT_ROOT / "python/runs/forestcraft_colab"
ap=argparse.ArgumentParser()
ap.add_argument('--package',type=Path,default=w/'optimized-v2/extracted')
ap.add_argument('--dll',type=Path)
ap.add_argument('--versions',type=int,nargs='+')
ap.add_argument('--label',default='deployed')
arg=ap.parse_args()
pkg=arg.package.resolve();game=pkg/'game-v0.114.0'
arg.dll=arg.dll or game/'engine/Sts2Headless/bin/Release/net9.0/Sts2Headless.dll'
os.environ.update(STS2_DOTNET=str(pkg/'dotnet/dotnet'),STS2_GAME_DIR=str(game/'game/v0.114.0'),STS2_VOCAB=str(game/'engine/catalog/vocab.txt'),
 STS2_NO_DOWNSIDE_RELICS=str(game/'engine/catalog/no_downside_relics.txt'),OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
sys.path.insert(0,str(game/'python'))
from sts2env import Sts2Env
from sts2env.protocol import parse
dest=d/arg.label;dest.mkdir(exist_ok=True)
versions=set(arg.versions or (2095,2415))
rows=[x for l in (r/'stuck.jsonl').read_text().splitlines() if (x:=json.loads(l)).get('version') in versions and (arg.versions or x['floor']==33)]
assert {x['version'] for x in rows}==versions
result=[]
counts=collections.Counter(x['version'] for x in rows)
for i,x in enumerate(rows):
 stamp=str(x['version']) if counts[x['version']]==1 else f"{x['version']}-rank{x.get('rank','eval')}-{i}"
 log=dest/(stamp+'.log')
 with log.open('wb') as f,Sts2Env(arg.dll,log=f) as env:
  q=x['req'];recent=collections.deque(maxlen=9);error=None;o=None
  try:
   for idx,action in enumerate([*x['actions'],None]):
    env._proc.send(q);raw=env._proc.recv();o=parse(raw)
    if action is None or o.done or o.stuck or not 0<=int(action)<o.num_actions:break
    action=int(action);recent.append(dict(decision=int(o.decision),index=action,kind=int(o.cand_ints[action,0]),keys=o.cand_ints[action].tolist(),floor=o.floor,hp=o.hp))
    q={'op':'step','action':action}
  except Exception as e:
   if o is None:raise RuntimeError("Engine did not return its initial observation; see "+str(log)) from e
   error=str(e)[:500]
 messages=[]
 for l in log.read_text(errors='replace').splitlines():
  if l.startswith(('[error-detail]','[stuck-detail]')):
   meta=json.loads(l.split(' ',1)[1]);messages.append({k:v for k,v in meta.items() if k not in ('reset','actions')})
 rec=dict(version=x['version'],rank=x.get('rank'),log=log.name,seed=x['req'].get('seed') or x['req'].get('spec',{}).get('seed'),actions_expected=len(x['actions']),action_index=idx,mode=x['req'].get('mode'),stuck=bool(o.stuck),done=bool(o.done),
  decisions=o.num_actions,decision=int(o.decision),floor=o.floor,hp=o.hp,error=error,messages=messages,recent=list(recent))
 print(rec['version'],idx,o.floor,o.hp,o.stuck,[(k,str(v)[:240]) for m in messages for k,v in m.items()],flush=True);result.append(rec)
(dest/'result.json').write_text(json.dumps(result,indent=2,ensure_ascii=False)+'\n')
