import json,os,sys,time
from pathlib import Path

PROJECT_ROOT = Path(
    os.environ.get("FORESTCRAFT_PROJECT_ROOT") or Path(__file__).resolve().parents[5]
).expanduser().resolve()

d=Path(__file__).resolve().parent;w=d.parent/'native-profile';repo=PROJECT_ROOT
rt=d.parent/'native-incidents-late/release-room-rewards/extracted';p=rt/'game-v0.114.0'
os.environ.update(STS2_DOTNET=str(rt/'dotnet/dotnet'),STS2_GAME_DIR=str(p/'game/v0.114.0'),STS2_VOCAB=str(p/'engine/catalog/vocab.txt'),STS2_NO_DOWNSIDE_RELICS=str(p/'engine/catalog/no_downside_relics.txt'),OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
sys.path.insert(0,str(repo/'python'))
from sts2env import Sts2Env
from sts2rl.archetypes import FORESTCRAFT_ID,FORESTCRAFT_INITIAL_4
for tag,dll in [('before',p/'engine/Sts2Headless/bin/Release/net9.0/Sts2Headless.dll'),('after',w/'identity-reset/publish/Sts2Headless.dll')]:
 if not dll.exists():raise RuntimeError('No candidate binary')
 with (d/('snapshot-growth-'+tag+'.log')).open('wb') as f,Sts2Env(dll,log=f) as e:
  for i in range(33):
   o=e.reset_run(FORESTCRAFT_ID,10,'FOREST-IDENTITIES',archetypes=FORESTCRAFT_INITIAL_4)
   assert o.num_actions and not o.stuck
   if i in (0,1,2,4,8,16,32):
    snap=e.snapshot(0);e.drop(0)
    print(tag,i,snap['objects'],flush=True)
