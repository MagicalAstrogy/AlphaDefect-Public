"""Read native state at the last action of the restored Forestcraft reward incident."""
import json
import os
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(
    os.environ.get("FORESTCRAFT_PROJECT_ROOT") or Path(__file__).resolve().parents[5]
).expanduser().resolve()

here=Path(__file__).resolve().parent;t=here.parent;req_version=12931
release=json.loads((t/'checkpoint-io/g4-release.json').read_text())
image=Path(release['directory'])/'extracted';game=image/'game-v0.114.0';run=PROJECT_ROOT / "python/runs/forestcraft_colab"
os.environ.update(STS2_DOTNET=str(image/'dotnet/dotnet'),STS2_DLL=str(game/'engine/Sts2Headless/bin/Release/net9.0/Sts2Headless.dll'),
  STS2_GAME_DIR=str(game/'game/v0.114.0'),STS2_VOCAB=str(game/'engine/catalog/vocab.txt'),DOTNET_EnableWriteXorExecute='0',DOTNET_TieredPGO='1')
sys.path.insert(0,str(game/'python'))
from sts2env import Sts2Env
from sts2env.protocol import parse
case=next(q for l in (run/'stuck.jsonl').read_text().splitlines() if (q:=json.loads(l)).get('version')==req_version and q['req'].get('seed')=='R4_935476563403')
with (here/'calamity-inspection.log').open('wb') as log,Sts2Env(log=log) as env:
    p=env._proc;p.send(dict(**case['req'],op='reset') if 'op' not in case['req'] else case['req']);o=parse(p.recv());rows=[]
    for i in range(len(case['actions'])+1):
        if i>=len(case['actions'])-2:
            p.send({'op':'state'});state=json.loads(p.recv());rows.append(dict(step=i,seed=case['req']['seed'],header=o.header.tolist(),state=state))
        if i<len(case['actions']):
            a=case['actions'][i];assert 0<=a<o.num_actions;o=env.step(a)
    assert rows[-1]['step']==172 and o.stuck
f=here/'calamity-state.json';f.write_text(json.dumps(dict(native=release['native'],rows=rows,at=time.time()),indent=2))
for r in rows:
    s=r['state'];print(r['step'],{k:s[k] for k in ('decision','in_combat','over','won','room','encounter','turn') if k in s},r['header'][4:14],flush=True)
