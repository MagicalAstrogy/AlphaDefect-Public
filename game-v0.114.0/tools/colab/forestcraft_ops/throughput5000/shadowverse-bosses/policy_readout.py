"""Exercise an existing deployed policy through learner and TPU-shaped CPU batches."""
import os
import hashlib,json,sys,copy
from pathlib import Path
import numpy as np
import torch

PROJECT_ROOT = Path(
    os.environ.get("FORESTCRAFT_PROJECT_ROOT") or Path(__file__).resolve().parents[5]
).expanduser().resolve()

here=Path(__file__).resolve().parent
sys.path.insert(0,str(here/'candidate/python'))
from sts2rl.config import TrainConfig
from sts2rl.model import PolicyValueNet
from sts2rl.features import collate_ragged,Ragged
from sts2rl.tpu_actor import padded_batch
from sts2rl.archetypes import FORESTCRAFT_ID
from sts2env import Sts2Env
from sts2env.protocol import Zone,TokenKind
torch.set_num_threads(1)
run=PROJECT_ROOT / "python/runs/forestcraft_colab"
cfg=TrainConfig.from_args(['--config',str(run/'config.json')])
top=json.loads((run/'best/index.json').read_bytes())['best'][0]
path=run/'best'/top['file'];net=PolicyValueNet(cfg.model).eval()
net.load_state_dict(torch.load(path,map_location='cpu',mmap=True,weights_only=True),strict=True)
report=dict(version=top['version'],standard_wins=round(40*top['win_rate']),source_parameters=len(net.state_dict()),cases=[])
with torch.inference_mode(),(here/'policy-readout.log').open('w') as log,Sts2Env(here/'published/Sts2Headless.dll',log=log) as env:
 for row in json.loads((here/'exercise.json').read_bytes())['rows']:
  o=env.reset_combat(dict(character=FORESTCRAFT_ID,ascension=10,act=row['act'],encounter=row['name'],seed='PANEL-READOUT',shadowverse_bosses=True))
  held=(o.tok_ints[:,0]==TokenKind.CARD)&(o.tok_ints[:,2]==Zone.ENEMY)
  assert np.any(held)
  changed=copy.copy(o);changed.tok_feats=o.tok_feats.copy();changed.tok_feats[held,0]+=2
  b=collate_ragged(Ragged.from_obs([o,changed],np.array([0,0],dtype=np.int64)))
  logits,v,_,_=net.forward_all(b.to('cpu'))
  packed=net.forward_all(padded_batch(b,4).to('cpu')|{'padded_actor':True})
  k=o.num_actions
  assert torch.isfinite(logits[:,:k]).all() and torch.isfinite(v).all()
  torch.testing.assert_close(logits[:,:k],packed[0][:2,:k],rtol=1e-4,atol=1e-4)
  torch.testing.assert_close(v,packed[1][:2],rtol=1e-4,atol=1e-4)
  diff=float((logits[0,:k]-logits[1,:k]).abs().max());vd=float((v[0]-v[1]).abs().max())
  report['cases'].append(dict(encounter=row['name'],legal=k,visible_cards=int(held.sum()),max_logit_change=diff,value_change=vd))
assert all(z['max_logit_change']>0 for z in report['cases'])
(here/'policy-readout.json').write_text(json.dumps(report,indent=2));print(report['version'],len(report['cases']))
