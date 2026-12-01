import sys,json
from probe_root import here,project,dll
sys.path.insert(0,str(project/'tools'))
import numpy as np
import sim_pimc as sim
from sts2env.env import Sts2Env
from sts2env.protocol import ActionKind as A, TokenKind, Zone, parse
before=here/'allied-targets.raw';after=here/'allied-damage.raw'
if not after.is_file():
 with Sts2Env(labels=True,dll=dll) as env:
  deck=['KAGEMITSU_ENDURING_WARRIOR']*2+['RETURNING_SLASH','FOREST_ATTACK']
  spec=dict(character='SHADOWVERSEBYDMOD_CHARACTER_FORESTCRAFT_CHARACTER',seed='CHECK1',ascension=0,act=0,encounter='THE_KIN_BOSS',
            archetypes=['combo','fairy','evolution','unkilling'],deck=[dict(id='SHADOWVERSEBYDMOD_CARD_'+s) for s in deck],relics=['LANTERN'])
  o=env.reset_combat(spec)
  def use(label):
   global o
   idx=next(i for i,x in enumerate(o.labels) if o.cand_ints[i,0]==A.PLAY_CARD and label in x)
   env._proc.send(dict(op='step',action=idx));raw=env._proc.recv();o=parse(raw);return raw
  use('KAGEMITSU_ENDURING_WARRIOR');before.write_bytes(use('KAGEMITSU_ENDURING_WARRIOR'));after.write_bytes(use('FOREST_ATTACK'))
o=parse(before.read_bytes());pair=[]
for i,c in enumerate(o.cand_ints):
 t=int(c[2])
 if 'RETURNING_SLASH' in o.labels[i] and t>=0 and o.tok_ints[t,2]==Zone.ALLY and o.tok_feats[t,5]==0:pair.append(i)
assert len(pair)==2 and o.cand_ints[pair[0],2]!=o.cand_ints[pair[1],2],(pair,o.labels)
out={}
for loose in (False,True):
 keys=sim.cand_keys(o,loose)
 out[str(loose)]=dict(targets=o.cand_ints[pair,2].tolist(),equal=keys[pair[0]][:-1]==keys[pair[1]][:-1])
o=parse(after.read_bytes());ids=sim._enemies(o)
out['fraction']={'reported':sim.enemy_left(o),'hp':float(o.tok_feats[ids,0].sum()),'max_hp':float(o.tok_feats[ids,1].sum())}
print(json.dumps(out))
