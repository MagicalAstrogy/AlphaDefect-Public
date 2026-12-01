import sys,json
from probe_root import here,project,dll,game
sys.path.insert(0,str(project/'tools'));import sim_pimc as sim
import numpy as np
from sts2env.env import Sts2Env
from sts2env.protocol import ActionKind as A,TokenKind,Zone,parse
file=here/'minion-actions.raw'
if not file.exists():
 with Sts2Env(labels=True,dll=dll) as env:
  spec=dict(character='SHADOWVERSEBYDMOD_CHARACTER_FORESTCRAFT_CHARACTER',seed='CHECK1',ascension=0,act=0,encounter='weak',
            archetypes=['combo','fairy','evolution','unkilling'],deck=[{'id':'SHADOWVERSEBYDMOD_CARD_SYNCHRONOUS_HEARTS'},{'id':'SHADOWVERSEBYDMOD_CARD_LIAM_CRAZED_CREATOR','upgrades':1}],
            relics=['LANTERN'],potions=['ENERGY_POTION'])
  o=env.reset_combat(spec);i=next(i for i,k in enumerate(o.labels) if o.cand_ints[i,0]==A.PLAY_CARD and 'SYNCHRONOUS' in k)
  env._proc.send(dict(op='step',action=i));file.write_bytes(env._proc.recv())
o=parse(file.read_bytes());allkeys=sim.cand_keys(o);idx=[i for i,k in enumerate(o.labels) if o.cand_ints[i,0]==A.RIGHT_CLICK_POWER and 'MINION_ATTACK_ACTION' in k]
pairs=[(x,y) for x in idx for y in idx if x<y and o.cand_ints[x,1]!=o.cand_ints[y,1] and o.cand_ints[x,2]==o.cand_ints[y,2]]
print('pairs',len(pairs),[(allkeys[x][:-1]==allkeys[y][:-1],o.cand_feats[x,:3].tolist(),o.cand_feats[y,:3].tolist()) for x,y in pairs])
print('allies',[(int(o.tok_ints[i,1]),int(o.tok_ints[i,4]),o.tok_feats[i,:6].tolist()) for i in range(len(o.tok_ints)) if o.tok_ints[i,0]==TokenKind.CREATURE and o.tok_ints[i,2]==Zone.ALLY])
