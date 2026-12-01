"""Exercise the retail-generated map and all boss builds on the future stage's engine."""
import json,sys,time
from pathlib import Path
from collections import Counter
import numpy as np
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here/'candidate/python'))
from sts2env import Sts2Env
from sts2env.protocol import TokenKind as K, Zone as Z, ActionKind as A
from sts2rl.archetypes import FORESTCRAFT_ID as char, FORESTCRAFT_INITIAL_4 as focus
vocab=(here/'candidate/engine/catalog/vocab.txt').read_text().splitlines()
rows=[]; routes=[]
with (here/'exercise.log').open('w') as stream,Sts2Env(log=stream) as e:
 for flag in (False,True,False):
  try:
   o=e.reset_run(char,10,'SV-BOSS-COMPARISON',snapshots=True,shadowverse_bosses=flag)
   q=dict(enabled=flag,decision=o.decision.name,header=[vocab[i] for i in o.header[16:18]],route=(o.extra or {}).get('shadowverse_boss_route'))
  except Exception as ex:q=dict(enabled=flag,error=str(ex))
  routes.append(q);print(q,flush=True)
 for i,n in enumerate(v for v in vocab if v.startswith('ENCOUNTER.SHADOWVERSEBYDMOD_ENCOUNTER_DOWNFALL_')):
  if any(k in n for k in ('ACT_THREE','ENHANCE','ENTWINING','MIDRANGE','PUPPET','ARTIFACT_ENCOUNTER','PHOENIX','RAMP','CRYSTAL','MYSTERIAN')):act=2
  elif any(k in n for k in ('ACT_TWO','EVOLUTION','DESTRUCTION','STORM','EARTH')):act=1
  else:act=0
  q=dict(name=n,act=act)
  try:
   o=e.reset_combat(dict(character=char,ascension=10,seed=f'SV-FIELD-{i:02}',act=act,archetypes=focus,encounter=n,shadowverse_bosses=True))
   q.update(decision=o.decision.name)
   summaries=[];hand=[]; rounds=[]
   for j in range(15):
    if o.stuck or o.done or o.num_actions==0:break
    ti,tf=o.tok_ints,o.tok_feats
    tab=(ti[:,0]==K.CARD)&(ti[:,2]==Z.ENEMY)
    if tab.any():
     summaries.append(dict(cards=int(tab.sum()),scheduled=int(np.count_nonzero(tf[tab,4])),damage=float(tf[tab,8].sum()),
            encounter=vocab[o.header[16]],unresolved=int(np.count_nonzero(ti[tab,1]<=1)),energy=tf[(ti[:,0]==K.OPTION)&(ti[:,2]==Z.ENEMY),0].tolist()))
     if not hand:hand=[vocab[x] for x in ti[tab,1]]
    ends=np.flatnonzero(o.cand_ints[:,0]==A.END_TURN)
    o=e.step(int(ends[0]) if len(ends) else 0);rounds.append(o.decision.name)
   q.update(summaries=summaries,hand=hand,end=o.decision.name,steps=len(rounds),stuck=bool(o.stuck))
  except Exception as ex:q['error']=str(ex)
  rows.append(q);print(n, q.get('error') or (q.get('steps'),q.get('stuck'),q.get('hand')),flush=True)
  (here/'exercise.json').write_text(json.dumps(dict(rows=rows,routes=routes),indent=2))
