"""Advance the five Shadowverse professions across late combat turns on the ordinary native runtime."""
from pathlib import Path
import json,sys
import numpy as np
d=Path(__file__).resolve().parent
sys.path.insert(0,str(d/'candidate/python'))
from sts2env import Sts2Env
from sts2env.protocol import ActionKind as A,TokenKind as K,Zone as Z
from sts2rl.archetypes import FORESTCRAFT_ID,FORESTCRAFT_INITIAL_4
builds=json.loads((d/'exercise.json').read_bytes())['rows']
report=[]
with (d/'stress-stderr.log').open('w') as f,Sts2Env(log=f) as env:
 for row in builds:
  n=row['name'];rec=dict(encounter=n,decisions=0,summons=0,crests=0,max_hand=0,unknown=0);report.append(rec)
  try:
   for seed in range(2):
    spec=dict(character=FORESTCRAFT_ID,archetypes=FORESTCRAFT_INITIAL_4,seed='BOSS-STRESS-'+str(seed),
             act=row['act'],ascension=10,shadowverse_bosses=True,encounter=n,max_hp=1500,hp=1500)
    obs=env.reset_combat(spec)
    for i in range(110):
     if obs.stuck:raise RuntimeError('stuck state')
     if obs.done:break
     ti=obs.tok_ints;enemy=(ti[:,2]==Z.ENEMY)
     rec['decisions']+=1;rec['crests']=max(rec['crests'],int((enemy&(ti[:,0]==K.ORB)).sum()))
     rec['summons']=max(rec['summons'],int((enemy&(ti[:,0]==K.CREATURE)).sum())-1)
     rec['max_hand']=max(rec['max_hand'],int((enemy&(ti[:,0]==K.CARD)).sum()))
     rec['unknown']+=int((enemy&(ti[:,0]==K.CARD)&(ti[:,1]<=1)).sum())
     ends=np.flatnonzero(obs.cand_ints[:,0]==A.END_TURN)
     obs=env.step(int(ends[0]) if len(ends) else 0)
  except Exception as exc:rec['error']=str(exc)[:1000]
  (d/'stress.json').write_text(json.dumps(report,indent=2));print(n,rec.get('error') or rec['decisions'],flush=True)
