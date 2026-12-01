import hashlib,json
from collections import Counter
import numpy as np
from sts2rl.catalog import Catalog
from sts2rl.curriculum import CombatCurriculum,CurriculumConfig,SnapshotPools
from sts2rl.archetypes import FORESTCRAFT_ID,FORESTCRAFT_ALL_10 as ALL,sample_train_archetypes

def epoch0(char):
 cur=CombatCurriculum(Catalog(),CurriculumConfig.for_character(char),seed=7361)
 active=ALL[:4] if char==FORESTCRAFT_ID else None;pool=SnapshotPools(24)
 for act in range(3):
  for j in range(10):
   snap=json.dumps({'serial':j,'archetype_run_data':{'SelectedArchetypeIds':active}} if active else {'serial':j})
   for room in ['Monster','Elite','Boss']:pool.add(dict(act=act,room=room,encounter='ROOM'+str(j)),snap,archetypes=active,second=j%3==0,next_encounter='BOSS2' if j%2 else None)
   pool.add_probe(act,snap,None,archetypes=active)
 if active:cur.set_archetypes(active)
 h=hashlib.sha256()
 for _ in range(1200):
  spec=cur.sample(.4,.2,pool,.75,(.15,.4,.1),.2,(.3,.4,.5),None,0,.15,.2,.25,.4,archetypes=active)
  h.update(json.dumps(spec,sort_keys=True,separators=(',',':')).encode())
 return h.hexdigest()
def after():
 old=ALL[:4];new=ALL[1:5];p=SnapshotPools(4)
 for act in range(3):p.add({'act':act,'room':'Boss','encounter':'boss'},json.dumps({'archetype_run_data':{'SelectedArchetypeIds':old}}),archetypes=old)
 st=dict(phase='frontier',focus=new,retired=old[:1],all_archetypes=ALL,review_prob=.2)
 c=CombatCurriculum(Catalog(),CurriculumConfig.for_character(FORESTCRAFT_ID),seed=491);c.set_archetypes(new)
 rnd=np.random.default_rng(932);cnt=Counter()
 for _ in range(1000):
  arch,_=sample_train_archetypes(st,rnd);s=c.sample(.5,1,p,1,archetypes=arch)
  cnt['scheduled_focus']+=set(arch)==set(new);cnt['actual_focus']+=set(s['archetypes'])==set(new);cnt['different']+=set(arch)!=set(s['archetypes']);cnt['native_replays']+='player_snapshot' in s
 return cnt
print(json.dumps({'specs_per_character':1200,'forest':epoch0(FORESTCRAFT_ID),'defect':epoch0('DEFECT'),'post_rotation':after()}))
