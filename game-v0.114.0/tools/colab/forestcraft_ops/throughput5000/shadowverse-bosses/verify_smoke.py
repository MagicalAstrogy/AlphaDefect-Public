import hashlib,json,time
from pathlib import Path
import torch
from package_course import here,read,record
d=here/'smoke-run';start=read(d/'boss_stage_start.json')
source=torch.load(d/'standard_mastered.pt',weights_only=True,map_location='cpu',mmap=True)
ck=torch.load(d/'latest.pt',weights_only=False,map_location='cpu',mmap=True)
assert ck['boss_stage']['sha256']==start['sha256']==hashlib.sha256((d/'standard_mastered.pt').read_bytes()).hexdigest()
assert ck['version']>start['first_policy_version'] and ck['total_steps']>=320
diff=sum(not torch.equal(v,ck['state'][k]) for k,v in source.items());assert diff>0 and ck['opt']['state'] and ck['muon']['buf']
rows=[json.loads(x) for x in (d/'log.jsonl').read_text().splitlines()];after=[r for r in rows if r['version']>start['first_policy_version']]
assert len(after)==ck['version']-start['first_policy_version'] and all(r['epochs'] and not r['nan_skipped'] for r in after)
assert sum(r['boss_episodes'] for r in after)>0
record('transition-smoke',dict(isolated=True,synthetic_course_fixture=True,model_width=32,source_sha=start['sha256'],
  first_policy=start['first_policy_version'],first_new_ppo=after[0]['version'],last=ck['version'],steps_after=ck['total_steps']-start['total_steps'],
  updates=len(after),boss_episodes=sum(r['boss_episodes'] for r in after),changed_tensors=diff,resumed_from=2,at=time.time()))
