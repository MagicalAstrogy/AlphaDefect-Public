"""Verify the recorded exception, all unchanged negative controls and the matched reward path."""
import os
from pathlib import Path
import hashlib,json,sys,time

PROJECT_ROOT = Path(
    os.environ.get("FORESTCRAFT_PROJECT_ROOT") or Path(__file__).resolve().parents[6]
).expanduser().resolve()

here=Path(__file__).resolve().parent;t=here.parents[1];root=PROJECT_ROOT
sys.path.insert(0,str(t/'forest-training-mix'))
from verify_previews import r2r
def read(f):return json.loads(f.read_text())
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
current=read(t/'checkpoint-io/g4-release.json');image=Path(current['directory'])/'extracted'
previous=read(here.parent/'postcap-12185-13377/result.json');controls=read(here/'controls/result.json')
baseline={r['version']:r for r in previous if r['version']!=12931};assert len(baseline)==len(controls)==27
for q in controls:
    src=baseline.pop(q['version'])
    assert all(q[k]==src[k] for k in ('mode','seed','actions_expected','action_index','stuck','done','decisions','decision','floor','hp','recent'))
    assert q['stuck'] and not q['done'] and q['action_index']==q['actions_expected']
    assert q['messages'][0]['error'].splitlines()[1:3]==src['messages'][0]['error'].splitlines()[1:3]
assert not baseline
match=read(here/'matched.json');obs=read(here/'observed.json')['states'][-1];old=match['incumbent'];new=match['candidate']
assert old['prefix']==new['prefix'] and old['actions']==new['actions']==172 and old['dll']==current['native']
assert obs['sameWonRoom'] and obs['sameRewardRoom'] and not obs['inflightFaults'] and obs['originAtWin']==obs['originBeforeAction']
assert obs['errors']-obs['originAtWin']==obs['sameErrors']==2 and not obs['nativeRunWin'] and not obs['nativeRunOver']
assert (new['after']['decision'],new['after']['won_this_action'],new['after']['done'])==('REWARDS',1,False)
assert [r['decision'] for r in new['trail']]==['CARD_REWARD','REWARDS','MAP','REST_SITE'] and new['trail'][-1]['floor']==16
dll=here/'published/Sts2Headless.dll';mfile='engine/Sts2Headless/Engine/RunSession.cs'
assert sha(dll)==new['dll'] and r2r(dll)==r2r(image/'game-v0.114.0/engine/Sts2Headless/bin/Release/net9.0/Sts2Headless.dll')
sources=read(Path(current['directory'])/'source-hashes.json')
changed={k:{'before':v,'after':sha(root/'engine/Sts2Headless'/k)} for k,v in sources.items() if sha(root/'engine/Sts2Headless'/k)!=v}
assert list(changed)==['Engine/RunSession.cs']
art=['python/tests/test_forestcraft_calamity.py','python/tests/fixtures/forestcraft_calamity_rewards.json']
doc=dict(incumbent=old['dll'],candidate=new['dll'],r2r=r2r(dll),common_actions=172,common_input_sha=old['prefix'],source_changes=changed,
    regression={f:sha(root/f) for f in art},controls=len(controls),control_actions=sum(r['action_index'] for r in controls),states=obs,
    seed=match['seed'],after=new['after'],follow=[{k:r[k] for k in ('action','label','decision','floor','hp')} for r in new['trail']],
    focused=(here/'focused.log').read_text().strip().splitlines()[-1],control_evidence=sha(here/'controls/result.json'),at=time.time())
assert doc['focused'].startswith('1 passed')
for f in (here/'verified.json',root/'python/runs/forestcraft_colab/performance_5000/learning-diagnostics/calamity-rewards.json'):
    f.write_text(json.dumps(doc,indent=2,ensure_ascii=False)+'\n')
print(doc['controls'],doc['control_actions'],doc['candidate'])
