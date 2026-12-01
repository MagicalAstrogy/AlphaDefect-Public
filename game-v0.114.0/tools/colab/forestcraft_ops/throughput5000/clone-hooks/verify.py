"""Check published clone behavior against independent fresh plays and the deployed predecessor."""
import os
import hashlib,json,struct,sys,time
from pathlib import Path

PROJECT_ROOT = Path(
    os.environ.get("FORESTCRAFT_PROJECT_ROOT") or Path(__file__).resolve().parents[5]
).expanduser().resolve()

here=Path(__file__).resolve().parent;t=here.parent;root=PROJECT_ROOT
sys.path.insert(0,str(t/'forest-training-mix'))
from verify_previews import r2r
def read(p):return json.loads(p.read_text())
def sha(p):
    with p.open('rb') as s:return hashlib.file_digest(s,'sha256').hexdigest()
spec=read(t/'sparse-primary/g4-release.json');before=read(Path(spec['directory'])/'source-hashes.json');engine=root/'engine/Sts2Headless'
diff={n:dict(before=h,after=sha(engine/n)) for n,h in before.items() if h!=sha(engine/n)}
source='Engine/Clone/ClonePolicy.cs';assert set(diff)=={source} and r2r(here/'published/Sts2Headless.dll')==[10,1]
assert sha(t/'native-incidents-late/calamity-reward/source/engine/Sts2Headless'/source)==diff[source]['before']
matched=read(here/'matched-clone-frames.json')
assert len(matched)==6 and all(not x['stuck'] and not x['difference'] and x['frame']==x['fresh'] for x in matched.values())
assert len(set(x['frame'] for x in matched.values()))==3
for f in ('baseline-suite.log','deployed-suite.log'):
    s=(here/f).read_text();assert '1 failed' in s and 'Mismatch' in s and 'test_clone_at_suspended_component_hook' in s
assert (here/'published-suite.log').read_text().splitlines()[-1].startswith('1 passed')
record=read(here/'invalid-first-attempt.json');case=read(here/'original-case.json')
test='python/tests/test_forestcraft_clone.py';tool='tools/future/boss_pimc.py'
proof=dict(parent=spec['bundle'],incumbent=spec['native'],candidate=sha(here/'published/Sts2Headless.dll'),r2r=[10,1],source=diff,
           real_root=dict(seed=case['reset']['spec']['seed'],native_actions=len(case['path']),world=case['reseed']['reseed'],paired_frames=matched,first_trial=record),
           focused=(here/'published-suite.log').read_text().splitlines()[-1],earlier_native_affected=read(t/'checkpoint-io/g4-release.json')['native'],
           tests={test:sha(root/test)},search_reader={tool:sha(root/tool)},at=time.time())
for p in (here/'verified.json',root/'python/runs/forestcraft_colab/performance_5000/learning-diagnostics/tactical-search/clone-repair.json'):
    temp=p.with_suffix('.incoming');temp.write_text(json.dumps(proof,indent=2)+'\n');temp.replace(p)
print(proof['candidate'],len(matched))
