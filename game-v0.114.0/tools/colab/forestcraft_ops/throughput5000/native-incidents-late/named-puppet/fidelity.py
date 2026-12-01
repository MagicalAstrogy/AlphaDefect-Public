import hashlib,json,os,sys,time
from pathlib import Path

PROJECT_ROOT = Path(
    os.environ.get("FORESTCRAFT_PROJECT_ROOT") or Path(__file__).resolve().parents[6]
).expanduser().resolve()

here=Path(__file__).resolve().parent;t=here.parents[1];root=PROJECT_ROOT
def read(p):return json.loads(p.read_text())
def sha(p):
 with p.open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()
def save(p,data):
 tmp=p.with_suffix('.incoming');tmp.write_text(json.dumps(data,indent=2)+'\n');tmp.replace(p)
old=read(t/'sparse-primary/g4-release.json');dll=here/'published/Sts2Headless.dll'
if __name__=='__main__':
 sys.path.insert(0,str(t/'clone-hooks'));sys.argv[1:]=[str(dll)]
 import compare as cm
 cm.here=here;cm.compare()
 cloned=read(here/'matched-clone-frames.json');assert len(cloned)==6 and all(not r['stuck'] and not r['difference'] and r['fresh']==r['frame'] for r in cloned.values())
 before=read(here.parent/'sparse-15610-16213/result.json');after=read(here/'controls/result.json');assert len(before)==len(after)==13
 repaired={}
 for a,b in zip(before,after):
  assert a['version']==b['version'] and a['stuck'] and a['action_index']==a['actions_expected']==b['action_index'] and a['recent']==b['recent']
  if 'VictoriaMinion.AfterDeath' in a['messages'][0]['error']:
   assert b['decision']==1 and b['decisions']>0 and b['hp']>0 and not b['stuck'] and not b['done'] and not b['messages']
   repaired[str(a['version'])]=dict(mode=a['mode'],floor=b['floor'],actions=b['action_index'],before_hp=a['hp'],after_hp=b['hp'],options=b['decisions'])
  else:
   assert b['stuck'] and all(b[k]==a[k] for k in ('hp','floor','decision','decisions','done'))
   assert a['messages'][0]['error'].splitlines()[1:4]==b['messages'][0]['error'].splitlines()[1:4]
 assert set(repaired)=={'15819','15950','16144'}
 ref=read(Path(old['directory'])/'source-hashes.json');updated={n:dict(before=h,after=sha(root/'engine/Sts2Headless'/n)) for n,h in ref.items() if h!=sha(root/'engine/Sts2Headless'/n)}
 assert set(updated)=={'Engine/Clone/ClonePolicy.cs','ModShim.cs'}
 regressions=['python/tests/test_forestcraft_puppets.py','python/tests/test_forestcraft_clone.py']
 sys.path.insert(0,str(t/'forest-training-mix'));from verify_previews import r2r
 assert r2r(dll)==[10,1]
 assert '2 failed' in (here/'original-tests.log').read_text() and '2 passed' in (here/'candidate-tests.log').read_text()
 proof=dict(parent=old['bundle'],incumbent=old['native'],candidate=sha(dll),r2r=r2r(dll),source=updated,original_mod=sha(Path(old['directory'])/'extracted/game-v0.114.0/game/v0.114.0/mods/shadowversebydmod/shadowversebydmod.dll'),
   restored=repaired,negative_controls=len(after)-len(repaired),all_native_actions=sum(r['actions_expected'] for r in after),clone_matches=len(cloned),
   regression={n:sha(root/n) for n in regressions},actual_mod_types={p.name:sha(p) for p in here.glob('*.cs')},at=time.time())
 save(here/'verified.json',proof);save(root/'python/runs/forestcraft_colab/performance_5000/learning-diagnostics/puppet-revival.json',proof)
