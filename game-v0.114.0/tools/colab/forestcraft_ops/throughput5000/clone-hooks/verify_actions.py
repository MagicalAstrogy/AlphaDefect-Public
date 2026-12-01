import os
import json,hashlib,time
from pathlib import Path

PROJECT_ROOT = Path(
    os.environ.get("FORESTCRAFT_PROJECT_ROOT") or Path(__file__).resolve().parents[5]
).expanduser().resolve()

here=Path(__file__).resolve().parent;root=PROJECT_ROOT
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text())
def save(p,v):
 tmp=p.with_suffix('.incoming');tmp.write_text(json.dumps(v,indent=2)+'\n');tmp.replace(p)
a=read(here/'targets-before.json');b=read(here/'targets-after.json')
for k in ['True','False']:
 assert a[k]['equal'] and not b[k]['equal'] and a[k]['targets']==b[k]['targets']==[21,23]
q=b['fraction'];assert q['reported']==q['hp']/q['max_hp'] and a['fraction']['reported']!=q['reported']
n='tools/sim_pimc.py';test='tools/test_sim_pimc.py'
proof=dict(source=n,previous=sha(here/'tactical/actual-source/sim_pimc.py'),current=sha(root/n),test={test:sha(root/test)},
    target_frame=sha(here/'allied-targets.raw'),damage_frame=sha(here/'allied-damage.raw'),before=a,after=b,
    regression=(here/'search-keys-tests.log').read_text().splitlines()[-1],at=time.time())
assert proof['regression'].startswith('1 passed')
for p in [here/'search-keys.json',root/'python/runs/forestcraft_colab/performance_5000/learning-diagnostics/tactical-search/allied-targets.json']:save(p,proof)
q=read(here/'full-suite.json')
q.update(additional=[(here/f).read_text().splitlines()[-1] for f in ('full-additional.log','search-keys-tests.log')])
q['passed']=sum(int(z.split()[0]) for z in [*q['summaries'],*q['additional']]);q['skipped']=1
assert q['passed']==70
save(here/'full-suite.json',q)
