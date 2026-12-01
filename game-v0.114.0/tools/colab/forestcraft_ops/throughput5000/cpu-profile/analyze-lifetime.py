import os
import collections,json,statistics,time
from pathlib import Path

PROJECT_ROOT = Path(
    os.environ.get("FORESTCRAFT_PROJECT_ROOT") or Path(__file__).resolve().parents[5]
).expanduser().resolve()

d=Path(__file__).resolve().parent;r=PROJECT_ROOT / "python/runs/forestcraft_colab/performance_5000"
runs=[json.loads(l) for l in (r/'cpu-collectors/native-lifetime.jsonl').read_text().splitlines()]
summary={}
for node in runs[0]['nodes']:
 samples=collections.defaultdict(list)
 for rec in runs:
  role=rec['nodes'][node]
  for e in role.get('engines',[]):
   if 'native-555cd56108db/release' in e['dll']:samples[(role['boot'],e['pid'])].append((e['age_s']/3600,e['private_mib'],role['available_gib']))
 if not samples:continue
 latest=max(s[-1][0] for s in samples.values());points=[]
 for m in (5,15,30,45,60,90,120,180,240,300,360):
  vals=[min(s,key=lambda p:abs(p[0]-m/60)) for s in samples.values() if s[0][0]<=m/60+.055 and s[-1][0]>=m/60-.055]
  vals=[p for p in vals if abs(p[0]-m/60)<.065]
  if vals:points.append(dict(age_minutes=m,processes=len(vals),median_private_mib=round(statistics.median(x[1] for x in vals),1),maximum_private_mib=round(max(x[1] for x in vals),1),minimum_machine_available_gib=round(min(x[2] for x in vals),1)))
 summary[node]=dict(longest_hours=round(latest,3),points=points)
out=r/'native-identity/memory-age.json';out.write_text(json.dumps(dict(as_of=time.time(),nodes=summary,source='Process-scoped smaps_rollup on the released native hash, interval about five minutes.'),indent=2)+'\n')
print([(n,x['points'][-1]['age_minutes'],x['points'][-1]['median_private_mib']) for n,x in summary.items() if x['points']])
