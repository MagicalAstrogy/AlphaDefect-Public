"""Summarize the variability within the two observed on-policy crossover legs."""
import json
import math
import random
import statistics
import sys
from pathlib import Path
w=Path(__file__).resolve().parent;sys.path[:0]=[str(w.parent/'hardware'),str(w.parents[1]/'ritsu-06161')]
from window import run,native,save
out=run/'performance_5000';phases=[json.loads((out/'hardware'/('engine-'+n+'.json')).read_text()) for n in ('paired-a','paired-b')]
with (run/'log.jsonl').open('rb') as stream:
 times={x['version']:x['time'] for l in stream if l.endswith(b'\n') and (x:=json.loads(l))['version']>=phases[0]['window']['start_version']}
observed=native(phases[0]['window']['start_version'])
rows={x['version']:x for x in observed['records']};blocks=[]
for study,arm in zip(phases,('700','701')):
 win=study['window'];control='701' if arm=='700' else '700';pairs=[[0,0] for _ in range(10)]
 for version in range(win['start_version'],win['end_version']+1):
  row=rows[version];assert row['skipped']==0 and row['epochs']>0
  bucket=min(9,max(0,int((times[version]-win['first_time'])/(win['last_time']-win['first_time'])*10)))
  for slot,k in enumerate((arm,control)):pairs[bucket][slot]+=row['ranks'].get(k,[0])[0]
 assert all(min(term)>0 for term in pairs) and sum(t[0] for t in pairs)==study['confirmed_ppo_by_rank'][arm]
 blocks.append(pairs)
rng=random.Random(792);boot=[]
for it in range(10000):
 ratios=[]
 for p in blocks:
  resampled=rng.choices(p,k=len(p));ratios.append(sum(t[0] for t in resampled)/sum(t[1] for t in resampled))
 boot.append(math.sqrt(math.prod(ratios)))
boot.sort();result=dict(segments=blocks,positive_segments=sum(t>c for b in blocks for t,c in b),total_segments=20,
 resampled_ratio_range_95=[boot[249],boot[9749]],scope='Conditional on these two observed ten-minute rank assignments, resampling simultaneous treated/control whole-update counts in approximately one-minute blocks within each leg. Does not measure across-run policy variance.')
save(out/'native-profile/paired-blocks.json',result)
print(result['positive_segments'],result['resampled_ratio_range_95'])
