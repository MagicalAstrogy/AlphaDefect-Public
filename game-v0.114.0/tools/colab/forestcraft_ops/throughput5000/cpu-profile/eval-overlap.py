import os
from pathlib import Path
import bisect,json,statistics,time

PROJECT_ROOT = Path(
    os.environ.get("FORESTCRAFT_PROJECT_ROOT") or Path(__file__).resolve().parents[5]
).expanduser().resolve()

d=Path(__file__).resolve().parent;r=PROJECT_ROOT / "python/runs/forestcraft_colab"
def readlines(p):
 with p.open('rb') as f:
  return [json.loads(l) for l in f if l.endswith(b'\n')]
ev=readlines(r/'eval.jsonl')
rows=readlines(r/'log.jsonl')
wins=[]
for x in ev:
 if x['version']<1600 or x['archetype_phase']!='frontier' or x['runs']!=40:continue
 end=x['time'];start=end-x['seconds'];entries=[];cold=[]
 for prev,v in zip(rows,rows[1:]):
  if v.get('epochs')!=3 or v.get('nan_skipped') or not 2<=v['t_ppo']<=12:continue
  if prev['time']>=start+20 and v['time']<=end-10:entries.append(v)
  elif prev['time']>=end+5 and v['time']<=min(end+130,next((y['time']-y['seconds'] for y in ev if y['version']>x['version']),end+130))-5:cold.append(v)
 if not (entries and cold):continue
 def median(j,k):return statistics.median(v[k] for v in j)
 wins.append(dict(version=x['version'],exam_time=x['seconds'],busy_updates=len(entries),gap_updates=len(cold),
  ppo_busy=median(entries,'t_ppo'),ppo_gap=median(cold,'t_ppo'),wait_busy=median(entries,'t_mb_wait'),wait_gap=median(cold,'t_mb_wait'),collect_busy=median(entries,'t_collect'),collect_gap=median(cold,'t_collect')))
p=r/'performance_5000/cpu-collectors/evaluation-overlap.json'
ret=dict(windows=wins,recorded_at=time.time(),median_ppo_gap_ratio=statistics.median(a['ppo_gap']/a['ppo_busy'] for a in wins),description="Wall-clock observational comparison of complete three-epoch updates, grouped by the preceding fixed-seed exam. The short post-exam interval may also change sample mix and CPU or network demand.")
p.write_text(json.dumps(ret,indent=2)+'\n')
print(len(wins),ret['median_ppo_gap_ratio'],wins[-4:])
