"""Wait on the actual learner and its collectors; report changes needing attention."""
import argparse,concurrent.futures,json,subprocess,time
from pathlib import Path
p=Path(__file__).resolve().parent
ap=argparse.ArgumentParser();ap.add_argument('--rounds',type=int,default=3);a=ap.parse_args()
primary="""
import json,time
from pathlib import Path
b=Path('/content/sv_rl');d=b/'runs/forestcraft'
pid=int((b/'forestcraft-job.pid').read_text());arg=Path(f'/proc/{pid}/cmdline')
live=arg.is_file() and any(x.endswith((b'/train_defect.py',b'/forestcraft-job.sh')) for x in arg.read_bytes().split(bytes(1)))
def tail(f):
 with f.open('rb') as h:
  h.seek(max(0,f.stat().st_size-1200000));return json.loads(h.read().splitlines()[-1])
l=tail(d/'log.jsonl');e=tail(d/'eval.jsonl');s=json.loads((d/'archetypes_state.json').read_text());g=tail(d/'gpu_window.jsonl')
print(json.dumps(dict(live=live,pid=pid,version=l['version'],steps=l['total_steps'],rank_lag=l['rank_lag'],update_age=round(time.time()-l['time']),eval_version=e['version'],wins=sum(x['win'] for x in e['archetype_results']),runs=e['runs'],floor=e['floor_mean'],stuck=e['stuck'],epoch=s['epoch'],phase=s['phase'],mastered=s['mastered'],eval_error=(d/'eval_error.txt').exists(),gpu_bytes=int(g['peak_mib']*2**20))))
"""
collector="""
import json
from pathlib import Path
p=Path('/content/sv_rl'); pid=int((p/'collector.pid').read_text());f=Path(f'/proc/{pid}/cmdline')
s=json.loads((p/'runs/collector/collector.json').read_text())
print(json.dumps(dict(live=f.is_file() and any(x.endswith(b'/remote_actors.py') for x in f.read_bytes().split(bytes(1))),alive=s.get('alive'),connected=s.get('connected'),restarts=s.get('restarts'))))
"""
def read(name):
 if name in ('gce','aws'):
  args=['ssh','-F',str(p/(name+'-credit')/(name+'.conf')),'forestcraft-'+name,'/content/sv_rl/.venv/bin/python','/content/sv_rl/health.py'];src=None
 else:
  args=['ssh','-S',str(p/(name+'.sock')),'-o','ProxyCommand=false','root@colab-runtime','python3','-'];src=primary if name=='sv-elf' else collector
 cp=subprocess.run(args,input=src,text=True,capture_output=True,timeout=25)
 if cp.returncode:raise RuntimeError(f'{name} observation returned {cp.returncode}')
 return name,json.loads(cp.stdout)
evals=0;prior=None;failures=0;start_epoch=None;start_wins=None;checks=0
while True:
 try:
  with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
   d=dict(pool.map(read,['sv-elf','sv-elf-cpu','sv-elf-cpu2','sv-elf-cpu3','gce','aws']))
  m=d.pop('sv-elf');g=d.pop('gce');aws=d.pop('aws');checks+=1
  issues=[n for n,c in d.items() if not c['live'] or not c['connected'] or c['alive']!=2]
  if not g['live'] or not g['status'].get('connected') or g['status'].get('alive')!=3:issues.append('gce')
  if not aws['live'] or not aws['status'].get('connected') or aws['status'].get('alive')!=2:issues.append('aws')
  if not m['live'] or m['eval_error'] or m['update_age']>240 or m['gpu_bytes']>19000000000 or issues or m['mastered']:
   print('inspect actual state',m,'collector observations',issues,flush=True);break
  if start_epoch is None:start_epoch=m['epoch'];start_wins=m['wins']
  if m['epoch']!=start_epoch or m['wins']>start_wins:
   print('evaluation milestone',m,flush=True);break
  if m['eval_version']!=prior:
   if prior is not None:evals+=1
   prior=m['eval_version']
   print('completed evaluation',m['eval_version'],m['wins'],m['runs'],m['floor'],'stuck',m['stuck'],flush=True)
  print('live',m['pid'],m['version'],m['steps'],'ranks',','.join(m['rank_lag']),'gpu GB',round(m['gpu_bytes']/1e9,2),flush=True)
  if evals>=a.rounds:break
  failures=0
 except (subprocess.TimeoutExpired,ValueError,RuntimeError,OSError) as e:
  failures+=1;print('observation retry',type(e).__name__,str(e)[:95],flush=True)
  if failures>=3:break
 time.sleep(50)
