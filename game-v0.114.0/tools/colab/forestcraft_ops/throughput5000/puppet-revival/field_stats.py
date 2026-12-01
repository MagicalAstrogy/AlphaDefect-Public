"""Measure completed PPO rows and terminal macro admission for the current release."""
import json,sys,time
from pathlib import Path
from release import here,t,run,read,record
def records(path):
 with path.open('rb') as source:
  for line in source:
   if line.endswith(b'\n'):yield json.loads(line)
def interval(start,length):
 origin=start['version'];lo=origin+25;hi=lo+length-1
 logs={r['version']:r for r in records(run/'log.jsonl') if lo-1<=r['version']<=hi}
 led={r['version']:r for r in records(run/'native_updates'/Path(start['stage']).name/'ppo-ranks.jsonl') if lo<=r['version']<=hi}
 if len(logs)!=length+1 or len(led)!=length:return None
 sums={};steps=received=selected=0
 for v in range(lo,hi+1):
  e=logs[v];p=led[v];assert e['epochs']>0 and not e['nan_skipped'] and e['epochs']==p['epochs'] and not p['nan_skipped']
  assert e['total_steps']-logs[v-1]['total_steps']==p['rows']==sum(d['used'] for d in p['ranks'].values())
  steps+=p['rows'];used=0
  for end,acts in e['macro_terminal_intake'].items():
   agg=sums.setdefault(end,[[0]*4 for _ in range(3)])
   for act,(arr,kept,games,empty) in enumerate(acts):
    assert 0<=kept<=arr and 0<=empty<=games
    for j,n in enumerate((arr,kept,games,empty)):agg[act][j]+=n
    used+=kept;received+=arr
  assert used==e['macro_deferred']==sum(d['deferred_post_switch'] for d in p['ranks'].values());selected+=used
 def rates(n):
  return [dict(released=a,selected=k,retained=(k/a if a else None),games_with_rows=g,
     games_without_selected=f,without_any_selected=(f/g if g else None)) for a,k,g,f in n]
 return dict(release=start['release'],pid=start['pid'],versions=[lo,hi],updates=length,committed=steps,steps_end=logs[hi]['total_steps'],
   seconds=logs[hi]['time']-logs[lo-1]['time'],terminal_macro_rows=received,optimizer_macro_rows=selected,
   acts_by_terminal={k:rates(v) for k,v in sums.items()},at=time.time())
def intake(start):
 for n in (200,600,1200):
  name=f'terminal-intake-{n}'
  while not (here/(name+'.json')).exists():
   if read(run/'archetypes_state.json')['mastered']:return
   status=read(run/'status.json')
   if status['version']>=start['version']+25+n-1:
    q=interval(start,n)
    if q is not None:record(name,q);break
   time.sleep(30)
def main():
 while not (here/'g4-started.json').exists():
  if read(run/'archetypes_state.json')['mastered']:return
  time.sleep(15)
 start=read(here/'g4-started.json')
 if sys.argv[1]=='intake':intake(start)
 else:
  sys.path.insert(0,str(t/'checkpoint-io'))
  import field
  field.main(here,record)
if __name__=='__main__':main()
