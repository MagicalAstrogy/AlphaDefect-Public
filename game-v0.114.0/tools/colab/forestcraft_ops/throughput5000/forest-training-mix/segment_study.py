"""Isolate segment-bootstrapped macro credit against the already paired full-chain PPO control."""
import fcntl,json,statistics,subprocess,sys,time
from pathlib import Path
import onpolicy_rate as study
here=study.here;out=study.report.parent/'macro-segment';out.mkdir(parents=True,exist_ok=True)
lab=here/'macro-segment';lab.mkdir(exist_ok=True)
read,sha,save=study.read,study.sha,study.save
def design():
 spec=read(study.report/'design.json');source=here.parent/'puppet-revival/terminal-intake-200.json';v=read(source)
 assert v['updates']==200 and v['acts_by_terminal']['win'][0]['selected']==0 and v['acts_by_terminal']['win'][0]['games_with_rows']>0
 milestone=read(study.study/'matched-restart.json');stored=read(study.report/'original-training.json');assert stored['effective_steps']==262144 and stored['start_sha256']==spec['initial_sha']
 plan=dict(control='original',treatment='segment',training_config_difference={'macro_cross_segment':False},source_measurement_sha=sha(source),
   base_spec_sha=sha(study.report/'design.json'),starting_version=spec['start_version'],initial_sha=spec['initial_sha'],original_sha=stored['final_sha256'],
   native=spec['native'],effective_steps=spec['effective_steps'],original_rate=spec['rates']['original'],seed=spec['training_seed'],
   matched_actor_restart=milestone['version'],weights=spec['eval_weights'],seeds=spec['seeds'],
   interpretation='The two-world local trial measures the learning cost of segment bootstrapping. The distributed cohort measures which completed-game rows actually entered PPO at cluster speed.')
 dest=out/'design.json'
 if dest.exists():assert plan==read(dest)
 else:save(dest,plan)
 return spec
def compare(spec):
 result={}
 for mode in spec['eval_weights']:
  def games(n):
   p=study.report/f'{n}-{mode}-runs.jsonl';s=read(study.report/f'{n}-{mode}.json');assert sha(p)==s['run_sha']
   return {r['seed']:r for r in map(json.loads,p.read_text().splitlines())}
  a,b=games('original'),games('segment');assert set(a)==set(b)==set(spec['seeds'])
  result[mode]=dict(n=len(a),original=sum(r['win'] for r in a.values()),segment=sum(r['win'] for r in b.values()),
   gained=sum(not r['win'] and b[k]['win'] for k,r in a.items()),lost=sum(r['win'] and not b[k]['win'] for k,r in a.items()),
   mean_floor_change=statistics.mean(b[k]['floor']-a[k]['floor'] for k in a),stuck=[sum(r['stuck'] for r in x.values()) for x in (a,b)])
 save(out/'result.json',dict(evaluations=result,design=sha(out/'design.json'),at=time.time()))
def main():
 spec=design();mode=sys.argv[1];study.rates={**study.rates,'segment':spec['rates']['original']}
 if mode=='train':
  with (here/'local-study-memory.lock').open('a') as slot:
   fcntl.flock(slot,fcntl.LOCK_EX);study.train_arm('segment',spec,macro_cross_segment=False)
  a=read(study.study/'original/training.json');b=read(study.study/'segment/training.json')
  diff={k for k in a.keys()|b.keys() if a.get(k)!=b.get(k)};assert diff=={'run_dir','macro_cross_segment'} and a['macro_cross_segment'] and not b['macro_cross_segment'],diff
  assert b['max_policy_lag']==6 and b['rolling_archetypes'] and b['full_card_pool'] and b['nostalgic_cards']
  save(out/'training.json',read(study.report/'segment-training.json'));return
 if mode in ('ema','raw'):
  with (here/'local-study-memory.lock').open('a') as slot:
   fcntl.flock(slot,fcntl.LOCK_SH);study.examine('segment',mode,spec)
  return
 while not (study.report/'comparison.json').exists():time.sleep(40)
 for kind in ('train','raw','ema'):
  with (lab/(kind+'.log')).open('ab') as s:subprocess.run([sys.executable,'-u',__file__,kind],check=True,stdout=s,stderr=subprocess.STDOUT)
 compare(spec)
if __name__=='__main__':main()
