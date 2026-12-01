import json,os,subprocess,sys,tempfile,time
from pathlib import Path

PROJECT_ROOT = Path(
    os.environ.get("FORESTCRAFT_PROJECT_ROOT") or Path(__file__).resolve().parents[5]
).expanduser().resolve()

here=Path(__file__).resolve().parent;t=here.parent;root=PROJECT_ROOT;case=t/'native-incidents-late/named-puppet'
sys.path.insert(0,str(case));from validate import env,new
os.environ.update(env(new));sys.path.insert(0,str(root/'python'))
from sts2rl.config import TrainConfig
with tempfile.TemporaryDirectory(dir=here) as temp:
 tmp=Path(temp);run=tmp/'run';cfg=TrainConfig.for_character('FORESTCRAFT');cfg.model.d=32;cfg.model.layers=1;cfg.model.heads=2
 cfg.actors=1;cfg.envs_per_actor=1;cfg.actor_threads=1;cfg.learner_threads=2;cfg.run_fraction=1.;cfg.actor_device=cfg.learner_device='cpu'
 cfg.learner_compile=False;cfg.learner_fast=False;cfg.learner_bf16=False;cfg.minibatch=64;cfg.batch_steps=128;cfg.grad_accum=1;cfg.epochs=1
 cfg.eval_runs=cfg.eval_envs=cfg.eval_workers=cfg.eval_combats=0;cfg.bridge_port=0;cfg.seed=961905;cfg.run_dir=str(run)
 cfg.save_every=2;cfg.checkpoint_write_ahead=2;cfg.macro_cross_segment=True;cfg.run_segment_steps=24;cfg.macro_defer_lag=12
 cfg.total_steps=1800;settings=tmp/'config.json';settings.write_text(json.dumps(cfg.to_dict()))
 with (here/'macro-native-smoke.log').open('w') as s:subprocess.run([sys.executable,'-I','-u',str(root/'python/train_defect.py'),'--config',str(settings)],cwd=root,env=dict(os.environ),check=True,stdout=s,stderr=subprocess.STDOUT,timeout=420)
 rows=[json.loads(l) for l in (run/'log.jsonl').open()];m=0;allgroups={}
 for r in rows:
  groups=r['macro_terminal_intake'];got=sum(a[1] for acts in groups.values() for a in acts);assert got==r['macro_deferred'] and r['epochs']>0 and not r['nan_skipped']
  for k,acts in groups.items():allgroups[k]=allgroups.get(k,0)+sum(a[0] for a in acts)
  m+=got
 assert m>0 and 'loss' in allgroups
 (here/'macro-native-smoke.json').write_text(json.dumps(dict(updates=len(rows),steps=rows[-1]['total_steps'],all_selected=m,outcomes=allgroups,
   settings=dict(macro_cross_segment=True,run_segment_steps=24,macro_defer_lag=12),at=time.time()),indent=2))
