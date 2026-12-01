import json,os,shutil,subprocess,sys,tempfile
from pathlib import Path
w=Path(__file__).resolve().parent;c=w.parent
p=w/'optimized-v2/extracted/game-v0.114.0'
py=c/'local-tools/forest-rl-venv/bin/python'
old=Path(os.environ["FORESTCRAFT_SMOKE_RUN"]).expanduser().resolve()
env=dict(os.environ,OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='1',
         STS2_DOTNET=str(w/'optimized-v2/extracted/dotnet/dotnet'),STS2_GAME_DIR=str(p/'game/v0.114.0'))
with tempfile.TemporaryDirectory(dir=w,prefix='short-harness-') as td:
    td=Path(td);run=td/'start';run.mkdir()
    for name in ('latest.pt','archetypes_state.json','config.json','status.json'):shutil.copyfile(old/name,run/name)
    cfg=json.loads((run/'config.json').read_text());s=json.loads((run/'status.json').read_text())
    cfg.update(run_dir=str(run),total_steps=s['total_steps']+1,eval_runs=0,eval_envs=0,eval_workers=0,actors=1,envs_per_actor=2,
               run_fraction=.5,run_segment_steps=24,actor_threads=1,learner_threads=1,ema_decay=.995,save_every=1)
    inp=td/'start.json';inp.write_text(json.dumps(cfg))
    with (w/'short-harness.log').open('w') as log:
        subprocess.run([str(py),'-I','-u',str(p/'python/train_defect.py'),'--config',str(inp)],cwd=p,env=env,stdout=log,stderr=log,check=True,timeout=160)
        subprocess.run([str(py),'-I','-u',str(w/'short-study.py'),'train','--python-dir',str(p/'python'),'--checkpoint',str(run/'latest.pt'),
                        '--course',str(run/'archetypes_state.json'),'--output',str(td/'branch'),'--batch-steps','128','--epochs','1','--budget','237'],
                       cwd=p,env=env,stdout=log,stderr=log,check=True,timeout=200)
    receipt=json.loads((td/'branch/short-training.json').read_text())
    assert receipt['effective_steps']==237 and len(receipt['per_update'])>=2
    (w/'short-harness.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print('Exact on-policy decisions',receipt['effective_steps'],receipt['per_update'])
