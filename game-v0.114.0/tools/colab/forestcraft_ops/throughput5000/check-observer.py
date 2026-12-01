import json,os,pickle,shutil,sys,tempfile
from pathlib import Path
import subprocess

w=Path(__file__).resolve().parent;c=w.parent
r=c/'ritsu-06161/extracted/game-v0.114.0'
e=r/'python/train_defect.py'
py=c/'local-tools/forest-rl-venv/bin/python'
ref=Path(os.environ["FORESTCRAFT_SMOKE_RUN"]).expanduser().resolve()
with tempfile.TemporaryDirectory(dir=w,prefix='observer-') as tmp:
    garden=Path(tmp);run=garden/'run';run.mkdir()
    for name in ('latest.pt','archetypes_state.json','status.json','config.json'):
        shutil.copyfile(ref/name,run/name)
    start=json.loads((run/'status.json').read_text())
    (garden/'learner-switch.json').write_text(json.dumps({'version':start['version']}))
    (garden/'measurement.json').write_text(json.dumps({'updates':2,'capture':2}))
    shutil.copyfile(w/'observe-ppo.py',garden/'observe-ppo.py')
    cfg=json.loads((ref/'config.json').read_text())
    cfg.update(run_dir=str(run),total_steps=start['total_steps']+448,eval_runs=0,eval_combats=0,eval_workers=0,
               actors=1,envs_per_actor=2,actor_threads=1,learner_threads=1,run_fraction=0.5,
               run_segment_steps=24,prefetch_steps=1.0,save_every=1)
    (garden/'input.json').write_text(json.dumps(cfg))
    env=dict(os.environ,STS2_GAME_DIR=str(r/'game/v0.114.0'),STS2_DOTNET=str(c/'ritsu-06161/extracted/dotnet/dotnet'),
             OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
    with (w/'observer-smoke.log').open('w') as log:
        subprocess.run([str(py),'-I','-u',str(garden/'observe-ppo.py'),str(e),'--config',str(garden/'input.json')],
                       env=env,cwd=r,stdout=log,stderr=log,timeout=180,check=True)
    def records(p):return [json.loads(x) for x in p.read_text().splitlines()]
    assert not (garden/'capture-errors.jsonl').exists()
    cap=records(garden/'capture.jsonl');pub=records(garden/'versions.jsonl');live=records(run/'log.jsonl')
    assert len(cap)==2 and len(pub)==3 and len(live)>2
    sys.path.insert(0,str(r/'python'))
    for n,t in enumerate(cap):
        with (garden/t['file']).open('rb') as h:batch=pickle.load(h)
        current=live[n];previous=start if n==0 else live[n-1]
        assert current['version']==t['version']==batch['version']==pub[n+1]['version']
        assert t['rows']==current['total_steps']-previous['total_steps']==len(batch['data'])
        assert all(len(x)==t['rows'] for x in batch['targets'].values())
    proof=dict(start=start['version'],versions=[r['version'] for r in live],captures=cap,snapshots=pub)
    (w/'observer-smoke.json').write_text(json.dumps(proof,indent=2))
    print('validated real PPO targets and continued unobserved training',proof['versions'])
