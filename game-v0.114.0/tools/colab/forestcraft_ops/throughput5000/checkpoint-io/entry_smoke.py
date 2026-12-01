"""Exercise the normal PPO entry point and compare each async save to the exact synchronous state."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

PROJECT_ROOT = Path(
    os.environ.get("FORESTCRAFT_PROJECT_ROOT") or Path(__file__).resolve().parents[5]
).expanduser().resolve()

here=Path(__file__).resolve().parent
root=PROJECT_ROOT;sys.path.insert(0,str(root/'python'))
released=here.parent/'native-c6b679c3a5d2/extracted';game=released/'game-v0.114.0'
os.environ.update(STS2_DOTNET=str(released/'dotnet/dotnet'),STS2_GAME_DIR=str(game/'game/v0.114.0'),
                  STS2_DLL=os.environ.get('FORESTCRAFT_ENTRY_DLL',str(here.parent/'forest-training-mix/conditional-previews/published/Sts2Headless.dll')),
                  STS2_VOCAB=str(root/'engine/catalog/vocab.txt'),STS2_NO_DOWNSIDE_RELICS=str(root/'engine/catalog/no_downside_relics.txt'),
                  PYTHONPATH=str(root/'python'),OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',DOTNET_EnableWriteXorExecute='0')


def stage(folder,stop_at):
    import torch
    from sts2rl import train
    from sts2rl.config import TrainConfig
    from sts2rl.checkpoint_io import BufferedCheckpointWriter
    from staging_bench import same
    actual=folder/'run';refs=folder/'reference';history=folder/'async';actual.mkdir(exist_ok=True);refs.mkdir(exist_ok=True);history.mkdir(exist_ok=True)
    cfg=TrainConfig.for_character('FORESTCRAFT');cfg.model.d=32;cfg.model.layers=1;cfg.model.heads=2
    cfg.actors=1;cfg.envs_per_actor=1;cfg.actor_threads=1;cfg.learner_threads=2;cfg.run_fraction=1.;cfg.actor_nice=0
    cfg.batch_steps=64;cfg.epochs=1;cfg.minibatch=32;cfg.grad_accum=1;cfg.run_segment_steps=24;cfg.optimizer='muon';cfg.ema_decay=.95
    cfg.eval_runs=cfg.eval_workers=cfg.eval_envs=cfg.eval_combats=0;cfg.bridge_port=0;cfg.seed=824220;cfg.run_dir=str(actual)
    cfg.save_every=2;cfg.checkpoint_write_ahead=2;cfg.total_steps=stop_at
    settings=folder/'config-study.json';settings.write_text(json.dumps(cfg.to_dict()));start=0
    if (actual/'latest.pt').is_file():start=torch.load(actual/'latest.pt',mmap=True,map_location='cpu',weights_only=False)['version']
    standard=train.save_checkpoint;publish=BufferedCheckpointWriter._publish;expected=[]
    def paired(path,net,opt,train_cfg,version,*args,writer=None,**kwargs):
        if writer is not None:
            standard(refs/f'{version}.pt',net,opt,train_cfg,version,*args,**kwargs);expected.append(version)
        return standard(path,net,opt,train_cfg,version,*args,writer=writer,**kwargs)
    def frozen(self,buffer):
        publish(self,buffer)
        value=torch.load(self.path,mmap=True,map_location='cpu',weights_only=False)
        f=history/f"{value['version']}.pt";os.link(self.path,f)
    train.save_checkpoint=paired;BufferedCheckpointWriter._publish=frozen
    status_updates=[]
    if os.environ.get('FORESTCRAFT_STATUS_PROBE'):
        publish_status=train._atomic_write_json
        def verify_status(path,doc):
            old=path.open('rb') if path.exists() else None
            try:
                before=old.read() if old else None
                publish_status(path,doc)
                assert json.loads(path.read_bytes())==doc
                if old:
                    old.seek(0)
                    assert old.read()==before and os.fstat(old.fileno()).st_ino!=path.stat().st_ino
                status_updates.append(doc['version'])
            finally:
                if old:old.close()
        train._atomic_write_json=verify_status
    train.main(['--config',str(settings)])
    rows=[json.loads(l) for l in (actual/'log.jsonl').read_text().splitlines()];last=rows[-1];state=torch.load(actual/'latest.pt',mmap=True,map_location='cpu',weights_only=False)
    assert state['version']==last['version'] and state['total_steps']==last['total_steps']>=stop_at
    assert all(q['nan_skipped']==0 for q in rows) and state['opt']['state'] and state['muon']['buf'] and state['ema']
    assert [q['version'] for q in rows if q['version']>start and q['version']%2==0]==expected and expected
    for v in expected:assert same(torch.load(refs/f'{v}.pt',mmap=True,map_location='cpu',weights_only=False),torch.load(history/f'{v}.pt',mmap=True,map_location='cpu',weights_only=False))
    if os.environ.get('FORESTCRAFT_STATUS_PROBE'):assert status_updates==list(range(start+1,state['version']+1))
    return dict(start=start,version=state['version'],steps=state['total_steps'],captured=expected,all_fields_equal=True,full_native=True,status_updates=status_updates)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--job',type=Path);ap.add_argument('--budget',type=int);a=ap.parse_args()
    if a.job:
        result=stage(a.job,a.budget);(a.job/'release.json').write_text(json.dumps(result))
    else:
        results=[]
        with tempfile.TemporaryDirectory(dir=here) as temp:
            directory=Path(temp)
            for j in range(2):
                budget=480 if j==0 else results[-1]['steps']+310
                subprocess.run([sys.executable,'-u',__file__,'--job',str(directory),'--budget',str(budget)],check=True,timeout=300)
                results.append(json.loads((directory/'release.json').read_text()))
        assert results[0]['version']==results[1]['start']
        f=Path(os.environ.get('FORESTCRAFT_ENTRY_RESULT',root/'python/runs/forestcraft_colab/performance_5000/checkpoint-io/native-entry-smoke.json'))
        f.write_text(json.dumps(results,indent=2)+'\n')
