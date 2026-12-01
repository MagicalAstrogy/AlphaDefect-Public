"""Exercise the production learner's phase transition in a small, isolated CPU training run."""
import hashlib,json,os,subprocess,sys,time
from pathlib import Path
import torch
from package_course import here,read,record,package
q=read(here/'g4-release.json');img=package.tree('g4',q);project=img/'game-v0.114.0'
sys.path.insert(0,str(project/'python'))
from sts2rl.archetypes import ensure_archetype_state, PHASE_SHADOWVERSE_BOSSES
from sts2rl.config import TrainConfig
from sts2rl.model import PolicyValueNet
def main():
    scratch=here/'smoke-run'
    scratch.mkdir(exist_ok=True,mode=0o700)
    cfg=TrainConfig.for_character("FORESTCRAFT")
    cfg.run_dir=str(scratch);cfg.shadowverse_boss_curriculum=True;cfg.total_steps=320
    cfg.actors=1;cfg.envs_per_actor=2;cfg.actor_threads=1;cfg.learner_threads=1;cfg.learner_device=cfg.actor_device="cpu"
    cfg.batch_steps=64;cfg.minibatch=32;cfg.epochs=1;cfg.eval_runs=0;cfg.eval_envs=0;cfg.save_every=1
    cfg.run_fraction=.5;cfg.boss_fraction=1.;cfg.run_segment_steps=16;cfg.ema_decay=.97;cfg.optimizer="muon";cfg.seed=41915
    cfg.model.d=32;cfg.model.heads=4;cfg.model.layers=1
    fixture=here/'transition-smoke-config.json';fixture.write_text(json.dumps(cfg.to_dict()))
    if not (scratch/'standard_mastered.pt').is_file():
        torch.manual_seed(9173)
        net=PolicyValueNet(cfg.model)
        weights=scratch/'standard_mastered.pt';torch.save(net.state_dict(),weights)
        h=hashlib.sha256(weights.read_bytes()).hexdigest()
        state=ensure_archetype_state(scratch,cfg);state.update(phase=PHASE_SHADOWVERSE_BOSSES,epoch=8,locked=[],
            active=state['all_archetypes'],retired=state['all_archetypes'],standard_mastered_version=0,standard_snapshot_sha256=h)
        (scratch/'archetypes_state.json').write_text(json.dumps(state))
    env=dict(os.environ,STS2_DOTNET=str(img/'dotnet/dotnet'),STS2_DLL=str(project/'engine/Sts2Headless/bin/Release/net9.0/Sts2Headless.dll'),
        STS2_GAME_DIR=str(project/'game/v0.114.0'),STS2_VOCAB=str(project/'engine/catalog/vocab.txt'),
        STS2_NO_DOWNSIDE_RELICS=str(project/'engine/catalog/no_downside_relics.txt'),DOTNET_EnableWriteXorExecute='0',
        DOTNET_TieredPGO='1',MALLOC_ARENA_MAX='2',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
    with (here/'transition-smoke-learner.log').open('ab') as f:
        subprocess.run([sys.executable,'-I',str(project/'python/train_defect.py'),'--config',str(fixture)],stdout=f,stderr=subprocess.STDOUT,
                       cwd=project,env=env,timeout=540,check=True)
    start=read(scratch/'boss_stage_start.json');ck=torch.load(scratch/'latest.pt',map_location='cpu',weights_only=False,mmap=True)
    rows=[json.loads(line) for line in (scratch/'log.jsonl').read_text().splitlines()]
    after=[r for r in rows if r['version']>start['first_policy_version'] and r['epochs']>0 and not r['nan_skipped']]
    assert after and ck['boss_stage']['sha256']==start['sha256']
    record('transition-smoke',dict(isolated=True,synthetic_course_fixture=True,model_width=cfg.model.d,
         original_sha=start['sha256'],first_policy=start['first_policy_version'],final_policy=ck['version'],
         first_new_ppo=after[0]['version'],total_after=ck['total_steps']-start['total_steps'],epochs=[r['epochs'] for r in after],at=time.time()))
if __name__=='__main__':main()
