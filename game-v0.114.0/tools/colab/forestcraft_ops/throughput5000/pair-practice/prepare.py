"""Verify the training-only double-boss bank on the new native and audit the standard curriculum's draw."""
from collections import Counter
import gzip
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import time
here=Path(__file__).resolve().parent;t=here.parent
sys.path.insert(0,str(t/'arrow-release'))
from package_arrow import tree,root,run,read,save,sha
out=run/'performance_5000/pair-practice';out.mkdir(exist_ok=True)
def record(name,r):
    for d in (here,out):save(d/(name+'.json'),r)
def prepare():
    previous=read(t/'arrow-release/tpu-release.json');img=tree('tpu',previous);game=img/'game-v0.114.0';dll=game/'engine/Sts2Headless/bin/Release/net9.0/Sts2Headless.dll'
    assert sha(dll)==previous['native']==read(t/'arrow-release/tpu-suite.json')['native']
    diag=run/'performance_5000/learning-diagnostics';split=read(diag/'solver-practice-chains/split.json')
    labels=run/'solver/boss3-chain-verified-training.jsonl';stock=run/'solver/act3-chain-training-tickets.json.gz'
    assert sha(labels)==read(diag/'solver-practice-chains/result.json')['labels_sha256'] and sha(stock)==split['source']
    verified={r['id']:r for l in labels.open() if (r:=json.loads(l))}
    original={r['id']:r['spec'] for r in json.loads(gzip.decompress(stock.read_bytes()))}
    assert set(verified)<=set(split['training']) and not set(verified)&set(split['reserved']) and len(verified)==16
    os.environ.update(STS2_DLL=str(dll),STS2_DOTNET=str(img/'dotnet/dotnet'),STS2_GAME_DIR=str(game/'game/v0.114.0'),
                      STS2_VOCAB=str(game/'engine/catalog/vocab.txt'),STS2_NO_DOWNSIDE_RELICS=str(game/'engine/catalog/no_downside_relics.txt'),
                      DOTNET_EnableWriteXorExecute='0',DOTNET_TieredPGO='1',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
    sys.path.insert(0,str(game/'python'))
    from sts2env import Sts2Env
    from sts2env.protocol import parse
    from sts2rl.config import TrainConfig
    from sts2rl.catalog import Catalog
    from sts2rl.curriculum import CombatCurriculum,CurriculumConfig,SnapshotPools
    from sts2rl.solver_pool import SolverPool
    import numpy as np
    cfg_file=img/previous['config_member'];assert sha(cfg_file)==previous['config_sha']
    cfg=TrainConfig.from_args(['--config',str(cfg_file)])
    assert cfg.solver_share==0 and cfg.solver_same_seed==.5 and cfg.max_policy_lag==6 and cfg.rolling_archetypes
    policy=read(diag/'certified-pair-intake/result.json')
    assert all(policy[k]['decisions']==24576 for k in ('real','cert-reroll','cert-mixed'))
    design=dict(parent=previous['bundle'],native=sha(dll),config=previous['config_sha'],training=sha(labels),split=sha(diag/'solver-practice-chains/split.json'),
                eligible=sorted(verified),reserved_count=len(split['reserved']),target_changes=dict(solver_share=.3,solver_same_seed=0.),
                coverage='Real randomized training states only. The 30 percent draw applies only within eligible realized Boss practice. Only Act 3 has verified labels. Use fresh encounter RNG on every certified start.',
                condition='Compare genuine optimized rows, reach and terminal wins. Keep normal exploration, lag limit, total concurrent worlds, gameplay, fixed full-run exams and the complete archetype curriculum.',
                starting_intake={k:policy[k]['groups']['all']['wins'] for k in ('real','cert-reroll','cert-mixed')})
    dest=here/'design.json'
    if dest.exists():assert read(dest)==design
    else:record('design',design)
    rows=[];footprint={};bank=here/'training.jsonl'
    with Sts2Env(dll) as env:
        for key,item in sorted(verified.items()):
            sp=item['spec'];assert sp==original[key] and sp['act']==2 and sp['ascension']==10 and sp['next_encounter']
            env._proc.send(dict(op='reset',mode='combat',spec=sp,obs_format=30,privileged=False,**cfg.cut_flags()));o=parse(env._proc.recv())
            actual=json.loads(env.player()['snapshot'])['archetype_run_data'];assert actual==json.loads(sp['player_snapshot'])['archetype_run_data']
            assert actual['FullCardPoolEnabled'] and actual['NostalgicCardsEnabled'] and actual['ResolvedPoolChecksum']
            second=False
            for action in item['proof']:
                assert not o.done and not o.stuck and 0<=action<o.num_actions
                o=env.step(action);second|=bool(o.header[23])
            assert second and o.done and o.victory and not o.stuck and o.hp==item['end_hp'] and o.hp>0
            rows.append(dict(id=key,act=2,spec=sp,win=True,end_hp=o.hp))
            footprint[key]=dict(actions=len(item['proof']),hp=o.hp,pair=[sp['encounter'],sp['next_encounter']],pool=actual['ResolvedPoolChecksum'])
    tmp=bank.with_suffix('.incoming');tmp.write_text(''.join(json.dumps(x,separators=(',',':'))+'\n' for x in rows));tmp.replace(bank)
    cfg.solver_share=.3;cfg.solver_same_seed=0.
    pools=SnapshotPools(256)
    for key in split['training']:
        sp=original[key];pools.add(dict(act=2,encounter=sp['encounter'],room='Boss'),sp['player_snapshot'],next_encounter=sp['next_encounter'],archetypes=sp['archetypes'])
    # An exact conditional test of first-boss draws when this slot already contains one of the ordinary 46 genuine decks.
    with tempfile.TemporaryDirectory(dir=here) as tmp:
        cfg.run_dir=tmp;solver=SolverPool(cfg,900);solver.labeled.write_bytes(bank.read_bytes());solver.refresh();assert set(solver.by_id)==set(verified)
        cur=CombatCurriculum(Catalog(),CurriculumConfig.for_character(cfg.character),seed=829041)
        cur.set_archetypes(cfg.active_archetypes,nostalgic_cards=True)
        cur.boss_act_probs=(0.,0.,1.)
        probes=Counter();picked=set();seeds=set()
        for _ in range(4000):
            q=cur.sample(0,boss_fraction=1.,pools=pools,real_share=1.,solver=solver,solver_share=cfg.solver_share,
                         chain_share=cfg.boss_chain_share,archetypes=cfg.active_archetypes)
            tag=q.get('cert')
            if tag:
                assert q['player_snapshot']==verified[tag]['spec']['player_snapshot'] and q['next_encounter']==verified[tag]['spec']['next_encounter']
                assert q['seed']!=verified[tag]['spec']['seed'] and q['seed'] not in seeds
                picked.add(tag);seeds.add(q['seed'])
            probes['verified_pair' if tag else 'regular_pair' if q.get('next_encounter') else 'single']+=1
        assert picked==set(verified)
        rng=np.random.default_rng(28092)
        assert solver.sample(2,rng,77,archetypes=['wood','machina','natura','beast']) is None
    result=dict(native=sha(dll),bank=sha(bank),bytes=bank.stat().st_size,actions=sum(x['actions'] for x in footprint.values()),cases=footprint,
                pairs=len(set(tuple(x['pair']) for x in footprint.values())),training=len(split['training']),held_out=len(split['reserved']),scheduler=probes,
                different_fresh_seeds=len(seeds),at=time.time())
    record('verified',result);print(result['actions'],result['pairs'],probes)
if __name__=='__main__':prepare()
