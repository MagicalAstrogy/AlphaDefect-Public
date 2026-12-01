"""Paired, held-out native full runs with the exact same published Forestcraft policy."""
import argparse
import json
from pathlib import Path
import statistics
import subprocess
import sys
import time

here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent/'glade-lesson'))
from build_roles import read, save, sha, run
from verify_previews import work, old, new

out=run/'performance_5000/learning-diagnostics/conditional-preview-games'
weights=here/'onpolicy-rate/initial.pt'


def design():
    cap=read(here.parent/'step-continuation/natural-limit.json')
    rules=read(work/'verified.json')
    assert sha(weights)==cap['sha'] and sha(old)==rules['incumbent'] and sha(new)==rules['candidate']
    spec=dict(version=cap['version'],source_steps=cap['steps'],weights='ema',checkpoint=cap['sha'],
              ascension=10,archetypes=cap['course']['focus'],nostalgic_cards=True,full_card_pool=True,
              seeds=[f'FOREST-V30-PREVIEW-PAIR-{i:03}' for i in range(80)],
              engines={'reference':rules['incumbent'],'corrected':rules['candidate']},concurrency=1)
    path=out/'design.json'
    if path.is_file():assert read(path)==spec
    else:save(path,spec)
    return spec


def exam(arm,spec):
    import quality_probe as probe
    from sts2rl import evaluator
    dll=old if arm=='reference' else new
    evidenced=[]
    normal=evaluator.VecEnv
    def create(envs,**kw):
        assert envs==spec['concurrency']
        v=normal(envs,dll=dll,**kw)
        for e in v.envs:
            p=e._proc.p
            assert Path(p.args[1]).resolve()==dll.resolve() and p.args[2]=='serve'
            evidenced.append(p.pid)
        return v
    evaluator.VecEnv=create
    ck=probe.torch.load(weights,mmap=True,weights_only=False,map_location='cpu')
    cfg_path=work/'exam-config.json';save(cfg_path,ck['config'])
    cfg=probe.TrainConfig.from_args(['--config',str(cfg_path)])
    assert cfg.eval_merge_equiv and cfg.eval_use_ema and cfg.full_card_pool and cfg.nostalgic_cards
    probe.torch.set_num_threads(2);probe.torch.set_num_interop_threads(1)
    net=probe.PolicyValueNet(cfg.model).eval()
    state={k:ck['ema'].get(k,v).to(v.dtype) for k,v in ck['state'].items()}
    probe.load_state(net,state);del state,ck
    path=out/(arm+'-games.jsonl')
    rows=probe.full_runs(net,cfg,spec,path,envs=1)
    assert {r['seed'] for r in rows}==set(spec['seeds'])
    assert evidenced or (out/(arm+'.json')).is_file()
    save(out/(arm+'.json'),dict(version=spec['version'],native=sha(dll),checkpoint=spec['checkpoint'],games_sha=sha(path),
                                games=len(rows),wins=sum(r['win'] for r in rows),finished=sum(r['finished'] for r in rows),
                                mean_floor=statistics.mean(r['floor'] for r in rows),act3=sum(r['act']>=2 for r in rows),
                                stuck=sum(r['stuck'] for r in rows),engine_processes=evidenced,at=time.time()))


def compare(spec):
    arms={}
    for arm in spec['engines']:
        path=out/(arm+'-games.jsonl');summary=read(out/(arm+'.json'))
        assert summary['games_sha']==sha(path) and summary['native']==spec['engines'][arm]
        arms[arm]={v['seed']:v for v in map(json.loads,path.read_text().splitlines())}
    a,b=arms['reference'],arms['corrected'];assert set(a)==set(b)==set(spec['seeds'])
    save(out/'result.json',dict(reference=read(out/'reference.json'),corrected=read(out/'corrected.json'),
            wins_gained=sum(b[k]['win'] and not a[k]['win'] for k in a),wins_lost=sum(a[k]['win'] and not b[k]['win'] for k in a),
            paired_mean_floor_change=statistics.mean(b[k]['floor']-a[k]['floor'] for k in a),
            same_floor_and_outcome=sum((a[k]['floor'],a[k]['win'])==(b[k]['floor'],b[k]['win']) for k in a),
            design_sha=sha(out/'design.json'),at=time.time()))


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('mode',choices=['schedule','reference','corrected']);mode=ap.parse_args().mode
    spec=design()
    if mode=='schedule':
        for arm in spec['engines']:
            if (out/(arm+'.json')).is_file():continue
            with (work/(arm+'-exam.log')).open('a') as log:
                subprocess.run([sys.executable,'-u',__file__,arm],check=True,stdout=log,stderr=subprocess.STDOUT)
        compare(spec)
    else:exam(mode,spec)
