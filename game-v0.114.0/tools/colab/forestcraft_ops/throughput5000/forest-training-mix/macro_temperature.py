"""Measure how a lower noncombat sampling temperature changes actual native full-run training exposure."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import statistics
import sys
import tarfile
import threading
import time

here=Path(__file__).resolve().parent;t=here.parent;lab=here/'macro-temperature';lab.mkdir(exist_ok=True)
sys.path.insert(0,str(t/'glade-lesson'))
from build_roles import read,root,run,save,sha
release=read(t/'checkpoint-io/g4-release.json');image=Path(release['directory'])/'extracted';game=image/'game-v0.114.0'
os.environ.update(STS2_DOTNET=str(image/'dotnet/dotnet'),STS2_GAME_DIR=str(game/'game/v0.114.0'),
    STS2_DLL=str(game/'engine/Sts2Headless/bin/Release/net9.0/Sts2Headless.dll'),STS2_VOCAB=str(game/'engine/catalog/vocab.txt'),
    STS2_NO_DOWNSIDE_RELICS=str(game/'engine/catalog/no_downside_relics.txt'),DOTNET_EnableWriteXorExecute='0',DOTNET_TieredPGO='1',
    OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
sys.path.insert(0,str(game/'python'))
import numpy as np
import torch
from sts2env.protocol import DecisionKind as Kind
from sts2rl.config import TrainConfig
from sts2rl.evaluator import MODE_RUN,play
from sts2rl.features import collate_ragged
from sts2rl.model import PolicyValueNet,load_state
out=run/'performance_5000/learning-diagnostics/macro-temperature';out.mkdir(parents=True,exist_ok=True)


def prepare():
    start=read(t/'checkpoint-io/g4-started.json');prior=read(t/'checkpoint-io/g4-fenced.json')
    assert start['sha']==prior['sha'] and start['version']==prior['version'] and not prior['course']['mastered']
    cfg=read(image/release['config_member']);assert cfg['explore_probs'] and not cfg['explore_temper'] and not cfg['macro_greedy']
    design=dict(version=start['version'],steps=start['steps'],checkpoint=start['sha'],weights='raw',native=release['native'],
                archetypes=prior['course']['focus'],ascension=10,source=sha(game/'python/sts2rl/evaluator.py'),
                noncombat_temperature=[1.0,0.6],combat_temperature=1.0,exploration=cfg['explore_probs'],rng_base=732076,
                seeds=[f'FOREST-FULL-MACRO-TEMP-{i:03d}' for i in range(48)])
    if (out/'design.json').is_file():assert read(out/'design.json')==design
    else:save(out/'design.json',design)
    weight=lab/'boundary.pt'
    if not weight.exists():
        live=run/'latest.pt'
        if sha(live)==design['checkpoint']:os.link(live,weight)
        else:
            temp=weight.with_suffix('.building')
            with tarfile.open(t/'checkpoint-io/source-generation/state.tar') as source,temp.open('wb') as dest:
                shutil.copyfileobj(source.extractfile('runs/forestcraft/latest.pt'),dest,4<<20)
            assert sha(temp)==design['checkpoint'];temp.replace(weight)
    assert sha(weight)==design['checkpoint'] and sha(Path(os.environ['STS2_DLL']))==design['native']
    return design,weight


class MacroPolicy:
    def __init__(self,net,temp):
        self.net=net;self.temp=temp;self.count=0;self.shape=np.zeros(3,dtype=np.float64)
    def from_ragged(self,rg,device):
        logits,value=self.net(collate_ragged(rg).to(device))
        mask=(rg.header[:,11]==0) & ~np.isin(rg.header[:,1],(Kind.COMBAT,Kind.GAME_OVER,Kind.STUCK))
        if not mask.any():return logits,value
        raw=logits[mask].float();scaled=raw/self.temp
        p=raw.softmax(-1);lp=raw.log_softmax(-1).nan_to_num(neginf=0.)
        q=scaled.softmax(-1);lq=scaled.log_softmax(-1).nan_to_num(neginf=0.)
        self.count+=int(mask.sum());self.shape+=np.array([float(-(p*lp).sum()),float(-(q*lq).sum()),float((q*(lq-lp)).sum())])
        if self.temp!=1.0:logits=logits.clone();logits[mask]=scaled.to(logits.dtype)
        return logits,value


def train_exposure():
    spec,ck=prepare();data=torch.load(ck,map_location='cpu',mmap=True,weights_only=False)
    cfg=TrainConfig.from_args(['--config',str(image/release['config_member'])])
    assert spec['version']==data['version'] and cfg.nostalgic_cards and cfg.full_card_pool and cfg.eval_merge_equiv
    torch.set_num_threads(2);torch.set_num_interop_threads(1)
    net=PolicyValueNet(cfg.model).eval();load_state(net,data['state']);del data
    caps=dict(run=cfg.max_steps_run,combat=cfg.max_steps_combat,fight=cfg.max_steps_fight)
    records=out/'runs.jsonl';seen={(r['seed'],r['temperature']) for r in map(json.loads,records.read_text().splitlines())} if records.exists() else set()
    for i,seed in enumerate(spec['seeds']):
        for temp in (spec['noncombat_temperature'] if i%2==0 else reversed(spec['noncombat_temperature'])):
            if (seed,temp) in seen:continue
            policy=MacroPolicy(net,temp)
            req=dict(mode='run',character=cfg.character,ascension=10,seed=seed,archetypes=spec['archetypes'],snapshots=True,
                     tag=i,route_summary=cfg.route_summary,**cfg.cut_flags(evaluating=True))
            if cfg.manual_gold_start is not None and spec['version']>=cfg.manual_gold_start+cfg.manual_gold_span:req['auto_gold']=False
            tasks=iter([(req,MODE_RUN,'run')])
            with torch.inference_mode():
                row,=play(policy,'cpu',lambda:next(tasks,None),1,threading.Event(),caps=caps,version=spec['version'],
                          time_cap=cfg.eval_time_cap,policy=dict(temp=1.,explore=cfg.explore_probs,seed=spec['rng_base']+i))
            assert row['seed']==seed and row['archetypes']==spec['archetypes'] and policy.count>0
            rec=dict(seed=seed,temperature=temp,version=spec['version'],win=bool(row['win']),stuck=bool(row['stuck']),
                     finished=bool(row['finished']),act=row['act'],floor=row['floor'],macro=policy.count,
                     pre_exploration_entropy_sum=list(policy.shape[:2]),sampling_kl_sum=float(policy.shape[2]))
            if temp==1.:assert abs(rec['sampling_kl_sum'])<1e-9
            with records.open('a') as stream:stream.write(json.dumps(rec)+'\n')
            seen.add((seed,temp))
    rows=[json.loads(l) for l in records.read_text().splitlines()]
    assert len(rows)==2*len(spec['seeds'])
    arms={tmp:{r['seed']:r for r in rows if r['temperature']==tmp} for tmp in (1.,.6)}
    assert set(arms[.6])==set(arms[1.])==set(spec['seeds'])
    def summary(group):
        values=list(group.values());count=sum(v['macro'] for v in values)
        return dict(n=len(values),wins=sum(v['win'] for v in values),finished=sum(v['finished'] for v in values),
                    stuck=sum(v['stuck'] for v in values),act3=sum(v['act']>=2 for v in values),mean_floor=statistics.mean(v['floor'] for v in values),
                    macro_decisions=count,action_entropy=sum(v['pre_exploration_entropy_sum'][1] for v in values)/count)
    diff=np.array([arms[.6][s]['floor']-arms[1.][s]['floor'] for s in spec['seeds']])
    boot=np.random.default_rng(37622).choice(diff,size=(4000,len(diff))).mean(axis=1)
    save(out/'result.json',dict(design_sha=sha(out/'design.json'),data_sha=sha(records),arms={str(k):summary(v) for k,v in arms.items()},
         paired_mean_floor_change=float(diff.mean()),paired_bootstrap_95=np.quantile(boot,[.025,.975]).tolist(),
         wins_gained=sum(arms[.6][s]['win'] and not arms[1.][s]['win'] for s in spec['seeds']),
         wins_lost=sum(arms[1.][s]['win'] and not arms[.6][s]['win'] for s in spec['seeds']),at=time.time()))
if __name__=='__main__':train_exposure()
