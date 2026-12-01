"""Recover the two unfinished Act-start simulations on the measured production native and its proposed successor."""
import gzip
import json
import os
from pathlib import Path
import sys
import threading
import time
from act_training import here,t,lab,base,read,save,sha,release,image,game,dll,out
work=here/'act-training/incidents';work.mkdir(exist_ok=True)
import torch
from sts2rl import evaluator
from sts2rl.config import TrainConfig
from sts2rl.model import load_state,PolicyValueNet
from sts2rl.features import collate_ragged
class Count:
    def __init__(self,net):self.n=0;self.net=net
    def from_ragged(self,rg,device):
        self.n+=len(rg.header);return self.net(collate_ragged(rg).to(device))
def main():
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    cfg=TrainConfig.from_args(['--config',str(image/release['config_member'])])
    d=read(out/'design.json');assert sha(lab/'parent.pt')==d['checkpoint']
    p=base.run/'solver/act-training-starts.json.gz';assert sha(p)==read(out/'captured.json')['sha256']
    bank=json.loads(gzip.decompress(p.read_bytes()));ck=torch.load(lab/'parent.pt',mmap=True,weights_only=False,map_location='cpu')
    net=PolicyValueNet(cfg.model).eval();load_state(net,ck['state']);del ck
    source=[r for l in (out/'runs.jsonl').open() if (r:=json.loads(l))['stuck']];assert len(source)==2
    ans=[];orig=evaluator.VecEnv
    for role,native in [('current',dll),('candidate',here/'arrow-branches/candidate/Sts2Headless.dll')]:
        log=work/(role+'.log')
        with log.open('wb') as stream,torch.inference_mode():
            evaluator.VecEnv=lambda n,**kw:orig(n,dll=native,log=stream,engine='csharp')
            for r in source:
                k=r['source'];rep=r['future'];number=sorted(bank).index(k)*2+rep+1
                req=dict(mode='run',act_start=bank[k]['2'],seed=r['seed'],ascension=10,character=cfg.character,
                         archetypes=d['archetypes'],snapshots=True,route_summary=cfg.route_summary,privileged=True,**cfg.cut_flags())
                if cfg.manual_gold_start is not None and d['version']>=cfg.manual_gold_start+cfg.manual_gold_span:req['auto_gold']=False
                queue=iter([(req,evaluator.MODE_RUN,'run')]);count=Count(net)
                row,=evaluator.play(count,'cpu',lambda:next(queue,None),1,threading.Event(),caps=dict(run=cfg.max_steps_run,combat=cfg.max_steps_combat,fight=cfg.max_steps_fight),
                                    time_cap=cfg.eval_time_cap,version=d['version'],policy=dict(temp=1.,explore=cfg.explore_probs,seed=d['rng_base']+number))
                if role=='current':assert (count.n,row['floor'],row['stuck'])==(r['decisions'],r['floor'],r['stuck'])
                ans.append(dict(role=role,native=sha(native),seed=r['seed'],moves=count.n,floor=row['floor'],stuck=row['stuck'],win=row['win']))
        faults=[json.loads(l.partition('] ')[2]) for l in log.open() if l.startswith('[stuck-detail]')]
        for q in ans:
            if q['role']==role:
                note=next((x for x in faults if json.loads(x['reset'])['seed']==q['seed']),None)
                q['error']=note['error'].splitlines()[:3] if note else None
    evaluator.VecEnv=orig
    save(out/'incidents.json',dict(cases=ans,at=time.time()))
if __name__=='__main__':main()
