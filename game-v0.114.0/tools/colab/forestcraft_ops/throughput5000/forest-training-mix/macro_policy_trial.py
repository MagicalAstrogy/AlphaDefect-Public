"""Compare an on-policy macro temperature with the matched same-checkpoint PPO control."""
import collections
import fcntl
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time
import onpolicy_rate as study

work=study.here/'macro-policy-trial';work.mkdir(exist_ok=True)
out=study.report.parent/'macro-policy-trial';out.mkdir(exist_ok=True)
temperature=.6
original_actor=study.seeded_actor

def design():
    spec=study.design()
    source=study.report.parent/'macro-temperature/result.json'
    prior=study.read(source)
    assert prior['arms']['1.0']['n']==prior['arms']['0.6']['n']==48
    assert prior['arms']['0.6']['act3']>prior['arms']['1.0']['act3']
    standard=study.read(study.report/'original-training.json')
    assert standard['effective_steps']==262144 and standard['start_sha256']==spec['initial_sha']
    plan=dict(control=standard['final_sha256'],start=spec['initial_sha'],native=spec['native'],
              matched=study.sha(study.report/'design.json'),evidence=study.sha(source),effective_steps=spec['effective_steps'],
              actor_temperature=temperature,learner_temperature=temperature,apply='Only the policy logits on macro decisions during training. Combat, values and the ordinary merged-greedy full-game exam are unchanged.',
              fixed='Same native actors, course, original Adam/Muon and EMA, three PPO epochs, step count, seeds and forced exploration. The action sampler and learner both use the sharpened policy before normal exploration corrections.',
              matched_restart=study.read(study.study/'matched-restart.json')['version'],eval_seeds=spec['seeds'],weights=spec['eval_weights'])
    dest=out/'design.json'
    if dest.exists():assert study.read(dest)==plan
    else:study.save(dest,plan)
    return spec

def install_temperature():
    import quality_probe
    import torch
    from sts2rl.model import PolicyValueNet
    original=PolicyValueNet.forward_all
    if getattr(original,'forest_training_temperature',None)==temperature:return
    def adjusted(self,b):
        logits,value,phi,aux=original(self,b)
        logits=torch.where(b['macro'][:,None],logits/temperature,logits)
        return logits,value,phi,aux
    adjusted.forest_training_temperature=temperature
    PolicyValueNet.forward_all=adjusted

def training_actor(rank,cfg,weights_path,output,stop):
    install_temperature()
    original_actor(rank,cfg,weights_path,output,stop)

def numeric_check(spec):
    import quality_probe as probe
    import numpy as np
    import pickle
    import torch
    from sts2rl.features import collate_ragged,macro_rows
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    ck=torch.load(study.initial,map_location='cpu',weights_only=False,mmap=True)
    assert ck['version']==spec['start_version']
    cfg=probe.TrainConfig.from_args(['--config',str(study.study/'original/training.json')])
    net=probe.PolicyValueNet(cfg.model).eval();probe.load_state(net,ck['state']);del ck
    with (study.here.parent/'corpus/parity-corpus.pkl').open('rb') as f:rg=pickle.load(f)['data']
    masks=macro_rows(rg.header,rg.modes());rng=np.random.default_rng(672093)
    ids=np.concatenate([rng.choice(np.flatnonzero(masks==b),min(160,int(np.sum(masks==b))),replace=False) for b in (False,True)])
    rng.shuffle(ids);original=probe.PolicyValueNet.forward_all
    install_temperature();totals=collections.Counter();max_error=0.;off_loss=[]
    with torch.no_grad():
        for i in range(0,len(ids),6):
            batch=collate_ragged(rg.select(ids[i:i+6])).to('cpu')
            old,value,z,aux=original(net,batch)
            actor,va,za=net.forward_phi(batch)
            new,vb,zb,newaux=net.forward_all(batch)
            mask=batch['macro']
            assert torch.equal(actor,new) and torch.equal(va,value) and torch.equal(vb,value) and torch.equal(za,z) and torch.equal(zb,z)
            assert torch.equal(old[~mask],new[~mask]) and torch.equal(old[mask]/temperature,new[mask])
            for k in aux:
                if isinstance(aux[k],torch.Tensor):assert torch.equal(aux[k],newaux[k])
            for before,after,macro in zip(old.float(),new.float(),mask):
                finite=torch.isfinite(before);assert torch.equal(finite,torch.isfinite(after))
                log0=torch.log_softmax(before[finite],-1)
                log1=torch.log_softmax(after[finite],-1)
                sample=torch.distributions.Categorical(logits=after).logits[finite]
                max_error=max(max_error,float(abs(sample-log1).max()))
                totals['macro' if bool(macro) else 'combat']+=1
                if bool(macro):off_loss.append(float((log1.exp()*((log0-log1).exp().sub(1).abs()>.2)).sum()))
    assert totals['macro']>8 and totals['combat']>8 and max_error<2e-4
    study.save(out/'matched-policy.json',dict(rows=totals,same_actor_learner_logits=True,max_initial_log_error=max_error,
                                              mean_initial_macro_clipped_mass_if_only_actor_tempered=float(np.mean(off_loss)),
                                              native=spec['native'],at=time.time()))
def score(spec):
    tables={}
    for wd in spec['eval_weights']:
        def rows(who):
            p=study.report/f'{who}-{wd}-runs.jsonl';assert study.sha(p)==study.read(study.report/f'{who}-{wd}.json')['run_sha']
            return {r['seed']:r for l in p.open() if (r:=json.loads(l))}
        ref=rows('original');test=rows('macrotemp');assert set(ref)==set(test)==set(spec['seeds'])
        import numpy as np
        delta=np.array([int(test[k]['win'])-int(ref[k]['win']) for k in sorted(ref)])
        boot=np.random.default_rng(61566).choice(delta,(5000,len(ref))).mean(axis=1)
        tables[wd]=dict(matched=len(delta),control=sum(x['win'] for x in ref.values()),treatment=sum(x['win'] for x in test.values()),
                        gained=int((delta>0).sum()),lost=int((delta<0).sum()),win_rate_change=float(delta.mean()),
                        paired_bootstrap_95=np.quantile(boot,[.025,.975]).tolist(),floor_change=statistics.mean(test[k]['floor']-ref[k]['floor'] for k in ref),
                        stuck=[sum(x['stuck'] for x in v.values()) for v in (ref,test)])
    study.save(out/'result.json',dict(pairs=tables,design=study.sha(out/'design.json'),at=time.time()))
def main():
    spec=design();mode=sys.argv[-1]
    if mode=='schedule':
        # The preceding equal-rate and segment trials use the same desktop CPU/memory allowance.
        while not (study.report.parent/'macro-segment/result.json').exists():time.sleep(40)
        for action in ('check','train','raw','ema'):
            with (work/(action+'.log')).open('ab') as sink:
                subprocess.run([sys.executable,'-u',__file__,action],check=True,stderr=subprocess.STDOUT,stdout=sink)
        score(spec);return
    with (study.here.parent/'boss-confirmation/native-study-slot.lock').open('a') as native,(study.here/'local-study-memory.lock').open('a') as slot:
        fcntl.flock(native,fcntl.LOCK_EX)
        fcntl.flock(slot,fcntl.LOCK_EX if mode in ('train','check') else fcntl.LOCK_SH)
        if mode=='check':numeric_check(spec);return
        if mode=='train':
            assert study.read(out/'matched-policy.json')['same_actor_learner_logits']
            study.rates={**study.rates,'macrotemp':study.rates['original']}
            study.seeded_actor=training_actor;install_temperature();study.train_arm('macrotemp',spec,collection_timeout=300)
            a=study.read(study.study/'original/training.json');b=study.read(study.study/'macrotemp/training.json')
            assert {k for k in a.keys()|b.keys() if a.get(k)!=b.get(k)}=={'run_dir'}
            study.save(out/'training.json',study.read(study.report/'macrotemp-training.json'));return
        assert mode in ('raw','ema')
        # This is a new process with the original policy readout.
        study.examine('macrotemp',mode,spec)
if __name__=='__main__':main()
