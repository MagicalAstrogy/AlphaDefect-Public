"""Test shared map and rest decisions from the released Ironclad policy in real Forestcraft runs."""
import os
import json
import sys
import time
from pathlib import Path
from macro_temperature import (Kind,PolicyValueNet,TrainConfig,collate_ragged,game,here,image,load_state,np,
                               read,release,root,run,save,sha,threading,torch)
from sts2rl.evaluator import MODE_RUN,play
from sts2rl.features import Ragged
from sts2rl.model import ModelConfig,zero_new_vocab
from sts2env import Sts2Env

lab=here/'transfer-policy';report=run/'performance_5000/learning-diagnostics/shared-map-rest';report.mkdir(parents=True,exist_ok=True)
teacher=lab/'ironclad_ema_v24782.pt'
forest=here/'macro-temperature/boundary.pt'
project=root.parent;manifest=next(x for x in read(project/'weights/MANIFEST_v6.json') if x['file']==teacher.name)
vocab=(game/'engine/catalog/vocab.txt').read_text().splitlines();base_vocab=(project/'engine/catalog/vocab.txt').read_text().splitlines()
assert vocab[:len(base_vocab)]==base_vocab and manifest['vocab_n']==len(base_vocab)==2557
shared=(int(Kind.MAP),int(Kind.REST_SITE))


def load_teacher():
    assert teacher.stat().st_size==manifest['bytes'] and sha(teacher)==manifest['sha256']
    ck=torch.load(teacher,weights_only=True,mmap=True,map_location='cpu')
    assert ck['version']==manifest['version'] and ck['vocab_n']==len(base_vocab) and ck['obs_format']==28
    cfg=dict(ck['config']['model']);cfg['vocab_size']=8192
    net=PolicyValueNet(ModelConfig(**cfg)).eval();state=dict(ck['state']);changed=[]
    tables=[name+'.weight' for name,module in net.named_modules() if isinstance(module,torch.nn.Embedding) and module.num_embeddings==8192]
    for key in tables:
        prior=state[key];assert prior.shape[0]==4096
        copied=prior.new_zeros((8192,*prior.shape[1:]));copied[:ck['vocab_n']].copy_(prior[:ck['vocab_n']]);state[key]=copied;changed.append(key)
    assert len(changed)==11 and all(state[k].shape==net.state_dict()[k].shape for k in changed)
    load_state(net,state,ck['content_names']);zero_new_vocab(net,ck['vocab_n'],len(vocab))
    return net,ck


def check_adapter():
    net,ck=load_teacher()
    original=PolicyValueNet(ModelConfig(**ck['config']['model'])).eval()
    load_state(original,ck['state'],ck['content_names']);zero_new_vocab(original,ck['vocab_n'],4096)
    rows=[];caps=[]
    with Sts2Env() as env,torch.inference_mode():
        # Run the unchanged v28 adapter and the expanded adapter on genuine common-vocabulary frames.
        for i in range(3):
            obs=env.reset_run('IRONCLAD',10,f'FOREST-TRANSFER-PARITY-{i}',obs_format=28)
            for _ in range(42):
                if obs.done or obs.stuck or not obs.num_actions:break
                rg=Ragged.from_obs([obs],np.array([MODE_RUN]))
                batch=collate_ragged(rg,attend=net.cfg.macro_attend).to('cpu')
                logits,val=net(batch);same_input=max(int(obs.tok_ints[:,1].max(initial=0)),int(obs.tok_ints[:,4].max(initial=0)),int(obs.cand_ints[:,3].max(initial=0)))<len(base_vocab)
                if same_input:
                    ref,rv=original(batch);a=logits[0,:obs.num_actions];b=ref[0,:obs.num_actions]
                    assert torch.isfinite(a).all() and torch.isfinite(b).all()
                    diff=float((a-b).abs().max());vdiff=float((val-rv).abs().max());caps.append([diff,vdiff])
                    assert torch.allclose(a,b,atol=2e-5,rtol=1e-5) and torch.allclose(val,rv,atol=2e-5,rtol=1e-5)
                    rows.append(int(obs.decision))
                obs=env.step(int(logits[0,:obs.num_actions].argmax()))
    assert len(rows)>=20 and any(q in shared for q in rows)
    save(report/'adapter.json',dict(asset=teacher.name,asset_sha=manifest['sha256'],known_ids=len(base_vocab),runtime_ids=len(vocab),
        learned_id_tables=11,preserved_initial_ids=True,content_by_name=True,shared_native_v28_frames=len(rows),
        max_abs_logit=max(x[0] for x in caps),max_abs_value=max(x[1] for x in caps),decisions=sorted(set(rows)),at=time.time()))


class RoutePolicy:
    def __init__(self,main,guide,active,decisions=shared):
        self.main=main;self.guide=guide;self.active=active;self.decisions=decisions;self.used=0;self.different=0
    def from_ragged(self,rg,device):
        base,val=self.main(collate_ragged(rg,attend=self.main.cfg.macro_attend).to(device))
        mask=(rg.header[:,11]==0) & np.isin(rg.header[:,1],self.decisions)
        if not mask.any():return base,val
        assert len(rg)==1
        alt,_=self.guide(collate_ragged(rg,attend=self.guide.cfg.macro_attend).to(device));assert alt.shape==base.shape
        self.used+=1;self.different+=int(alt.argmax(-1).item()!=base.argmax(-1).item())
        return (alt if self.active else base),val


def study(isolate=False):
    proof=read(report/'adapter.json');assert proof['asset_sha']==manifest['sha256'] and proof['shared_native_v28_frames']>=20
    bound=read(here.parent/'checkpoint-io/g4-fenced.json');assert sha(forest)==bound['sha'] and bound['course']['phase']=='frontier'
    cfg=TrainConfig.from_args(['--config',str(image/release['config_member'])])
    ck=torch.load(forest,weights_only=False,mmap=True,map_location='cpu');net=PolicyValueNet(cfg.model).eval()
    load_state(net,{k:ck['ema'].get(k,v).to(v.dtype) for k,v in ck['state'].items()});del ck
    guide,foreign=load_teacher();del foreign
    design=dict(version=bound['version'],steps=bound['total_steps'],checkpoint=bound['sha'],weights='ema',native=release['native'],
                source=sha(game/'python/sts2rl/evaluator.py'),teacher=manifest['sha256'],character=cfg.character,
                decision_kinds=['MAP','REST_SITE'],seeds=[f'FOREST-MAP-REST-HOLDOUT-{i:03d}' for i in range(48)],
                arms=['forest','shared-map-rest'],archetypes=bound['course']['focus'],ascension=10)
    scope={'forest':shared,'shared-map-rest':shared,'only-map':(int(Kind.MAP),),'only-rest':(int(Kind.REST_SITE),)}
    if isolate:
        design.update(arms=['only-map','only-rest'],predecessor=sha(report/'result.json'),
                      decision_kinds_by_arm={'only-map':['MAP'],'only-rest':['REST_SITE']})
    prefix='isolated-' if isolate else ''
    df=report/(prefix+'design.json')
    if df.exists():assert read(df)==design
    else:save(df,design)
    file=report/(prefix+'runs.jsonl')
    def finished():return [json.loads(l) for l in file.read_text().splitlines()] if file.exists() else []
    for arm in design['arms']:
        seen={r['seed'] for r in finished() if r['arm']==arm}
        policy=RoutePolicy(net,guide,arm!='forest',scope[arm]);jobs=[]
        for j,seed in enumerate(design['seeds']):
            if seed in seen:continue
            req=dict(mode='run',character=cfg.character,ascension=10,seed=seed,archetypes=design['archetypes'],snapshots=True,
                     tag=j,route_summary=cfg.route_summary,**cfg.cut_flags(evaluating=True))
            if cfg.manual_gold_start is not None and design['version']>=cfg.manual_gold_start+cfg.manual_gold_span:req['auto_gold']=False
            jobs.append((req,MODE_RUN,'run'))
        def done(row):
            assert row['seed'] in design['seeds'] and row['seed'] not in seen and row['archetypes']==design['archetypes'];seen.add(row['seed'])
            data=dict(arm=arm,seed=row['seed'],win=bool(row['win']),finished=bool(row['finished']),stuck=bool(row['stuck']),floor=row['floor'],
                      act=row['act'],shared_decisions=policy.used,different_raw_argmax=policy.different)
            with file.open('a') as stream:stream.write(json.dumps(data)+'\n')
            policy.used=policy.different=0
        iterator=iter(jobs)
        if jobs:
            with torch.inference_mode():
                play(policy,'cpu',lambda:next(iterator,None),1,threading.Event(),on_result=done,policy=dict(merge=True),
                    caps=dict(run=cfg.max_steps_run,combat=cfg.max_steps_combat,fight=cfg.max_steps_fight),version=design['version'],time_cap=cfg.eval_time_cap)
        assert seen==set(design['seeds'])
    rows=finished();groups={arm:{r['seed']:r for r in rows if r['arm']==arm} for arm in design['arms']};a,b=(groups[k] for k in design['arms'])
    assert len(rows)==len(a)+len(b)==96 and set(a)==set(b)
    if isolate:
        baseline={q['seed']:q for l in (report/'runs.jsonl').read_text().splitlines() if (q:=json.loads(l))['arm']=='forest'}
        contrasts={}
        for arm,group in groups.items():
            assert set(group)==set(baseline)==set(design['seeds'])
            differences=np.array([group[s]['floor']-baseline[s]['floor'] for s in design['seeds']])
            replicates=np.random.default_rng(1792).choice(differences,(4000,len(differences))).mean(axis=1)
            contrasts[arm]=dict(runs=len(group),wins=sum(v['win'] for v in group.values()),stuck=sum(v['stuck'] for v in group.values()),
                reached_act3=sum(v['act']>=2 for v in group.values()),mean_floor=np.mean([v['floor'] for v in group.values()]),
                gained=sum(group[s]['win'] and not baseline[s]['win'] for s in group),lost=sum(baseline[s]['win'] and not group[s]['win'] for s in group),
                mean_floor_change=float(differences.mean()),paired_bootstrap_95=np.quantile(replicates,[.025,.975]).tolist())
        save(report/'isolated-result.json',dict(design=sha(df),data=sha(file),reference=sha(report/'runs.jsonl'),contrasts=contrasts,at=time.time()))
        return
    diff=np.array([b[s]['floor']-a[s]['floor'] for s in design['seeds']]);boot=np.random.default_rng(1209).choice(diff,(4000,len(diff))).mean(axis=1)
    save(report/'result.json',dict(design_sha=sha(df),runs_sha=sha(file),arms={k:dict(runs=len(v),wins=sum(r['win'] for r in v.values()),
        reached_act3=sum(r['act']>=2 for r in v.values()),floor_mean=np.mean([r['floor'] for r in v.values()]),
        finished=sum(r['finished'] for r in v.values()),stuck=sum(r['stuck'] for r in v.values()),
        changed_raw_top=sum(r['different_raw_argmax'] for r in v.values()),shared_decisions=sum(r['shared_decisions'] for r in v.values())) for k,v in groups.items()},
        paired_mean_floor_change=float(diff.mean()),paired_bootstrap_95=np.quantile(boot,[.025,.975]).tolist(),
        wins_gained=sum(b[s]['win'] and not a[s]['win'] for s in a),wins_lost=sum(a[s]['win'] and not b[s]['win'] for s in a),at=time.time()))

if __name__=='__main__':
    torch.set_num_threads(2);torch.set_num_interop_threads(1)
    if sys.argv[1]=='check':check_adapter()
    elif sys.argv[1] in ('study','isolate'):study(sys.argv[1]=='isolate')
    else:raise ValueError('Expected check, study or isolate')
