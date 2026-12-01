"""Test two externally verified EMA checkpoints on paired, untouched Act 3 double bosses."""
import collections
import gzip
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
here=Path(__file__).resolve().parent;t=here.parent
sys.path.insert(0,str(t/'macro-cuts'))
from release_cut import root,run,read,save,sha
out=run/'performance_5000/learning-diagnostics/heldout-boss-pairs';out.mkdir(exist_ok=True)
quality=t/'macro-cuts/quality';report=out.parent/'cut-quality'
release=read(t/'macro-cuts/g4-release.json');img=Path(release['directory'])/'extracted';game=img/'game-v0.114.0'
dll=here/'arrow-branches/candidate/Sts2Headless.dll'
def design():
    validation=read(here/'arrow-branches/verified.json')
    assert validation['renewed']==42 and validation['native']==release['native'] and validation['candidate']==sha(dll)
    split=read(out.parent/'solver-practice-chains/split.json');store=run/'solver/act3-chain-training-tickets.json.gz'
    assert sha(store)==split['source'] and len(split['reserved'])==18 and set(split['training']).isdisjoint(split['reserved'])
    bank={r['id']:r['spec'] for r in json.loads(gzip.decompress(store.read_bytes()))}
    keys=sorted(split['reserved'])
    plan=dict(versions={v:read(quality/(v+'.json')) for v in ('before','after')},native=sha(dll),split=sha(out.parent/'solver-practice-chains/split.json'),
              eligible=keys,ordered_pairs={k:[bank[k]['encounter'],bank[k]['next_encounter']] for k in keys},
              seeds={k:['FOREST-HELD-ORDERED-PAIR-'+k+'-'+str(i) for i in range(3)] for k in keys},
              units='18 separately reserved source decks, each tested on three independent native worlds shared across both weights.',
              policy='Merged greedy ordinary standalone-combat EMA. A win requires live player HP and true terminal victory after entering the second encounter.')
    if (out/'design.json').exists():assert read(out/'design.json')==plan
    else:save(out/'design.json',plan)
    return plan,bank
def assess(arm,d,bank,*,out=out,quality=quality,img=img,release=release,dll=dll,prepare_model=None):
    game=img/'game-v0.114.0'
    os.environ.update(STS2_DOTNET=str(img/'dotnet/dotnet'),STS2_DLL=str(dll),STS2_GAME_DIR=str(game/'game/v0.114.0'),
                      STS2_VOCAB=str(game/'engine/catalog/vocab.txt'),STS2_NO_DOWNSIDE_RELICS=str(game/'engine/catalog/no_downside_relics.txt'),
                      OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='1',DOTNET_EnableWriteXorExecute='0',DOTNET_TieredPGO='1')
    sys.path.insert(0,str(game/'python'))
    import numpy as np
    import torch
    from sts2env import Sts2Env
    from sts2env.protocol import parse
    from sts2rl.actor import MODE_COMBAT
    from sts2rl.config import TrainConfig
    from sts2rl.features import Ragged,collate_ragged
    from sts2rl.greedy import merged_argmax
    from sts2rl.model import load_state,PolicyValueNet
    torch.set_num_threads(2);torch.set_num_interop_threads(1)
    cfg=TrainConfig.from_args(['--config',str(img/release['config_member'])]);ckp=quality/(arm+'.pt')
    assert sha(ckp)==d['versions'][arm]['sha'];ck=torch.load(ckp,mmap=True,map_location='cpu',weights_only=False)
    assert ck['version']==d['versions'][arm]['version'] and len(ck['ema'])==162 and len(ck['state'])==163
    model=PolicyValueNet(cfg.model).eval();state={k:ck['ema'].get(k,v).to(v.dtype) for k,v in ck['state'].items()};load_state(model,state);del state,ck
    if prepare_model is not None:prepare_model(model)
    path=out/(arm+'-fights.jsonl');seen=set()
    if path.exists():
        with path.open('rb+') as stream:
            raw=stream.read();cut=raw.rfind(b'\n')+1;stream.truncate(cut)
        for line in raw[:cut].splitlines():
            r=json.loads(line);assert r['seed'] not in seen and r['version']==d['versions'][arm]['version'];seen.add(r['seed'])
    with torch.inference_mode(),Sts2Env(dll) as env:
        for key in d['eligible']:
            for seed in d['seeds'][key]:
                if seed in seen:continue
                spec=dict(bank[key],seed=seed);assert spec['ascension']==10 and spec['act']==2 and spec['next_encounter']
                env._proc.send(dict(op='reset',mode='combat',spec=spec,obs_format=30,privileged=False,**cfg.cut_flags(evaluating=True)))
                o=parse(env._proc.recv());pool=json.loads(env.player()['snapshot'])['archetype_run_data']
                assert pool==json.loads(spec['player_snapshot'])['archetype_run_data'] and pool['ResolvedPoolChecksum']
                top=o.hp;second_hp=None;steps=0
                while not (o.done or o.stuck) and o.num_actions and steps<cfg.max_steps_combat:
                    if o.num_actions==1:index=0
                    else:
                        ragged=Ragged.from_obs([o],np.array([MODE_COMBAT]))
                        logits=model(collate_ragged(ragged).to('cpu'))[0][0,:o.num_actions].float()
                        index=merged_argmax(o,logits.softmax(-1).numpy())
                    o=env.step(index);steps+=1
                    if o.header[23] and second_hp is None:second_hp=o.hp
                win=bool(o.done and o.victory and o.hp>0 and not o.stuck)
                assert not win or second_hp is not None
                r=dict(id=key,seed=seed,version=d['versions'][arm]['version'],first=spec['encounter'],second=spec['next_encounter'],
                       hp0=top,second_hp=second_hp,final_hp=o.hp,finished=bool(o.done and not o.stuck),stuck=bool(o.stuck),win=win,decisions=steps)
                with path.open('a') as f:f.write(json.dumps(r)+'\n')
                seen.add(seed)
    assert seen=={s for v in d['seeds'].values() for s in v}
    data=[json.loads(l) for l in path.open()]
    save(out/(arm+'.json'),dict(sha=sha(path),cases=len(data),wins=sum(r['win'] for r in data),entered_second=sum(r['second_hp'] is not None for r in data),
                                finished=sum(r['finished'] for r in data),stuck=sum(r['stuck'] for r in data),decisions=sum(r['decisions'] for r in data)))
def main():
    d,bank=design()
    if sys.argv[-1] in ('before','after'):assess(sys.argv[-1],d,bank);return
    while not (report/'result.json').exists():time.sleep(24)
    for arm in ('before','after'):
        if not (out/(arm+'.json')).exists():subprocess.run([sys.executable,'-u',__file__,arm],check=True,timeout=7200)
    import numpy as np
    sets=[{r['seed']:r for l in (out/(a+'-fights.jsonl')).open() if (r:=json.loads(l))} for a in ('before','after')]
    l,r=sets;assert set(l)==set(r)
    diff=np.array([np.mean([int(r[s]['win'])-int(l[s]['win']) for s in d['seeds'][key]]) for key in d['eligible']])
    boot=np.random.default_rng(783311).choice(diff,(5000,len(diff))).mean(1)
    save(out/'result.json',dict(design=sha(out/'design.json'),paired_roots=len(diff),paired_fights=len(r),mean_win_change=float(diff.mean()),
         source_bootstrap_95=np.quantile(boot,[.025,.975]).tolist(),gained=sum(r[s]['win'] and not l[s]['win'] for s in l),lost=sum(l[s]['win'] and not r[s]['win'] for s in l),
         arms={a:read(out/(a+'.json')) for a in ('before','after')},at=time.time()))
if __name__=='__main__':main()
