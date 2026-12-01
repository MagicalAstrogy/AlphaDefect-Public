"""Measure whether fair full-run continuations improve uncertain Forestcraft reward choices on independent futures."""
import hashlib,json,os,sys,threading,time
from pathlib import Path
from collections import Counter

PROJECT_ROOT = Path(
    os.environ.get("FORESTCRAFT_PROJECT_ROOT") or Path(__file__).resolve().parents[5]
).expanduser().resolve()

here=Path(__file__).resolve().parent;t=here.parent
rest=len(sys.argv)>1 and sys.argv[1]=='rest'
study_name='rest-branches' if rest else 'draft-branches'
lab=here/study_name;lab.mkdir(exist_ok=True)
project=PROJECT_ROOT
report=project/'python/runs/forestcraft_colab/performance_5000/learning-diagnostics'/study_name;report.mkdir(exist_ok=True,parents=True)
def read(p):return json.loads(p.read_text())
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def save(p,value):
    tmp=p.with_suffix('.incoming');tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n');tmp.replace(p)
release=read(t/'sparse-primary/g4-release.json');image=Path(release['directory'])/'extracted';game=image/'game-v0.114.0'
dll=game/'engine/Sts2Headless/bin/Release/net9.0/Sts2Headless.dll';weights=here/'tactical-search/forest-ema.pt';prior=read(report.parent/'tactical-search/design.json')
assert sha(dll)==release['native'] and sha(weights)==prior['policy_sha']
os.environ.update(STS2_DOTNET=str(image/'dotnet/dotnet'),STS2_GAME_DIR=str(game/'game/v0.114.0'),STS2_DLL=str(dll),STS2_VOCAB=str(game/'engine/catalog/vocab.txt'),
    STS2_NO_DOWNSIDE_RELICS=str(game/'engine/catalog/no_downside_relics.txt'),DOTNET_EnableWriteXorExecute='0',DOTNET_TieredPGO='1',
    OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
sys.path.insert(0,str(game/'python'))
import numpy as np,torch
from sts2env import ActionKind as A,DecisionKind as D,Sts2Env
from sts2rl.config import TrainConfig
from sts2rl.catalog import Catalog
from sts2rl.actor import cand_name
from sts2rl.model import PolicyValueNet,load_state
from sts2rl.evaluator import play,MODE_RUN
from sts2rl.features import Ragged,collate_ragged
from sts2rl.greedy import equivalence_classes,merged_argmax
cfg=TrainConfig.from_args(['--config',str(image/release['config_member'])])
base=dict(mode='run',character=cfg.character,ascension=10,archetypes=prior['archetypes'],snapshots=True,route_summary=cfg.route_summary,privileged=False,**cfg.cut_flags(evaluating=True))
caps=dict(run=cfg.max_steps_run,combat=cfg.max_steps_combat,fight=cfg.max_steps_fight)
def request(env,**fields):
    from sts2env.protocol import parse
    env._proc.send(dict(base,op='reset',labels=True,**fields));return parse(env._proc.recv())
def signature(o):
    return dict(floor=o.floor,act=o.act,hp=o.hp,decision=o.decision.name,actions=o.cand_ints[:,[0,3]].tolist(),labels=o.labels)
def score(net,o):
    b=collate_ragged(Ragged.from_obs([o],np.array([MODE_RUN])));logits=net(b.to('cpu'))[0][0,:o.num_actions];p=torch.softmax(logits.float(),-1).numpy()
    return merged_argmax(o,p),p
def pool(env):
    d=json.loads(env.player()['snapshot'])['archetype_run_data']
    return hashlib.sha256(json.dumps(d,sort_keys=True,separators=(',',':')).encode()).hexdigest()
def options(o,masses,vocab):
    if not rest:
        return [i for i in masses if o.cand_ints[i,0]==A.PICK_CARD_REWARD or
                o.cand_ints[i,0]==A.CARD_REWARD_ALT and ('跳过' in o.labels[i] or 'SKIP' in o.labels[i].upper())]
    return [i for i in masses if o.cand_ints[i,0]==A.REST_OPTION and cand_name(o,i,vocab) in ('REST:HEAL','REST:SMITH')]
def collect(net,design):
    f=lab/'roots.json';roots=read(f) if f.exists() else []
    if len(roots)==design['root_count']:return roots
    first=roots[-1]['tag']+1 if roots else 0
    progress=lab/'root-progress.json'
    if progress.is_file():first=max(first,read(progress)['last_examined']+1)
    with Sts2Env(labels=True) as env:
        vocab=Catalog().vocab
        prefix='REST' if rest else 'DRAFT'
        for tag in range(first,160 if rest else 80):
            seed=f"FOREST-{prefix}-FUTURE-V14170-{tag:03d}";act=1+len(roots)%2;o=request(env,seed=seed);tape=[]
            while not (o.stuck or o.done or not o.num_actions) and len(tape)<cfg.max_steps_run:
                chosen,p=score(net,o)
                eligible=(o.decision==D.REST_SITE and o.floor>=(28 if act==1 else 43) and .15<=o.hp/o.max_hp<=.90) if rest else o.decision==D.CARD_REWARD
                if o.act==act and eligible:
                    masses=Counter()
                    for key,pr in zip(equivalence_classes(o),p):masses[key]+=float(pr)
                    legal=options(o,masses,vocab)
                    ranked=sorted(legal,key=lambda c:(-masses[c],c))
                    if len(ranked)>=2 and chosen==ranked[0] and masses[chosen]<design['max_top_probability']:
                        pair=ranked[:2];src=dict(tag=tag,seed=seed,act=act,floor=o.floor,tape=tape,public=signature(o),pool=pool(env),options=pair,
                                                  probabilities=[masses[c] for c in pair])
                        roots.append(src);save(f,roots);break
                tape.append(chosen);o=env.step(chosen)
            save(progress,dict(last_examined=tag,accepted=len(roots),at=time.time()))
            if len(roots)==design['root_count']:break
    assert len(roots)==design['root_count'];return roots
def measure(net,design,roots):
    done=lab/'outcomes.jsonl';known={(v['tag'],v['salt'],v['action']) for v in map(json.loads,done.read_text().splitlines())} if done.is_file() else set()
    for root in roots:
        task_specs=[]
        salts=[base_s+root['tag']*17+j for base_s,num in design['salt_blocks'] for j in range(num)]
        with Sts2Env(labels=True) as env:
            # The native Branch API preserves the visible reward screen and the resolved four-archetype pool.
            for salt in salts:
                o=request(env,seed=root['seed'],replay=root['tape'],branch=salt)
                assert signature(o)==root['public'] and pool(env)==root['pool'],(root['tag'],salt)
        for salt in salts:
            for a in root['options']:
                if (root['tag'],salt,a) in known:continue
                task_specs.append((dict(base,seed=root['seed'],replay=root['tape'],branch=salt,first=a,tag=[root['tag'],salt,a]),MODE_RUN,'run'))
        if not task_specs:continue
        it=iter(task_specs)
        def keep(row):
            tag,salt,a=row['tag'];assert row['seed']==root['seed'] and row['archetypes']==base['archetypes']
            rec=dict(tag=tag,salt=salt,action=a,win=bool(row['win']),finished=bool(row['finished']),stuck=bool(row['stuck']),floor=row['floor'],act=row['act'])
            with done.open('a') as s:s.write(json.dumps(rec)+'\n')
        play(net,'cpu',lambda:next(it,None),1,threading.Event(),caps=caps,version=prior['version'],policy={'merge':True},time_cap=cfg.eval_time_cap,on_result=keep)
def summarize(design,roots):
    loc=lab/'outcomes.jsonl';rows=[json.loads(l) for l in loc.read_text().splitlines()];index={(r['tag'],r['salt'],r['action']):r for r in rows}
    assert len(index)==len(rows)==len(roots)*2*sum(n for _,n in design['salt_blocks'])
    checks=[];deltas=[]
    for root in roots:
        a,b=root['options'];tag=root['tag']
        def rows_for(base,n,k):return [index[tag,base+tag*17+i,k] for i in range(n)]
        (train,nt),(valid,nv)=design['salt_blocks']
        left,right=(rows_for(train,nt,k) for k in (a,b))
        # Both decisions must finish all nomination futures, and the alternative must win more often to be chosen.
        change=all(q['finished'] and not q['stuck'] for q in left+right) and sum(q['win'] for q in right)>sum(q['win'] for q in left)
        original,selected=(rows_for(valid,nv,k) for k in (a,b if change else a))
        pairs=[(l,r) for l,r in zip(original,selected)]
        dw=sum(int(r['win'])-int(l['win']) for l,r in pairs);deltas.append(dw/nv)
        checks.append(dict(tag=tag,act=root['act'],floor=root['floor'],changed=change,baseline_wins=sum(q['win'] for q in original),
                           selected_wins=sum(q['win'] for q in selected),wins_gained=sum(r['win'] and not l['win'] for l,r in pairs),
                           wins_lost=sum(l['win'] and not r['win'] for l,r in pairs),validation_stuck=sum(l['stuck'] or r['stuck'] for l,r in pairs)))
    rng=np.random.default_rng(291104);boot=rng.choice(deltas,(10000,len(roots)),replace=True).mean(1)
    save(report/'result.json',dict(design=sha(report/'design.json'),roots=len(roots),native_continuations=len(rows),recorded=sha(loc),
              nomination_changes=sum(r['changed'] for r in checks),heldout_comparisons=len(roots)*design['salt_blocks'][1][1],
              baseline_wins=sum(r['baseline_wins'] for r in checks),selected_wins=sum(r['selected_wins'] for r in checks),
              stuck=sum(q['stuck'] for q in rows),paired_root_bootstrap_95=np.quantile(boot,[.025,.975]).tolist(),per_root=checks,at=time.time()))
def main():
    design=dict(version=prior['version'],policy_sha=prior['policy_sha'],native=release['native'],archetypes=base['archetypes'],ascension=10,
        max_top_probability=.85,root_count=16,root_rule='First eligible reward, alternating act two and three across roots, top two distinct pick or skip options',
        salt_blocks=[[284621,3],[7488103,5]],selection='Use the second choice only if it wins more of the three nomination continuations. Keep the first on ties.',
        holdout='Five separate common-random-number continuations per choice and root; report per-root paired win rate with clustering by original game.',
        official_seed_overlap=False)
    if rest:
        design.update(root_count=20,max_top_probability=.97,salt_blocks=[[1368813,4],[9516181,6]],
            root_rule='First eligible rest on or after floor 28 in Act 2 or 43 in Act 3, alternating acts. HP 15–90%, both HEAL and SMITH available and the incumbent chooses one.',
            selection='Use the other rest option only when it wins more of four paired nomination futures; keep the original on ties.',
            holdout='Six other common-random-number continuations per action and root. Cluster paired wins by original game.')
    receipt=report/'design.json'
    if receipt.exists():assert read(receipt)==design
    else:save(receipt,design)
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    net=PolicyValueNet(cfg.model).eval();blob=torch.load(weights,mmap=True,map_location='cpu',weights_only=False);load_state(net,blob['state']);del blob
    with torch.inference_mode():
        roots=collect(net,design);measure(net,design,roots)
    summarize(design,roots)
if __name__=='__main__':main()
