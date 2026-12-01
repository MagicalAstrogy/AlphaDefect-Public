"""Fit boss survival estimates on training decks, then score the preassigned held-out native worlds."""
import collections
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time

PROJECT_ROOT = Path(
    os.environ.get("FORESTCRAFT_PROJECT_ROOT") or Path(__file__).resolve().parents[5]
).expanduser().resolve()

os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
import numpy as np
b=Path(__file__).resolve().parent
run=PROJECT_ROOT / "python/runs/forestcraft_colab"
reports=run/'performance_5000/learning-diagnostics'
work=b/'deck-outcomes';out=reports/'deck-outcomes'
for directory in (work,out):directory.mkdir(exist_ok=True)
def read(path):return json.loads(path.read_bytes())
def sha(path):
    with path.open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()
def save(path,value):
    temp=path.with_suffix('.writing');temp.write_text(json.dumps(value,indent=1,ensure_ascii=False)+'\n');temp.replace(path)
def derived(sp):
    s=json.loads(sp['player_snapshot']);d=s['deck'];powers=s.get('relics',[]);pot=s.get('potions',[])
    arch=s['archetype_run_data']
    assert arch['FullCardPoolEnabled'] and arch['NostalgicCardsEnabled'] and arch['ResolvedPoolChecksum']
    assert sorted(arch['ResolvedActiveArchetypeIds'])==sorted(sp['archetypes']) and sp['act']==2
    n=len(d);hp,mhp=s['current_hp'],s['max_hp']
    features={'base:bias':1.,'base:enc:'+sp['encounter']:1.,'base:health':hp/100.,'base:relative':hp/max(1,mhp),
              'base:maxhp':mhp/100.,'base:energy':s.get('max_energy',3)/3.,'base:deck':n/35.,
              'base:upgrade':sum(x.get('current_upgrade_level',0)>0 for x in d)/max(1,n),
              'base:relics':len(powers)/15.,'base:potions':len(pot)/3.}
    for card in d:
        name=card['id'];key='card:'+name;features[key]=features.get(key,0)+1
        if card.get('current_upgrade_level',0)>0:
            key='up:'+name;features[key]=features.get(key,0)+1
        if (ench:=card.get('enchantment')):
            key='enchant:'+ench['id'];features[key]=features.get(key,0)+ench.get('amount',1)
    for prefix,items in [('relic:',powers),('potion:',pot)]:
        for x in items:
            key=prefix+x['id'];features[key]=features.get(key,0)+1
    return features
def probabilities(x,w):
    return 1/(1+np.exp(-np.clip(x@w,-36,36)))
def loss(y,p):
    return -y*np.log(np.maximum(1e-12,p))-(1-y)*np.log(np.maximum(1e-12,1-p))
def fit(x,y,reg):
    weights=np.zeros(x.shape[1]);pen=np.full(len(weights),float(reg));pen[0]=0
    for _ in range(35):
        prob=probabilities(x,weights)
        grad=x.T@(prob-y)+pen*weights
        if np.max(abs(grad))<1e-6:break
        hess=x.T@((prob*(1-prob))[:,None]*x)+np.diag(pen)
        delta=np.linalg.solve(hess,grad)
        old=loss(y,prob).sum()+.5*np.dot(pen,weights**2)
        step=1.
        while step>1.e-6:
            proposal=weights-step*delta
            trial=loss(y,probabilities(x,proposal)).sum()+.5*np.dot(pen,proposal**2)
            if trial<=old+1e-12:break
            step*=.5
        weights=proposal
    return weights
def matrix(rows,features):
    return np.array([[v.get(k,0.) for k in features] for v in rows],dtype=np.float64)
def load():
    group=reports/'solver-practice-donors';split=read(group/'split.json');guide=read(group/'result.json');plan=read(group/'design.json')
    manifest=read(run/'solver/act3-donor-manifest.json');store=run/'solver'/manifest['archive']
    assert sha(store)==manifest['sha256']==split['source']
    by_id={r['id']:r for r in json.loads(gzip.decompress(store.read_bytes()))}
    train=sorted(split['training']);external=sorted(split['reserved'])
    assert set(train).isdisjoint(external) and set(train)|set(external)==set(by_id) and len(train)==248 and len(external)==88
    target={r['id']:int(r['greedy']) for r in guide['per_ticket']};assert set(target)==set(train) and sum(target.values())==guide['baseline_wins']
    corpus=dict(native=plan['native'],source=sha(store),training_sha=sha(group/'result.json'),split_sha=sha(group/'split.json'),
                training_policy=plan['policy'],target='Single native Act 3 encounter victory with the recorded starting deck and health under merged greedy play.',
                training_count=len(train),reserved_count=len(external),arms=['state','state_and_contents'],reg=[.25,1.,4.,16.,64.],
                feature_rule='Collection identity, seed, win witness and future choices are excluded. All game features come from the player snapshot and encounter name. Content terms must occur in at least three training decks.',
                tuning='Five deterministic folds stratified by training encounter and collector. Choose L2 from the specified list on held-in cross-validated log loss only.',
                validation='Fixed 88 reserved donor states, new encounter seeds, no fitting to their outcomes. Test v18275 and the independently pinned later EMA observed by cut-quality. These are single-fight probabilities.')
    if (out/'design.json').exists():assert corpus==read(out/'design.json')
    else:save(out/'design.json',corpus)
    return corpus,by_id,train,external,target
def train_model():
    plan,data,train,ext,target=load()
    groups=collections.defaultdict(list)
    for k in train:groups[(data[k]['spec']['encounter'],data[k]['role'])].append(k)
    folds={}
    for members in groups.values():
        for i,k in enumerate(sorted(members,key=lambda v:hashlib.sha256(('FOREST-DECK-CV-'+v).encode()).digest())):folds[k]=i%5
    row=[derived(data[k]['spec']) for k in train];y=np.array([target[k] for k in train])
    freq=collections.Counter(k for s in row for k in s)
    cv=np.array([folds[k] for k in train])
    model={};stats={}
    for arm in plan['arms']:
        keys=['base:bias']+sorted(k for k,n in freq.items() if k!='base:bias' and (k.startswith('base:') or arm=='state_and_contents' and n>=3))
        x=matrix(row,keys);record=[]
        for reg in plan['reg']:
            preds=np.zeros(len(train))
            for j in range(5):
                tr=cv!=j;preds[~tr]=probabilities(x[~tr],fit(x[tr],y[tr],reg))
            record.append(float(loss(y,preds).mean()))
        best=int(np.argmin(record));w=fit(x,y,plan['reg'][best])
        model[arm]=dict(keys=keys,coefficients=w.tolist());stats[arm]=dict(reg=plan['reg'][best],variables=len(keys),cv_logloss=record)
    save(work/'model.json',model)
    save(out/'training.json',dict(sha=sha(work/'model.json'),design=sha(out/'design.json'),wins=int(y.sum()),models=stats,
                                  assignments=hashlib.sha256(json.dumps(folds,sort_keys=True).encode()).hexdigest()))
def assess(label):
    plan,data,train,ext,target=load()
    meta=read(out/'training.json');model=read(work/'model.json');assert meta['sha']==sha(work/'model.json')
    detail=read(reports/'cut-quality'/f'{label}.json');path=reports/'cut-quality'/f'{label}-runs.jsonl';assert sha(path)==detail['per_seed']
    external={}
    for line in path.open():
        q=json.loads(line)
        if q['kind']=='combat':
            key=q['seed'].removeprefix('FOREST-CUT-QUALITY-BOSS-')
            assert key in ext and key not in external and q['version']==detail['checkpoint']['version']
            external[key]=q
    assert set(external)==set(ext)
    usable=[k for k in ext if external[k]['finished'] and not external[k]['stuck']]
    y=np.array([int(external[k]['win']) for k in usable])
    estimates={};case={}
    for arm,spec in model.items():
        x=matrix([derived(data[k]['spec']) for k in usable],spec['keys'])
        p=probabilities(x,np.array(spec['coefficients']));estimates[arm]=p
        positive=p[y==1,None];negative=p[y==0][None,:]
        case[arm]=dict(log_loss=float(loss(y,p).mean()),brier=float(np.mean((p-y)**2)),mean_predicted=float(p.mean()),
                       auc=float(np.mean((positive>negative)+.5*(positive==negative))))
    dif=loss(y,estimates['state_and_contents'])-loss(y,estimates['state'])
    boot=np.random.default_rng(125930).choice(dif,(5000,len(dif))).mean(1)
    save(out/f'{label}.json',dict(design=sha(out/'design.json'),model=meta['sha'],external_policy=detail['checkpoint'],
        external_rows=sha(path),examined=len(ext),complete=len(usable),wins=int(y.sum()),scores=case,
        content_logloss_minus_state=float(dif.mean()),paired_95=np.quantile(boot,[.025,.975]).tolist(),
        estimates={k:dict(y=int(y[i]),state=float(estimates['state'][i]),contents=float(estimates['state_and_contents'][i])) for i,k in enumerate(usable)}))
if __name__=='__main__':
    if not (out/'training.json').exists():train_model()
    for arm in ['before','after']:
        if (reports/'cut-quality'/f'{arm}.json').exists() and not (out/f'{arm}.json').exists():assess(arm)
    print(read(out/'training.json')['models'])
    for arm in ('before','after'):
        if (out/f'{arm}.json').exists():print(arm,read(out/f'{arm}.json')['scores'])
