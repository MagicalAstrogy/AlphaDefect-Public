"""Measure native turn-by-turn tree search on matched Forestcraft double-boss starts."""
import hashlib,json,os,subprocess,sys,time
from pathlib import Path

PROJECT_ROOT = Path(
    os.environ.get("FORESTCRAFT_PROJECT_ROOT") or Path(__file__).resolve().parents[5]
).expanduser().resolve()

here=Path(__file__).resolve().parent;t=here.parent;root=PROJECT_ROOT
out=root/'python/runs/forestcraft_colab/performance_5000/learning-diagnostics/tactical-search';out.mkdir(exist_ok=True,parents=True)
lab=here/'tactical-search';lab.mkdir(exist_ok=True)
def read(p):return json.loads(p.read_text())
def save(p,d):
    temp=p.with_suffix('.writing');temp.write_text(json.dumps(d,indent=2,ensure_ascii=False)+'\n');temp.replace(p)
def sha(p):
    with p.open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()
release=read(t/'checkpoint-io/g4-release.json');image=Path(release['directory'])/'extracted';game=image/'game-v0.114.0';dll=game/'engine/Sts2Headless/bin/Release/net9.0/Sts2Headless.dll'
os.environ.update(STS2_DOTNET=str(image/'dotnet/dotnet'),STS2_GAME_DIR=str(game/'game/v0.114.0'),STS2_DLL=str(dll),STS2_VOCAB=str(game/'engine/catalog/vocab.txt'),
        STS2_NO_DOWNSIDE_RELICS=str(game/'engine/catalog/no_downside_relics.txt'),OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',
        DOTNET_EnableWriteXorExecute='0',DOTNET_TieredPGO='1',PYTHONHASHSEED='0',PYTHONDONTWRITEBYTECODE='1')
def make():
    import torch
    parent=read(t/'checkpoint-io/g4-fenced.json');ck=here/'macro-temperature/boundary.pt';assert sha(ck)==parent['sha'] and sha(dll)==release['native']
    weights=lab/'forest-ema.pt'
    if not weights.exists():
        source=torch.load(ck,mmap=True,map_location='cpu',weights_only=False);state={k:source['ema'].get(k,v).to(v.dtype) for k,v in source['state'].items()}
        assert len(state)==163 and len(source['ema'])==162 and source['version']==parent['version']
        payload={k:source[k] for k in ('version','obs_format','vocab_n','config','content_names') if k in source}
        payload['state']=state;temp=weights.with_suffix('.tmp');torch.save(payload,temp);temp.replace(weights)
    trace=out.parent/'late-fights-runs.jsonl';rows=[r for l in trace.read_text().splitlines() if 'boss3' in (r:=json.loads(l))]
    assert len(rows)==17
    items=[]
    for x in rows:
        tag=x['tag'];boss=x['boss3'];assert boss['encounter'] and boss['next_encounter'] and boss['snap']
        spec=dict(character=parent['course']['character'],ascension=10,seed=f'FOREST-TACTICAL-FUTURE-{tag:03d}',act=2,room='Boss',
                  encounter=boss['encounter'],next_encounter=boss['next_encounter'],player_snapshot=boss['snap'],archetypes=parent['course']['focus'])
        items.append(dict(id=tag,spec=spec))
    item_file=lab/'items.json';save(item_file,dict(items=items))
    modes=dict(policy='standalone combat',value='standalone combat',sims=32,candidates=4,tau=.9,lambda_kl=.06,min_visits=4,keep_known_draw_top=True,
               hidden_worlds='independent reseeds at each simulation',oracle=False,search_worker_processes=1)
    design=dict(version=parent['version'],checkpoint=parent['sha'],policy_sha=sha(weights),weights='ema',native=release['native'],ascension=10,archetypes=parent['course']['focus'],
                real_deck_snapshots=len(items),items_sha=sha(item_file),snapshot_origin=sha(trace),settings=modes,
                source={n:sha(root/n) for n in ('tools/future/tree_search.py','tools/future/boss_pimc.py','tools/sim_pimc.py')})
    file=out/'design.json'
    if file.exists():assert read(file)==design
    else:save(file,design)
    return design

def arm(label):
    import torch
    torch.set_num_threads(2);torch.set_num_interop_threads(1)
    sys.path.insert(0,str(root/'tools/future'));import boss_pimc,tree_search
    cfg=read(image/release['config_member']);assert cfg['eval_stall_turns']==25 and cfg['loop_cut']
    boss_pimc.EXTRA=dict(loop_cut=True,stall_turns=cfg['eval_stall_turns'])
    args=['run','--items',str(lab/'items.json'),'--ckpt',str(lab/'forest-ema.pt'),'--out',str(lab/label),'--dll',str(dll),'--device','cpu','--procs','1','--policy-seed','328856']
    if label=='forest':sys.argv=['boss_pimc.py',*args,'--no-search'];boss_pimc.main()
    else:sys.argv=['tree_search.py',*args,'--sims','32','--k','4','--tau','.9','--min-visits','4','--lam','.06','--keep-top'];tree_search.main()

def summary():
    design=read(out/'design.json');groups={}
    for name in ('forest','search'):
        f=lab/name/'res_s0.jsonl';rows=[json.loads(l) for l in f.read_text().splitlines()]
        assert len(rows)==len(set(r['id'] for r in rows))==design['real_deck_snapshots']
        groups[name]={r['id']:r for r in rows};(out/(name+'.jsonl')).write_bytes(f.read_bytes())
    ref,guide=(groups[k] for k in ('forest','search'));assert ref.keys()==guide.keys()
    res=dict(design=sha(out/'design.json'),arms={k:dict(runs=len(g),wins=sum(r['win'] for r in g.values()),second_boss=sum(r['stage2'] for r in g.values()),
              stuck=sum(r['stuck'] for r in g.values()),searches=sum(r['searches'] for r in g.values()),changed=sum(r['changed'] for r in g.values()),
              native_actions=sum(r['steps'] for r in g.values()),simulation_errors=sum(r.get('tree',{}).get('err',0) for r in g.values()),
              simulations=sum(r.get('tree',{}).get('sims',0) for r in g.values()),seconds=sum(r['s'] for r in g.values())) for k,g in groups.items()},
              wins_gained=sum(bool(guide[s]['win']) and not ref[s]['win'] for s in ref),wins_lost=sum(bool(ref[s]['win']) and not guide[s]['win'] for s in ref),at=time.time())
    save(out/'result.json',res)
if __name__=='__main__':
    if sys.argv[1]=='schedule':
        make()
        for mode in ('forest','search'):
            with (lab/(mode+'.log')).open('ab') as stream:
                subprocess.run([sys.executable,'-u',__file__,mode],check=True,stdout=stream,stderr=subprocess.STDOUT,timeout=10800)
        summary()
    else:arm(sys.argv[1])
