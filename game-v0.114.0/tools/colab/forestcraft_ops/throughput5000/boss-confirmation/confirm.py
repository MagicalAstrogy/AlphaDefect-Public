"""Confirm the tactical teacher on an independent cohort of real late Forestcraft runs."""
import fcntl,hashlib,json,os,shutil,subprocess,sys,tarfile,tempfile,threading,time
from pathlib import Path
here=Path(__file__).resolve().parent;t=here.parent;mix=t/'forest-training-mix';p=t/'puppet-revival';sys.path.insert(0,str(mix));import tactical_search as tree
root=tree.root;out=root/'python/runs/forestcraft_colab/performance_5000/learning-diagnostics/boss-confirmation';out.mkdir(exist_ok=True,parents=True)
read,save,sha=tree.read,tree.save,tree.sha
released=read(p/'g4-release.json');restored=read(p/'g4-cold-restore.json');img=Path(released['directory'])/'extracted';game=img/'game-v0.114.0'
tree.image,tree.release,tree.game,tree.lab,tree.out=img,released,game,here,out
tree.dll=game/'engine/Sts2Headless/bin/Release/net9.0/Sts2Headless.dll'
os.environ.update(STS2_DOTNET=str(img/'dotnet/dotnet'),STS2_GAME_DIR=str(game/'game/v0.114.0'),STS2_DLL=str(tree.dll),
   STS2_VOCAB=str(game/'engine/catalog/vocab.txt'),STS2_NO_DOWNSIDE_RELICS=str(game/'engine/catalog/no_downside_relics.txt'),
   STS2_ACTOR_ENGINE_RECYCLE_MIB='560',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
sys.path.insert(0,str(game/'python'))
def weights():
 import torch
 path=here/'forest-ema.pt';receipt=here/'policy.json'
 if receipt.exists():
  r=read(receipt);assert r['parent']==restored['checkpoint'] and sha(path)==r['policy'];return r
 with tempfile.TemporaryDirectory(dir=here) as tmp:
  src=Path(tmp)/'latest.pt'
  with tarfile.open(p/'restore-kit/state.tar') as arc,arc.extractfile('runs/forestcraft/latest.pt') as f,src.open('wb') as dest:shutil.copyfileobj(f,dest,1<<20)
  assert sha(src)==restored['checkpoint']
  blob=torch.load(src,mmap=True,map_location='cpu',weights_only=False);assert blob['version']==restored['version'] and len(blob['state'])==163 and len(blob['ema'])==162 and blob['obs_format']==30
  state={k:blob['ema'].get(k,v).to(v.dtype) for k,v in blob['state'].items()}
  proof={k:blob[k] for k in ('version','obs_format','vocab_n','config','content_names') if k in blob};proof['state']=state
  dest=path.with_suffix('.pending');torch.save(proof,dest);dest.replace(path)
 data=dict(parent=restored['checkpoint'],version=restored['version'],steps=restored['steps'],policy=sha(path),weights='ema');save(receipt,data);return data
def setup():
 original=read(out.parent/'tactical-search/repaired/result.json');prior=read(out.parent/'tactical-search/repaired/design.json')
 assert original['error_free'] and original['arms']['forest']['wins']==3 and original['arms']['search']['wins']==5 and original['wins_gained']==3 and original['wins_lost']==1
 assert released['native']==sha(tree.dll)==restored['native'] and released['bundle']==restored['archive']
 policy=weights();design=dict(version=policy['version'],checkpoint=policy['parent'],policy_sha=policy['policy'],weights='ema',native=released['native'],
  ascension=10,archetypes=prior['archetypes'],real_deck_snapshots=24,settings=prior['settings'],previous_experiment=sha(out.parent/'tactical-search/repaired/result.json'),
  source={n:sha(root/n) for n in prior['source']},full_run_seeds='FOREST-BOSS-CONFIRM-GAME-V17025-000 to 159, in order until the 24th eligible start',
  selection='First 24 full native runs reaching their first act-three boss, independent of the subsequent result; original deck, HP, relics, potions, and observed second boss.',
  paired_worlds='One independent encounter seed per root, both arms share it. Simulations independently reseed hidden futures and preserve known draw tops.')
 f=out/'design.json'
 if f.exists():assert read(f)==design
 else:save(f,design)
 return design
def capture():
 import torch
 from sts2rl.config import TrainConfig
 from sts2rl.evaluator import MODE_RUN,play
 from sts2rl.model import PolicyValueNet,load_state
 torch.set_num_threads(1);torch.set_num_interop_threads(1)
 design=setup();cfg=TrainConfig.from_args(['--config',str(img/released['config_member'])]);assert cfg.rolling_archetypes and cfg.full_card_pool and cfg.nostalgic_cards and cfg.eval_merge_equiv
 net=PolicyValueNet(cfg.model).eval();blob=torch.load(here/'forest-ema.pt',mmap=True,map_location='cpu',weights_only=False);load_state(net,blob['state']);del blob
 directory=here/'source-games';directory.mkdir(exist_ok=True)
 played={rec['tag']:rec for f in directory.glob('*.json') if (rec:=read(f))};seq=iter(i for i in range(160) if i not in played)
 def num():return sum(bool(v.get('boss3')) for v in played.values())
 def task():
  if num()>=design['real_deck_snapshots']:return None
  i=next(seq,None)
  if i is None:return None
  req=dict(mode='run',character=cfg.character,ascension=10,archetypes=design['archetypes'],seed=f'FOREST-BOSS-CONFIRM-GAME-V17025-{i:03d}',
     tag=i,route_summary=cfg.route_summary,snapshots=True,privileged=False,**cfg.cut_flags(evaluating=True))
  return req,MODE_RUN,'run'
 def commit(row):
  rec={k:row[k] for k in ('tag','seed','stuck','finished','archetypes')}
  if row.get('boss3'):rec['boss3']=row['boss3']
  assert rec['archetypes']==design['archetypes'] and rec['tag'] not in played
  save(directory/f"{rec['tag']:03d}.json",rec);played[rec['tag']]=rec
 with torch.inference_mode():
  play(net,'cpu',task,1,threading.Event(),caps=dict(run=cfg.max_steps_run,combat=cfg.max_steps_combat,fight=cfg.max_steps_fight),version=design['version'],
       time_cap=cfg.eval_time_cap,on_result=commit,policy={'merge':True,'boss3_snap':True})
 rows=[played[k] for k in sorted(played) if 'boss3' in played[k]]
 assert len(rows)==design['real_deck_snapshots']
 items=[]
 for r in rows:
  src=r['boss3'];pool=json.loads(src['snap'])['archetype_run_data']
  assert pool['ResolvedPoolChecksum'] and pool['FullCardPoolEnabled'] and pool['NostalgicCardsEnabled'] and set(pool['ResolvedActiveArchetypeIds'])==set(design['archetypes'])
  spec=dict(character=cfg.character,ascension=10,act=2,room='Boss',encounter=src['encounter'],next_encounter=src['next_encounter'],player_snapshot=src['snap'],
            archetypes=design['archetypes'],seed=f"FOREST-BOSS-CONFIRM-WORLD-V17025-{r['tag']:03d}")
  assert spec['next_encounter'] and spec['encounter'];items.append(dict(id=r['tag'],spec=spec))
 save(here/'items.json',dict(items=items))
 save(out/'cohort.json',dict(policy_sha=design['policy_sha'],games=len(played),roots=len(items),items_sha=sha(here/'items.json'),source_games={k:sha(directory/f'{k:03d}.json') for k in sorted(played)}))
def main():
 mode=sys.argv[1]
 if mode=='capture':capture();return
 if mode in ('forest','search'):
  assert sha(here/'items.json')==read(out/'cohort.json')['items_sha']
  if mode=='search':
   with (here/'native-study-slot.lock').open('a') as native_slot:
    fcntl.flock(native_slot,fcntl.LOCK_EX);tree.arm(mode)
  else:tree.arm(mode)
  return
 # The short-rest experiment and root collection each use one native world. One occupies this memory allowance at a time.
 while subprocess.run(['systemctl','--user','is-active','--quiet','forestcraft-rest-branches.service']).returncode==0:time.sleep(35)
 if not (out/'cohort.json').is_file():
  with (here/'capture.log').open('ab') as s:subprocess.run([sys.executable,'-u',__file__,'capture'],stdout=s,stderr=subprocess.STDOUT,check=True,timeout=4500)
 assert read(out/'cohort.json')['items_sha']==sha(here/'items.json')
 # The same lock excludes every local PPO training arm and permits the lighter holdout exams to coexist.
 with (mix/'local-study-memory.lock').open('a') as slot:
  fcntl.flock(slot,fcntl.LOCK_SH)
  for label in ('forest','search'):
   with (here/(label+'.log')).open('ab') as s:subprocess.run([sys.executable,'-u',__file__,label],stdout=s,stderr=subprocess.STDOUT,check=True,timeout=16000)
  tree.summary()
  d=read(out/'result.json');d['error_free']=all(not g['simulation_errors'] and not g['stuck'] for g in d['arms'].values());d['paired_root_count']=read(out/'cohort.json')['roots']
  save(out/'result.json',d)
if __name__=='__main__':main()
