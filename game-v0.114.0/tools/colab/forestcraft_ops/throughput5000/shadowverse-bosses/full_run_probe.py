"""Read actual native boss-room entries in ordinary full-run evaluation using a frozen policy."""
import os,sys,json,threading,time
from pathlib import Path
from package_course import here,read,package,record,run
q=read(here/'g4-release.json');img=package.tree('g4',q);p=img/'game-v0.114.0'
os.environ.update(STS2_DOTNET=str(img/'dotnet/dotnet'),STS2_DLL=str(p/'engine/Sts2Headless/bin/Release/net9.0/Sts2Headless.dll'),STS2_GAME_DIR=str(p/'game/v0.114.0'),STS2_VOCAB=str(p/'engine/catalog/vocab.txt'),STS2_NO_DOWNSIDE_RELICS=str(p/'engine/catalog/no_downside_relics.txt'),DOTNET_EnableWriteXorExecute='0',DOTNET_TieredPGO='1')
sys.path.insert(0,str(p/'python'))
import torch
from sts2rl.model import PolicyValueNet
from sts2rl.evaluator import play
from sts2rl.archetypes import FORESTCRAFT_INITIAL_4,verified_boss_run
from sts2rl.config import TrainConfig
cfg=TrainConfig.from_args(['--config',str(run/'config.json')]);torch.set_num_threads(1)
net=PolicyValueNet(cfg.model)
net.load_state_dict(torch.load(run/'best/v30124.pt',map_location='cpu',weights_only=True,mmap=True),strict=True);net.eval()
jobs=[]
for i in (0,1,5,8):
 req=dict(mode='run',seed=f'EVAL{i:03}',tag=i,snapshots=True,character=cfg.character,ascension=10,archetypes=FORESTCRAFT_INITIAL_4,route_summary=cfg.route_summary,shadowverse_bosses=True,**cfg.cut_flags(evaluating=True))
 jobs.append((req,1,'run'))
it=iter(jobs);caps={'run':cfg.max_steps_run,'combat':cfg.max_steps_combat,'fight':cfg.max_steps_fight} if hasattr(cfg,'max_steps_fight') else {'run':cfg.max_steps_run,'combat':cfg.max_steps_combat}
def done(row):
 clean={k:row[k] for k in ('seed','win','finished','floor','shadowverse_boss_route')}
 clean['fought_bosses']=[c['encounter'] for c in row['combats'] if c.get('scheduled_boss')]
 checks.append(dict(clean,native_route_verified=verified_boss_run(clean)))
 record('heldout-route-probe',dict(source_version=30124,seeds_selected_from_prior_standard_wins=True,formal=False,runs=checks,at=time.time()))
checks=[]
with torch.inference_mode():
 rows=play(net,torch.device('cpu'),lambda:next(it,None),1,threading.Event(),caps=caps,version=30124,
           on_result=done,policy={'merge':cfg.eval_merge_equiv},time_cap=cfg.eval_time_cap)
assert len(rows)==len(jobs) and all(v['native_route_verified'] and v['finished'] for v in checks) and any(v['fought_bosses'] for v in checks)
