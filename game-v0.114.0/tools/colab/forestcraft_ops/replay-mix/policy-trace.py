import gzip,hashlib,json,sys,threading
from pathlib import Path
import torch
from sts2rl.actor import MODE_RUN
from sts2rl.archetypes import FORESTCRAFT_INITIAL_4
from sts2rl.config import TrainConfig
from sts2rl.evaluator import play
from sts2rl.model import PolicyValueNet
root,run=map(Path,sys.argv[1:])
r=run/'forestcraft';cfg=TrainConfig.from_args(['--config',str(r/'config.json')])
ck=torch.load(r/'latest.pt',map_location='cpu',weights_only=False,mmap=True)
torch.set_num_threads(1);torch.manual_seed(49)
net=PolicyValueNet(cfg.model).eval()
# The learner publishes floating EMA tensors with the live non-EMA buffers, including hl_beta.
state={k:(ck['ema'][k].to(v.dtype) if cfg.eval_use_ema and k in ck['ema'] else v) for k,v in ck['state'].items()}
net.load_state_dict(state,strict=True)
seeds=('EVAL000','EVAL037')
tasks=iter([(dict(mode='run',character=cfg.character,ascension=10,seed=s,snapshots=True,tag=i,route_summary=cfg.route_summary,
                       archetypes=FORESTCRAFT_INITIAL_4,**cfg.cut_flags(evaluating=True)),MODE_RUN,'run') for i,s in enumerate(seeds)])
root.mkdir(exist_ok=True)
results=play(net,torch.device('cpu'),lambda:next(tasks,None),1,threading.Event(),loop_log=str(root/'loops'),version=ck['version'],all_dir=str(root/'traces'),policy={'merge':cfg.eval_merge_equiv},caps={'run':cfg.max_steps_run,'fight':cfg.max_steps_fight},time_cap=cfg.eval_time_cap)
assert len(results)==len(seeds) and all(not x['stuck'] for x in results)
rows=[]
for seed in seeds:
 with gzip.open(root/'traces'/f"v{ck['version']}_{seed}.jsonl.gz",'rt') as fp:
  header=json.loads(next(fp));header.pop('time');dig=hashlib.sha256()
  for line in fp:dig.update(json.dumps(json.loads(line),sort_keys=True,separators=(',',':')).encode()+b'\n')
 rows.append({**header,'trace_sha256':dig.hexdigest()})
print(json.dumps(rows))
