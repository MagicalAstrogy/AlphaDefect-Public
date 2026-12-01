"""Compare stochastic and greedier sampling on the same held-out seeds and frozen current live-policy weights."""
import errno,gzip,hashlib,json,os,shutil,sys,threading,time
from pathlib import Path

PROJECT_ROOT = Path(
    os.environ.get("FORESTCRAFT_PROJECT_ROOT") or Path(__file__).resolve().parents[5]
).expanduser().resolve()

w=Path(__file__).resolve().parent;u=w.parent/"tpu-v6e1";repo=PROJECT_ROOT;run=repo/"python/runs/forestcraft_colab"
release=json.loads((u/"adaptive-release/release.json").read_text());image=u/"adaptive-release/verified"/release["bundle"][:12];game=image/"game-v0.114.0"
os.environ.update(STS2_DOTNET=str(image/"dotnet/dotnet"),STS2_DLL=str(game/"engine/Sts2Headless/bin/Release/net9.0/Sts2Headless.dll"),STS2_GAME_DIR=str(game/"game/v0.114.0"))
sys.path.insert(0,str(game/"python"))
import torch
from sts2rl.archetypes import FORESTCRAFT_INITIAL_4
from sts2rl.config import TrainConfig
from sts2rl.evaluator import play,MODE_RUN
from sts2rl.model import PolicyValueNet,load_state
out=run/"performance_5000/learning-diagnostics";out.mkdir(exist_ok=True)
def save(name,obj):
 f=out/name;tmp=f.with_suffix(".tmp");tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2));os.replace(tmp,f)
def main():
 torch.set_num_threads(2);torch.set_num_interop_threads(1);cfg=TrainConfig.from_args(["--config",str(run/"config.json")])
 pinned=w/"frozen-raw-policy-source.pt"
 if not pinned.is_file():
  try:os.link(run/"latest.pt",pinned)
  except OSError as exc:
   if exc.errno!=errno.EXDEV:raise
   tmp=pinned.with_suffix(".pending")
   with (run/"latest.pt").open("rb") as inp,tmp.open("wb") as out_file:shutil.copyfileobj(inp,out_file,4<<20)
   os.replace(tmp,pinned)
 with pinned.open("rb") as f:sha=hashlib.file_digest(f,"sha256").hexdigest()
 ck=torch.load(pinned,mmap=True,weights_only=False,map_location="cpu");v=ck["version"];net=PolicyValueNet(cfg.model).eval();load_state(net,ck["state"]);del ck
 seeds=[f"FOREST-DIAG-BEHAVIOR-{i:03d}" for i in range(24)]
 info=dict(version=v,checkpoint_sha256=sha,weights="live",ascension=10,seeds=seeds,archetypes=list(FORESTCRAFT_INITIAL_4),native=release["native"],at=time.time())
 save("sampled-policy-design.json",info);stop=threading.Event();logfile=out/"sampled-policy-runs.jsonl";seen=set();rows={}
 if logfile.is_file():
  for line in logfile.read_text().splitlines():
   r=json.loads(line);assert r["version"]==v;seen.add((r["seed"],r["arm"]));rows[(r["seed"],r["arm"])]=r
 for idx,seed in enumerate(seeds):
  arms=["normal","cool","greedy"];arms=arms[idx%3:]+arms[:idx%3]
  for arm in arms:
   if (seed,arm) in seen:continue
   req=dict(mode="run",character=cfg.character,ascension=10,seed=seed,tag=idx,archetypes=list(FORESTCRAFT_INITIAL_4),snapshots=True,
     route_summary=cfg.route_summary,**cfg.cut_flags(evaluating=True))
   if cfg.manual_gold_start is not None and v>=cfg.manual_gold_start+cfg.manual_gold_span:req["auto_gold"]=False
   tasks=iter([(req,MODE_RUN,"run")]);pol=dict(seed=81093+idx,merge=True) if arm=="greedy" else dict(seed=81093+idx,temp=1.0 if arm=="normal" else .65,explore=cfg.explore_probs)
   caps={"run":cfg.max_steps_run,"combat":cfg.max_steps_combat}
   if cfg.max_steps_fight:caps["fight"]=cfg.max_steps_fight
   began=time.time()
   with torch.no_grad():sample,=play(net,torch.device("cpu"),lambda:next(tasks,None),1,stop,caps=caps,version=v,policy=pol,time_cap=cfg.eval_time_cap)
   assert sample["seed"]==seed and sample["archetypes"]==list(FORESTCRAFT_INITIAL_4)
   row=dict(version=v,seed=seed,arm=arm,win=bool(sample["win"]),floor=sample["floor"],act=sample["act"],stuck=sample["stuck"],elapsed_s=time.time()-began)
   with logfile.open("a") as f:f.write(json.dumps(row)+"\n");f.flush()
   rows[seed,arm]=row;print(seed,arm,row["floor"],row["win"],row["stuck"],flush=True)
 assert len(rows)==3*len(seeds)
 totals={}
 for arm in ["normal","cool","greedy"]:
  items=[rows[s,arm] for s in seeds];totals[arm]=dict(runs=len(items),wins=sum(x["win"] for x in items),mean_floor=sum(x["floor"] for x in items)/len(items),reach_act3=sum(x["act"]>=2 or x["win"] for x in items),stuck=sum(x["stuck"] for x in items))
 save("sampled-policy-result.json",dict(**info,totals=totals,finished_at=time.time()))
if __name__=="__main__":main()
