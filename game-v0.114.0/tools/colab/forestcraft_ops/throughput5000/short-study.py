"""Short on-policy branches and paired native full-run exams, each isolated from the campaign run directory."""
import argparse
import hashlib
import inspect
import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

import torch


def sha(path):
    with path.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()


def save(path,value):
    tmp=path.with_suffix(".pending")
    tmp.write_text(json.dumps(value,indent=2)+"\n");os.replace(tmp,path)


def read(path):return json.loads(path.read_text())


def branch(args,ck,cfg,run):
    from sts2rl import train
    start=ck["total_steps"]
    config={**cfg,"run_dir":str(run),"bridge_port":0,"eval_runs":0,"eval_envs":0,"eval_workers":0,
            "batch_steps":args.batch_steps,"epochs":args.epochs,"total_steps":start+args.budget}
    settings=run.parent/"training.json"
    if settings.exists():assert read(settings)==config
    else:save(settings,config)
    latest=run/"latest.pt"
    if not latest.exists():
        assert not (run/"log.jsonl").exists()
        os.link(args.checkpoint,latest)
        save(run/"archetypes_state.json",read(args.course))
    if (run.parent/"short-training.json").is_file():
        cached=read(run.parent/"short-training.json")
        assert sha(latest)==cached["final_sha256"] and cached["effective_steps"]==args.budget
        return
    # Limit only the last eligible row set, after full returns and advantages have been computed.
    # All preceding collections, optimizer groups, actor weights and curriculum use the production path.
    src=inspect.getsource(train.main)
    marker="            N = len(use)"
    assert src.count(marker)==1
    exact=src.replace(marker,"            use = use[:max(0, cfg.total_steps - total_steps)]\n"+marker)
    if getattr(args,"disk_actor_weights",False):
        assert not config["bridge_port"] and not config["eval_runs"] and config["actor_device"]=="cpu"
        shared='    shm = Path("/dev/shm") if Path("/dev/shm").exists() else run_dir'
        restore='blob = torch.load(ckpt, map_location=device, weights_only=False)'
        assert exact.count(shared)==exact.count(restore)==1
        exact=exact.replace(shared,"    shm = run_dir").replace(restore,"blob = torch.load(ckpt, mmap=True, map_location=device, weights_only=False)")
    limit_version=getattr(args,"limit_version",None)
    if limit_version is not None:
        check="while total_steps < cfg.total_steps and not stop.is_set():"
        assert exact.count(check)==1
        exact=exact.replace(check,f"while version < {int(limit_version)} and total_steps < cfg.total_steps and not stop.is_set():")
    if getattr(args,"collection_timeout",None):
        check="wait = 60 if got_any else 600";assert exact.count(check)==1
        exact=exact.replace(check,f"wait = {int(args.collection_timeout)} if got_any else 600")
    scope=vars(train).copy()
    exec(compile(exact,inspect.getsourcefile(train),"exec"),scope)
    scope["main"](["--config",str(settings)])
    result=torch.load(latest,map_location="cpu",mmap=True,weights_only=False)
    log=[json.loads(l) for l in (run/"log.jsonl").read_text().splitlines()]
    assert result["total_steps"]==log[-1]["total_steps"] and result["version"]==log[-1]["version"]
    if limit_version is not None:
        assert result["version"]==limit_version and result["total_steps"]<start+args.budget
        return
    assert result["total_steps"]==start+args.budget
    assert result["obs_format"]==30 and result["opt"]["state"] and result["ema"]
    assert all(r["nan_skipped"]==0 and r["remote_used"]==0 for r in log)
    commits=[r["total_steps"] for r in log]
    deltas=[b-a for a,b in zip([start]+commits[:-1],commits,strict=True)]
    assert sum(deltas)==args.budget and all(x>0 for x in deltas)
    assert all(r["version"]==ck["version"]+i+1 for i,r in enumerate(log))
    course=read(run/"archetypes_state.json")
    assert course["phase"]==read(args.course)["phase"] and course["focus"]==read(args.course)["focus"]
    save(run.parent/"short-training.json",dict(start_version=ck["version"],start_steps=start,start_sha256=sha(args.checkpoint),
         final_version=result["version"],effective_steps=sum(deltas),per_update=deltas,final_sha256=sha(latest),epochs=[r["epochs"] for r in log],
         batch_steps=args.batch_steps,requested_epochs=args.epochs,course=course["focus"],seed=cfg["seed"],train_source_sha256=sha(Path(train.__file__)),
         exact_ceiling_source_sha256=hashlib.sha256(exact.encode()).hexdigest(),minibatch=cfg["minibatch"],grad_accum=cfg["grad_accum"],
         actors=cfg["actors"],envs_per_actor=cfg["envs_per_actor"],actor_device=cfg["actor_device"]))


def exam(args,checkpoint,cfg,path):
    from sts2rl.config import TrainConfig
    from sts2rl.evaluator import run_evaluator
    ck=torch.load(checkpoint,map_location="cpu",mmap=True,weights_only=False)
    path.mkdir(parents=True,exist_ok=True)
    dest=path/"paired-eval.json"
    if dest.is_file():
        old=read(dest)
        assert old["sha256"]==sha(checkpoint) and len(old["seeds"])==args.eval_runs
        return
    seeds=[f"EVAL{k:03d}" for k in range(args.eval_runs)]
    config={**cfg,"run_dir":str(path),"bridge_port":0,"eval_runs":len(seeds),"eval_seeds":seeds,
            "eval_every_s":86400,"eval_keep_runs":1,"stop_on_archetype_mastery":False}
    assert config["eval_use_ema"] and config["eval_device"]=="cuda" and config["full_card_pool"] and config["nostalgic_cards"]
    settings=path/"exam-config.json";save(settings,config)
    save(path/"archetypes_state.json",read(args.course))
    save(path/"status.json",dict(total_steps=ck["total_steps"],version=ck["version"]))
    weights=path/"frozen-eval.pt"
    # This is the same EMA snapshot the normal publisher passes to the native evaluator.
    ema={k:ck["ema"].get(k,v).to(v.dtype) for k,v in ck["state"].items()}
    torch.save(dict(state=ck["state"],ema_state=ema,version=ck["version"],progress=ck.get("progress",0.0),shaping=0.0),weights)
    ctx=mp.get_context("spawn")
    stop=ctx.Event();cfgobj=TrainConfig.from_args(["--config",str(settings)])
    proc=ctx.Process(target=run_evaluator,args=(cfgobj,str(weights),str(path),stop))
    proc.start()
    deadline=time.monotonic()+3600
    tagged=path/"eval_runs"/f"v{ck['version']}.jsonl"
    try:
        while True:
            if (path/"eval.jsonl").is_file():
                with (path/"eval.jsonl").open("rb") as f:completed=[json.loads(l) for l in f if l.endswith(b"\n")]
                if completed and tagged.is_file():break
            if (path/"eval_error.txt").exists() or not proc.is_alive() or time.monotonic()>deadline:
                raise RuntimeError(f"Native fixed-seed evaluation interrupted in {path}")
            stop.wait(2)
    finally:
        stop.set();proc.join(20)
        if proc.is_alive():proc.terminate();proc.join(10)
    matches=[r for r in completed if r["version"]==ck["version"]]
    assert len(matches)==1
    row=matches[0];pairs=sorted(row["archetype_results"],key=lambda x:x["tag"])
    assert row["weights"]=="ema" and row["expected_runs"]==row["runs"]==len(pairs)==len(seeds)
    focus=read(args.course)["focus"]
    assert [v["seed"] for v in pairs]==seeds and all(v["finished"] and v["archetypes"]==focus for v in pairs)
    # Parallel workers complete out of order. The native per-run file binds each floor to its seed.
    games={game["seed"]:game for game in (json.loads(l) for l in tagged.read_text().splitlines())}
    assert set(games)==set(seeds) and all(bool(games[v["seed"]]["win"])==v["win"] for v in pairs)
    assert abs(sum(g["floor"] for g in games.values())/len(seeds)-row["floor_mean"])<1e-8
    save(dest,dict(sha256=sha(checkpoint),eval_publication_sha256=sha(weights),version=ck["version"],steps=ck["total_steps"],
                   seeds=seeds,results=[{"seed":s,"win":bool(games[s]["win"]),"floor":int(games[s]["floor"]),"position":games[s]["pos"]} for s in seeds],
                   **{k:row[k] for k in ("win_rate","floor_mean","reach_act2","reach_act3","combat_win_rate","stuck","weights","seconds")}))


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("action",choices=["train","exam","initial-exam"])
    ap.add_argument("--python-dir",type=Path,required=True)
    ap.add_argument("--checkpoint",type=Path,required=True)
    ap.add_argument("--course",type=Path,required=True)
    ap.add_argument("--output",type=Path,required=True)
    ap.add_argument("--batch-steps",type=int,required=True)
    ap.add_argument("--epochs",type=int,required=True)
    ap.add_argument("--budget",type=int,default=262144)
    ap.add_argument("--eval-runs",type=int,default=80)
    a=ap.parse_args()
    sys.path.insert(0,str(a.python_dir))
    ck=torch.load(a.checkpoint,mmap=True,map_location="cpu",weights_only=False)
    cfg=ck["config"]
    assert ck["obs_format"]==30 and cfg["full_card_pool"] and cfg["nostalgic_cards"]
    assert a.output.resolve()!=Path(cfg["run_dir"]).resolve()
    run=a.output/"train"
    run.mkdir(parents=True,exist_ok=True)
    if a.action=="train":branch(a,ck,cfg,run)
    elif a.action=="exam":exam(a,run/"latest.pt",cfg,a.output/"eval")
    else:exam(a,a.checkpoint,cfg,a.output/"eval")


if __name__=="__main__":
    main()
