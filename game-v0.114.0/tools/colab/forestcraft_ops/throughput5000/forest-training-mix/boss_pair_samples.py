"""Count real legal wins on unchanged final-boss snapshots under eight seeded policy samples."""
from late_fights import (Path, json, torch, load, save, rows, append, run, work, out,
    TrainConfig, PolicyValueNet, load_state, play, MODE_COMBAT, MODE_RUN, threading, time)

def main():
    torch.set_num_threads(2);torch.set_num_interop_threads(1)
    design=load(out/"late-fights-design.json")
    cfg=TrainConfig.from_args(["--config",str(run/"config.json")])
    ck=torch.load(work/"late-fights-weights.pt",mmap=True,weights_only=False,map_location="cpu")
    assert ck["version"]==design["version"]
    net=PolicyValueNet(cfg.model).eval()
    load_state(net,{n:ck["ema"].get(n,x).to(x.dtype) for n,x in ck["state"].items()});del ck
    starts={}
    for r in rows(out/"late-fights-runs.jsonl"):
        if "boss3" not in r:continue
        b=r["boss3"];tag=r["tag"]*3+2
        spec=dict(character=cfg.character,ascension=10,seed=f"FOREST-DIAG-FIGHT-{tag:03d}",act=2,encounter=b["encounter"],
                  room="Boss",player_snapshot=b["snap"],archetypes=design["archetypes"],next_encounter=b["next_encounter"])
        starts[tag]=(dict(mode="combat",spec=spec,tag=tag,**cfg.cut_flags(evaluating=True)),MODE_COMBAT,"boss-pair")
    base={r["tag"]:r for r in rows(out/"late-fights-results.jsonl") if r["arm"]=="run_context" and r["act"]==3}
    assert set(base)==set(starts)
    logfile=out/"late-fights-samples.jsonl";caps={"boss-pair":cfg.max_steps_combat*2}
    if cfg.max_steps_fight:caps["fight"]=cfg.max_steps_fight
    stop=threading.Event()
    with torch.inference_mode():
        for rep in range(8):
            done={r["tag"] for r in rows(logfile) if r["rep"]==rep}
            if done==set(starts):continue
            it=iter(starts[k] for k in sorted(starts))
            def observe(r):
                if r["tag"] in done:return
                append(logfile,dict(rep=rep,tag=r["tag"],win=r["win"],stage2=r["stage2"],finished=r["finished"],stuck=r["stuck"]))
            play(net,"cpu",lambda:next(it,None),1,stop,caps=caps,version=design["version"],policy=dict(mode_as=MODE_RUN,temp=.75,seed=843159+rep),
                 time_cap=cfg.eval_time_cap,on_result=observe)
            print("Finished action sample",rep,flush=True)
    completed=rows(logfile)
    assert len(completed)==8*len(starts) and len({(q["tag"],q["rep"]) for q in completed})==len(completed)
    sample_success={q["tag"] for q in completed if q["win"]};greedy_success={k for k,v in base.items() if v["win"]}
    per_tag={k:sum(q["win"] for q in completed if q["tag"]==k) for k in sorted(starts)}
    save(out/"late-fights-sampling-summary.json",dict(version=design["version"],native=design["native"],checkpoint_sha256=design["checkpoint_sha256"],
       snapshot_count=len(starts),samples_per_snapshot=8,sampled_wins=sum(per_tag.values()),sampled_stuck=sum(r["stuck"] for r in completed),
       greedy_wins=len(greedy_success),snapshots_with_witness=len(greedy_success|sample_success),converted_greedy_losses=sorted(sample_success-greedy_success),
       wins_by_snapshot=per_tag,temperature=.75,at=time.time()))
if __name__=="__main__":main()
