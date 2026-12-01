"""Measure the decisions between an actual second-boss defeat and the game's whole-run victory."""
import fcntl
import json
import threading
from pathlib import Path
from act_training import here,t,lab,base,read,save,sha,release,image,game,dll

out=base.reports/"terminal-credit"
out.mkdir(exist_ok=True)


def main():
    import torch
    from sts2env.protocol import ActionKind
    from sts2rl import evaluator
    from sts2rl.config import TrainConfig
    from sts2rl.model import PolicyValueNet,load_state
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    split=read(base.reports/"solver-practice-chains/split.json")
    dataset=lab/"runs_s0.jsonl"
    source={x["seed"]:x for l in dataset.open() if (x:=json.loads(l))["seed"] in split["training"] and x["win"]}
    assert len(source)==11 and not set(source)&set(split["reserved"])
    ckpt=read(lab/"policy.json")
    assert sha(dll)==release["native"] and sha(lab/"ema.pt")==ckpt["policy"]
    design=dict(seeds=sorted(source),cohort=sha(dataset),training_split=sha(base.reports/"solver-practice-chains/split.json"),
                native=sha(dll),policy=ckpt,diagnostic="All previously successful full runs in the existing training-only deck split. Reproduce their first-boss snapshots and terminal victories on the same engine and weights. Count the intervening decisions and alternatives after the game records its second final-boss victory.")
    if (out/"design.json").exists():assert read(out/"design.json")==design
    else:save(out/"design.json",design)
    cfg=TrainConfig.from_args(["--config",str(image/release["config_member"])])
    net=PolicyValueNet(cfg.model).eval()
    weights=torch.load(lab/"ema.pt",map_location="cpu",mmap=True,weights_only=False)
    load_state(net,weights["state"]);del weights
    games={};last={};per_engine={}
    vec=evaluator.VecEnv
    class Capture(vec):
        def send(self,i,q):
            if q["op"]=="reset":
                per_engine[i]=games[q["seed"]]=dict(bosses=[],last_action=None,transition=None,after=[])
                last.pop(i,None)
            elif q["op"]=="step":
                info=per_engine[i];o=last[i];a=q["action"]
                info["last_action"]=dict(step=int(o.header[13]),decision=o.decision.name,choices=o.num_actions,
                    action=ActionKind(o.cand_ints[a,0]).name,hp=o.hp,floor=o.floor)
                if info["transition"] is not None:
                    info["after"].append(info["last_action"])
            return super().send(i,q)
        def recv_ready(self,timeout=None):
            replies=super().recv_ready(timeout)
            for i,o in replies:
                info=per_engine[i]
                c=(o.extra or {}).get("combat")
                if c and c["act"]==2 and c["room"]=="Boss":
                    info["bosses"].append(dict(encounter=c["encounter"],wins_before=o.combats_won,step=int(o.header[13])))
                if len(info["bosses"])==2 and info["transition"] is None and o.combats_won>info["bosses"][-1]["wins_before"]:
                    assert o.combats_won==info["bosses"][-1]["wins_before"]+1
                    info["transition"]=dict(action=info["last_action"],wins_after=o.combats_won,hp=o.hp,
                                            next_decision=o.decision.name,terminal=o.done)
                last[i]=o
            return replies
    file=out/"runs.jsonl"
    done={q["seed"] for l in file.open() if (q:=json.loads(l))} if file.exists() else set()
    seeds=iter(sorted(set(source)-done))
    def task():
        seed=next(seeds,None)
        if seed is None:return None
        return dict(mode="run",seed=seed,character=cfg.character,ascension=10,archetypes=cfg.active_archetypes,
                    snapshots=True,privileged=False,route_summary=cfg.route_summary,**cfg.cut_flags(evaluating=True)),evaluator.MODE_RUN,"run"
    def commit(row):
        seed=row["seed"];info=games.pop(seed);source_row=source[seed]
        assert row["boss3"]["snap"]==source_row["boss3"]["snap"] and row["floor"]==source_row["floor"]
        assert row["win"] and row["finished"] and not row["stuck"] and len(info["bosses"])==2 and info["transition"]
        assert last[0].done and last[0].victory
        del info["last_action"]
        with file.open("a") as f:
            f.write(json.dumps(dict(seed=seed,won=True,terminal_hp=last[0].hp,**info),separators=(",",":"))+"\n")
    evaluator.VecEnv=Capture
    try:
        with torch.inference_mode():
            evaluator.play(net,"cpu",task,1,threading.Event(),on_result=commit,version=ckpt["version"],
                           caps=dict(run=cfg.max_steps_run,combat=cfg.max_steps_combat,fight=cfg.max_steps_fight),
                           policy=dict(merge=True,boss3_snap=True),time_cap=cfg.eval_time_cap)
    finally:evaluator.VecEnv=vec
    all_rows=[json.loads(l) for l in file.open()]
    assert len(all_rows)==len(source) and set(source)=={r["seed"] for r in all_rows}
    save(out/"result.json",dict(design=sha(out/"design.json"),runs=sha(file),wins=len(all_rows),
        decisions_after_final_boss=[len(x["after"]) for x in all_rows],
        multiple_legal_actions=[sum(v["choices"]>1 for v in x["after"]) for x in all_rows],
        postboss_decisions=sorted({s["decision"] for x in all_rows for s in x["after"]}),
        last_combat_choices=[x["transition"]["action"]["choices"] for x in all_rows],terminal_hp=[x["terminal_hp"] for x in all_rows]))


if __name__=="__main__":
    with (here/"native-study-slot.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        main()
