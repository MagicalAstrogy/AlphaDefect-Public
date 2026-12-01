"""Pair native full-run outcomes by seed and compare equal-budget on-policy arms."""
import json
import math
import sys
from pathlib import Path

import numpy as np

w=Path(__file__).resolve().parent
sys.path.insert(0,str(w.parent/"ritsu-06161"))
from stage import root,save
p=root/"python/runs/forestcraft_colab/performance_5000";d=p/"learning"
def read(path):return json.loads(path.read_text())
plan=read(p/"timing-decision.json");complete=read(d/"completed.json")
arms=["16384-e3"]+[f"{bs}-e{ep}" for bs,ep in plan["beneficial"]]
initial=read(d/"initial/exam.json")
res={}
index=np.random.default_rng(31073).integers(0,len(initial["seeds"]),(12000,len(initial["seeds"])))
def scores(rec):
    assert rec["seeds"]==initial["seeds"]==[x["seed"] for x in rec["results"]] and rec["weights"]=="ema"
    return np.array([x["win"] for x in rec["results"]],float),np.array([x["floor"] for x in rec["results"]],float)

def diff(treatment,control):
    v,f=scores(treatment);base_v,base_f=scores(control)
    dv=v-base_v;df=f-base_f
    def interval(values):
        return [float(x) for x in np.quantile(values[index].mean(1),[.025,.975])]
    gained=int((dv==1).sum());lost=int((dv==-1).sum())
    discordant=gained+lost
    mcnemar=min(1.,2*sum(math.comb(discordant,j) for j in range(min(gained,lost)+1))/2**discordant) if discordant else 1.
    return dict(win_rate_delta=float(dv.mean()),win_delta_empirical_95=interval(dv),
                won_only_here=gained,won_only_comparator=lost,discordant_pairs=discordant,mcnemar_exact_two_sided=mcnemar,
                floor_delta=float(df.mean()),floor_delta_empirical_95=interval(df),floor_median_delta=float(np.median(df)),
                different_floors=int((df!=0).sum()))

control=read(d/arms[0]/"exam.json")
for name in arms:
    training=read(d/name/"training.json");exam=read(d/name/"exam.json")
    assert training["start_sha256"]==plan["checkpoint_sha256"]==initial["sha256"]
    assert training["effective_steps"]==plan["short_training_decisions_per_branch"]
    assert training["final_sha256"]==exam["sha256"] and training["final_version"]==exam["version"]
    assert exam["steps"]-initial["steps"]==training["effective_steps"] and sum(training["per_update"])==training["effective_steps"]
    assert training["minibatch"]==1024 and training["grad_accum"]==2
    res[name]=dict(effective_steps=training["effective_steps"],updates=len(training["per_update"]),mean_actual_epochs=float(np.mean(training["epochs"])),
                   win_count=int(scores(exam)[0].sum()),runs=len(exam["seeds"]),**{k:exam[k] for k in ("win_rate","floor_mean","reach_act2","reach_act3","combat_win_rate","stuck")},
                   vs_initial=diff(exam,initial),vs_control=diff(exam,control))
save(p/"paired-learning.json",dict(checkpoint=plan["checkpoint_sha256"],seeds=initial["seeds"],initial={k:initial[k] for k in ("win_rate","floor_mean","reach_act2","reach_act3","combat_win_rate","stuck")},
                                  trials=res,training_replicates_per_arm=1,learning_data="Fresh native on-policy trajectories with the same configured seed and actor layout.",
                                  confidence="Intervals resample the 80 fixed evaluation seeds in pairs 12,000 times. Training-seed variation is unmeasured. Zero discordant wins give a degenerate empirical interval.",
                                  completion=complete))
print(json.dumps(res,indent=2))
