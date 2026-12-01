"""Compare full-run exploration distributions on the same unseen Forestcraft worlds."""
import collections
import fcntl
import json
import os
from pathlib import Path
import statistics
import sys
import threading
import time
from types import SimpleNamespace

here = Path(__file__).resolve().parent
t = here.parent
sys.path.insert(0, str(t / "boss-confirmation"))
from practice_intake import read, sha, save, run, reports, lab

release = read(t / "macro-cuts/g4-release.json")
image = Path(release["directory"]) / "extracted"
game = image / "game-v0.114.0"
receipt = read(t / "macro-cuts/g4-cold-restore.json")
weight = lab / "actor.pt"
out = reports / "training-choice-mixture"
out.mkdir(exist_ok=True)
os.environ.update(STS2_DOTNET=str(image/"dotnet/dotnet"), STS2_DLL=str(game/"engine/Sts2Headless/bin/Release/net9.0/Sts2Headless.dll"),
                  STS2_GAME_DIR=str(game/"game/v0.114.0"), STS2_VOCAB=str(game/"engine/catalog/vocab.txt"),
                  STS2_NO_DOWNSIDE_RELICS=str(game/"engine/catalog/no_downside_relics.txt"),
                  DOTNET_EnableWriteXorExecute="0", DOTNET_TieredPGO="1", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
sys.path.insert(0, str(game / "python"))


def design():
    cfg = read(image / release["config_member"])
    baseline = read(reports / "certified-practice-intake/real.json")
    assert baseline["frozen_actor"] == sha(weight) and receipt["native"] == sha(Path(os.environ["STS2_DLL"]))
    assert cfg["explore_offpolicy"] and not cfg["combat_explore"] and not cfg["explore_temper"]
    scheme = dict(checkpoint=receipt["checkpoint"],version=receipt["version"],raw_actor=baseline["frozen_actor"],
                  native=receipt["native"],archive=receipt["archive"],ascension=10,
                  archetypes=cfg["active_archetypes"],uniform_swap=cfg["explore_probs"],rng_base=876219,
                  weights="Frozen raw actor, no optimizer updates",seeds=[f"FOREST-BEHAVIOR-MIX-18285-{i:03d}" for i in range(96)],
                  arms={"standard":0., "mixture":.5}, temperature=.28,
                  comparison="Mix the ordinary probabilities and a sharpened distribution on each decision before the live uniform exploration rule. Track the actual native outcomes and the likelihood ratios after exploration.")
    if (out/"design.json").exists():
        assert read(out/"design.json") == scheme
    else:
        save(out/"design.json",scheme)
    return scheme


def launch():
    import numpy as np
    import torch
    from sts2rl.actor import explore_spec, explore_logmu
    from sts2rl.config import TrainConfig
    from sts2rl.evaluator import MODE_RUN, play
    from sts2rl.features import collate_ragged, macro_rows
    from sts2rl.model import PolicyValueNet, load_state
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    d=design()
    cfg=TrainConfig.from_args(["--config",str(image/release["config_member"])])
    vocab=Path(os.environ["STS2_VOCAB"]).read_text().splitlines()
    blob=torch.load(weight,map_location="cpu",mmap=True,weights_only=False)
    assert blob["version"]==d["version"] and not cfg.skip_easy and cfg.nostalgic_cards and cfg.full_card_pool
    net=PolicyValueNet(cfg.model).eval()
    load_state(net,blob["state"])
    del blob

    class Sampler:
        def __init__(self, fraction):
            self.fraction=fraction
            self.stats=collections.defaultdict(collections.Counter)
        def from_ragged(self,rg,device):
            logits,value=net(collate_ragged(rg).to(device))
            assert len(rg.header)==1
            p=logits.float().log_softmax(-1)
            if self.fraction:
                sharp=(logits.float()/d["temperature"]).log_softmax(-1)
                mixed=torch.logaddexp(p+np.log1p(-self.fraction),sharp+np.log(self.fraction))
            else:
                mixed=p
            n=int(rg.cand_off[1])
            pol=p[0,:n].double().exp().numpy()
            sampler=mixed[0,:n].double().exp().numpy()
            mac=bool(macro_rows(rg.header,rg.modes())[0])
            spec=None
            if mac:
                obs=SimpleNamespace(decision=int(rg.header[0,1]),num_actions=n,cand_ints=rg.cand_ints,tok_ints=rg.tok_ints)
                spec=explore_spec(obs,vocab,d["uniform_swap"])
            def after(base):
                if spec is None:
                    return base
                return np.exp([explore_logmu(base,k,spec) for k in range(n)])
            standard=after(pol)
            actual=after(sampler)
            assert np.isclose(actual.sum(),1.,atol=5e-6) and np.isclose(standard.sum(),1.,atol=5e-6)
            support=standard>1e-10
            # The same final exploration rule leaves at least half of every baseline action probability.
            assert np.all(actual[support] >= (1-self.fraction)*standard[support]-2e-7)
            ratio=pol/np.maximum(actual,1e-300)
            stats=self.stats["macro" if mac else "combat"]
            stats.update(decisions=1,multi=int(n>1),sum_ratio2=float(np.sum(actual*ratio**2)),
                         ratio_clip_mass=float(actual[(ratio<1-cfg.clip)|(ratio>1+cfg.clip)].sum()),
                         kl_baseline_to_sampler=float(np.sum(standard[support]*np.log(standard[support]/actual[support]))))
            return (mixed if self.fraction else logits), value

    rows=out/"runs.jsonl"
    if rows.exists():
        with rows.open("rb+") as f:
            data=f.read();complete=data.rfind(b"\n")+1
            if complete<len(data):f.truncate(complete)
    seen={(r["seed"],r["arm"]) for r in map(json.loads,rows.read_text().splitlines())} if rows.exists() else set()
    caps=dict(run=cfg.max_steps_run,combat=cfg.max_steps_combat,fight=cfg.max_steps_fight)
    for i,seed in enumerate(d["seeds"]):
        for name in (list(d["arms"]) if i%2==0 else list(reversed(d["arms"]))):
            if (seed,name) in seen:continue
            sample=Sampler(d["arms"][name])
            req=dict(mode="run",character=cfg.character,seed=seed,ascension=10,archetypes=d["archetypes"],snapshots=True,
                     route_summary=cfg.route_summary,privileged=True,**cfg.cut_flags())
            if cfg.manual_gold_start is not None and d["version"]>=cfg.manual_gold_start+cfg.manual_gold_span:req["auto_gold"]=False
            task=iter([(req,MODE_RUN,"run")])
            with torch.inference_mode():
                row,=play(sample,"cpu",lambda:next(task,None),1,threading.Event(),caps=caps,version=d["version"],
                          time_cap=cfg.eval_time_cap,policy=dict(temp=1.,explore=d["uniform_swap"],seed=d["rng_base"]+i))
            assert row["seed"]==seed and row["archetypes"]==d["archetypes"]
            battle=[(r["act"],r["encounter"]) for r in row["combats"] if r["room"]=="Boss"]
            result=dict(seed=seed,arm=name,win=row["win"],stuck=row["stuck"],finished=row["finished"],act=row["act"],
                        floor=row["floor"],boss2=int(any(a==1 for a,_ in battle)),boss3=int(any(a==2 for a,_ in battle)),
                        two_bosses=int(sum(a==2 for a,_ in battle)==2),sampling=sample.stats)
            with rows.open("a") as f:f.write(json.dumps(result,ensure_ascii=False)+"\n")
        if (i+1)%16==0:print("Finished",i+1,"paired worlds",flush=True)
    data=[json.loads(x) for x in rows.read_text().splitlines()]
    arms={k:{r["seed"]:r for r in data if r["arm"]==k} for k in d["arms"]}
    metrics={}
    for key,records in arms.items():
        assert set(records)==set(d["seeds"]) and len(data)==2*len(records)
        ensemble=list(records.values())
        signals={}
        for group in ("combat","macro"):
            totals=sum((collections.Counter(v["sampling"][group]) for v in ensemble),collections.Counter())
            n=totals["decisions"]
            signals[group]=dict(decisions=n,multi=totals["multi"],ratio_ess_fraction=n/totals["sum_ratio2"],
                                initial_ratio_clipped_mass=totals["ratio_clip_mass"]/n,kl_vs_standard=totals["kl_baseline_to_sampler"]/n)
        steps=sum(v["decisions"] for v in signals.values())
        metrics[key]=dict(completed=sum(r["finished"] for r in ensemble),stuck=sum(r["stuck"] for r in ensemble),
                          wins=sum(r["win"] for r in ensemble),act3=sum(r["act"]>=2 for r in ensemble),
                          reached_first_final_boss=sum(r["boss3"] for r in ensemble),reached_second_final_boss=sum(r["two_bosses"] for r in ensemble),
                          mean_floor=statistics.mean(r["floor"] for r in ensemble),
                          wins_per_10000_decisions=10000*sum(r["win"] for r in ensemble)/steps,sampling=signals)
    before,after=arms.values()
    diffs=np.array([[after[k]["floor"]-before[k]["floor"],int(after[k]["win"])-int(before[k]["win"])] for k in d["seeds"]])
    boot=diffs[np.random.default_rng(340697).integers(0,len(diffs),size=(5000,len(diffs)))].mean(axis=1)
    save(out/"result.json",dict(raw_checkpoint=d["checkpoint"],arms=metrics,design=sha(out/"design.json"),per_seed=sha(rows),
                               paired_floor_and_win_delta=diffs.mean(axis=0).tolist(),paired_bootstrap_95=np.quantile(boot,[.025,.975],axis=0).tolist(),at=time.time()))


if __name__=="__main__":
    design()
    with (t/"forest-training-mix/local-study-memory.lock").open("a") as f:
        fcntl.flock(f,fcntl.LOCK_SH)
        launch()
