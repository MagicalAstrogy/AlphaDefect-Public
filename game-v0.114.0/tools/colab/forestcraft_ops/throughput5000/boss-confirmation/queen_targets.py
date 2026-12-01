"""Count the frozen policy's targeted damage choices in real Queen/Amalgam fights."""
from collections import Counter
import json
import os
import sys

from turn_survival import A, D, Sts2Env, dll, img, input_data, out as previous, policy_file, read, release, reset, save, sha

out = previous.parent / "queen-targets"
out.mkdir(exist_ok=True)


def options(obs, chosen, enemies):
    if obs.decision != D.COMBAT:
        return {}
    ci = obs.cand_ints[chosen]
    target = int(ci[2])
    if not 0 <= target < len(obs.tok_ints) or int(obs.tok_ints[target,1]) not in enemies or obs.cand_feats[chosen,4] <= 0:
        return {}
    choices = {}
    for i, row in enumerate(obs.cand_ints):
        target = int(row[2])
        if (ci[[0,1,3,4]] != row[[0,1,3,4]]).any() or not 0 <= target < len(obs.tok_ints):
            continue
        identity = int(obs.tok_ints[target,1])
        if identity in enemies and obs.cand_feats[i,4] > 0:
            name = enemies[identity]
            assert name not in choices
            choices[name] = i
    return choices if len(choices)==2 and chosen in choices.values() else {}


def main():
    _, bank = input_data()
    path = previous / "pairs.jsonl"
    proof = read(previous/"result.json")
    assert sha(path)==proof["records"]
    trace = [json.loads(line) for line in path.open()]
    rows = [r for r in trace if any("QUEEN_BOSS" in str(bank[r["id"]].get(k, "")) for k in ("encounter","next_encounter"))]
    events = []
    with open(os.devnull, "wb") as sink, Sts2Env(dll, log=sink) as env:
        vocab = env.vocab()
        enemies = {vocab.index("MONSTER.QUEEN"):"queen", vocab.index("MONSTER.TORCH_HEAD_AMALGAM"):"amalgam"}
        for r in rows:
            base = r["original"]
            obs = reset(env, dict(bank[r["id"]], seed=r["seed"]))
            targets = []
            for step, chosen in enumerate(base["actions"]):
                assert not obs.done and not obs.stuck and 0 <= chosen < obs.num_actions
                choices = options(obs, chosen, enemies)
                if choices:
                    target = next(n for n,i in choices.items() if i==chosen)
                    targets.append(dict(step=step, second=bool(obs.header[23]), source=int(obs.cand_ints[chosen,1]),
                                        kind=A(int(obs.cand_ints[chosen,0])).name, target=target,
                                        opponent_health={n:float(obs.tok_feats[obs.cand_ints[i,2],0]) for n,i in choices.items()}))
                obs = env.step(chosen)
            assert (obs.done, obs.stuck, obs.victory, obs.hp) == (base["finished"], base["stuck"], base["win"], base["hp"])
            events.append(dict(id=r["id"], seed=r["seed"], win=base["win"], stage2=base["second"], choices=targets))
    evidence = out/"choices.jsonl"
    evidence.write_text("".join(json.dumps(r,separators=(",",":"))+"\n" for r in events))
    counts = Counter(e["target"] for r in events for e in r["choices"])
    groups = Counter(tuple(sorted({e["target"] for e in r["choices"]})) for r in events)
    save(out/"audit.json", dict(native=sha(dll), source=sha(path), records=sha(evidence), seeds=len(rows),
                               roots=len({r["id"] for r in rows}), choices=counts,
                               per_fight={",".join(k) or "no paired target":v for k,v in groups.items()}))


def compare():
    import numpy as np
    import torch
    from sts2rl.actor import MODE_COMBAT
    from sts2rl.config import TrainConfig
    from sts2rl.features import Ragged, collate_ragged
    from sts2rl.greedy import merged_argmax
    from sts2rl.model import PolicyValueNet, load_state

    _, bank = input_data()
    audit = read(out/"audit.json")
    evidence = out/"choices.jsonl"
    assert sha(evidence)==audit["records"] and audit["source"]==sha(previous/"pairs.jsonl")
    choices = {r["seed"]:r for l in evidence.open() if (r:=json.loads(l))}
    rows = [r for l in (previous/"pairs.jsonl").open() if (r:=json.loads(l))["seed"] in choices]
    plan = dict(audit=sha(out/"audit.json"), native=sha(dll), policy=read(previous/"design.json")["policy"],
                snapshots=len(rows), arms=["original","amalgam","queen"],
                eligibility="For the learned action, both enemy targets must be legal with the same source, action kind, key and flags. Both must have positive public damage previews.",
                endpoint="Native double-boss clears on every matched training seed. Only the eligible target changes. Cluster paired uncertainty on the original deck snapshot.")
    if (out/"design.json").is_file():
        assert plan==read(out/"design.json")
    else:
        save(out/"design.json",plan)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    cfg=TrainConfig.from_args(["--config",str(img/release["config_member"])])
    ck=torch.load(policy_file, mmap=True, map_location="cpu", weights_only=False)
    assert ck["version"]==plan["policy"]["version"] and sha(policy_file)==plan["policy"]["sha"]
    net=PolicyValueNet(cfg.model).eval()
    load_state(net,{k:ck["ema"].get(k,v).to(v.dtype) for k,v in ck["state"].items()})
    del ck
    data=out/"target-branches.jsonl"
    existing={r["seed"]:r for l in data.open() if (r:=json.loads(l))} if data.is_file() else {}
    with open(os.devnull,"wb") as sink, Sts2Env(dll,log=sink) as env, torch.inference_mode():
        vocab=env.vocab()
        enemies={vocab.index("MONSTER.QUEEN"):"queen",vocab.index("MONSTER.TORCH_HEAD_AMALGAM"):"amalgam"}
        for r in rows:
            if r["seed"] in existing:
                continue
            base=r["original"]
            ref=dict(win=base["win"],finished=base["finished"],stuck=base["stuck"],hp=base["hp"],changes=0)
            result=dict(id=r["id"],seed=r["seed"],original=ref)
            for focus in ("amalgam","queen"):
                first=next((e["step"] for e in choices[r["seed"]]["choices"] if e["target"]!=focus),None)
                if first is None:
                    result[focus]=ref
                    continue
                obs=reset(env,dict(bank[r["id"]],seed=r["seed"]))
                for a in base["actions"][:first]:
                    obs=env.step(a)
                changes=0
                for step in range(first,cfg.max_steps_combat):
                    if obs.done or obs.stuck or not obs.num_actions:
                        break
                    a=0
                    if obs.num_actions>1:
                        batch=collate_ragged(Ragged.from_obs([obs],np.array([MODE_COMBAT]))).to("cpu")
                        probs=net(batch)[0][0,:obs.num_actions].float().softmax(-1).numpy()
                        a=merged_argmax(obs,probs)
                        other=options(obs,a,enemies).get(focus,a)
                        if step==first:
                            assert a==base["actions"][first] and other!=a
                        changes+=int(other!=a)
                        a=other
                    obs=env.step(a)
                result[focus]=dict(win=bool(obs.done and obs.victory and not obs.stuck),finished=bool(obs.done and not obs.stuck),
                                   stuck=bool(obs.stuck),hp=int(obs.hp),changes=changes)
            with data.open("a") as f:f.write(json.dumps(result,separators=(",",":"))+"\n")
            existing[r["seed"]]=result
    assert set(existing)==set(choices)
    summary={}
    for focus in ("amalgam","queen"):
        by_root={}
        for r in existing.values():
            by_root.setdefault(r["id"],[]).append(int(r[focus]["win"])-int(r["original"]["win"]))
        diff=np.array([np.mean(x) for x in by_root.values()])
        boot=np.random.default_rng(23820031).choice(diff,(8000,len(diff))).mean(1)
        summary[focus]=dict(gained=sum(r[focus]["win"] and not r["original"]["win"] for r in existing.values()),
                            lost=sum(r["original"]["win"] and not r[focus]["win"] for r in existing.values()),
                            changes=sum(r[focus]["changes"] for r in existing.values()),paired_root_95=np.quantile(boot,[.025,.975]).tolist())
    save(out/"result.json",dict(design=sha(out/"design.json"),records=sha(data),seeds=len(existing),roots=audit["roots"],
                               wins={k:sum(r[k]["win"] for r in existing.values()) for k in plan["arms"]},
                               stuck={k:sum(r[k]["stuck"] for r in existing.values()) for k in plan["arms"]},pairs=summary))


if __name__ == "__main__":
    if sys.argv[1:] == ["compare"]:
        compare()
    else:
        main()
