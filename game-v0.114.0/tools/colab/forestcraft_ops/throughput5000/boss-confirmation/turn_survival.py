"""Test the policy's visible end-of-turn HP forecast on native, training-partition boss fights."""
import fcntl
import gzip
import json
import os
from pathlib import Path
import sys

here = Path(__file__).resolve().parent
t = here.parent
sys.path.insert(0, str(t / "pair-practice"))
from prepare import read, run, save, sha, tree

source = run / "performance_5000/learning-diagnostics/boss-potions"
out = source.parent / "turn-survival"
out.mkdir(exist_ok=True)
policy_file = t / "pair-practice/checkpoints/before.pt"
release = read(t / "closed-hand/g4-release.json")
img = tree("g4", release)
game = img / "game-v0.114.0"
dll = game / "engine/Sts2Headless/bin/Release/net9.0/Sts2Headless.dll"
os.environ.update(STS2_DOTNET=str(img / "dotnet/dotnet"), STS2_DLL=str(dll),
                  STS2_GAME_DIR=str(game / "game/v0.114.0"), STS2_VOCAB=str(game / "engine/catalog/vocab.txt"),
                  STS2_NO_DOWNSIDE_RELICS=str(game / "engine/catalog/no_downside_relics.txt"),
                  DOTNET_EnableWriteXorExecute="0", DOTNET_TieredPGO="1", OMP_NUM_THREADS="1",
                  MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
sys.path.insert(0, str(game / "python"))

import numpy as np
from sts2env import Sts2Env
from sts2env.protocol import ActionKind as A, DecisionKind as D, parse


def input_data():
    original = read(source / "design.json")
    policy = read(policy_file.with_suffix(".json"))
    assert original["policy"] == policy and sha(policy_file) == policy["sha"]
    traces = source / "pairs.jsonl"
    assert sha(traces) == read(source / "result.json")["evidence"] and sha(dll) == release["native"]
    rows = [json.loads(line) for line in traces.open()]
    split_file = source.parent / "solver-practice-chains/split.json"
    split = read(split_file)
    tickets = run / "solver/act3-chain-training-tickets.json.gz"
    assert sha(tickets) == split["source"] and sha(split_file) == original["split"]
    bank = {r["id"]: r["spec"] for r in json.loads(gzip.decompress(tickets.read_bytes()))}
    assert {r["id"] for r in rows} == set(split["training"]) and not set(split["training"]) & set(split["reserved"])
    assert len(rows) == len(set(r["seed"] for r in rows)) == 92
    d = dict(policy=policy, native=sha(dll), evidence=sha(traces), training_split=sha(split_file),
             arms=["unmodified merged-greedy EMA", "projected HP"],
             proposal="In an ordinary combat decision where End Turn is legal, if the greedy choice has nonpositive public end-of-turn HP and at least one legal choice has positive HP, choose the highest-probability equivalence class among the latter. Continue with the same rule.",
             endpoints="All 92 starts. Actual completed double-boss wins and stucks, paired by seed and clustered on the 46 original worlds. The headless engine settles all actions.",
             provenance="The corrected native edition can continue the previously recorded post-combat Tree of Wonders case. Regenerate both arms on this same edition before comparing them.")
    plan = out / "design.json"
    if plan.is_file():
        assert read(plan) == d
    else:
        save(plan, d)
    return rows, bank


def reset(env, spec):
    env._proc.send(dict(op="reset", mode="combat", spec=spec, obs_format=30, privileged=False, loop_cut=True, stall_turns=25))
    obs = parse(env._proc.recv())
    pool = json.loads(env.player()["snapshot"])["archetype_run_data"]
    assert pool == json.loads(spec["player_snapshot"])["archetype_run_data"]
    assert pool["NostalgicCardsEnabled"] and pool["FullCardPoolEnabled"] and pool["ResolvedPoolChecksum"]
    return obs


def alternatives(o, chosen):
    if o.decision != D.COMBAT or not np.any(o.cand_ints[:,0] == A.END_TURN):
        return None
    hp = o.cand_feats[:,11]
    return (hp > 0) if hp[chosen] <= 0 and np.any(hp > 0) else None


def audit():
    rows, bank = input_data()
    results = []
    with Sts2Env(dll) as env:
        for row in rows:
            control = row["greedy"]
            o = reset(env, dict(bank[row["id"]], seed=row["seed"]))
            opportunities = []
            for step, chosen in enumerate(control["actions"]):
                assert not (o.done or o.stuck) and 0 <= chosen < o.num_actions
                mask = alternatives(o, chosen)
                if mask is not None:
                    opportunities.append(dict(step=step, current_hp=o.hp, kind=A(o.cand_ints[chosen,0]).name,
                                              projected_hp=float(o.cand_feats[chosen,11]), positive=int(mask.sum()),
                                              suggested_types=sorted({A(v).name for v in o.cand_ints[mask,0]})))
                o = env.step(chosen)
            if control["stuck"]:
                assert not o.stuck and not o.done and o.header[23] == 1 and o.hp == 73
            else:
                assert (o.done, o.stuck, o.hp, o.victory) == (control["finished"], control["stuck"], control["final_hp"], control["win"])
            results.append(dict(id=row["id"], seed=row["seed"], recorded_win=control["win"],
                                recorded_stuck=control["stuck"], opportunities=opportunities))
    path = out / "audit.json.gz"
    path.write_bytes(gzip.compress(json.dumps(results,separators=(",",":")).encode(),mtime=0))
    save(out / "audit.json", dict(design=sha(out / "design.json"), events=sha(path), roots=len(results),
         decisions=sum(len(r["greedy"]["actions"]) for r in rows), states=sum(len(r["opportunities"]) for r in results),
         affected_worlds=sum(bool(r["opportunities"]) for r in results), affected_wins=sum(bool(r["opportunities"]) and r["recorded_win"] for r in results),
         end_turns=sum(s["kind"] == "END_TURN" for r in results for s in r["opportunities"])))


def measure():
    rows, bank = input_data()
    import torch
    from sts2rl.actor import MODE_COMBAT
    from sts2rl.config import TrainConfig
    from sts2rl.features import Ragged, collate_ragged
    from sts2rl.greedy import merged_argmax
    from sts2rl.model import PolicyValueNet, load_state
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    cfg = TrainConfig.from_args(["--config", str(img/release["config_member"])])
    ck = torch.load(policy_file, mmap=True, map_location="cpu", weights_only=False)
    assert ck["version"] == read(out / "design.json")["policy"]["version"]
    net = PolicyValueNet(cfg.model).eval()
    load_state(net,{k:ck["ema"].get(k,v).to(v.dtype) for k,v in ck["state"].items()})
    del ck
    def play(env, spec, use_rule):
        o = reset(env, spec)
        actions, events = [], []
        second = False
        while not (o.done or o.stuck) and o.num_actions > 0 and len(actions) < cfg.max_steps_combat:
            second |= bool(o.header[23])
            a = 0
            if o.num_actions > 1:
                batch = collate_ragged(Ragged.from_obs([o],np.array([MODE_COMBAT]))).to("cpu")
                p = net(batch)[0][0,:o.num_actions].float().softmax(-1).numpy()
                a = merged_argmax(o,p)
                mask = alternatives(o,a)
                if mask is not None:
                    eligible = np.where(mask,p,0.)
                    candidate = merged_argmax(o,eligible)
                    assert mask[candidate] and a != candidate
                    events.append(dict(step=len(actions),greedy=a,alternative=candidate))
                    if use_rule:
                        a = candidate
            actions.append(a)
            o = env.step(a)
        return dict(win=bool(o.done and o.victory and not o.stuck and o.hp>0),second=second or bool(o.header[23]),
                    finished=bool(o.done and not o.stuck),stuck=bool(o.stuck),hp=int(o.hp),events=events,actions=actions)
    file = out / "pairs.jsonl"
    finished = {r["seed"] for l in file.open() if (r:=json.loads(l))} if file.exists() else set()
    with Sts2Env(dll) as env, torch.inference_mode():
        for r in rows:
            if r["seed"] in finished: continue
            spec = dict(bank[r["id"]],seed=r["seed"])
            original = play(env,spec,False)
            recorded = r["greedy"]["actions"]
            assert original["actions"][:len(recorded)] == recorded
            if not r["greedy"]["stuck"]:
                assert original["actions"] == recorded and original["win"] == r["greedy"]["win"]
            guided = play(env,spec,True) if original["events"] else original
            if original["events"]:
                at=original["events"][0]["step"]
                assert guided["actions"][:at] == original["actions"][:at] and guided["actions"][at] == original["events"][0]["alternative"]
            with file.open("a") as f:
                f.write(json.dumps(dict(id=r["id"],seed=r["seed"],original=original,guided=guided),separators=(",",":"))+"\n")
            finished.add(r["seed"])
    pairs=[json.loads(l) for l in file.open()]
    assert len(pairs)==len(rows) and {r["seed"] for r in pairs}=={r["seed"] for r in rows}
    groups={}
    for row in pairs:
        groups.setdefault(row["id"],[]).append(int(row["guided"]["win"])-int(row["original"]["win"]))
    difference=[np.mean(v) for v in groups.values()]
    boot=np.random.default_rng(60191).choice(difference,(6000,len(difference))).mean(1)
    save(out/"result.json",dict(design=sha(out/"design.json"),records=sha(file),worlds=len(pairs),roots=len(groups),
         arms={arm:{k:sum(row[arm][k] for row in pairs) for k in ("win","second","finished","stuck")} for arm in ("original","guided")},
         gains=sum(row["guided"]["win"] and not row["original"]["win"] for row in pairs),
         losses=sum(row["original"]["win"] and not row["guided"]["win"] for row in pairs),
         changes=sum(len(row["guided"]["events"]) for row in pairs),root_bootstrap_95=np.quantile(boot,[.025,.975]).tolist()))


if __name__ == "__main__":
    if sys.argv[-1]=="audit":
        audit()
    else:
        with (here/"native-study-slot.lock").open("a") as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            measure()
