"""Measure unused potions and test a public end-turn rule on training-partition boss pairs."""
import collections
import fcntl
import gzip
import json
import os
import sys
from pathlib import Path

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent / "pair-practice"))
from prepare import read, run, save, sha, t, tree

reports = run / "performance_5000/learning-diagnostics"
out = reports / "boss-potions"
out.mkdir(exist_ok=True)


def measure():
    release = read(t / "arrow-release/g4-release.json")
    image = tree("g4", release)
    game = image / "game-v0.114.0"
    dll = game / "engine/Sts2Headless/bin/Release/net9.0/Sts2Headless.dll"
    pin = t / "pair-practice/checkpoints/before.pt"
    policy = read(pin.with_suffix(".json"))
    assert sha(pin) == policy["sha"] and policy["runtime"] == release["bundle"]
    assert sha(dll) == release["native"]
    split_path = reports / "solver-practice-chains/split.json"
    split = read(split_path)
    source = run / "solver/act3-chain-training-tickets.json.gz"
    assert sha(source) == split["source"] and set(split["training"]).isdisjoint(split["reserved"])
    bank = {r["id"]: r["spec"] for r in json.loads(gzip.decompress(source.read_bytes()))}
    ids = sorted(split["training"])
    assert len(ids) == 46 and all(bank[k]["next_encounter"] for k in ids)
    plan = dict(policy=policy, native=release["native"], split=sha(split_path), ids=ids, futures=2,
                arms=["greedy", "use_potion"], seed_prefix="FOREST-POTION-PAIR-",
                trigger="The model chooses End Turn, its visible feature 11 is nonpositive, and a legal Use Potion candidate exists.",
                choice="Use the potion with the highest visible predicted remaining HP. Break ties by model probability, then by candidate order.",
                endpoint="Live terminal win over both bosses. Both arms use the original EMA at every other move. Count all starts including those with no potions or no trigger.")
    plan_path = out / "design.json"
    if plan_path.exists():
        assert read(plan_path) == plan
    else:
        save(plan_path, plan)
    os.environ.update(STS2_DLL=str(dll), STS2_DOTNET=str(image / "dotnet/dotnet"),
                      STS2_GAME_DIR=str(game / "game/v0.114.0"), STS2_VOCAB=str(game / "engine/catalog/vocab.txt"),
                      STS2_NO_DOWNSIDE_RELICS=str(game / "engine/catalog/no_downside_relics.txt"),
                      DOTNET_TieredPGO="1", DOTNET_EnableWriteXorExecute="0", OPENBLAS_NUM_THREADS="1",
                      MKL_NUM_THREADS="1", OMP_NUM_THREADS="1")
    sys.path.insert(0, str(game / "python"))
    import numpy as np
    import torch
    from sts2env import Sts2Env
    from sts2env.protocol import ActionKind as A, DecisionKind, TokenKind, Zone, parse
    from sts2rl.actor import MODE_COMBAT
    from sts2rl.config import TrainConfig
    from sts2rl.features import Ragged, collate_ragged
    from sts2rl.greedy import merged_argmax
    from sts2rl.model import PolicyValueNet, load_state
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    cfg = TrainConfig.from_args(["--config", str(image / release["config_member"])])
    data = torch.load(pin, mmap=True, weights_only=False, map_location="cpu")
    assert data["version"] == policy["version"]
    net = PolicyValueNet(cfg.model).eval()
    load_state(net, {k:data["ema"].get(k,v).to(v.dtype) for k,v in data["state"].items()})
    del data
    words = Path(os.environ["STS2_VOCAB"]).read_text().splitlines()

    def inventory(obs):
        mask = (obs.tok_ints[:,0] == TokenKind.POTION) & (obs.tok_ints[:,2] == Zone.ALLY)
        return [words[int(i)] for i in obs.tok_ints[mask,1]]

    def play(env, key, seed, intervene):
        spec = dict(bank[key], seed=seed)
        env._proc.send(dict(op="reset", mode="combat", spec=spec, obs_format=30, privileged=False,
                            **cfg.cut_flags(evaluating=True)))
        o = parse(env._proc.recv())
        pool = json.loads(env.player()["snapshot"])["archetype_run_data"]
        assert pool == json.loads(spec["player_snapshot"])["archetype_run_data"] and pool["ResolvedPoolChecksum"]
        turns, changes, actions = [], [], []
        held_initial, used = inventory(o), []
        assert not o.done and not o.stuck and o.num_actions > 0
        stage2 = False
        while not (o.done or o.stuck) and o.num_actions and len(actions) < cfg.max_steps_combat:
            if o.num_actions == 1:
                probabilities = np.ones(1)
            else:
                b = collate_ragged(Ragged.from_obs([o], np.array([MODE_COMBAT]))).to("cpu")
                probabilities = net(b)[0][0,:o.num_actions].float().softmax(-1).numpy()
            a = merged_argmax(o, probabilities)
            stage = int(bool(o.header[23]))
            stage2 |= bool(stage)
            potions = np.flatnonzero(o.cand_ints[:,0] == A.USE_POTION)
            if o.cand_ints[a,0] == A.END_TURN and o.cand_feats[a,11] <= 0 and len(potions):
                chosen = max(map(int,potions), key=lambda j: (o.cand_feats[j,11], probabilities[j], -j))
                changes.append(dict(step=len(actions), stage=stage, hp=o.hp, end_hp=float(o.cand_feats[a,11]),
                                    potion=words[int(o.tok_ints[o.cand_ints[chosen,1],1])],
                                    potion_hp=float(o.cand_feats[chosen,11]), candidate=chosen, held=inventory(o)))
                if intervene:
                    a = chosen
            kind = o.cand_ints[a,0]
            if kind == A.USE_POTION:
                used.append(words[int(o.tok_ints[o.cand_ints[a,1],1])])
            nxt = env.step(a)
            death = bool(nxt.done and not nxt.stuck and nxt.hp <= 0)
            if kind == A.END_TURN:
                comparable = (death or (nxt.decision == DecisionKind.COMBAT and not nxt.done and
                                        not nxt.stuck and bool(nxt.header[23]) == bool(stage)))
                turns.append(dict(step=len(actions), stage=stage, boss=spec["next_encounter"] if stage else spec["encounter"],
                                  hp=o.hp, predicted_remaining=float(o.cand_feats[a,11]), next_hp=nxt.hp,
                                  comparable=comparable, death=death, potions=inventory(o), legal_potions=len(potions)))
            actions.append(a)
            if nxt.done or nxt.stuck or not nxt.num_actions:
                break
            o = nxt
        win = bool(nxt.done and nxt.victory and nxt.hp > 0 and not nxt.stuck)
        assert not win or stage2 or bool(nxt.header[23])
        remaining = [p["id"] for p in json.loads(env.player()["snapshot"]).get("potions", [])]
        return dict(win=win, finished=bool(nxt.done and not nxt.stuck), stuck=bool(nxt.stuck), stage2=stage2,
                    final_hp=nxt.hp, held_initial=held_initial, held_last=inventory(o), held_after=remaining, used=used, turns=turns,
                    triggers=changes, actions=actions)

    raw = out / "pairs.jsonl"
    seen = {r["seed"] for l in raw.open() if (r:=json.loads(l))} if raw.exists() else set()
    with Sts2Env(dll) as env, torch.inference_mode():
        for key in ids:
            for n in range(plan["futures"]):
                seed = plan["seed_prefix"] + key + "-" + str(n)
                if seed in seen:
                    continue
                control = play(env, key, seed, False)
                alt = play(env, key, seed, True) if control["triggers"] else None
                if alt is not None:
                    first = control["triggers"][0]["step"]
                    assert alt["actions"][:first] == control["actions"][:first]
                    assert alt["actions"][first] == control["triggers"][0]["candidate"] != control["actions"][first]
                with raw.open("a") as stream:
                    stream.write(json.dumps(dict(id=key, seed=seed, greedy=control, alternative=alt), separators=(",",":"))+"\n")
                seen.add(seed)
    assert len(seen) == len(ids) * plan["futures"]
    rows = [json.loads(l) for l in raw.open()]
    controls = [r["greedy"] for r in rows]
    alternatives = [r["alternative"] or r["greedy"] for r in rows]
    lost = [r for r in controls if r["finished"] and not r["win"]]
    forecasts = [turn for c in controls for turn in c["turns"] if turn["comparable"]]
    deaths = [turn for turn in forecasts if turn["death"]]
    groups = collections.defaultdict(list)
    for r, a, b in zip(rows, controls, alternatives):
        groups[r["id"]].append(int(b["win"])-int(a["win"]))
    diff = [np.mean(g) for g in groups.values()]
    boot = np.random.default_rng(44926).choice(diff,(5000,len(diff))).mean(1)
    summary = dict(design=sha(plan_path), evidence=sha(raw), roots=len(groups), worlds=len(controls),
                   triggered_worlds=sum(bool(c["triggers"]) for c in controls),
                   greedy_wins=sum(c["win"] for c in controls), alternate_wins=sum(c["win"] for c in alternatives),
                   gained=sum(b["win"] and not a["win"] for a,b in zip(controls,alternatives)),
                   lost=sum(a["win"] and not b["win"] for a,b in zip(controls,alternatives)),
                   stuck=[sum(c["stuck"] for c in p) for p in (controls, alternatives)],
                   complete=[sum(c["finished"] for c in p) for p in (controls, alternatives)],
                   paired_root_bootstrap_95=np.quantile(boot,[.025,.975]).tolist(),
                   native_losses=len(lost), losses_with_unspent_potions=sum(bool(c["held_after"]) for c in lost),
                   comparable_ends=len(forecasts), end_turn_deaths=len(deaths),
                   deaths_with_positive_hp_forecast=sum(q["predicted_remaining"] > 0 for q in deaths),
                   predicted_deaths=sum(q["predicted_remaining"] <= 0 for q in forecasts),
                   predicted_and_actual_deaths=sum(q["predicted_remaining"] <= 0 for q in deaths))
    save(out / "result.json", summary)


if __name__ == "__main__":
    with (here / "native-study-slot.lock").open("a") as slot:
        fcntl.flock(slot, fcntl.LOCK_EX)
        measure()
