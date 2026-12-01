"""Find replayable wins for real boss training tickets on the deployed native simulator."""
import hashlib
import gzip
import json
import os
from pathlib import Path
import shutil
import sys
import tarfile
import tempfile
import time

PROJECT_ROOT = Path(
    os.environ.get("FORESTCRAFT_PROJECT_ROOT") or Path(__file__).resolve().parents[5]
).expanduser().resolve()

here = Path(__file__).resolve().parent
t = here.parent
root = PROJECT_ROOT
run = root/"python/runs/forestcraft_colab"
donors = sys.argv[-1:] == ["donors"]
chains = sys.argv[-1:] == ["chains"]
group = "chains" if chains else "donors" if donors else ""
out = run/"performance_5000/learning-diagnostics"/("solver-practice" + ("-" + group if group else ""))
out.mkdir(parents=True,exist_ok=True)
lab = here/("chain-witnesses" if chains else "donor-witnesses" if donors else "training-problems")
lab.mkdir(exist_ok=True)


def read(p):
    return json.loads(p.read_bytes())


def save(p, obj):
    tmp = p.with_suffix(".pending")
    tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+"\n")
    tmp.replace(p)


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def sources():
    source = "act3-chain-training-manifest.json" if chains else "act3-donor-manifest.json" if donors else "pending-manifest.json"
    manifest = read(run/"solver"/source)
    blob = run/"solver"/manifest["archive"]
    assert sha(blob) == manifest["sha256"]
    if donors or chains:
        items = json.loads(gzip.decompress(blob.read_bytes()))
        assert len(items) == manifest["tickets"] == len({x["id"] for x in items})
        groups = {}
        for item in items:
            key = (item["spec"]["encounter"], item["spec"]["next_encounter"]) if chains else (item["role"], item["spec"]["encounter"])
            groups.setdefault(key,[]).append(item)
        train, held = [], []
        for group in groups.values():
            order = sorted(group,key=lambda q:hashlib.sha256(("forest-solver-split-1/"+q["id"]).encode()).digest())
            held.extend(q["id"] for q in order[::4])
            train.extend(q for i,q in enumerate(order) if i%4)
        split = dict(source=manifest["sha256"],training=sorted(q["id"] for q in train),reserved=sorted(held),
                     assignment="Within each donor and encounter, reserve every fourth ticket in fixed hash order before attempting solves.")
        if chains:
            split["assignment"] = "Within each original ordered encounter pair, reserve every fourth root in fixed hash order before attempting solves."
        assert set(split["training"]).isdisjoint(held) and len(train)+len(held)==len(items)
        if (out/"split.json").is_file():assert read(out/"split.json")==split
        else:save(out/"split.json",split)
        items = train
    else:
        with tarfile.open(blob) as arc:
            items = [json.load(arc.extractfile(m)) for m in arc if m.isfile()]
        assert len(items) == manifest["snapshots"] and len({q["id"] for q in items}) == len(items)
    items = sorted((q for q in items if q["spec"]["act"] == 2), key=lambda e:e["id"])
    for item in items:
        sp = item["spec"]
        pool = json.loads(sp["player_snapshot"])["archetype_run_data"]
        assert sp["ascension"] == 10 and sp["seed"] == "V"+item["id"]
        assert pool["ResolvedPoolChecksum"] and pool["FullCardPoolEnabled"] and pool["NostalgicCardsEnabled"]
        assert set(sp["archetypes"]) == set(pool["ResolvedActiveArchetypeIds"])
    return manifest, items


def setup():
    release = read(t/("macro-cuts" if chains else "puppet-revival")/"g4-release.json")
    restore = read(t/"puppet-revival/g4-cold-restore.json")
    receipt = read(here/"policy.json")
    policy = here/"forest-ema.pt"
    if chains:
        receipt=read(here/"pair-bank/policy.json")
        policy=here/"pair-bank/ema.pt"
        assert receipt["parent"]==read(here/"pair-bank/source.json")["sha256"] and receipt["archive"]==release["bundle"]
    else:
        assert receipt["parent"] == restore["checkpoint"]
    assert sha(policy) == receipt["policy"]
    manifest, items = sources()
    plan = dict(policy=receipt, native=release["native"], bundle=release["bundle"], tickets=manifest["sha256"],
                ids=[q["id"] for q in items], action_temperatures=[0.55,0.85,1.0,0.55,0.85,1.0,0.7,0.7],
                policy_mode="combat", rng_salt="forest-native-solver-practice-20261129",
                selection="Every Act 3 ticket in the fixed 400-ticket training archive. Start with merged greedy. For losses try up to eight action streams on the same exact encounter seed, stopping at the first win.",
                output="Only wins reproduced on a separate clean native process become positive SolverPool labels. An exhausted search is unresolved. Each ticket describes one fight.")
    if donors:
        plan["selection"] = "All training tickets in the fixed per-donor, per-encounter split. Merged greedy followed by at most eight action streams on each original seed, stopping at first win."
        plan["split_sha256"] = sha(out/"split.json")
    if chains:
        plan.update(selection="Training-only fraction of the stratified final-boss pairs. Use each pair's original native deck and independently assigned fixed combat seed in every attempt.",
                    output="Only independently replayed victories that entered the second boss and finished alive are positive double-boss practice labels.",
                    split_sha256=sha(out/"split.json"))
    if (out/"design.json").exists():
        assert read(out/"design.json") == plan
    else:
        save(out/"design.json",plan)
    image = Path(release["directory"])/"extracted"
    project = image/"game-v0.114.0"
    dll = project/"engine/Sts2Headless/bin/Release/net9.0/Sts2Headless.dll"
    assert sha(dll) == plan["native"]
    os.environ.update(STS2_DOTNET=str(image/"dotnet/dotnet"),STS2_DLL=str(dll),STS2_GAME_DIR=str(project/"game/v0.114.0"),
                      STS2_VOCAB=str(project/"engine/catalog/vocab.txt"),DOTNET_EnableWriteXorExecute="0",DOTNET_TieredPGO="1",
                      OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",MKL_NUM_THREADS="1")
    sys.path.insert(0,str(project/"python"))
    cfg_file = image/release["config_member"]
    assert sha(cfg_file) == release["config_sha"]
    return plan, items, dll, policy, cfg_file


def run_jobs():
    plan, items, dll, policy, cfg_file = setup()
    import numpy as np
    import torch
    from sts2env import Sts2Env
    from sts2env.protocol import parse
    from sts2rl.actor import MODE_COMBAT
    from sts2rl.config import TrainConfig
    from sts2rl.features import collate_ragged, Ragged
    from sts2rl.greedy import merged_argmax
    from sts2rl.model import load_state, PolicyValueNet
    from sts2rl.solver_pool import SolverPool
    cfg = TrainConfig.from_args(["--config",str(cfg_file)])
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    ck = torch.load(policy,map_location="cpu",weights_only=False,mmap=True)
    net = PolicyValueNet(cfg.model).eval()
    load_state(net,ck["state"])
    del ck
    def reset(env, spec):
        env._proc.send(dict(op="reset", mode="combat", spec=spec, obs_format=30, privileged=False, **cfg.cut_flags()))
        o = parse(env._proc.recv())
        assert o.header[0] == 30
        data = json.loads(env.player()["snapshot"])["archetype_run_data"]
        assert data == json.loads(spec["player_snapshot"])["archetype_run_data"]
        return o
    def play(env, item, trial):
        sp = item["spec"]
        seed = int.from_bytes(hashlib.sha256(f'{plan["rng_salt"]}-{item["id"]}-{trial}'.encode()).digest()[:8], "little")
        rng = np.random.default_rng(seed)
        o = reset(env,sp)
        tape = []
        stage2 = False
        while not (o.done or o.stuck) and o.num_actions and len(tape) < cfg.max_steps_combat:
            if chains and int(o.header[23]) >= 1:
                stage2 = True
            if o.num_actions == 1:
                action = 0
            else:
                b = collate_ragged(Ragged.from_obs([o],np.array([MODE_COMBAT])), attend=cfg.model.macro_attend).to("cpu")
                logits = net(b)[0][0,:o.num_actions].float()
                if not trial:
                    action = merged_argmax(o,torch.softmax(logits,-1).numpy())
                else:
                    prob = torch.softmax(logits/plan["action_temperatures"][trial-1],-1).double().numpy()
                    action = int(rng.choice(len(prob),p=prob/prob.sum()))
            tape.append(action)
            o = env.step(action)
        win = bool(o.done and o.victory and not o.stuck and o.hp>0)
        summary = dict(trial=trial,win=win,finished=bool(o.done),stuck=bool(o.stuck),hp=int(o.hp),steps=len(tape))
        if chains:
            summary["stage2"] = stage2 or int(o.header[23]) >= 1
            assert not win or summary["stage2"]
        if win:
            summary["tape"] = tape
        return summary
    def batch(env, batch_items):
        for item in batch_items:
            path = lab/(item["id"]+".json")
            attempts = read(path) if path.exists() else []
            if any(a["win"] for a in attempts):
                continue
            for trial in range(len(attempts), 1+len(plan["action_temperatures"])):
                outcome = play(env,item,trial)
                attempts.append(outcome)
                save(path,attempts)
                if outcome["win"]:
                    break
    with torch.inference_mode():
        size = 24 if donors or chains else len(items)
        for first in range(0,len(items),size):
            with Sts2Env(dll) as env:
                batch(env,items[first:first+size])
    labels, result = [], []
    for item in items:
        attempts = read(lab/(item["id"]+".json"))
        winner = next((a for a in attempts if a["win"]),None)
        row = dict(id=item["id"],encounter=item["spec"]["encounter"],attempts=len(attempts),greedy=attempts[0]["win"],
                   stuck=sum(a["stuck"] for a in attempts),replayed=False)
        if winner:
            with Sts2Env(dll) as fresh:
                o = reset(fresh,item["spec"])
                stage2 = False
                for action in winner["tape"]:
                    if chains and int(o.header[23]) >= 1:
                        stage2 = True
                    assert not o.done and not o.stuck and 0 <= action < o.num_actions
                    o = fresh.step(action)
            assert o.done and o.victory and not o.stuck and o.hp == winner["hp"]
            if chains:
                assert winner["stage2"] and (stage2 or int(o.header[23])>=1)
                row.update(second_encounter=item["spec"]["next_encounter"],entered_second_boss=True)
            row.update(trial=winner["trial"],replayed=True,end_hp=int(o.hp))
            labels.append(dict(id=item["id"],act=item["spec"]["act"],spec=item["spec"],win=True,end_hp=int(o.hp),
                               native=plan["native"],proof=winner["tape"],policy=plan["policy"]["policy"]))
        result.append(row)
    dest=lab/"labeled.jsonl";tmp=dest.with_suffix(".pending")
    tmp.write_text("".join(json.dumps(v,separators=(",",":"))+"\n" for v in labels));tmp.replace(dest)
    verified = {label["id"]:label for label in labels}
    sampled = set()
    if verified:
        with tempfile.TemporaryDirectory(dir=lab) as temp:
            cfg.run_dir = temp
            cfg.solver_same_seed = 1.0
            pool = SolverPool(cfg,0)
            shutil.copyfile(dest, pool.labeled)
            pool.refresh()
            assert set(pool.by_id) == set(verified)
            rng = np.random.default_rng(345102)
            arch = items[0]["spec"]["archetypes"]
            assert pool.sample(2,rng,0,archetypes=["beast","natura","machina","wood"]) is None
            for counter in range(max(2000,30*len(verified))):
                spec = pool.sample(2,rng,counter,archetypes=arch)
                key = spec["cert"]
                assert all(spec[k] == v for k,v in verified[key]["spec"].items())
                sampled.add(key)
                if len(sampled) == len(verified):
                    break
            assert sampled == set(verified)
        target = run/"solver"/("boss3-chain-verified-training.jsonl" if chains else "boss3-donor-verified-training.jsonl" if donors else "boss3-verified-training.jsonl")
        temp_path = target.with_suffix(".pending")
        shutil.copyfile(dest,temp_path)
        temp_path.replace(target)
        assert sha(target) == sha(dest)
    save(out/"result.json",dict(design=sha(out/"design.json"),labels_sha256=sha(dest),tickets=len(items),
         baseline_wins=sum(r["greedy"] for r in result),verified_wins=len(labels),extra_winnable=sum(r["replayed"] and not r["greedy"] for r in result),
         unresolved=len(items)-len(labels),solver_pool_distinct_sampled=len(sampled),stuck=sum(r["stuck"] for r in result),per_ticket=result,at=time.time()))


if __name__ == "__main__":
    if sys.argv[-1] == "schedule":
        cohort = run/"performance_5000/learning-diagnostics/boss-confirmation/cohort.json"
        while not cohort.exists():
            if read(run/"archetypes_state.json")["mastered"]:
                sys.exit(0)
            time.sleep(30)
    if chains:
        import fcntl
        while not (out/"cohort.json").exists():
            if read(run/"archetypes_state.json")["mastered"]:
                sys.exit(0)
            time.sleep(30)
        if not (out/"result.json").exists():
            with (t/"forest-training-mix/local-study-memory.lock").open("a") as slot:
                fcntl.flock(slot,fcntl.LOCK_SH)
                run_jobs()
    else:
        run_jobs()
