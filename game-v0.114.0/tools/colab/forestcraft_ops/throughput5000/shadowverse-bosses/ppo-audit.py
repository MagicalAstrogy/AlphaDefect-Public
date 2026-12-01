"""Observe the first complete PPO pass without changing the training package, tensors, or sampling order."""
import json
import os
import runpy
import sys
import time
import weakref
from pathlib import Path


def episode_outcome(t, rank):
    # The actor has accumulated the complete return. Its arrays cover the final submitted segment.
    return [t["gid"],int(rank),int(t.get("start_act",0)),int(t["floor"]),int(t["win"]),int(t["stuck"]),
            sum(bool(won) for enc,won in t["bosses"] if enc.startswith("2:")),float(t["reward"]),
            float(t["hp_shaped"]),float(t["dmg_shaped"]),float(t["pot_cost"]),float(t["skip_cost"]),
            float(t["relic_shaped"]),int(t["pot_wasted"]),int(t["run_len"]),float(t["rewards"][-1]),
            float(t["values"][-1]),int(t["ragged"].header[-1,1])]


def install(train, directory):
    import numpy as np
    import torch

    boundary = json.loads((directory / "learner-switch.json").read_text())["version"]
    completed = directory / "acceptance.complete"
    if completed.exists():
        return
    original_get = train.Feeder.get
    original_defer = train.macro_defer
    original_batches = train.minibatches
    original_publish = train.publish
    source = {}
    captured = {}

    def remember(actions, rank):
        key = id(actions)
        def release(ref):
            if key in source and source[key][0] is ref:
                del source[key]
        source[key] = (weakref.ref(actions, release), int(rank))

    def rank_of(t):
        actions = t["actions"]
        ref, rank = source[id(actions)]
        if ref() is not actions:
            raise ValueError("Trajectory identity changed")
        return rank

    def error(exc):
        with (directory / "audit-errors.jsonl").open("a") as f:
            f.write(json.dumps(dict(time=time.time(), type=type(exc).__name__, detail=str(exc)[:350])) + "\n")

    def get(feeder, *args, **kwargs):
        item = original_get(feeder, *args, **kwargs)
        if item[0] == "traj":
            remember(item[2]["actions"], item[1])
        return item

    def defer(item, *args, **kwargs):
        result = original_defer(item, *args, **kwargs)
        if result is not None:
            try:
                remember(result["actions"], rank_of(item))
            except (KeyError, ValueError, TypeError) as exc:
                error(exc)
        return result

    def batches(data, perm, *args, **kwargs):
        iterator = original_batches(data, perm, *args, **kwargs)
        frame = sys._getframe(1)
        if frame.f_code is not train.main.__code__:
            return iterator
        values = frame.f_locals
        update = values["version"] + 1
        if update in captured:
            return iterator
        try:
            trajs = values["trajs"]
            lens = [t["len"] for t in trajs]
            ranks = np.repeat([rank_of(t) for t in trajs], lens)
            versions = np.concatenate([t["vers"] for t in trajs])
            deferred = np.repeat([bool(t.get("deferred")) for t in trajs], lens)
            selected = np.zeros(len(versions), dtype=bool)
            expected = np.asarray(values["use"])
        except (KeyError, ValueError, TypeError) as exc:
            error(exc)
            return iterator

        def measured():
            count = 0
            for idx, batch in iterator:
                yield idx, batch
                # The caller has returned from processing this exact optimizer minibatch.
                selected[idx] = True
                count += len(idx)
            if count != len(expected) or int(selected.sum()) != count or not selected[expected].all():
                error(ValueError("PPO pass differs from the selected learner rows"))
                return
            result = {}
            for rank in np.unique(ranks[selected]):
                used = selected & (ranks == rank)
                fresh_build = used & (versions > boundary)
                result[str(rank)] = dict(used=int(used.sum()), post_switch=int(fresh_build.sum()),
                                         direct_post_switch=int((fresh_build & ~deferred).sum()),
                                         deferred_post_switch=int((fresh_build & deferred).sum()),
                                         min_policy=int(versions[used].min()), max_policy=int(versions[used].max()))
            captured[update] = dict(version=update, rows=count, ranks=result)

        return measured()

    def equal(a, b):
        if isinstance(a, torch.Tensor):
            return isinstance(b, torch.Tensor) and a.dtype == b.dtype and a.shape == b.shape and torch.equal(a, b.to(a.device))
        if isinstance(a, dict):
            return isinstance(b, dict) and a.keys() == b.keys() and all(equal(v,b[k]) for k,v in a.items())
        if isinstance(a, (list,tuple)):
            return type(a) is type(b) and len(a)==len(b) and all(equal(x,y) for x,y in zip(a,b))
        return a == b

    def publish(net, path, version, *args, **kwargs):
        wire = original_publish(net, path, version, *args, **kwargs)
        try:
            frame = sys._getframe(1)
            while frame is not None and frame.f_code is not train.main.__code__:
                frame = frame.f_back
            if frame is None:
                raise ValueError("Weight publication has no enclosing learner update")
            values = frame.f_locals
            if version == boundary:
                blob, opt, ema = values["blob"], values["opt"].state_dict(), values["ema"]
                proof = dict(version=version, total_steps=values["total_steps"], checkpoint_version=blob["version"],
                             model_equal=equal(net.state_dict(), blob["state"]), optimizer_equal=equal(opt, blob["opt"]),
                             optimizer_state_equal=equal(opt["state"], blob["opt"]["state"]), ema_equal=equal(ema,blob["ema"]),
                             model_tensors=len(blob["state"]), optimizer_entries=len(opt["state"]), ema_tensors=len(ema))
                if values.get("muon") is not None:
                    muon = values["muon"].state_dict()
                    proof.update(muon_equal=equal(muon,blob["muon"]), muon_buffers=len(muon["buf"]))
                tmp = directory / "loaded-checkpoint.tmp"
                tmp.write_text(json.dumps(proof, indent=2))
                tmp.replace(directory / "loaded-checkpoint.json")
            elif version in captured:
                proof = captured.pop(version)
                proof.update(total_steps=values["total_steps"], epochs=values["epochs_done"],
                             nan_skipped=values["stats"]["nan_skipped"], checkpoint_version=boundary)
                assert proof["rows"] == values["N"] == sum(v["used"] for v in proof["ranks"].values())
                if directory.name == 'native-31f57faddc93' and version <= boundary + 1200:
                    try:
                        proof["run_outcomes"] = [episode_outcome(t, rank_of(t)) for t in (*values["runs"], *values["mids"])]
                    except Exception as exc:
                        proof["outcome_error"] = f"{type(exc).__name__}: {exc}"
                with (directory / "ppo-ranks.jsonl").open("a") as f:
                    f.write(json.dumps(proof) + "\n")
            if completed.exists():
                train.Feeder.get, train.macro_defer = original_get, original_defer
                train.minibatches, train.publish = original_batches, original_publish
                source.clear()
                captured.clear()
        except (KeyError, ValueError, TypeError, AttributeError, AssertionError, OSError) as exc:
            error(exc)
        return wire

    train.Feeder.get, train.macro_defer = get, defer
    train.minibatches, train.publish = batches, publish


if __name__ == "__main__":
    sys.argv = sys.argv[1:]
    entry = Path(sys.argv[0]).resolve()
    sys.path.insert(0, str(entry.parent))
    from sts2rl import train
    install(train, Path(__file__).resolve().parent)
    runpy.run_path(str(entry), run_name="__main__")
