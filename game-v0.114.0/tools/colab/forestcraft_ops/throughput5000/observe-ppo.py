"""Observe the unmodified training entry and preserve real, selected PPO targets for paired replay."""
import hashlib
import json
import os
import pickle
import runpy
import struct
import sys
import threading
import time
from pathlib import Path


def append(path, record):
    with path.open("a") as output:
        output.write(json.dumps(record, separators=(",", ":")) + "\n")


def install(train, work):
    import numpy as np
    import torch
    import torch._dynamo
    from torch._dynamo.utils import counters

    settings = json.loads((work / "measurement.json").read_text())
    start = json.loads((work / "learner-switch.json").read_text())["version"]
    observe_until = start + settings["updates"]
    selected = set()
    current = [start]
    original_batches = train.minibatches
    original_publish = train.publish
    events = work / "compile.jsonl"
    if settings["capture"]:
        from sts2rl import bridge
        decode = bridge.decode
        lock = threading.Lock()
        sampled = {}

        def sample_wire(head, payload):
            item = decode(head,payload)
            if isinstance(item,(list,tuple)) and len(item)==3 and item[0]=="traj":
                mode = int(item[2]["mode"])
                with lock:
                    count = sampled.get(mode,0)
                    if count < 16:
                        sampled[mode] = count+1
                        try:
                            target = work / f"trajectory-{mode}-{count:02d}.bin"
                            with target.open("wb") as out:
                                out.write(bridge.MAGIC+struct.pack("<QQ", len(head), len(payload)))
                                out.write(head)
                                out.write(payload)
                        except OSError as exc:
                            append(work/"capture-errors.jsonl",dict(error=repr(exc)))
                    if len(sampled)>=2 and min(sampled.values())>=16:
                        bridge.decode=decode
            return item
        bridge.decode = sample_wire

    def event(phase, args):
        if current[0] <= observe_until:
            append(events, dict(phase=phase, version=current[0], time=time.time(), pid=os.getpid(),
                                 trigger=args.callback_trigger.name, compile_id=str(args.compile_id)))

    def begin(args):
        event("start", args)

    def end(args):
        event("end", args)

    torch._dynamo.on_compile_start(begin)
    torch._dynamo.on_compile_end(end)

    def dump(path, value):
        tmp = path.with_suffix(".part")
        with tmp.open("wb") as f:
            pickle.dump(value, f, protocol=5)
        os.replace(tmp, path)

    def batches(data, perm, size, device, timing=None, per_step=None, **kwargs):
        call = sys._getframe(1)
        if call.f_code is train.main.__code__:
            values = call.f_locals
            version = int(values["version"]) + 1
            current[0] = version
            if start < version <= start + settings["capture"] and version not in selected:
                selected.add(version)
                try:
                    use = values["use"]
                    rows = data.select(use)
                    if not np.all(rows.header[:, 0] == 30):
                        raise ValueError("Capture contains an unexpected observation format")
                    arrays = {k: v[use] for k, v in per_step.items()}
                    versions = np.concatenate([t["vers"] for t in values["trajs"]])[use]
                    payload = dict(version=version, source_checkpoint=start, data=rows, targets=arrays,
                                   use=use, source_policy=versions)
                    output = work / f"batch-{version}.pkl"
                    dump(output, payload)
                    if version == start + 1:
                        # A deterministic sample, plus exact small homogeneous batches for optional-feature guards.
                        prefix = np.r_[0,np.cumsum(rows.tok_ints[:,0] == 20)]
                        counts = np.diff(prefix[rows.tok_off])
                        rng = np.random.default_rng(19031)
                        ix = np.unique(np.concatenate([rng.choice(len(rows), min(640,len(rows)), replace=False),
                                                       *(rng.permutation(np.flatnonzero(mask))[:128] for mask in
                                                         (counts == 0, counts == 1, counts > 1, rows.modes() == 1))]))
                        dump(work / "parity-corpus.pkl", dict(data=rows.select(ix), targets={k:v[ix] for k,v in arrays.items()},
                                                               version=version, source_rows=use[ix], source_policy=versions[ix]))
                    append(work / "capture.jsonl", dict(version=version, file=output.name, bytes=output.stat().st_size,
                                                        rows=len(use), input_rows=len(data), min_policy=int(versions.min()),
                                                        max_policy=int(versions.max()), target_keys=sorted(arrays)))
                except Exception as exc:
                    append(work / "capture-errors.jsonl", dict(version=version, error=repr(exc)))
        return original_batches(data, perm, size, device, timing, per_step, **kwargs)

    def publish(net, path, version, *args, **kwargs):
        wire = original_publish(net, path, version, *args, **kwargs)
        values = sys._getframe(1).f_locals
        current[0] = version
        if settings["capture"] and start <= version <= start+1 and isinstance(wire,bytes):
            try:
                target = work / f"actor-{version}.pt"
                tmp = target.with_suffix(".part")
                tmp.write_bytes(wire)
                os.replace(tmp,target)
                append(work / "weights.jsonl",dict(version=version,bytes=len(wire),sha256=hashlib.sha256(wire).hexdigest()))
            except OSError as exc:
                append(work/"capture-errors.jsonl",dict(version=version,error=repr(exc)))
        if version <= observe_until:
            record = dict(time=time.time(), version=version, total_steps=values["total_steps"],
                          stats=dict(counters["stats"]), frames=dict(counters["frames"]),
                          graph_breaks=sum(counters["graph_break"].values()))
            if net.fast and torch.cuda.is_available():
                record.update(allocated=int(torch.cuda.max_memory_allocated()), reserved=int(torch.cuda.max_memory_reserved()))
            append(work / "versions.jsonl", record)
        if version >= observe_until:
            train.minibatches = original_batches
            train.publish = original_publish
            from torch._dynamo.callback import callback_handler
            callback_handler.remove_start_callback(begin)
            callback_handler.remove_end_callback(end)
        return wire

    train.minibatches = batches
    train.publish = publish


if __name__ == "__main__":
    sys.argv = sys.argv[1:]
    entry = Path(sys.argv[0]).resolve()
    sys.path.insert(0, str(entry.parent))
    from sts2rl import train
    install(train, Path(__file__).resolve().parent)
    runpy.run_path(str(entry), run_name="__main__")
