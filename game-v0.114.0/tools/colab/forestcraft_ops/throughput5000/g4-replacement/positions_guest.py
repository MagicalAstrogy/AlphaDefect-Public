"""Record native decision frames for fitting a single policy on independent full games."""
import gzip
import hashlib
import json
import os
from pathlib import Path
import pickle
import signal
import sys
import threading

work = Path(__file__).resolve().parent
meta = json.loads((work / "workers.json").read_text())
plan = json.loads((work / "positions-plan.json").read_text())
worker = int(sys.argv[1])
role = meta["role"]
sys.path.insert(0, str(Path(meta["project"]) / "python"))
import numpy as np
import torch
from sts2rl import evaluator
from sts2rl.config import TrainConfig
from sts2rl.features import Ragged
from sts2rl.model import PolicyValueNet, load_state


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def main():
    assert Path("/proc/sys/kernel/random/boot_id").read_text().strip() == meta["boot"]
    assert sha(Path(os.environ["STS2_DLL"])) == plan["native"] and sha(work / "ema.pt") == plan["weights"]
    cfg = TrainConfig.from_args(["--config", meta["config"]])
    assert cfg.active_archetypes == plan["archetypes"] and cfg.full_card_pool and cfg.nostalgic_cards
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    net = PolicyValueNet(cfg.model).eval()
    blob = torch.load(work / "ema.pt", mmap=True, weights_only=False, map_location="cpu")
    assert blob["checkpoint"] == plan["checkpoint"]
    load_state(net, blob["state"])
    del blob

    area = work / "positions"
    area.mkdir(exist_ok=True)
    targets = [x for x in plan["seeds"] if x["role"] == role][worker::meta["workers"]]
    by_seed = {x["seed"]: x for x in targets}
    pending = iter(x for x in targets if not (area / (x["seed"] + ".json")).exists())
    stop = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: stop.set())
    current, captured, latest, visited = {}, {}, {}, {}
    base = evaluator.VecEnv

    class Frames(base):
        def send(self, i, req):
            if req["op"] == "reset":
                seed = req["seed"]
                current[i] = seed
                captured[seed], visited[seed] = [], 0
            elif req["op"] == "step":
                seed, obs = current[i], latest[i]
                if obs.num_actions > 1:
                    number = visited[seed]
                    visited[seed] = number + 1
                    if number % plan["stride"] == by_seed[seed]["phase"]:
                        captured[seed].append(obs)
            return super().send(i, req)

        def recv_ready(self, timeout=None):
            replies = super().recv_ready(timeout)
            latest.update(replies)
            return replies

    def task():
        item = next(pending, None)
        if item is None:
            return None
        req = dict(mode="run", character=cfg.character, ascension=10, seed=item["seed"],
                   archetypes=cfg.active_archetypes, obs_format=30, snapshots=True, privileged=False,
                   route_summary=cfg.route_summary, **cfg.cut_flags(evaluating=True))
        return req, evaluator.MODE_RUN, "run"

    def finish(row):
        seed = row["seed"]
        frames = captured.pop(seed)
        assert seed in by_seed and row["archetypes"] == plan["archetypes"]
        data = area / (seed + ".pkl.gz")
        if frames:
            rg = Ragged.from_obs(frames, np.full(len(frames), evaluator.MODE_RUN, np.int32))
            assert np.all(np.diff(rg.cand_off) >= 2)
            tmp = data.with_suffix(".partial")
            with gzip.open(tmp, "wb", compresslevel=1) as f:
                pickle.dump(rg, f, protocol=5)
            os.replace(tmp, data)
        receipt = dict(by_seed[seed], n=len(frames), available=visited.pop(seed),
                       sha=sha(data) if frames else None, bytes=data.stat().st_size if frames else 0,
                       win=row["win"], finished=row["finished"], stuck=row["stuck"], floor=row["floor"])
        end = data.with_name(seed + ".json")
        tmp = end.with_suffix(".next")
        tmp.write_text(json.dumps(receipt))
        os.replace(tmp, end)

    evaluator.VecEnv = Frames
    try:
        with torch.inference_mode():
            evaluator.play(net, "cpu", task, 3, stop, version=plan["version"], on_result=finish,
                           policy=dict(merge=True), time_cap=cfg.eval_time_cap,
                           caps=dict(run=cfg.max_steps_run, combat=cfg.max_steps_combat, fight=cfg.max_steps_fight))
    finally:
        evaluator.VecEnv = base
    (area / f"done-{worker}").write_text(str(len(targets)))


if __name__ == "__main__":
    main()
