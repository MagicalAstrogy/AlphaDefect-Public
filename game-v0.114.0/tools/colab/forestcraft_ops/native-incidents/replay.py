"""Replay the exact decisions captured by the running engines on a chosen binary."""
import argparse
import hashlib
import json
from pathlib import Path

from sts2env import Sts2Env
from sts2env.protocol import parse


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("dll", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    directory = Path(__file__).parent
    results = []
    with args.output.with_suffix(".log").open("wb") as log, Sts2Env(dll=args.dll, labels=True, log=log) as env:
        for path in sorted(directory.glob("*.json")):
            data = json.loads(path.read_text())
            if not isinstance(data, dict) or "stack" not in data:
                continue
            for error, episode in zip(data["stack"], data["episodes"], strict=True):
                request = json.loads(error["reset"])
                assert request.get("spec", request)["seed"] == episode["req"].get("spec", episode["req"])["seed"]
                request["labels"] = True
                env._proc.send(request)
                obs = parse(env._proc.recv())
                prefix = hashlib.sha256()
                for i, action in enumerate(error["actions"]):
                    if obs.done or obs.stuck or action >= obs.num_actions:
                        raise ValueError(f"{path.stem} v{episode['version']} diverged at {i}: {obs.decision}")
                    for ar in (obs.header, obs.tok_ints, obs.tok_feats, obs.cand_ints, obs.cand_feats):
                        prefix.update(ar.tobytes())
                    desc = obs.labels[action]
                    old_wins = int(obs.header[12])
                    obs = env.step(action)
                result = dict(host=path.stem, version=episode["version"], seed=request.get("spec", request)["seed"],
                              actions=len(error["actions"]), prefix_sha=prefix.hexdigest(), decision=obs.decision.name,
                              action=desc, done=obs.done, victory=obs.victory, stuck=obs.stuck, combat=obs.in_combat,
                              old_wins=old_wins, wins=int(obs.header[12]), hp=int(obs.header[8]), floor=int(obs.floor),
                              options=obs.labels[:6], original=error["error"].splitlines()[0])
                results.append(result)
                print(result["version"], result["action"], result["decision"], result["old_wins"], result["wins"],
                      result["hp"], result["combat"], flush=True)
    args.output.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
