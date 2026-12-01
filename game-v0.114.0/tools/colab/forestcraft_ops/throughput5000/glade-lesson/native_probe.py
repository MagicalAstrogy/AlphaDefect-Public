"""Replay a native Forestcraft boss pair with its real game resources on the assigned host."""
import hashlib
import json
import os
import sys
from pathlib import Path

project, component = map(Path, sys.argv[1:3])
fixture = json.load(sys.stdin)
sys.path.insert(0, str(project / "python"))
os.environ["STS2_VOCAB"] = str(project / "engine/catalog/vocab.txt")
os.environ["STS2_NO_DOWNSIDE_RELICS"] = str(project / "engine/catalog/no_downside_relics.txt")
from sts2env import Sts2Env
from sts2env.protocol import ActionKind


def pass_turns(engine, obs):
    for _ in range(100):
        if obs.done or obs.stuck:
            break
        action = next((i for i in range(obs.num_actions) if obs.cand_ints[i, 0] in
                       (ActionKind.END_TURN, ActionKind.CONFIRM_SELECTION)), 0)
        obs = engine.step(action)
    assert obs.done and not obs.victory and not obs.stuck
    return int(obs.header[23])


with Sts2Env(component, labels=True) as env:
    spec = fixture["spec"]
    obs = env.reset_combat(spec)
    bosses = tuple(map(int, obs.header[16:18]))
    wins = obs.combats_won
    for index, action in enumerate(fixture["actions"]):
        assert not obs.done and not obs.stuck and 0 <= action < obs.num_actions
        if index + 1 == len(fixture["actions"]):
            assert "GLADE_FRAGRANTWOOD_WARD" in obs.labels[action]
        obs = env.step(action)
    assert obs.header[0] == 30 and obs.header[23] == 1 and obs.combats_won == wins + 1
    assert obs.in_combat and obs.num_actions > 0 and not obs.done and not obs.stuck
    assert tuple(obs.header[16:18]) == bosses
    vocab = Path(os.environ["STS2_VOCAB"]).read_text().splitlines()
    assert any(vocab[int(i)] == "MONSTER.AEONGLASS" for i in obs.tok_ints[:, 1] if 0 <= i < len(vocab))
    hp = obs.hp
    assert pass_turns(env, obs) == 1
    assert pass_turns(env, env.reset_combat(dict(spec, hp=1))) == 0
    mod = Path(os.environ["STS2_GAME_DIR"]) / "mods/STS2-RitsuLib/compat/0.114.0/STS2-RitsuLib.Runtime.dll"
    mappings = (Path("/proc") / str(env._proc.p.pid) / "maps").read_text().splitlines()
    for file in (component, mod):
        assert any(len(cols := line.split(maxsplit=5)) == 6 and cols[-1] == str(file)
                   and int(cols[4]) == file.stat().st_ino for line in mappings)
    print(json.dumps(dict(seed=spec["seed"], actions=len(fixture["actions"]), second_boss="AEONGLASS",
                          second_hp=hp, native_first_loss=True, native_second_loss=True,
                          native=hashlib.sha256(component.read_bytes()).hexdigest(),
                          ritsu=hashlib.sha256(mod.read_bytes()).hexdigest())))
