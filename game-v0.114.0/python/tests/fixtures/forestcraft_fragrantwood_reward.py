"""Reproduce a delayed Fragrantwood exhaust and ordinary exhausts through the native game."""
import hashlib
import json
import os
from pathlib import Path
import sys

CHARACTER = "SHADOWVERSEBYDMOD_CHARACTER_FORESTCRAFT_CHARACTER"
ARCHETYPES = ["combo", "fairy", "evolution", "unkilling"]
PREFIX = "SHADOWVERSEBYDMOD_CARD_"
FIELD_ACTIONS = [
    1, 1, 7, 1, 0, 5, 2, 0, 0, 2, 2, 2, 1, 1, 0, 0, 2, 0, 2, 2, 3, 2, 0, 0, 1, 0, 0, 2, 0, 1,
    1, 5, 2, 0, 2, 0, 1, 1, 1, 1, 0, 1, 0, 1, 2, 2, 3, 2, 2, 1, 4, 3, 2, 0, 1, 1, 0, 1, 1, 0,
    0, 0, 0, 2, 2, 0, 0, 0, 4, 0, 8, 1, 3, 3, 0, 3, 1, 2, 3, 0, 1, 1, 1, 1, 2, 1, 0, 1, 3, 2,
    2, 0, 1, 0, 1, 0, 1, 3, 1, 2, 0, 0, 0, 0, 1, 7, 1, 3, 3, 2, 0, 0, 1, 2, 0, 0, 1, 3, 4, 1,
    0, 0, 2, 0, 1, 0, 0, 3, 11, 15, 18, 3, 3, 8, 3, 1, 3, 1, 1, 3, 6, 0, 0, 1, 1, 1, 0, 2, 2, 0,
    1, 11, 0, 1, 2, 0, 0, 3, 6, 1, 1, 0, 3, 0, 0, 1, 0, 0, 10, 1, 0, 5, 0, 2, 0, 7, 2, 0, 7, 0,
    5, 0, 0, 1, 2, 1, 1, 0, 1, 1, 2, 3, 4, 5, 0, 0, 0, 0, 8, 2, 2, 0, 1, 2, 2, 0, 2, 4, 3, 2,
    2, 5, 3, 2, 1, 1, 2, 4, 7, 1, 3, 3, 0, 0, 1, 0, 0, 0, 0, 0, 2, 7, 6, 0, 2, 1, 4, 0, 0, 3,
    0, 4, 5, 5, 5, 4, 1, 2, 2, 2, 1, 2, 3, 2, 3, 2, 3, 3, 1, 2, 4, 3, 0, 2, 2, 2, 3, 0, 5, 4,
    9, 7, 5, 6, 5, 3, 6, 0, 0, 3, 4, 3, 0, 1, 0, 0, 2, 1, 5, 0, 0, 0, 2, 2, 0, 0, 0, 0, 0, 3,
    1, 0, 1, 0, 7, 1, 5, 4, 4, 1, 7, 1, 0, 3, 3, 2, 5, 0, 2, 3, 2, 6, 5, 1, 1, 1, 1, 0, 8, 1,
    4, 1, 4, 4, 4, 0, 0, 0, 1, 4, 6, 1, 1, 0, 0, 19, 10, 5, 4, 8, 0, 4, 6, 6, 0, 9, 1, 5, 4, 0,
    0, 2, 0, 0, 2, 0, 1, 1, 0, 0, 1, 0, 0, 10, 6, 0, 0, 0, 0, 3, 0, 0, 5, 8, 4, 0, 0, 2, 5, 5,
    3, 0, 0, 1, 0, 3, 1, 6, 0, 0, 1, 0, 3, 12, 6, 0, 4, 0, 6, 2, 1, 1, 7, 1, 1, 1, 9, 3, 1, 6,
    6, 0, 0, 1, 0, 0, 1, 1, 0, 0, 4, 3, 0, 3, 2, 2, 0, 2, 0, 0, 1, 2, 1, 1, 2, 4, 0, 1, 0, 1,
    3, 14, 3, 0, 2, 0, 0, 1, 0, 1, 11, 2, 0, 0, 2, 1, 1, 0, 2, 2, 4, 2, 0, 5, 2, 0, 4, 4, 0, 4,
    0, 0, 4, 0, 0, 0, 2, 1, 0, 11, 0, 3, 5, 0, 3, 0, 0, 3, 2, 0, 0, 9, 0, 3, 5, 3, 3, 4, 3, 6,
    0, 1, 2, 0, 3, 1, 3, 3, 2, 1, 1, 0, 1, 0, 0, 0, 0, 0, 1, 0, 3, 0, 3, 2, 7, 1, 1, 2, 0, 0,
    2, 2, 1, 0, 1, 6, 3, 0, 1, 0, 0, 1, 9, 1, 7, 3, 1, 4, 3, 7, 3, 2, 5, 1, 2, 1, 4, 2, 1, 2,
    1, 12, 1, 4, 1, 0, 3, 1, 2, 2, 2, 0, 0, 16, 1, 0, 0, 1, 0, 1, 0, 2, 0, 0, 1, 0, 0, 6, 1, 0,
    1, 1, 1, 0, 0, 0, 11, 5, 3, 4, 8, 13, 3, 4, 1, 1, 0, 0, 0, 9, 9, 4, 2, 0, 0, 15, 2, 2, 5, 4,
    14, 6, 0, 0, 0, 1, 2, 1, 6, 0, 2, 3, 0, 3, 3, 1, 0, 6, 5, 3, 2, 4, 4, 3, 3, 2, 4, 0, 0, 4,
    5, 3, 4, 0, 1, 0, 0, 0, 3, 0, 3, 1, 4, 3, 1, 3, 0, 1, 4, 2, 0, 1, 0, 0, 2, 2, 10, 6, 3, 8,
    0, 0, 0, 0, 0, 2, 2, 0, 0, 0, 0, 4, 0, 4, 2, 1, 0, 0, 0, 0, 1, 0, 7, 0, 2, 0, 5, 0, 1, 17,
    8, 3, 3, 3, 2, 2, 2, 2, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 2, 0, 0, 0, 5, 17, 1, 1, 0, 6,
    1, 12, 9, 2, 0, 3, 2, 2, 0, 2, 9, 0, 2, 0, 3, 2, 4, 0, 1, 2, 0, 7, 17, 0, 4, 2, 20, 0, 18, 11,
    2, 0, 3, 2, 1, 2, 3, 3, 12, 0, 0, 0, 0, 1, 0, 0, 10, 3, 2, 0, 0, 0, 0, 4, 0, 0, 2, 2, 2, 0,
    3, 0, 2, 5, 4, 4, 0, 5, 0, 4, 3, 1, 1, 0, 2, 0, 0, 0, 0, 1, 2, 1, 1, 1, 3, 2, 6, 0, 6, 7,
    0, 0, 4, 0, 2, 4, 0, 0, 1, 6, 1, 12, 1, 7, 1, 1, 1, 5, 7, 0, 3, 0, 0, 0, 3, 2, 3, 3, 4, 0,
    0, 25, 0, 0, 4, 6, 15, 3, 11, 4, 0, 4, 1, 12, 11, 7, 6, 2,
]

def frame(obs):
    digest = hashlib.sha256()
    for value in (obs.header, obs.tok_ints, obs.tok_feats, obs.cand_ints, obs.cand_feats):
        digest.update(value.tobytes())
    return digest.hexdigest()

def field_reward():
    from sts2env import ActionKind, DecisionKind, Sts2Env
    with Sts2Env(labels=True) as env:
        obs = env.reset_run(CHARACTER, 10, "FOREST-EVOLVE-CLASSES-FULL-062", snapshots=True, archetypes=ARCHETYPES,
                            obs_format=30, route_summary=True, loop_cut=True, stall_turns=25, replay=FIELD_ACTIONS[:-1])
        selection = FIELD_ACTIONS[-1]
        assert obs.floor == 44 and obs.hp == 102 and obs.decision == DecisionKind.CARD_SELECT
        assert "TERRORFORMER" in obs.labels[selection]
        wins = obs.combats_won
        before = frame(obs)
        reward = env.step(selection)
        assert reward.decision == DecisionKind.REWARDS and reward.num_actions == 4
        assert reward.hp == 86 and reward.combats_won == wins + 1 and not reward.in_combat
        leave = next(i for i, c in enumerate(reward.cand_ints) if c[0] == ActionKind.LEAVE)
        maps = env.step(leave)
        assert maps.decision == DecisionKind.MAP and any(c[0] == ActionKind.MAP_MOVE for c in maps.cand_ints)
        return [before, frame(reward), frame(maps)]

def exhaust_with_ashes(potions):
    from sts2env import ActionKind, DecisionKind, Sts2Env
    from sts2env.protocol import Zone
    spec = dict(character=CHARACTER, ascension=10, seed="FRAGRANTWOOD-TWO-ENCOUNTERS", act=2,
                encounter="SLUDGE_SPINNER_WEAK", next_encounter="SHRINKER_BEETLE_WEAK", archetypes=ARCHETYPES,
                relics=["CHARONS_ASHES"], potions=["FIRE_POTION", "FIRE_POTION"],
                deck=[{"id": PREFIX + k} for k in ("FRAGRANTWOOD_WHISPERS", "FOREST_ATTACK", "FOREST_DEFENSE")])
    def pick(obs, kind, name):
        return next(i for i, c in enumerate(obs.cand_ints) if c[0] == kind and name in obs.labels[i])
    with Sts2Env(labels=True) as env:
        obs = env.reset_combat(spec)
        for _ in range(potions):
            obs = env.step(pick(obs, ActionKind.USE_POTION, "FIRE_POTION"))
        obs = env.step(pick(obs, ActionKind.PLAY_CARD, "FRAGRANTWOOD_WHISPERS"))
        assert obs.decision == DecisionKind.CARD_SELECT
        before = frame(obs)
        obs = env.step(next(i for i, label in enumerate(obs.labels) if "FOREST_DEFENSE" in label))
        assert obs.decision == DecisionKind.COMBAT and obs.in_combat
        vocab = env.vocab()
        bounties = [c for c in obs.tok_ints if c[2] == Zone.HAND and vocab[c[1]].endswith("CARD_DEEPWOOD_BOUNTY")]
        if potions == 1:
            assert len(bounties) == 2 and obs.header[23] == 0 and any("SLUDGE_SPINNER" in label for label in obs.labels)
        else:
            assert not bounties and obs.header[23] == 1 and any("SHRINKER_BEETLE" in label for label in obs.labels)
        return [before, frame(obs)]

if __name__ == "__main__":
    sys.path.insert(0, str(Path(sys.argv[1]) / "python"))
    cases = [field_reward(), exhaust_with_ashes(1), exhaust_with_ashes(2)]
    with Path(os.environ["STS2_DLL"]).open("rb") as dll:
        native = hashlib.file_digest(dll, "sha256").hexdigest()
    visible = hashlib.sha256("".join(digest for case in cases for digest in case).encode()).hexdigest()
    print(json.dumps(dict(native=native, visible_sha=visible, cases=cases)))
