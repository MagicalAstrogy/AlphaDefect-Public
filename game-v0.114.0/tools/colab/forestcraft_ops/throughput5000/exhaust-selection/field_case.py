"""Replay the logged selection loop and compare the native successor of its legal exit."""
import hashlib
import json
import os
from pathlib import Path
import sys

here = Path(__file__).resolve().parent


def configure(project):
    os.environ.update(STS2_VOCAB=str(project / "engine/catalog/vocab.txt"),
                      STS2_NO_DOWNSIDE_RELICS=str(project / "engine/catalog/no_downside_relics.txt"))
    sys.path.insert(0, str(project / "python"))


def digest(frame, *, drop_steps=False):
    header = frame.header.copy()
    if drop_steps:
        header[13] = 0
    h = hashlib.sha256()
    for array in (header, frame.tok_ints, frame.tok_feats, frame.tok_priv, frame.cand_ints, frame.cand_feats):
        h.update(array.tobytes())
    return h.digest()


def play(dll, case, original):
    from sts2env import ActionKind, DecisionKind, Sts2Env
    from sts2env.protocol import parse
    with open(os.devnull, "wb") as log, Sts2Env(dll, log=log) as engine:
        engine._proc.send(case["reset"])
        obs = parse(engine._proc.recv())
        prefix = hashlib.sha256()
        for action in case["prefix"]:
            assert not obs.stuck and not obs.done and 0 <= action < obs.num_actions
            prefix.update(digest(obs))
            obs = engine.step(action)
        assert obs.floor == case["floor"] and obs.hp == 73 and obs.decision == DecisionKind.CARD_SELECT
        actions = obs.cand_ints[:, 0].tolist()
        if original:
            assert actions == [ActionKind.SELECT_CARD, ActionKind.CONFIRM_SELECTION]
            state = digest(obs, drop_steps=True)
            for invalid in case["invalid_suffix"]:
                obs = engine.step(invalid)
                assert digest(obs, drop_steps=True) == state
        else:
            assert actions == [ActionKind.CONFIRM_SELECTION]
        obs = engine.step(actions.index(ActionKind.CONFIRM_SELECTION))
        assert obs.decision == DecisionKind.COMBAT and not obs.stuck and not obs.done
        return dict(prefix=prefix.hexdigest(), next_state=digest(obs, drop_steps=True).hex(),
                    choices=actions, next_actions=obs.cand_ints[:, 0].tolist())


def main():
    if len(sys.argv) == 3:
        project, dll = map(Path, sys.argv[1:])
        configure(project)
        print(json.dumps(play(dll, json.load(sys.stdin), False)))
        return
    release = json.loads((here.parent / "closed-hand/g4-release.json").read_bytes())
    image = Path(release["directory"]) / "extracted"
    project = image / "game-v0.114.0"
    os.environ.update(STS2_DOTNET=str(image/"dotnet/dotnet"), STS2_GAME_DIR=str(project/"game/v0.114.0"),
                      DOTNET_TieredPGO="1", DOTNET_EnableWriteXorExecute="0")
    configure(project)
    case_path = here / "field-case.json"
    case = json.loads(case_path.read_bytes())
    old = project / "engine/Sts2Headless/bin/Release/net9.0/Sts2Headless.dll"
    new = here / "published/Sts2Headless.dll"
    old_sha = hashlib.sha256(old.read_bytes()).hexdigest()
    assert old_sha == release["native"]
    reference = play(old, case, True)
    corrected = play(new, case, False)
    assert corrected["prefix"] == reference["prefix"] and corrected["next_state"] == reference["next_state"]
    output = dict(case_sha=hashlib.sha256(case_path.read_bytes()).hexdigest(), version=case["version"],
                  source_native=old_sha, native=hashlib.sha256(new.read_bytes()).hexdigest(),
                  prefix_frames=len(case["prefix"]), repeated=len(case["invalid_suffix"]),
                  original=reference, corrected=corrected, floor=case["floor"])
    (here / "field-verified.json").write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps(output), flush=True)


if __name__ == "__main__":
    main()
