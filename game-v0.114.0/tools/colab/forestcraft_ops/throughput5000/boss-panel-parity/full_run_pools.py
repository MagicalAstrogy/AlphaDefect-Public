"""Check the two A10 map modes and saved player pools for every scheduled four-archetype combination."""
from collections import Counter
import itertools
import json
import os
import sys

from package_panel import here, package, read, record, sha

spec = read(here / "g4-release.json")
image = package.tree("g4", spec)
project = image / "game-v0.114.0"
dll = project / "engine/Sts2Headless/bin/Release/net9.0/Sts2Headless.dll"
os.environ.update(STS2_GAME_DIR=str(project / "game/v0.114.0"), STS2_DOTNET=str(image / "dotnet/dotnet"),
                  STS2_VOCAB=str(project / "engine/catalog/vocab.txt"), DOTNET_EnableWriteXorExecute="0", DOTNET_TieredPGO="1")
sys.path.insert(0, str(project / "python"))
from sts2env import Sts2Env
from sts2rl.archetypes import FORESTCRAFT_ALL_10, FORESTCRAFT_ID, PHASE_ALL_UNLOCKED, sample_eval_archetypes, verified_boss_route
from sts2rl.catalog import Catalog
from sts2rl.curriculum import CombatCurriculum, CurriculumConfig


def visible_archetypes(obs, vocab):
    keys = [vocab[n] for n in obs.tok_ints[:, 1] if n > 1 and vocab[n].startswith("ARCHETYPE:")]
    return sorted(key.rsplit(".", 1)[1] for key in keys)


def main():
    assert sha(dll) == spec["native"]
    state = dict(phase=PHASE_ALL_UNLOCKED, all_archetypes=FORESTCRAFT_ALL_10)
    expected = set(itertools.combinations(FORESTCRAFT_ALL_10, 4))
    groups, _ = sample_eval_archetypes(state, len(expected), 0)
    assert {tuple(group) for group in groups} == expected and len(groups) == 210
    curriculum = CombatCurriculum(Catalog(), CurriculumConfig.for_character("FORESTCRAFT"))
    rows = []
    route_builds = [Counter() for _ in range(3)]
    with (here / "full-run-pools-engine.log").open("wb") as log, Sts2Env(dll, log=log) as env:
        vocab = env.vocab()
        for index, group in enumerate(groups):
            seed = f"FOREST-DUAL-POOL-{index:03d}"
            canonical = set(itertools.chain.from_iterable(curriculum.cards_for(group, seed=seed).values()))
            captures = []
            for bosses in (False, True):
                obs = env.reset_run(FORESTCRAFT_ID, 10, seed, snapshots=True, archetypes=group, shadowverse_bosses=bosses)
                assert not obs.done and not obs.stuck and visible_archetypes(obs, vocab) == sorted(group)
                route = (obs.extra or {}).get("shadowverse_boss_route")
                if bosses:
                    assert verified_boss_route(route) and vocab[obs.header[16]] == "ENCOUNTER." + route[0][0]
                    for counter, act in zip(route_builds, route, strict=True):
                        counter.update(act)
                else:
                    assert route is None and "DOWNFALL_" not in vocab[obs.header[16]]
                saved = env.player()["snapshot"]
                snapshot = json.loads(saved)
                pool = snapshot["archetype_run_data"]
                assert bool(snapshot.get("shadowverse_bosses")) == bosses
                assert pool["FullCardPoolEnabled"] and pool["NostalgicCardsEnabled"]
                assert sorted(pool["ResolvedActiveArchetypeIds"]) == sorted(group) and pool["ResolvedPoolChecksum"]
                assert set(pool["ResolvedAvailableCardIds"]) == canonical
                # The caller requests a different quartet and a new seed. The saved player supplies
                # the original resolved cards, archetypes, and boss mode on a later act's real map.
                different = groups[(index + 1) % len(groups)]
                obs = env.reset_run(FORESTCRAFT_ID, 10, seed+"-NEXT", snapshots=True, archetypes=different,
                                    act_start=dict(Act=1, Player=saved, History="[]", Events="[]"))
                restored = json.loads(env.player()["snapshot"])
                assert not obs.done and not obs.stuck and visible_archetypes(obs, vocab) == sorted(group)
                assert restored["archetype_run_data"] == pool and bool(restored.get("shadowverse_bosses")) == bosses
                later_route = (obs.extra or {}).get("shadowverse_boss_route")
                if bosses:
                    assert verified_boss_route(later_route) and vocab[obs.header[16]] == "ENCOUNTER." + later_route[1][0]
                else:
                    assert later_route is None and "DOWNFALL_" not in vocab[obs.header[16]]
                captures.append(pool)
            assert captures[0] == captures[1]
            rows.append(dict(seed=seed, archetypes=group, cards=len(canonical), pool_checksum=captures[0]["ResolvedPoolChecksum"],
                             boss_route=route))
    counts = Counter(a for row in rows for a in row["archetypes"])
    assert set(counts.values()) == {84}
    assert [len(c) for c in route_builds] == [5,5,10]
    record("full-run-pools", dict(native=spec["native"], release=spec["bundle"], combinations=len(rows),
           new_runs=2*len(rows), act_two_restores=2*len(rows), groups_per_archetype=counts,
           cards_per_pool=[min(r["cards"] for r in rows), max(r["cards"] for r in rows)],
           boss_build_counts=route_builds, runs=rows))


if __name__ == "__main__":
    main()
