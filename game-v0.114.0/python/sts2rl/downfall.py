"""Native Shadowverse Downfall practice, whole runs and assessments."""
from __future__ import annotations

import gzip
import hashlib
import json
from collections import Counter
from pathlib import Path

from .archetypes import FORESTCRAFT_ID, FORESTCRAFT_INITIAL_4

FOCUS_KIND = "downfall_combat"
RUN_KIND = "downfall_run"
RUN_TRAIN_SEED_PREFIX = "DWF-RUN-TRAIN-"
RUN_EXAM_SEED_PREFIX = "DWF-RUN-EXAM-"
RUN_EXAM_ROUNDS = 3
RUN_EXAM_SIZE = 40
RUN_EXAM_WINS = 28
RUN_BOSS_SLOTS = ("act1", "act2", "act3_first", "act3_second")
TRAINING_BANK = "data/downfall-training.json.gz"
ASSESSMENT_BANK = "data/downfall-assessment.json.gz"
_PREFIX = "SHADOWVERSEBYDMOD_ENCOUNTER_DOWNFALL_"
# The three pools in DownfallBossMapPatch. The four slots use distinct professions.
BOSSES_BY_ACT = tuple(tuple(f"{_PREFIX}{name}_ENCOUNTER" for name in names) for names in (
    ("RUNE_SPELLBOOST", "ROYAL_ACT_ONE", "NIGHTMARE_LOVERS", "PORTAL_ARTIFACT_ACT_ONE", "DRAGON_NINE", "FOREST_ROACH", "HAVEN_CONTROL"),
    ("RUNE_EARTH", "ROYAL_ACT_TWO", "NIGHTMARE_EVOLUTION", "PORTAL_DESTRUCTION", "DRAGON_STORM", "FOREST_TEMPO", "HAVEN_WARD"),
    ("RUNE_CRYSTAL", "RUNE_MYSTERIAN", "ROYAL_ACT_THREE", "ROYAL_ENHANCE", "NIGHTMARE_ENTWINING",
     "NIGHTMARE_MIDRANGE", "PORTAL_PUPPET", "PORTAL_ARTIFACT", "DRAGON_RAMP", "DRAGON_PHOENIX",
     "FOREST_DUST", "FOREST_EVOLUTION", "HAVEN_CREST", "HAVEN_AMULET"),
))
ACT_OF = {boss: act for act, bosses in enumerate(BOSSES_BY_ACT) for boss in bosses}


def file_sha256(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def data_path(path):
    return Path(__file__).resolve().parents[2] / path


def _read_bank(path):
    with (gzip.open if Path(path).suffix == ".gz" else open)(path, "rt", encoding="utf-8") as f:
        return json.load(f)


def checked_root(root):
    snap = root["player_snapshot"]
    doc = json.loads(snap)
    pool = doc["archetype_run_data"]
    if (root["act"] not in range(3) or not root["source_seed"]
            or not doc["character_id"] == "CHARACTER." + FORESTCRAFT_ID
            or not 0 < doc["current_hp"] <= doc["max_hp"] or not doc["deck"]
            or not pool["FullCardPoolEnabled"] or not pool["NostalgicCardsEnabled"]
            or set(pool["ResolvedActiveArchetypeIds"]) != set(FORESTCRAFT_INITIAL_4)
            or not pool["ResolvedPoolChecksum"]):
        raise ValueError("Downfall combat requires an intact Forestcraft boss-entry snapshot")
    return hashlib.sha256(snap.encode()).hexdigest()


def training_roots(path):
    bank = _read_bank(path)
    if bank["kind"] != "training":
        raise ValueError("Downfall training requires the training-only snapshot bank")
    roots = tuple(tuple(r for r in bank["roots"] if r["act"] == i) for i in range(3))
    hashes = [checked_root(r) for group in roots for r in group]
    if any(not group for group in roots) or len(set(hashes)) != len(hashes) or len(hashes) != len(bank["roots"]):
        raise ValueError("Downfall training needs distinct roots covering all three acts")
    return roots


def profession(encounter):
    return encounter.removeprefix(_PREFIX).split("_", 1)[0]


def whole_run_request(seed):
    return dict(mode="run", character=FORESTCRAFT_ID, ascension=10, seed=seed, snapshots=True,
                archetypes=list(FORESTCRAFT_INITIAL_4), shadowverse_bosses=True, downfall_run=True)


def native_run_route(route):
    if not (isinstance(route, list) and len(route) == len(BOSSES_BY_ACT)):
        return False
    if not all(isinstance(act, list) and len(act) == n and all(boss in allowed for boss in act)
               for act, n, allowed in zip(route, (1, 1, 2), BOSSES_BY_ACT)):
        return False
    professions = {profession(boss) for bosses in route for boss in bosses}
    return len(professions) == len(RUN_BOSS_SLOTS)


def native_run_result(route, fought, win):
    if not native_run_route(route) or not isinstance(fought, list):
        return False
    scheduled = [boss for act in route for boss in act]
    return fought == scheduled[:len(fought)] and (not win or len(fought) == len(scheduled))


def run_boss_counts(rows):
    counts = {slot: {"scheduled": 0, "fought": 0, "wins": 0, "unresolved": 0, "encounters": {}}
              for slot in RUN_BOSS_SLOTS}
    for row in rows:
        if not row["native"]:
            continue
        route = row["shadowverse_boss_route"]
        results = row["fought_boss_results"]
        for i, (slot, boss) in enumerate(zip(RUN_BOSS_SLOTS, (b for act in route for b in act))):
            c = counts[slot]
            by_boss = c["encounters"].setdefault(boss, [0, 0, 0, 0])
            fought = i < len(results)
            won = fought and results[i] is True
            unresolved = fought and results[i] is None
            for k, add in enumerate((1, int(fought), int(won), int(unresolved))):
                by_boss[k] += add
            c["scheduled"] += 1
            c["fought"] += fought
            c["wins"] += won
            c["unresolved"] += unresolved
    return counts


def run_assessment_cases(path):
    bank = _read_bank(path)
    rounds = bank["rounds"]
    if bank["kind"] != RUN_KIND or len(rounds) != RUN_EXAM_ROUNDS:
        raise ValueError("Downfall whole-run assessment requires three sealed rounds")
    if not all(isinstance(seeds, list) and len(seeds) == RUN_EXAM_SIZE for seeds in rounds):
        raise ValueError("Each Downfall whole-run assessment round requires 40 seeds")
    seeds = [s for rows in rounds for s in rows]
    if not all(isinstance(s, str) and s.startswith(RUN_EXAM_SEED_PREFIX) for s in seeds) or len(set(seeds)) != len(seeds):
        raise ValueError("Downfall whole-run assessment seeds must be unique and reserved for assessment")
    return rounds


def committed_assessment(pending, result):
    """Check that the scored result extends the pending frozen assessment."""
    rounds = result["rounds"]
    eligible = [round_record["eligible"] for round_record in rounds]
    recorded = {key: value for key, value in result.items() if key != "qualified"}
    recorded["rounds"] = rounds[:len(pending["rounds"])]
    if (recorded != pending or not 1 <= len(rounds) <= RUN_EXAM_ROUNDS
            or not all(eligible[:-1]) or (len(rounds) < RUN_EXAM_ROUNDS and eligible[-1])
            or result["qualified"] is not (len(rounds) == RUN_EXAM_ROUNDS and all(eligible))):
        raise ValueError("The scored Downfall assessment differs from the pending transaction")
    return result


def combat_spec(root, encounter, seed, next_encounter=None):
    spec = dict(character=FORESTCRAFT_ID, ascension=10, act=root["act"], encounter=encounter,
                seed=seed, player_snapshot=root["player_snapshot"], shadowverse_bosses=True,
                archetypes=list(FORESTCRAFT_INITIAL_4), slot="boss", room="Boss")
    if next_encounter:
        spec["next_encounter"] = next_encounter
    return spec


class DownfallPractice:
    def __init__(self, path, rng, rank, chain_fraction):
        self.roots = training_roots(path)
        self.rng, self.rank, self.chain_fraction = rng, rank, chain_fraction
        self.singles = []

    def sample(self, boss_pools=None):
        if self.chain_fraction and self.rng.random() < self.chain_fraction:
            bosses = BOSSES_BY_ACT[2]
            encounter = str(self.rng.choice(bosses))
            following = str(self.rng.choice([boss for boss in bosses if profession(boss) != profession(encounter)]))
        else:
            if not self.singles:
                self.singles = list(self.rng.permutation(tuple(ACT_OF)))
            encounter = str(self.singles.pop())
            following = None
        roots = self.roots[ACT_OF[encounter]]
        seed = f"DWF-TRAIN-{self.rank}-{int(self.rng.integers(1 << 62))}"
        if boss_pools is not None:
            matches = [entry for entry in boss_pools[ACT_OF[encounter]]
                       if entry["encounter"] == encounter and not entry.get("second")]
            if matches:
                entry = matches[int(self.rng.integers(len(matches)))]
                return combat_spec(dict(act=entry["act"], player_snapshot=entry["snap"]), encounter, seed, following)
        return combat_spec(roots[int(self.rng.integers(len(roots)))], encounter, seed, following)


def native_boss_matches(obs, spec, vocab):
    expected = ("ENCOUNTER." + spec["encounter"],
                "ENCOUNTER." + spec["next_encounter"] if spec.get("next_encounter") else None)
    ids = [int(i) for i in obs.header[16:18]]
    actual = tuple(vocab[i] if 0 < i < len(vocab) else None for i in ids)
    return obs.act == spec["act"] and actual == expected


def assessment_cases(path, train_path):
    bank = _read_bank(path)
    train = [root for roots in training_roots(train_path) for root in roots]
    train_hash = {checked_root(root) for root in train}
    train_seed = {root["source_seed"] for root in train}
    if bank["kind"] != "assessment" or len(bank["rounds"]) != 3:
        raise ValueError("Downfall assessment needs three independent rounds")
    result = []
    all_encounter_seeds = set()
    all_root_hashes = set()
    all_source_seeds = set()
    current = set(ACT_OF)
    legacy = {boss for boss in current if profession(boss) not in {"FOREST", "HAVEN"}}
    bank_bosses = {row["encounter"] for row in bank["rounds"][0] if not row.get("next_encounter")}
    if bank_bosses not in (current, legacy):
        raise ValueError("Unknown Downfall assessment boss pool")
    for rows in bank["rounds"]:
        singles = Counter()
        root_hashes, source_seeds = set(), set()
        seen = set()
        for row in rows:
            encounter, seed = row["encounter"], row["seed"]
            root, following = row["root"], row.get("next_encounter")
            h = checked_root(root)
            source = root["source_seed"]
            if (ACT_OF.get(encounter) != root["act"] or h in train_hash or source in train_seed
                    or seed in all_encounter_seeds or seed in seen or not seed.startswith("DWF-EXAM-")):
                raise ValueError("Downfall assessment has an invalid encounter or overlapping source")
            if following:
                if ACT_OF.get(following) != 2 or root["act"] != 2 or profession(encounter) == profession(following):
                    raise ValueError("Invalid Downfall assessment chain")
            else:
                singles[encounter] += 1
            seen.add(seed)
            root_hashes.add(h)
            source_seeds.add(source)
        if (set(singles) != bank_bosses or set(singles.values()) != {10}
                or root_hashes & all_root_hashes or source_seeds & all_source_seeds):
            raise ValueError("Each Downfall assessment round must have ten independent singles per encounter")
        for encounter in bank_bosses:
            cases = [row for row in rows if row["encounter"] == encounter and not row.get("next_encounter")]
            if len({row["root"]["source_seed"] for row in cases}) != 10:
                raise ValueError("Each tested encounter needs ten distinct player roots per round")
        all_encounter_seeds.update(seen)
        all_root_hashes.update(root_hashes)
        all_source_seeds.update(source_seeds)
        result.append([combat_spec(row["root"], row["encounter"], row["seed"], row.get("next_encounter")) for row in rows])
    return result
