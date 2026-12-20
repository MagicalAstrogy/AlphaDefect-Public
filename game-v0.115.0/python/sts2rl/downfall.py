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
    ("RUNE_EARTH", "ROYAL_ACT_TWO", "NIGHTMARE_EVOLUTION", "PORTAL_DESTRUCTION", "DRAGON_STORM", "FOREST_TEMPO", "HAVEN_WARD",
     "RUNE_EXPERIMENT", "ROYAL_PIRATE", "PORTAL_HIGHLANDER"),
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


def whole_run_request(seed, archetypes=None):
    if archetypes is not None:
        from .rotation import combination_id
        combination_id(archetypes)
    return dict(mode="run", character=FORESTCRAFT_ID, ascension=10, seed=seed, snapshots=True,
                archetypes=list(FORESTCRAFT_INITIAL_4 if archetypes is None else archetypes), shadowverse_bosses=True, downfall_run=True)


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


def validate_practice_fractions(chain, second):
    if not 0 <= chain < 1:
        raise ValueError("Downfall chain fraction must be in [0, 1)")
    if not 0 <= second <= 0.5 * (1 - chain):
        raise ValueError("Downfall second-only fraction exceeds the Act 3 single budget")


def practice_history(prior):
    """Unpack historical training counts into per-slot loss weights.

    This is for the very first training draw in each worker. The resulting
    observations decay just like new ones in RunLossSampler.observe().
    """
    if prior is None or prior == {}:
        return {}
    if not isinstance(prior, dict) or set(prior) != {"source", "first", "last", "runs", "strength", "counts"}:
        raise ValueError("Expected a complete training-only practice history")
    if prior["source"] != "ppo-training" or not all(type(prior[k]) is int for k in ("first", "last", "runs", "strength")):
        raise ValueError("Invalid training practice history")
    if not (0 <= prior["first"] <= prior["last"] and prior["runs"] > 0 and 0 < prior["strength"] <= 100):
        raise ValueError("Invalid training span or historical strength")
    required = {(slot, foe) for slot, group in enumerate((*BOSSES_BY_ACT, BOSSES_BY_ACT[2])) for foe in group}
    # Only the signed, pre-1.7.0 PPO history lacks the three new Act 2 rows.
    # Missing keys retain the sampler's usual 3-in-15 prior until first played.
    entries = prior["counts"]
    if isinstance(entries, list) and len(entries) == 42:
        raw = json.dumps(prior, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
        if hashlib.sha256(raw).hexdigest() != "89416d33b63db661ed34b93d08186cc65ac3ca79aad9e15e6efc8c57226f35ec":
            raise ValueError("Unexpected legacy practice history")
        required.difference_update((1, boss) for boss in BOSSES_BY_ACT[1][7:])
    if not isinstance(entries, list) or len(entries) != len(required):
        raise ValueError("Every training encounter needs one count")
    history = {}
    totals = [0] * 4
    wins = [0] * 4
    for row in entries:
        if not isinstance(row, list) or len(row) != 4:
            raise ValueError("Expected slot, encounter, losses, games")
        slot, foe, lost, n = row
        if (type(slot) is not int or type(foe) is not str or (slot, foe) not in required
                or type(lost) is not int or type(n) is not int or not (0 <= lost <= n <= prior["runs"])
                or n == 0):
            raise ValueError("Invalid per-opponent counts")
        required.remove((slot, foe))
        totals[slot] += n
        wins[slot] += n - lost
        # Shrink noisy estimates and never give a small sample more weight than its size.
        weight = min(n, prior["strength"])
        history[slot, foe] = (weight * (lost + 3.) / (n + 15.), float(weight))
    if required or totals[0] > prior["runs"] or any(n > won for n, won in zip(totals[1:], wins)):
        raise ValueError("Inconsistent Downfall encounter totals")
    return history


def practice_settings(cfg, bank_sha):
    prior = getattr(cfg, "downfall_failure_prior", None)
    if practice_history(prior) and not (cfg.downfall_full_run and cfg.downfall_failure_mix > 0):
        raise ValueError("A historical prior requires mixed whole-run practice")
    unseen = getattr(cfg, "downfall_unseen_first", False)
    if type(unseen) is not bool or (unseen and not (cfg.downfall_full_run and 0 < cfg.downfall_rematch_fraction <= 1)):
        raise ValueError("First-visit priority requires active whole-run rematches")
    validate_practice_fractions(cfg.downfall_chain_fraction, cfg.downfall_second_fraction)
    return dict(training_bank_sha256=bank_sha, chain_fraction=cfg.downfall_chain_fraction,
                second_fraction=cfg.downfall_second_fraction)


def practice_kind(act, chain, second):
    if chain:
        return "chain"
    if second:
        return "second_only"
    return f"act{act + 1}_single"


class RunLossSampler:
    """Estimate the recent loss probability of a boss in each actual tower slot.

    Only full runs feed the statistics. Practice outcomes would reflect the
    sampler's own choice of decks, opponents and fights. Priors correspond to
    three losses in fifteen attempts. Each observation discounts the previous
    history for just that encounter, so rare bosses retain their evidence.
    """
    def __init__(self, mix, prior=None):
        if not 0 <= mix <= 1:
            raise ValueError("Downfall failure mixture must be in [0, 1]")
        self.mix = mix
        self.history = practice_history(prior)
        if self.history and not mix:
            raise ValueError("Historical counts require positive loss mixing")

    def observe(self, fought, results):
        if not self.mix:
            return
        for slot, boss in enumerate(fought):
            key = (slot, boss)
            won = results.get(f"{ACT_OF[boss]}:{boss}")
            if won is None:
                continue
            lost, n = self.history.get(key, (0., 0.))
            self.history[key] = (lost * .99 + int(not won), n * .99 + 1)

    def probabilities(self, pool, slot):
        weights = []
        for boss in pool:
            lost, n = self.history.get((slot, boss), (0., 0.))
            weights.append(((lost + 3) / (n + 15)) ** 1.5)
        total = sum(weights)
        return [weight / total for weight in weights]

    def select(self, rng, default, pool, slot):
        if not self.mix or rng.random() >= self.mix:
            return default
        return str(rng.choice(pool, p=self.probabilities(pool, slot)))


def live_practice_ready(boss_pools):
    """Wait for first-boss snapshots in all acts before sampling any practice quota."""
    return len(boss_pools) == 3 and all(
        any(not entry.get("second") for entry in group) for group in boss_pools)


class DownfallPractice:
    def __init__(self, path, rng, rank, chain_fraction, second_fraction=0.0, failure_mix=0.0, *,
                 failure_prior=None, live_only=False):
        validate_practice_fractions(chain_fraction, second_fraction)
        self.roots = None if live_only else training_roots(path)
        self.rng, self.rank, self.chain_fraction = rng, rank, chain_fraction
        self.second_fraction = second_fraction
        self.singles = []
        # A single rotation has seven Act 2 slots. Distribute ten encounters
        # by a random cyclic order, giving each seven visits per ten rotations.
        self.act_two = []
        self.act_two_start = 0
        self.loss_sampler = RunLossSampler(failure_mix, failure_prior)

    def sample(self, boss_pools=None, second_pool=None):
        if self.chain_fraction and self.rng.random() < self.chain_fraction:
            bosses = BOSSES_BY_ACT[2]
            encounter = self.loss_sampler.select(self.rng, str(self.rng.choice(bosses)), bosses, 2)
            pool = [boss for boss in bosses if profession(boss) != profession(encounter)]
            following = self.loss_sampler.select(self.rng, str(self.rng.choice(pool)), pool, 3)
        else:
            if not self.singles:
                if not self.act_two_start:
                    self.act_two = list(self.rng.permutation(BOSSES_BY_ACT[1]))
                i = self.act_two_start
                middle = (self.act_two + self.act_two)[i:i + 7]
                self.act_two_start = (i + 7) % len(self.act_two)
                choices = (*BOSSES_BY_ACT[0], *middle, *BOSSES_BY_ACT[2])
                self.singles = list(self.rng.permutation(choices))
            encounter = str(self.singles.pop())
            act = ACT_OF[encounter]
            encounter = self.loss_sampler.select(self.rng, encounter, BOSSES_BY_ACT[act], act)
            following = None
        seed = f"DWF-TRAIN-{self.rank}-{int(self.rng.integers(1 << 62))}"
        # Preserve the 7/7/14 act quotas with ten Act 2 encounters. Only an Act 3 single
        # can spend its slot on a real second fight. Zero consumes no extra RNG.
        fallback = False
        if self.second_fraction and not following and ACT_OF[encounter] == 2:
            if self.rng.random() < self.second_fraction / (0.5 * (1 - self.chain_fraction)):
                if second_pool is None:
                    second_pool = boss_pools[2] if boss_pools is not None else ()
                eligible = [e for e in second_pool if e.get("second") and e.get("act") == 2
                            and e.get("snap") and ACT_OF.get(e.get("prev")) == ACT_OF.get(e.get("encounter")) == 2
                            and profession(e["prev"]) != profession(e["encounter"])]
                if eligible:
                    if self.loss_sampler.mix and self.rng.random() < self.loss_sampler.mix:
                        probs = self.loss_sampler.probabilities([e["encounter"] for e in eligible], 3)
                        entry = eligible[int(self.rng.choice(len(eligible), p=probs))]
                    else:
                        entry = eligible[int(self.rng.integers(len(eligible)))]
                    spec = combat_spec(dict(act=2, player_snapshot=entry["snap"]), entry["encounter"], seed)
                    return dict(spec, second=True, prev_encounter=entry["prev"])
                fallback = True
        root = None
        if boss_pools is not None:
            matches = [entry for entry in boss_pools[ACT_OF[encounter]]
                       if entry["encounter"] == encounter and not entry.get("second")]
            if not matches and self.roots is None:
                # Preserve the encounter draw, using a real same-act 80-card
                # tower snapshot in place of the historical full-pool bank.
                matches = [entry for entry in boss_pools[ACT_OF[encounter]] if not entry.get("second")]
            if matches:
                entry = matches[int(self.rng.integers(len(matches)))]
                root = dict(act=entry["act"], player_snapshot=entry["snap"])
        if root is None:
            if self.roots is None:
                raise ValueError("Missing live boss entry for native 80 practice")
            roots = self.roots[ACT_OF[encounter]]
            root = roots[int(self.rng.integers(len(roots)))]
        spec = combat_spec(root, encounter, seed, following)
        if fallback:
            spec["second_fallback"] = True
        return spec


def native_boss_matches(obs, spec, vocab):
    expected = ("ENCOUNTER." + spec["encounter"],
                "ENCOUNTER." + spec["next_encounter"] if spec.get("next_encounter") else None)
    ids = [int(i) for i in obs.header[16:18]]
    actual = tuple(vocab[i] if 0 < i < len(vocab) else None for i in ids)
    if spec.get("second"):
        previous, current = spec.get("prev_encounter"), spec["encounter"]
        return (obs.act == spec["act"] == 2 and not spec.get("next_encounter")
                and ACT_OF.get(previous) == ACT_OF.get(current) == 2 and profession(previous) != profession(current)
                and actual == ("ENCOUNTER." + previous, "ENCOUNTER." + current)
                and tuple(obs.header[23:26]) == (0, 1, 1))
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
