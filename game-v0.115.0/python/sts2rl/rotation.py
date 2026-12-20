"""Independent balanced training schedule for Forestcraft's native four-card-family pool."""
from __future__ import annotations

from functools import lru_cache
from collections import Counter
import hashlib
import itertools
import json
import random
import re
from pathlib import Path

from .archetypes import FORESTCRAFT_ID, FORESTCRAFT_ALL_10

FAMILIES = tuple(FORESTCRAFT_ALL_10)
COMBINATIONS = tuple(itertools.combinations(FAMILIES, 4))
INDEX = {frozenset(group): i for i, group in enumerate(COMBINATIONS)}
RULE = 'downfall-balanced-210-v1'
NATIVE80 = 'native-80'
NATIVE80_RULE = 'forestcraft-native-80-live-practice-v1'
# Same eligibility as C32 RequireExamGroup32, independent training seeds.
_MAJOR = frozenset(('combo', 'fairy', 'condemned', 'utopia', 'machina', 'wood'))
_OUTSIDE = frozenset(FAMILIES) - _MAJOR


def combination_id(ids):
    if not isinstance(ids, (list, tuple)) or len(ids) != 4 or not all(type(x) is str for x in ids):
        raise ValueError("Four Forestcraft archetype IDs required")
    try:
        return INDEX[frozenset(ids)]
    except KeyError as err:
        raise ValueError("Unknown or repeated Forestcraft archetype") from err


def native_pool(snapshot, expected=None, *, native80=False):
    """Verify the resolved pool, not just the reset request. Keep its original selection order."""
    if type(native80) is not bool:
        raise ValueError("Invalid pool mode")
    expected_full = not native80
    player = json.loads(snapshot) if isinstance(snapshot, str) else snapshot
    data = (player or {}).get('archetype_run_data') or {}
    selected = data.get('SelectedArchetypeIds')
    group = combination_id(selected)
    checksum = data.get('ResolvedPoolChecksum')
    if (data.get('CharacterId') != FORESTCRAFT_ID or not data.get('ResolvedAvailableCardIds')
            or data.get('FullCardPoolEnabled') is not expected_full or data.get('NostalgicCardsEnabled') is not True
            or group != combination_id(data.get('ResolvedActiveArchetypeIds'))
            or (expected is not None and group != combination_id(expected))
            or not isinstance(checksum, str) or not re.fullmatch('[0-9a-fA-F]{64}', checksum)):
        raise ValueError("Downfall rotation snapshot differs from the requested pool")
    if native80:
        cards = data['ResolvedAvailableCardIds']
        extra = data.get('ResolvedRandomPoolCardIds')
        if (type(data.get('ActivationMode')) is not int or data['ActivationMode'] != 1
                or not _MAJOR.intersection(selected)
                or not isinstance(cards, list) or len(cards) != 80 or not isinstance(extra, list)
                or not all(isinstance(k, str) and k for k in cards + extra)
                or len(set(cards)) != 80 or not set(extra) <= set(cards)
                or len(set(extra)) != len(extra)):
            raise ValueError("Expected 80 distinct cards and four eligible active archetypes")
        # CardArchetypeSelection.ComputeResolvedPoolChecksum signs the actual list.
        join = '\x1f'.join
        payload = '\n'.join(('card-archetype-pool-v2', FORESTCRAFT_ID, '1',
                             join(sorted(selected)), '1', '0', join(data['ResolvedActiveArchetypeIds']),
                             join(cards), join(extra)))
        if hashlib.sha256(payload.encode()).hexdigest() != checksum.lower():
            raise ValueError("Native 80-card pool checksum mismatch")
    return list(selected), checksum


def _orbits():
    """Translation orbits of 4-subsets of Z/10. Each orbit gives every ID equal exposure."""
    groups = set(itertools.combinations(range(len(FAMILIES)), 4))
    while groups:
        a = min(groups)
        shifts = sorted({tuple(sorted((i + k) % 10 for i in a)) for k in range(10)})
        groups.difference_update(shifts)
        yield tuple(shifts)


_BLOCKS = tuple(_orbits())


@lru_cache(maxsize=128)
def schedule(seed, rank, initial_version, cycle):
    if any(type(x) is not int or x < 0 for x in (seed, rank, initial_version, cycle)):
        raise ValueError("Invalid rotation key")
    rng = random.Random(f'{RULE}/{seed}/{rank}/{initial_version}/{cycle}')
    order = list(FAMILIES)
    rng.shuffle(order)
    blocks = list(_BLOCKS)
    rng.shuffle(blocks)
    sequence = []
    for block in blocks:
        rows = [INDEX[frozenset(order[k] for k in row)] for row in block]
        rng.shuffle(rows)
        sequence.extend(rows)
    if sorted(sequence) != list(range(210)):
        raise RuntimeError("Incomplete rotation schedule")
    return tuple(sequence)


# The legacy RULE identifies the resumable, balanced base rotation. START_RULE
# modifies training starts only. No reward, family preference at play, or exam
# decision is read when sampling. Draws are still indexed in COMBINATIONS.
START_RULE = 'run-exposure-78-of-210-v1'
# A partition of all 84 triples into 28 parallel classes. Each class uses every
# label once. Remove two classes per cycle with the tenth family attached.
_TRIPLES = (
    '023157468', '048123567', '012347568', '034125678', '013258467', '015236478', '016234578',
    '026138457', '027136458', '036145278', '024158367', '037156248', '035148267', '067124358',
    '056127348', '045168237', '058137246', '017238456', '038167245', '078126345', '014256378',
    '028146357', '046178235', '025147368', '057128346', '018247356', '068134257', '047135268',
)
# Representatives of 14 translation orbits of 4-subsets of Z/9. Each pair
# contains eight distinct labels. All nine translates cover all 126 sets.
_PAIRS = ('01234568','01253467','01263478','01273468','01362457','01462578','01572468')


@lru_cache(maxsize=128)
def exposure_schedule(seed, rank, initial_version, cycle):
    base = list(schedule(seed, rank, initial_version, cycle))
    key = f'{START_RULE}/{seed}/{rank}/{initial_version}'
    others = [x for x in FAMILIES if x != 'utopia']
    labels = others.copy()
    rng = random.Random(f'{key}/drop/{cycle // 14}')
    rng.shuffle(labels)
    parts = list(_TRIPLES)
    rng.shuffle(parts)
    first = 2 * (cycle % 14)
    drop = {INDEX[frozenset(['utopia', *(labels[int(i)] for i in part[j:j+3])])]
            for part in parts[first:first+2] for j in (0,3,6)}
    rng = random.Random(f'{key}/add/{cycle // 21}')
    rng.shuffle(others)
    pairs = list(_PAIRS)
    rng.shuffle(pairs)
    pair = pairs[(cycle % 21)//3]
    shifts = list(range(9))
    # Independent shuffle within each orbit pair, stable for its three cycles.
    random.Random(f'{key}/shift/{cycle // 3}').shuffle(shifts)
    first = 3 * (cycle % 3)
    add = [INDEX[frozenset(others[(int(i)+k) % 9] for i in pair[j:j+4])]
           for k in shifts[first:first+3] for j in (0,4)]
    random.Random(f'{key}/swap/{cycle}').shuffle(add)
    if len(drop) != 6 or len(set(add)) != 6 or drop.intersection(add):
        raise RuntimeError('Invalid exposure schedule')
    return tuple(add.pop() if n in drop else n for n in base)


@lru_cache(maxsize=128)
def native80_schedule(seed, rank, initial_version, cycle):
    """Repair only forbidden starts, preserving all ten R30 marginal counts."""
    order = list(exposure_schedule(seed, rank, initial_version, cycle))
    rng = random.Random(f'{NATIVE80_RULE}/{seed}/{rank}/{initial_version}/{cycle}')
    banned = INDEX[_OUTSIDE]
    multiplicity = Counter(order)
    for i, key in enumerate(order):
        if key != banned:
            continue
        # Trade two seats with a disjoint all-major start. Never create a
        # third copy of a combination.
        options = []
        for j, k in enumerate(order):
            major = COMBINATIONS[k]
            if not _MAJOR.issuperset(major):
                continue
            union = _OUTSIDE.union(major)
            for a in itertools.combinations(COMBINATIONS[banned], 2):
                for b in itertools.combinations(major, 2):
                    first = frozenset(a + b)
                    x, y = INDEX[first], INDEX[union - first]
                    if x < y and max(multiplicity[x], multiplicity[y]) < 2:
                        gain = int(not multiplicity[x]) + int(not multiplicity[y]) - int(multiplicity[k] == 1)
                        options.append((gain, j, x, y))
        if not options:
            raise ValueError("Could not preserve the native pool start quotas")
        best = max(item[0] for item in options)
        _, j, x, y = rng.choice([item for item in options if item[0] == best])
        if rng.getrandbits(1):
            x, y = y, x
        multiplicity.subtract((banned, order[j]))
        multiplicity.update((x, y))
        order[i], order[j] = x, y
    return tuple(order)


def start_schedule(balance_starts, native80):
    if type(native80) is not bool or native80 and not balance_starts:
        raise ValueError("Native 80 requires the exposure-balanced start schedule")
    if native80:
        return native80_schedule
    return exposure_schedule if balance_starts else schedule


class Rotation:
    """Assign to starts, never terminals. A restart uses an independent version key."""
    def __init__(self, seed, rank, initial_version, *, balance_starts=False, native80=False):
        if type(balance_starts) is not bool:
            raise ValueError('Bad rotation start mode')
        self.schedule = start_schedule(balance_starts, native80)
        self.key = seed, rank, initial_version
        self.cursor = 0

    def draw(self):
        cycle, j = divmod(self.cursor, len(COMBINATIONS))
        idx = self.schedule(*self.key, cycle)[j]
        row = dict(start=self.key[-1], draw=self.cursor, combination=idx, checksum=None)
        self.cursor += 1
        return list(COMBINATIONS[idx]), row


def validate_config(cfg):
    if type(cfg.downfall_rotation) is not bool:
        raise ValueError("downfall_rotation must be boolean")
    balance = getattr(cfg, 'rotation_balance_starts', False)
    native80 = getattr(cfg, 'rotation_native80', False)
    if type(native80) is not bool or (native80 and not (
            cfg.downfall_rotation and balance and cfg.rotation_tiered_tests
            and cfg.engine == 'csharp' and cfg.full_card_pool is False)):
        raise ValueError("Native 80 training requires a C32 rotation with the full pool disabled")
    if type(balance) is not bool or (balance and not cfg.downfall_rotation):
        raise ValueError('Start exposure adjustment requires rotation')
    robust = getattr(cfg, "rotation_robust_value", False)
    if type(robust) is not bool:
        raise ValueError("rotation_robust_value must be boolean")
    if robust and (not cfg.downfall_rotation or not cfg.model.value_hl or not cfg.model.hl_detach
                   or cfg.hl_start is not None or cfg.ppg_every or cfg.model.hl_min != -2.5 or cfg.model.hl_max != 8.0):
        raise ValueError("Guarded rotation requires the trained, detached distributional baseline and no PPG")
    validate_prior(cfg)
    validate_card_step(cfg)
    validate_focus(cfg)
    validate_transfer(cfg)
    tiered = getattr(cfg, 'rotation_tiered_tests', False)
    if (type(tiered) is not bool or tiered and (
            not cfg.downfall_rotation or cfg.eval_runs or not 0. < cfg.ema_decay < 1.
            or cfg.sf_adam or cfg.sf_muon or cfg.ppg_every or cfg.run_fraction >= 1.
            or not cfg.downfall_combat_bank or not cfg.eval_use_ema or not cfg.eval_merge_equiv
            or cfg.log_every != 1)):
        raise ValueError("Tiered assessment requires a normal rotating EMA run with logged PPO groups")
    if not cfg.downfall_rotation:
        return
    if (not cfg.downfall_full_run or cfg.character != FORESTCRAFT_ID
            or cfg.rolling_archetypes or cfg.shadowverse_boss_curriculum or cfg.train_bonus_hp
            or cfg.fixed_boss_hands or cfg.skip_easy or cfg.eval_runs or cfg.active_archetypes
            or cfg.archetype_queue or not cfg.nostalgic_cards or cfg.full_card_pool is native80
            or type(cfg.full_card_pool) is not bool
            or cfg.run_start_probs != [1, 0, 0] or cfg.run_group != 1 or cfg.stop_on_archetype_mastery):
        raise ValueError("Rotation needs native full climbs, a clean schedule and separate frozen evaluation")
    if Path(cfg.run_dir, 'archetypes_state.json').exists():
        raise ValueError("Use a fresh rotation run directory without the legacy archetype curriculum")


def check_trajectory(item, rank, seed, *, balance_starts=False, native80=False):
    if type(balance_starts) is not bool:
        raise ValueError('Bad trajectory start mode')
    resolver = start_schedule(balance_starts, native80)
    r = item.get('rotation')
    ids = item.get('run_archetypes')
    if (not isinstance(r, dict) or set(r) != {'start', 'draw', 'combination', 'checksum'}
            or type(r['draw']) is not int or r['draw'] < 0
            or type(r['start']) is not int or r['start'] > item['version']
            or type(r['combination']) is not int or r['combination'] != combination_id(ids)):
        raise ValueError("Invalid rotation metadata")
    cycle, j = divmod(r['draw'], len(COMBINATIONS))
    idx = resolver(seed, rank, r['start'], cycle)[j]
    if idx != r['combination'] or tuple(ids) != COMBINATIONS[idx]:
        raise ValueError("Incorrect rotation schedule or ID order")
    # A failed run that got stuck before the first map still counts as a loss.
    if r['checksum'] is None and (item.get('segment') or (item.get('stuck') and not item.get('win'))):
        return
    if not isinstance(r['checksum'], str) or not re.fullmatch('[0-9a-fA-F]{64}', r['checksum']):
        raise ValueError("Missing native pool receipt")


def track_menu(t, o, action, behavior, groups=None):
    """Record public menu IDs for credit analysis. The actor never reads them when choosing actions."""
    from sts2env.protocol import DecisionKind as D, TokenKind
    if o.num_actions <= 1 or o.decision not in (D.CARD_REWARD, D.SHOP, D.EVENT, D.REST_SITE,
                                               D.MAP, D.REWARDS, D.CARD_SELECT):
        return
    ids = []
    for kind, a, b, vid, _ in o.cand_ints.tolist():
        j = b if o.decision == D.MAP else a
        aux = 0
        if 0 <= j < len(o.tok_ints):
            row = o.tok_ints[j]
            if row[0] in (TokenKind.ORACLE, TokenKind.FUTURE_CONTENT):
                return
            if not vid or o.decision == D.MAP:
                vid = int(row[1])
            if o.decision == D.EVENT:
                aux = int(row[4])
        ids.append([kind, vid, aux])
    # Store categorical masses on the chosen behavior distribution, including skip.
    probabilities = [round(float(p), 6) for p in behavior]
    if groups is not None and o.decision == D.CARD_SELECT:
        picker_receipt(t, o, action, behavior, groups, len(t.spec['menus']))
    t.spec['menus'].append([o.act, o.floor, o.hp, o.max_hp, o.gold, int(o.decision), action, ids, probabilities])

# A few out-of-distribution attachments can make the private scalar head
# predict thousands of points on games whose entire score is around 3.5.
# Keep the public policy and engine unchanged. Use the trained bounded
# distributional baseline for these frames only, before computing GAE.
CRITIC_RULE = "rotation-hl-fallback-v1"


def baseline_in_support(values, lower, upper):
    return (values >= lower) & (values <= upper)


def guarded_baseline(values, logits, centers, lower, upper):
    import torch
    estimate = logits.float().softmax(-1) @ centers.float()
    valid = baseline_in_support(values, lower, upper)
    # Preserve non-finite results to let the normal training guards report them.
    return torch.where(valid | ~torch.isfinite(values), values, estimate.to(values.dtype))


def square_log_tail(error, cutoff):
    """Squared loss on [-cutoff, cutoff], continuous log tail with derivative 2c²/e."""
    import torch
    if cutoff <= 0:
        raise ValueError("Expected a positive cutoff")
    mag = error.abs()
    z = (mag / cutoff).clamp(min=1)
    return torch.where(mag <= cutoff, torch.where(mag <= cutoff, error, 0.).square(),
                       (cutoff * cutoff) * (1 + 2 * z.log()))


def soft_tail(nonnegative_loss, cutoff):
    """Identity up to the cutoff. Reduce leverage of extremely implausible predictions."""
    import torch
    if cutoff <= 0:
        raise ValueError("Expected a positive cutoff")
    z = (nonnegative_loss / cutoff).clamp(min=1)
    return torch.where(nonnegative_loss <= cutoff, nonnegative_loss, cutoff * (1 + z.log()))


def validate_prior(cfg):
    """A learner-only prior on the public family tags. Disabled for legacy runs."""
    neutral = getattr(cfg, 'rotation_neutral_mentor', False)
    amount = getattr(cfg, 'rotation_tag_pull', 0.)
    stop = getattr(cfg, 'rotation_tag_until', 0)
    fade = getattr(cfg, 'rotation_tag_fade', 0)
    if type(neutral) is not bool or type(amount) not in (int, float) or not 0 <= amount < 1.:
        raise ValueError("Family prior expects a boolean and a coefficient in [0,1)")
    if type(stop) is not int or type(fade) is not int or not 0 <= fade <= stop or stop < 0:
        raise ValueError("Invalid fade schedule for the family prior")
    if bool(amount) != bool(stop) or (amount and fade == 0):
        raise ValueError("Use a finite positive decay window together with a nonzero tag pull")
    if not (neutral or amount):
        return
    if (not cfg.downfall_rotation or not cfg.rotation_robust_value or not cfg.downfall_full_run
            or cfg.sf_muon or cfg.sf_adam or cfg.ppg_every or cfg.eval_runs or cfg.run_group != 1):
        raise ValueError("Family prior requires ordinary, balanced rotation training")
    if neutral and not (cfg.downfall_mentor and cfg.downfall_mentor_sha256 and cfg.downfall_mentor_macro > 0.):
        raise ValueError("Neutral reference requires a frozen Downfall mentor")


def family_tags(vocab):
    from .archetypes import FORESTCRAFT_INITIAL_4
    if tuple(FORESTCRAFT_INITIAL_4) != FAMILIES[:4] or len(FAMILIES) != 10:
        raise ValueError("Unexpected Forestcraft archetype order")
    tags = ['ARCHETYPE:FORESTCRAFT_CARD_POOL.' + name for name in FAMILIES]
    if any(vocab.count(k) != 1 for k in tags):
        raise ValueError("Missing or ambiguous Forestcraft archetype token")
    return [vocab.index(k) for k in tags]


class FamilyPrior:
    """Shrink the tag rows after an accepted PPO update. Their current initial-four mean is preserved.

    Unused tag rows start far from the active sum seen by the old policy. A temporary
    proximal step repairs this mismatch without changing optimizer buffers, shared
    attention/heads, or the observation protocol. EMA follows its usual update.
    """
    def __init__(self, cfg, vocab, net, mentor, version):
        import torch
        validate_prior(cfg)
        if not (cfg.rotation_neutral_mentor or cfg.rotation_tag_pull):
            raise ValueError("Unexpected disabled prior")
        self.param = net.id_emb.weight
        rows = family_tags(vocab)
        if (not self.param.requires_grad or self.param.ndim != 2 or self.param.dtype != torch.float32
                or min(rows) <= 0 or max(rows) >= self.param.size(0)):
            raise ValueError("Expected trainable family rows")
        self.ids = torch.tensor(rows, dtype=torch.long, device=self.param.device)
        self.amount = float(cfg.rotation_tag_pull)
        self.stop = cfg.rotation_tag_until
        self.fade = cfg.rotation_tag_fade
        self.mentor_shift = None
        if not cfg.rotation_neutral_mentor:
            return
        if mentor is None:
            if cfg.downfall_mentor_until == 0 or version < cfg.downfall_mentor_until:
                raise ValueError("Missing active mentor")
            return
        source = mentor.id_emb.weight
        if (mentor.training or source.requires_grad or source.data_ptr() == self.param.data_ptr()
                or source.shape != self.param.shape or source.dtype != self.param.dtype
                or source.device != self.param.device):
            raise ValueError("Expected a distinct frozen reference")
        with torch.no_grad():
            before = source.index_select(0, self.ids)
            target = before[:4].mean(0, keepdim=True).expand_as(before)
            if not torch.isfinite(before).all():
                raise ValueError("Non-finite reference tags")
            self.mentor_shift = float((before - target).norm())
            source.index_copy_(0, self.ids, target)

    def step(self, version, accepted):
        import torch
        if type(version) is not int or version < 0 or type(accepted) is not bool:
            raise ValueError("Expected a published version and an acceptance flag")
        rate = self.amount * min(1., (self.stop - version) / self.fade) if accepted and version < self.stop else 0.
        result = dict(accepted=accepted, pull=rate, mentor_shift=self.mentor_shift)
        if not rate:
            return result
        with torch.no_grad():
            before = self.param.index_select(0, self.ids)
            center = before[:4].mean(0, keepdim=True)
            after = before.lerp(center, rate)
            self.param.index_copy_(0, self.ids, after)
            metrics = torch.stack(((before - center).norm(), (after - center).norm(),
                                   (after[:4].mean(0) - center[0]).norm())).tolist()
            result.update(distance=metrics[0], after=metrics[1], drift=metrics[2])
        return result


def validate_card_step(cfg):
    names = getattr(cfg, 'rotation_new_cards', [])
    scale = getattr(cfg, 'rotation_card_lr', 1.)
    end = getattr(cfg, 'rotation_card_until', 0)
    fade = getattr(cfg, 'rotation_card_fade', 0)
    if (type(names) is not list or len(names) > 192
            or any(type(x) is not str or not re.fullmatch(r'CARD\.SHADOWVERSEBYDMOD_CARD_[A-Z_0-9]+', x) for x in names)
            or len(set(names)) != len(names)):
        raise ValueError("Expected distinct public Forestcraft card names")
    if (type(scale) not in (int, float) or not 1 <= scale <= 16.
            or type(end) is not int or type(fade) is not int or not 0 <= fade <= end
            or bool(names) != bool(scale > 1.) or bool(names) != bool(end) or bool(names) != bool(fade)):
        raise ValueError("Expected a finite acceleration and decay window for card embeddings")
    if not names:
        return
    if (not cfg.downfall_rotation or not cfg.rotation_robust_value or not cfg.downfall_full_run
            or cfg.sf_adam or cfg.sf_muon or cfg.ppg_every or cfg.eval_runs or cfg.model.d != 256
            or cfg.value_warmup_until or cfg.weight_decay or cfg.optimizer != 'muon' or cfg.deck_shaping):
        raise ValueError("Targeted step sizes require the standard rotation learner")


class CardStep:
    """Scale just the Adam parameter step, leaving moments and the shared trunk intact.

    Scaling a gradient before Adam tends to cancel in the second moment. Work
    with the actual parameter difference after a guarded step. Bound the extra
    change per vector and keep all other token rows bit-identical.
    """
    EXTRA_CAP = .025

    def __init__(self, cfg, vocab, net, opt):
        import torch
        validate_card_step(cfg)
        if not cfg.rotation_new_cards:
            raise ValueError("Missing new card names")
        index = {s:i for i, s in enumerate(vocab)}
        if len(index) != len(vocab) or not all(k in index for k in cfg.rotation_new_cards):
            raise ValueError("Missing or ambiguous card in the active vocabulary")
        ids = [index[k] for k in cfg.rotation_new_cards]
        self.param = net.id_emb.weight
        if (not self.param.requires_grad or self.param.dtype != torch.float32 or self.param.ndim != 2
                or min(ids) <= 0 or max(ids) >= self.param.size(0)
                or sum(p is self.param for group in opt.param_groups for p in group['params']) != 1
                or not hasattr(opt, 'muon') or any(p is self.param for p in opt.muon.params)):
            raise ValueError("The primary token table must be updated by Adam only")
        self.ids = torch.tensor(ids, dtype=torch.long, device=self.param.device)
        self.end, self.fade = cfg.rotation_card_until, cfg.rotation_card_fade
        self.extra = float(cfg.rotation_card_lr) - 1.
        self.factor = None
        self.stats = None

    def begin(self, version):
        if type(version) is not int or version < 0 or self.factor is not None:
            raise ValueError("Invalid rotation update boundary")
        self.factor = self.extra * max(0., min(1., (self.end - version) / self.fade))
        self.stats = []

    def before(self):
        if self.factor is None:
            raise ValueError("No active update")
        return self.param.detach().index_select(0, self.ids) if self.factor else None

    def after(self, old, bad):
        import torch
        if self.factor is None:
            raise ValueError("No active update")
        if not self.factor:
            return
        with torch.no_grad():
            now = self.param.index_select(0, self.ids)
            move = now - old
            norm = move.norm(dim=1, keepdim=True)
            extra = (self.EXTRA_CAP / norm.clamp_min(1.e-12)).clamp_max(self.factor)
            valid = (bad == 0) & torch.isfinite(move).all()
            diff = torch.where(valid, move * extra, torch.zeros_like(move))
            self.param.index_copy_(0, self.ids, now + diff)
            self.stats.append(torch.stack([valid.float(), (extra < self.factor).sum().float(),
                                           norm.nan_to_num().amax(), diff.norm(dim=1).amax(),
                                           diff.square().sum()]))

    def finish(self):
        import torch
        if self.factor is None:
            raise ValueError("No active update")
        data = dict(rows=len(self.ids), scale=1. + self.factor, attempts=len(self.stats))
        if self.stats:
            v = torch.stack(self.stats)
            accepted, clips, base, added, squared = torch.stack(
                [v[:, 0].sum(), v[:, 1].sum(), v[:, 2].amax(), v[:, 3].amax(), v[:, 4].sum()]).tolist()
            data.update(accepted=int(accepted), capped_rows=int(clips), base_max=base, extra_max=added,
                        rms_added=(squared / max(1, accepted * len(self.ids)))**.5)
        self.factor, self.stats = None, None
        return data


ASSESSMENT_RULE = 'forestcraft-rotation-tiers-v1'


def tier_request(count, *, final=False):
    """Counts are effective PPO publications, relative to activation of rotation."""
    if type(count) is not int or count < 0 or type(final) is not bool:
        raise ValueError("Expected a nonnegative effective update count")
    if not count or count % (100 if count <= 37000 else 250):
        if final:
            raise ValueError("Only a passing stage can trigger acceptance")
        return None
    if final and count % 500:
        raise ValueError("No acceptance after a daily assessment")
    tier, repeats = (('accept', 20) if final else
                     ('stage', 5) if count % 500 == 0 else ('daily', 1))
    return dict(rule=ASSESSMENT_RULE, updates=count, tier=tier, cycles=repeats, name=f'{tier}{count:04d}',
                games=210 * repeats, per_family=84 * repeats)


def tier_at_start(blob, stage, run_dir):
    """Read a persisted count, or verify that EVERY legacy rotation batch succeeded."""
    anchor, current = stage['rotation_version'], blob['version']
    if (type(anchor) is not int or type(current) is not int or current < anchor
            or stage['rotation'] != RULE or stage['kind'] != 'downfall_run'):
        raise ValueError("Invalid rotation lineage")
    if 'rotation_effective' in blob:
        value = blob['rotation_effective']
        if (blob.get('rotation_assessment') != ASSESSMENT_RULE or type(value) is not int
                or not 0 <= value <= current - anchor):
            raise ValueError("Invalid cumulative rotation count")
        return value
    if anchor == current:
        return 0
    seen, total = anchor, stage['rotation_steps']
    with (Path(run_dir) / 'log.jsonl').open('rb') as f:
        for line in f:
            row = json.loads(line)
            if row['version'] <= anchor:
                continue
            if row['version'] > current:
                break
            if (row['version'] != seen + 1 or row['total_steps'] <= total or row['epochs'] < 1
                    or row['nan_skipped'] != 0 or row['rotation']['rule'] != RULE):
                raise ValueError("Ambiguous historical PPO counter")
            seen, total = row['version'], row['total_steps']
    if (seen, total) != (current, blob['total_steps']):
        raise ValueError("Incomplete rotation log prefix")
    return current - anchor


def advance_tier(count, rows, epochs, groups, skipped):
    if (any(type(k) is not int or k < 0 for k in (count, rows, epochs, groups, skipped))
            or skipped > groups or (groups > 0 and (not rows or not epochs))):
        raise ValueError("Invalid accepted PPO groups")
    active = groups > skipped
    return count + int(active), tier_request(count + 1) if active else None


def freeze_tier(directory, request, version, steps, state, ema, anchor):
    """Atomically expose the exact current EMA. No new random draws, no learner pause for evaluation."""
    import hashlib
    import tempfile
    import torch
    if (request != tier_request(request['updates']) or type(anchor) is not int
            or version - anchor < request['updates'] or not state or not ema
            or set(state) - set(ema) != {'hl_beta'} or not set(ema) <= set(state)):
        raise ValueError("Inconsistent EMA snapshot or tier")
    parent = Path(directory) / 'tiered'
    parent.mkdir(exist_ok=True, mode=0o700)
    name = f"emaR{request['updates']:04d}"
    folder = parent / name
    if folder.exists():
        raise FileExistsError(f"Unconsumed duplicate milestone {name}")
    chosen = {}
    for k, t in state.items():
        value = ema.get(k, t)
        if value.shape != t.shape or not torch.is_floating_point(value):
            raise ValueError(f"Bad EMA tensor {k}")
        tensor = value.detach().to(dtype=t.dtype, device='cpu', copy=True).contiguous()
        if not torch.isfinite(tensor).all():
            raise FloatingPointError(f"Non-finite EMA tensor {k}")
        chosen[k] = tensor
    with tempfile.TemporaryDirectory(prefix='.freeze-', dir=parent) as temporary:
        tmp = Path(temporary)
        f = tmp / 'frozen.pt'
        with f.open('xb') as stream:
            torch.save(chosen, stream)
        with f.open('rb') as stream:
            digest = hashlib.file_digest(stream, 'sha256').hexdigest()
        check = torch.load(f, weights_only=True, map_location='cpu', mmap=True)
        if (check.keys() != chosen.keys() or
                not all(t.dtype == check[k].dtype and torch.equal(t, check[k]) for k, t in chosen.items())):
            raise ValueError("Serialized EMA differs from current publication")
        report = dict(version=version, steps=steps, anchor=anchor, kind='ema', pull=0., name=name,
                      sha256=digest, request=request, counts=dict(ema=len(ema), state=len(state)))
        with (tmp / 'freeze.json').open('x') as s:
            json.dump(report, s, allow_nan=False, indent=2)
        tmp.rename(folder)
    return report


def validate_focus(cfg):
    """Training-only modifiers with no action substitutions or inference fields."""
    x = getattr(cfg, 'rotation_focus', [])
    if type(x) is not list:
        raise ValueError("Expected a rotation focus list")
    if not x:
        return
    if (len(x) != 4 or not all(type(v) in (int, float) for v in x)
            or not 1. <= x[0] <= 3. or not 0. <= x[1] <= 1.
            or not .5 <= x[2] < cfg.macro_lam < cfg.downfall_early_macro_lam <= 1.
            or not 0. <= x[3] <= .8):
        raise ValueError("Expected card policy and reference multipliers, short lambda and blending weight")
    if (not cfg.downfall_rotation or not cfg.rotation_new_cards or not cfg.rotation_robust_value
            or not cfg.macro_cross_segment or not cfg.macro_choice_trace or cfg.macro_seg_adv
            or cfg.macro_only_pi or cfg.combat_only_pi or cfg.macro_greedy or cfg.gamma != 1.
            or not cfg.downfall_mentor or cfg.downfall_mentor_combat <= 0 or cfg.downfall_mentor_macro <= 0):
        raise ValueError("Focus requires full rotation with deferred choices and an initial reference")


def card_options(data, vocabulary, names, eligible):
    """Mark entire menus, never selected actions. Include cards played, upgraded or bought.

    Only public card tokens directly addressed by legal choices count. A card
    in the deck, an enemy's hand or a future reward cannot change the weight.
    """
    import numpy as np
    from sts2env.protocol import TokenKind
    lookup = np.zeros(len(vocabulary), dtype=bool)
    named = set(names)
    ids = [j for j, key in enumerate(vocabulary) if key in named]
    if len(ids) != len(names) or not ids or min(ids) == 0:
        raise ValueError("Invalid card vocabulary for focus")
    lookup[ids] = True
    sizes = np.diff(data.cand_off)
    if sizes.shape != eligible.shape or not (sizes >= 1).all():
        raise ValueError("Invalid menu boundaries")
    src = data.cand_ints[:, 1]
    starts = np.repeat(data.tok_off[:-1], sizes)
    present = src >= 0
    if np.any(src[present] >= np.repeat(np.diff(data.tok_off), sizes)[present]):
        raise ValueError("Card option refers to another observation")
    # Non-card candidates need no vocabulary lookup.
    at = starts + np.maximum(src, 0)
    present &= data.tok_ints[at, 0] == TokenKind.CARD
    vid = data.tok_ints[at[present], 1]
    if np.any((vid < 0) | (vid >= len(lookup))):
        raise ValueError("Unknown public card ID")
    present[present] = lookup[vid]
    return eligible & (sizes > 1) & np.logical_or.reduceat(present, data.cand_off[:-1])


def mix_build_credit(trajs, advantages, eligible, decisions, short_lambda, weight, gae_macro):
    """Blend a second GAE of the very same sampled run into policy gradients only.

    Only apply to deck building with real choices. Rescale separately by
    decision kind and act so a noisier late game cannot suppress early credit.
    Small cells use the long trace. The value regression targets, rewards,
    selected actions and behavior probabilities are unchanged.
    """
    import numpy as np
    from sts2env.protocol import DecisionKind as D
    n = len(advantages)
    if eligible.shape != (n,) or decisions.shape != (n,):
        raise ValueError("Mismatched policy masks")
    short = np.zeros_like(advantages)
    act = np.full(n, -1, dtype=np.int32)
    start = 0
    count = 0
    for t in trajs:
        end = start + t['len']
        if (t.get('deferred') and t['macro_outcome'] in ('win', 'loss', 'stuck')
                and not t['forced'].any() and not t['boot'] and end > start
                and t['ragged'].header[0, 13] == 0):
            if not t['macro'].all():
                raise ValueError("Expected deferred macro trajectory")
            ragged = t['ragged']
            xs = short[start:end]
            gae_macro(t['values'], t['rewards'], t['macro'], short_lambda, xs,
                      np.empty_like(xs), cand_off=ragged.cand_off)
            act[start:end] = ragged.header[:, 6]
            count += 1
        start = end
    if start != n:
        raise ValueError("Inconsistent trajectory length in rotation")
    result = dict(complete=count, rows=0, reversed=0, cells={})
    for d in (D.CARD_REWARD, D.SHOP):
        multi = eligible & (decisions == d)
        for k in range(3):
            select = np.flatnonzero(multi & (act == k))
            if len(select) < 24:
                continue
            before = advantages[select].astype(np.float64)
            score = short[select].astype(np.float64)
            if not (np.isfinite(score).all() and np.isfinite(before).all()):
                raise ValueError("Nonfinite build credit")
            sd, std = score.std(), before.std()
            if min(sd, std) < 1.e-4:
                continue
            xs = (score - score.mean()) / sd
            xl = (before - before.mean()) / std
            combined = (1. - weight) * xl + weight * xs
            if combined.std() < .5:
                continue
            after = before.mean() + std * (combined / combined.std())
            if weight:
                advantages[select] = after
            result['rows'] += len(select)
            rev = int((before * after < 0.).sum())
            result['reversed'] += rev
            result['cells'][f'{d.name}{k}'] = dict(
                n=len(select), short_std=float(sd), old_std=float(std),
                corr=float((xl * xs).mean()), reversed=rev)
    return result


def validate_transfer(cfg):
    """A single whole-run action head for both sources, with two value objectives."""
    share = getattr(cfg, "rotation_share_practice", False)
    weights = getattr(cfg, "rotation_pool_weights", [])
    if type(share) is not bool or type(weights) is not list:
        raise ValueError("Expected a boolean and a list of rotation pool weights")
    if weights and (len(weights) != 2 or not all(type(v) in (float, int) and 1. <= v <= 3. for v in weights)
                    or weights[1] > weights[0]):
        raise ValueError("Expected two non-increasing weights between 1 and 3")
    if not share and not weights:
        return
    if not (cfg.downfall_rotation and cfg.rotation_robust_value and cfg.downfall_full_run
            and cfg.rotation_tiered_tests and cfg.downfall_split_combat_adv and cfg.model.n_modes >= 2
            and not cfg.model.recycle and not cfg.learner_compile and not cfg.bridge_port
            and 0. < cfg.run_fraction < 1. and cfg.downfall_combat_bank and not cfg.run_replay_frac
            and not cfg.combat_greedy and not cfg.macro_greedy and cfg.macro_cross_segment
            and not cfg.macro_only_pi and not cfg.combat_only_pi and not cfg.search_kl_coef):
        raise ValueError("Practice transfer requires standard independent PPO tasks and local actors")


def set_action_context(net, cfg):
    # No additional weights or persistent state. The assessment process uses the original model.
    net.rotation_share_practice = bool(getattr(cfg, "rotation_share_practice", False))
    return net


@lru_cache(maxsize=210)
def pool_class(group):
    """Classify a public four-family draw by overlap with the four training families."""
    ids = COMBINATIONS[group]
    if "utopia" in ids:
        return 2
    known = sum(x in FAMILIES[:4] for x in ids)
    return 0 if known < 2 else 1 if known == 2 else 2


def balance_pools(trajs, valid, macro, policy_weight, factors):
    """Balance run decisions by assigned pool before looking at actions, targets or outcomes.

    Keep total actor loss weight within each of the combat and noncombat
    populations fixed. No change to the practice critic or the practice PPO weight.
    """
    import numpy as np
    n = len(policy_weight)
    if valid.shape != (n,) or macro.shape != (n,) or valid.dtype != bool or macro.dtype != bool:
        raise ValueError("Invalid rotation reweighting masks")
    bucket = np.full(n, 3, np.int8)
    pos = 0
    for t in trajs:
        size = t['len']
        if t['mode'] == 1:
            group = combination_id(t.get('run_archetypes'))
            bucket[pos:pos + size] = pool_class(group)
        elif t['mode'] != 0:
            raise ValueError("Unexpected mode")
        pos += size
    if pos != n:
        raise ValueError("Unexpected batch length")
    levels = [*factors, 1.]
    stats = dict(factors=factors, practice=int(np.count_nonzero(valid & (bucket == 3))))
    for key, mask in (('combat', ~macro), ('macro', macro)):
        use = np.flatnonzero(valid & mask & (bucket != 3))
        cls = bucket[use]
        counts = np.bincount(cls, minlength=3)
        old = policy_weight[use].astype(np.float64)
        base = np.bincount(cls, weights=old, minlength=3)
        if use.size:
            if not (np.isfinite(old) & (old > 0)).all():
                raise ValueError("Invalid PPO weight in rotation")
            adjusted = old * np.take(levels, cls)
            if (counts > 0).sum() > 1:
                policy_weight[use] = adjusted * (old.sum() / adjusted.sum())
        after = np.bincount(cls, weights=policy_weight[use], minlength=3)
        if not np.isclose(after.sum(), base.sum(), atol=1.e-5, rtol=1.e-6):
            raise ValueError("Rotation policy weight drift")
        stats[key] = dict(n=counts.tolist(), before=base.tolist(), after=after.tolist())
    return stats


def exposure_groups(trajs, macro):
    """Run cohorts by assigned pool. Keep practice and deferred macro rows distinct."""
    import numpy as np
    groups = []
    for item in trajs:
        if item['mode'] == 1:
            families = COMBINATIONS[combination_id(item['run_archetypes'])]
            groups.append(1 + int('utopia' in families))
        elif item['mode'] == 0:
            groups.append(0)
        else:
            raise ValueError('Unexpected training mode')
    rows = np.repeat(np.asarray(groups, dtype=np.int64), [t['len'] for t in trajs])
    if rows.shape != macro.shape or macro.dtype != bool:
        raise ValueError('Invalid exposure alignment')
    rows[(rows != 0) & macro] += 2
    return rows


class GradientExposure:
    """Read first-pass gradients on sparse updates, without a second backward.

    The derivative at the decision embedding output equals the derivative at
    the shared input before the two mode additions. The distinct critic input
    g receives scalar and combat-auxiliary derivatives, with HL detached.
    These are sums of per-row L2 norms, not parameter gradients. No global
    or parameter hooks, random draws, changes to gradients or optimizer steps.
    """
    cohorts = ('practice', 'combat_other', 'combat_utopia', 'macro_other', 'macro_utopia')
    fields = ('n', 'aux_n', 'policy_weight', 'scalar', 'hl', 'aux', 'critic', 'policy', 'shared')

    def __init__(self, device):
        import torch
        self.table = torch.zeros(len(self.cohorts), len(self.fields), device=device)
        self.skipped = 0
        self.pending = {}

    def forward(self, net, fwd, batch):
        values = self.pending = {}

        def observe(name, tensor):
            def save(grad):
                values[name] = grad.detach()
            if tensor.requires_grad:
                tensor.register_hook(save)

        def capture(module, args, result):
            observe('shared', result)

        handle = net.dec_emb.register_forward_hook(capture)
        try:
            out = fwd(batch)
        finally:
            handle.remove()
        extra = out[3]
        for name, key in (('critic', 'g'), ('scalar', 'v_scalar'), ('hl', 'hl_logits'), ('aux', 'aux')):
            observe(name, extra[key])
        return out

    def collect(self, batch):
        import torch
        grads, self.pending = self.pending, {}
        if set(grads) != {'critic', 'scalar', 'hl', 'aux', 'shared'}:
            self.skipped += 1
            return
        with torch.no_grad():
            ix = batch['exposure_bucket']
            grads['policy'] = grads['shared'].float() - grads['critic'].float()
            n = len(ix)
            norms = [grads[k].float().reshape(n, -1).norm(dim=1) for k in self.fields[3:]]
            ones = torch.ones_like(batch['ppo_w'])
            rows = torch.stack([ones, batch['aux_m'], batch['ppo_w'], *norms], dim=1)
            groups = ix[None, :, None] == torch.arange(len(self.cohorts), device=ix.device)[:, None, None]
            self.table.add_(torch.where(groups, rows[None, :, :], 0.).sum(dim=1))

    def report(self, expected):
        import math
        result = self.table.tolist()
        rows = sum(row[0] for row in result)
        if not all(math.isfinite(v) for row in result for v in row):
            return dict(valid=False, reason='nonfinite')
        return dict(valid=(not self.skipped and rows == expected), skipped=self.skipped,
                    fields=self.fields, totals=dict(zip(self.cohorts, result)))



"""Fixed 1.7.0 Beelzebub quest evidence, shared by the simulator clients and grader."""
BEELZEBUB = 'SHADOWVERSEBYDMOD_ENCOUNTER_BEELZEBUB_ENCOUNTER'
FLAGS = ('Board', 'Broken', 'Demand', 'Forged', 'Proof', 'Entered', 'Met', 'Killed')
MASKS = ('Seals', 'Tributes')
EMPTY = dict.fromkeys(FLAGS, False) | dict.fromkeys(MASKS, 0) | {'Pact': 0}


def require_quest(condition, issue):
    if not condition:
        raise ValueError('Beelzebub evidence: '+issue)


def observe_quest(current, frame, *, reset=False, required=False):
    """Only accept a fresh, monotone v1 quest on each physical run."""
    if frame is None:
        require_quest(not reset and not required and current is not None, 'missing state')
        return current
    q = frame
    require_quest(type(q) is dict and q.keys() == EMPTY.keys(), 'milestone fields')
    require_quest(all(type(q[k]) is bool for k in FLAGS), 'non-boolean flag')
    require_quest(all(type(q[k]) is int and 0 <= q[k] <= 7 for k in MASKS), 'mask')
    require_quest(type(q['Pact']) is int and q['Pact'] in (0, 1, 2, 4), 'first victory pact')
    if reset:
        require_quest(current is None and q == EMPTY, 'dirty start')
    elif current is not None:
        require_quest(all(not current[k] or q[k] for k in FLAGS), 'regressed milestone')
        require_quest(all(current[k] & q[k] == current[k] for k in MASKS), 'regressed mask')
        require_quest(not current['Pact'] or q['Pact'] == current['Pact'], 'changed pact')
    require_quest(not q['Seals'] or q['Board'], 'seals without board')
    require_quest(not (q['Tributes'] & 2) or (q['Demand'] and not q['Broken']), 'demand offering')
    ready = q['Board'] and q['Seals'] == q['Tributes'] == 7 and q['Demand'] and not q['Broken']
    require_quest(not q['Forged'] or ready, 'forged without six requirements')
    require_quest(not q['Proof'] or q['Forged'], 'proof without forge')
    require_quest(not q['Pact'] or q['Proof'], 'pact without proof')
    require_quest(not q['Entered'] or q['Pact'] in (1, 2), 'entered without acceptance')
    require_quest(not q['Met'] or q['Entered'], 'incorrect encounter')
    require_quest(not q['Killed'] or q['Met'], 'unobserved death')
    return q


def quest_result(q, outcomes, victory, stuck):
    """The four scheduled bosses and the hidden boss have separate numerators."""
    observe_quest(None, q, required=True)
    require_quest(type(victory) is type(stuck) is bool and not (victory and stuck), 'terminal')
    require_quest(len(outcomes) <= 4 and all(x is None or type(x) is bool for x in outcomes), 'four bosses')
    four = len(outcomes) == 4 and all(x is True for x in outcomes)
    require_quest(not victory or four, 'invalid tower victory')
    require_quest(not q['Met'] or four, 'missing preceding victory')
    require_quest(stuck or not q['Killed'] or victory, 'incomplete terminal')
    require_quest(stuck or not q['Met'] or not victory or q['Killed'], 'final death missing')
    return dict(four=bool(four and not stuck), met=q['Met'],
                killed=bool(q['Killed'] and victory and not stuck))


def meets_king_target(wins, games):
    require_quest(type(games) is type(wins) is int and 0 <= wins <= games and games > 0, 'counts')
    return 20*wins >= 13*games


def quest_credit(q):
    if not q or q['Broken']:
        return 0.
    return (.05 * q['Seals'].bit_count() + .1 * q['Tributes'].bit_count()
            + .15 * q['Forged'] + .15 * q['Met'])


def picker_receipt(t, o, action, probs, groups, index):
    # Link back to the immutable ordinary menu. Report masses on *classes*,
    # not on physical duplicate slots. The amount is the stack delta.
    import numpy as np
    from sts2env.protocol import ActionKind, Zone
    ci = o.cand_ints
    mark = (ci[:,0] == ActionKind.SELECT_CARD) & (ci[:,4] != 0)
    if not np.any(mark):
        return
    purposes = set(int(x) for x in ci[mark,4])
    if len(purposes) != 1 or not purposes <= {1,2,3}:
        raise ValueError("Mixed candidate purposes")
    purpose = purposes.pop()
    sources = ci[mark,1]
    if np.any(sources < 0) or not np.all(o.tok_ints[sources,2] == Zone.DECK):
        raise ValueError("Expected a linked deck target")
    effect = amount = 0
    if purpose == 1:
        after = ci[mark,2]
        if np.any(after < 0):
            raise ValueError("Missing linked enchantment preview")
        ids = np.unique(o.tok_ints[after,4])
        amounts = np.unique(o.tok_feats[after,13] - o.tok_feats[sources,13])
        if len(ids) != 1 or len(amounts) != 1 or ids[0] <= 0 or amounts[0] <= 0:
            raise ValueError("Inconsistent enchantment offer")
        effect, amount = int(ids[0]), float(amounts[0])
    if len(groups) != len(probs) or not np.isclose(sum(probs), 1., atol=2.e-6):
        raise ValueError("Bad selection probability")
    masses = np.bincount(groups, weights=probs)
    group, best = int(groups[action]), int(masses.argmax())
    def card(slot):
        return int(o.tok_ints[ci[slot,1],1]) if mark[slot] else 0
    first = int(np.flatnonzero(groups == best)[0])
    scores = [round(float(masses[k]), 8) for k in (best,group)]
    t.pickers35.append([index, purpose, effect, amount, card(action), card(first),
                        int(np.unique(groups).size), int(group != best), *scores])


def check_receipts35(item):
    q = item["beelzebub"]
    result = quest_result(q, item["fought_boss_results"], item["win"], item["stuck"])
    if item["quest_result"] != result:
        raise ValueError("Wrong quest terminal receipt")
    last = -1
    for index, purpose, effect, amount, taken, top, n, other, peak, p in item["pickers35"]:
        if not (last < index < len(item["menus"])):
            raise ValueError("Invalid linked deck menu")
        menu = item["menus"][index]
        if not (menu[5] == 2 and purpose in (1,2,3) and (purpose == 1) == (effect > 0 and amount > 0)
                and 1 <= n <= len(menu[7]) and other in (0,1)
                and 0 <= p <= peak <= 1.00001 and peak*n >= .99999
                and (other or p == peak) and min(taken,top) >= 0):
            raise ValueError("Invalid picker receipt")
        last = index
    return result


def quest_metrics35(rows):
    return {**{k:sum(row[k] for row in rows) for k in ('four','met','killed')},
            **{k:sum(row['beelzebub'][k] for row in rows)
               for k in ('Board','Broken','Demand','Forged','Proof','Entered')},
            **{k:[sum(bool(row['beelzebub'][k] & bit) for row in rows)
                  for bit in (1,2,4)] for k in MASKS}}
