"""Training-only targets from the original native Downfall run segments.

No model imports, simulation, extra rollout, or sampling. The terminal join is
the same as in the earlier paired PPO experiment. The hand target uses only
an actually observed next turn, independently of macro release.
"""
from __future__ import annotations

import hashlib
import re
from collections import Counter
from dataclasses import dataclass

import numpy as np


EXCLUDE = ('partial', 'mid_win', 'mid_loss', 'mid_stuck', 'cut_prefix')


def require(condition, why):
    if not condition:
        raise ValueError(why)


def as_bool(value):
    require(isinstance(value, (bool, np.bool_)), 'not a boolean')
    return bool(value)


def count_groups(total, size, accumulate):
    require(all(type(n) is int and n >= 1 for n in (total, size, accumulate)), 'optimizer counts')
    return -(-total // (size * accumulate))


@dataclass(frozen=True)
class Completion:
    group: str
    gid: str
    steps: int
    bosses: int
    lost_third: bool
    combination: int
    seed: str


def completion(item, t):
    """Bind the returned deferred rows to the actual terminal input at release."""
    require(t['deferred'] is True and t['mode'] == item['mode'] == 1 and
            item['downfall_run'] is True and not item.get('downfall_combat') and
            item['shadowverse_bosses'] is True, 'expected native run')
    seed = item['run_seed']
    gid = item['gid']
    require(isinstance(seed, str) and seed.startswith('DWF-RUN-TRAIN-') and
            isinstance(gid, str) and re.fullmatch('[0-9a-f]{16}', gid), 'nontraining identity')
    group = t['macro_outcome']
    if item.get('segment'):
        require(group == 'cut_prefix', 'segment is not terminal')
        return Completion(group, gid, 0, 0, False, -1, seed)
    win, stuck = map(as_bool, (item['win'], item['stuck']))
    require(not (win and stuck), 'stuck is a failure')
    outcome = 'stuck' if stuck else 'win' if win else 'loss'
    if item['start_act']:
        outcome = 'mid_' + outcome
    require(group in ('partial', outcome), 'terminal outcome mismatch')
    require(item['boot'] == 0 and t['boot'] == 0, 'bootstrapped terminal')
    steps = item['run_len']
    require(type(steps) is int and steps > 0, 'terminal length')
    bosses = item['fought_bosses']
    results = item['fought_boss_results']
    route = item['shadowverse_boss_route']
    require(len(bosses) == len(results) <= 4 and list(map(len, route)) == [1, 1, 2]
            and [x for group_ in route for x in group_][:len(bosses)] == bosses,
            'boss sequence')
    require(all(v is None or isinstance(v, (bool, np.bool_)) for v in results)
            and (not win or len(results) == 4 and all(results)), 'boss results')
    combo = item['rotation']['combination']
    require(type(combo) is int and 0 <= combo < 210, 'pool')
    return Completion(group, gid, steps, len(bosses),
                      len(results) == 3 and not results[2], combo, seed)


class Receipts:
    """One update of source identities, separate from observations and policy labels."""
    def __init__(self):
        self.joins = {}
        self.seen = set()
        self.seeds = set()
        self.stats = Counter()

    def observe(self, item, t):
        # macro_defer drops the deterministic mask. The current config never
        # emits such actions. Reject that input before it can become hidden.
        if item.get('det') is not None:
            require(item['det'].dtype == np.bool_ and item['det'].shape == (item['len'],)
                    and not item['det'].any(), 'unexpected deterministic trajectory')
        if item.get('segment'):
            if t is None:
                return
        else:
            self.stats['completed'] += 1
            if t is None:
                self.stats['unreleased'] += 1
                return
        c = completion(item, t)
        require(id(t) not in self.joins, 'duplicate deferred trajectory')
        if c.group != 'cut_prefix':
            require(c.gid not in self.seen and c.seed not in self.seeds, 'duplicate original game')
            self.seen.add(c.gid)
            self.seeds.add(c.seed)
        self.joins[id(t)] = c

    def prepare(self, trajs, data, use, macro, fresh, forced, legacy, det, version, lag):
        """Build two detached CPU columns, including zero weight on every non-target.

        Eligible rows are exactly the learner's released, current-enough public
        multi-candidate macro rows of complete original games. Weight is inverse
        of the game's admitted row count, then inverse of game count in this update.
        """
        n = len(data)
        require(type(version) is int and type(lag) is int and lag >= 0, 'invalid version')
        require(all(isinstance(v, np.ndarray) and v.shape == (n,) and v.dtype == np.bool_
                    for v in (macro, fresh, forced, legacy, det)), 'misaligned masks')
        require(use.ndim == 1 and use.dtype.kind == 'i' and len(use) and
                np.array_equal(np.flatnonzero(fresh), use), 'PPO selection mismatch')
        multi = np.diff(data.cand_off) > 1
        require(multi.shape == (n,) and np.array_equal(np.diff(data.cand_off), data.header[:, 3]),
                'candidate offsets')
        require(not np.any(fresh & macro & (data.modes() != 1)), 'practice macro rows')
        out = np.zeros((n, 2), np.float32)
        row_game = np.full(n, -1, np.int32)
        games = []
        summary = self.stats.copy()
        remaining = dict(self.joins)
        pos = 0
        for item in trajs:
            size = item['len']
            start, pos = pos, pos + size
            require(type(size) is int and 0 <= size and pos <= n, 'row range')
            part = slice(start, pos)
            if not item.get('deferred'):
                require(not (fresh[part] & macro[part]).any(), 'macro row without release')
                continue
            c = remaining.pop(id(item), None)
            require(c is not None and size > 0 and item['macro_outcome'] == c.group,
                    'missing terminal join')
            summary['released_' + c.group] += 1
            if c.group in EXCLUDE:
                summary['excluded_' + c.group] += 1
                continue
            require(c.group in ('win', 'loss', 'stuck'), 'unsupported terminal group')
            idx = data.header[part]
            r = item['ragged']
            require(np.array_equal(r.header, idx) and (idx[:, 0] == 30).all()
                    and len(idx) == size and (idx[:, 11] == 0).all()
                    and np.all((idx[:, 1] >= 2) & (idx[:, 1] <= 11))
                    and np.array_equal(np.diff(r.cand_off), idx[:, 3]) and (idx[:, 3] >= 1).all()
                    and np.all(np.diff(idx[:, 13]) > 0) and 0 <= idx[0, 13] <= idx[-1, 13] < c.steps
                    and np.all((0 <= idx[:, 6]) & (idx[:, 6] <= 2)), 'macro alignment')
            require(item['mode'] == 1 and (data.modes()[part] == 1).all() and
                    np.array_equal(item['macro'], macro[part]) and macro[part].all() and
                    np.array_equal(item['forced'], forced[part]) and
                    np.array_equal(item['fresh'], fresh[part]), 'macro masks')
            require(item['vers'].dtype.kind == 'i', 'version type')
            ages = version - item['vers'].astype(np.int64)
            require(ages.shape == (size,) and np.array_equal(fresh[part], (ages >= 0) & (ages <= lag)),
                    'macro version lag')
            if c.lost_third:
                summary['lost_third'] += 1
            if idx[0, 13] != 0 or len(item.get('completed_cuts', (None,))) != 1:
                summary['excluded_prefix'] += 1
                continue
            if forced[part].any() or legacy[part].any() or det[part].any():
                summary['excluded_intervention'] += 1
                continue
            eligible = multi[part] & fresh[part]
            k = int(eligible.sum())
            summary['candidate_rows'] += int(multi[part].sum())
            summary['stale_rows'] += int((multi[part] & ~fresh[part]).sum())
            if not k:
                summary['excluded_empty'] += 1
                continue
            selected = start + np.flatnonzero(eligible)
            row_game[selected] = len(games)
            games.append(c)
            out[selected, 0] = float(c.group == 'win')
            out[selected, 1] = 1. / k
            summary['used_' + c.group] += 1
            summary['used_third_failures'] += int(c.lost_third)
            summary['used_rows'] += k
            summary['used_games'] += 1
            summary['age_sum'] += int(ages[eligible].sum())
            summary['age_max'] = max(summary['age_max'], int(ages[eligible].max()))
        require(pos == n and not remaining, 'incomplete PPO input')
        require(summary['completed'] == summary['unreleased'] + len(self.seen), 'terminal accounting')
        active = row_game >= 0
        require(int(active.sum()) == summary['used_rows'] and
                np.all(~active | (fresh & macro & multi & ~forced & ~legacy & ~det)), 'coverage')
        if games:
            out[:, 1] /= len(games)
            normalized = np.bincount(row_game[active], weights=out[active, 1])
            require(len(normalized) == len(games) and np.allclose(normalized * len(games), 1.,
                    rtol=2.e-7, atol=0.), 'unequal game weights')
        checksum = hashlib.sha256()
        for c in games:
            checksum.update(c.gid.encode('ascii'))
        checksum.update(row_game.tobytes())
        checksum.update(out.tobytes())
        return Targets(out, row_game, tuple(games), dict(summary), checksum.hexdigest())


@dataclass(frozen=True)
class Targets:
    rows: np.ndarray
    row_game: np.ndarray
    games: tuple
    stats: dict
    checksum: str


# Index in the actual native 0.115.0 vocabulary, not a hand-curated card pool.
# The starting and charged relics allow hands of 13 and 15 respectively.
VOCAB_SHA = '3a7c9d5c3d464014fe0e5ab2971f07988b02598d3a817765b3fe70dc0db46850'
MAX_HAND = 16
CARD_NAMES = 2915


def card_index(vocab):
    """A compact output for every CARD. term, stable even for generated cards."""
    require(hashlib.sha256('\n'.join(vocab).encode()).hexdigest() == VOCAB_SHA, 'changed vocabulary')
    ids = [i for i, name in enumerate(vocab) if name.startswith('CARD.')]
    require(len(ids) == CARD_NAMES and len({vocab[k] for k in ids}) == len(ids), 'card vocabulary')
    table = np.full(len(vocab), -1, np.int16)
    table[ids] = np.arange(len(ids))
    table.flags.writeable = False
    return table


@dataclass(frozen=True)
class HandTargets:
    # Rows are sorted multisets of compact IDs. -1 pads the tail.
    cards: np.ndarray
    weights: np.ndarray
    next_row: np.ndarray
    frequencies: np.ndarray
    summary: dict
    checksum: str


def observed_hands(data, targets, lookup):
    """Count the visible cards in each target. Powers and enemy cards are not hand cards."""
    start = data.tok_off[targets]
    lengths = data.tok_off[targets + 1] - start
    offsets = np.cumsum(lengths) - lengths
    rows = np.repeat(np.arange(len(targets)), lengths)
    ii = np.arange(len(rows)) + (start - offsets)[rows]
    t = data.tok_ints
    keep = (t[ii, 0] == 4) & (t[ii, 2] == 3)  # TokenKind.CARD, Zone.HAND
    r = rows[keep]
    vid = t[ii[keep], 1]
    known = (vid > 1) & (vid < len(lookup))
    card = np.full(len(vid), -1, np.int16)
    card[known] = lookup[vid[known]]
    bad = np.bincount(r, weights=(card < 0), minlength=len(targets)) > 0
    n = np.bincount(r, minlength=len(targets))
    ok = ~(bad | (n > MAX_HAND))
    # Never silently truncate a hand or discard an unknown card from a hand.
    col = np.arange(len(r)) - (np.cumsum(n) - n)[r]
    s = ok[r]
    out = np.full((len(targets), MAX_HAND), CARD_NAMES, np.int16)
    out[r[s], col[s]] = card[s]
    out.sort(axis=1)
    out[out == CARD_NAMES] = -1
    require(np.array_equal((out >= 0).sum(axis=1), n * ok), 'incomplete hand')
    return out, ok, int(bad.sum()), int((n > MAX_HAND).sum())


def next_hands(trajs, data, macro, fresh, forced, legacy, det, lookup):
    """Supervise pre-action combat states using the next turn's first regular decision.

    A transition gets one vote, split across its current-turn decisions.
    A turn can have selector prompts both before and after a turn change.
    Compare turn counters, not action names. No target beyond a segment,
    run, floor, battle, or missing decision, and no synthetic empty hand
    for a combat that has ended.
    """
    n = len(data)
    h = data.header
    require(n > 0 and h.shape == (n, 34) and h.dtype.kind == 'i' and np.all(h[:, 0] == 30),
            'expected native v30')
    require(all(v.dtype == np.bool_ and v.shape == (n,) for v in (macro, fresh, forced, legacy, det)),
            'misaligned hand flags')
    require(data.tok_off.shape == (n + 1,) and data.tok_off[0] == 0 and
            data.tok_off[-1] == len(data.tok_ints) == len(data.tok_feats) and
            np.array_equal(h[:, 2], np.diff(data.tok_off)) and np.all(h[:, 2] > 0),
            'token offsets')
    lengths = [t['len'] for t in trajs]
    require(all(type(k) is int and k > 0 for k in lengths) and sum(lengths) == n, 'segment lengths')
    seg = np.repeat(np.arange(len(trajs)), lengths)
    mode = np.array([t['mode'] for t in trajs], np.int8)
    require(np.array_equal(mode[seg], data.modes()), 'trajectory modes')
    run = (mode == 1) & np.array([not t.get('deferred') for t in trajs])
    for i in np.flatnonzero(run):
        t = trajs[i]
        require(t.get('downfall_run') is True and not t.get('downfall_combat') and
                t.get('shadowverse_bosses') is True and not t.get('start_act') and
                t.get('run_seed', '').startswith('DWF-RUN-TRAIN-') and
                re.fullmatch('[0-9a-f]{16}', t['gid']), 'hand training source')
    # One token read per observation, then token gathers for unique targets only.
    glob = data.tok_off[:-1]
    fighting = run[seg] & ~macro & (h[:, 11] == 1) & (h[:, 4] == 0) & (h[:, 15] == 0)
    turns = data.tok_feats[glob, 9]
    require(np.all(data.tok_ints[glob[fighting], 0] == 1) and
            np.all(data.tok_feats[glob[fighting], 13] == 1) and
            np.all(np.isfinite(turns[fighting])) and np.all(turns[fighting] == np.floor(turns[fighting])),
            'missing combat turn')
    fighting &= turns > 0
    regular = fighting & (h[:, 1] == 1)  # DecisionKind.COMBAT
    ready = fresh & ~forced & ~det & ~legacy
    adjacent = ((seg[:-1] == seg[1:]) & fighting[:-1] & fighting[1:] & (np.diff(h[:, 13]) == 1))
    # Act, floor, fights won, visible boss IDs, practice stage, bosses won/to go.
    for k in (6, 7, 12, 16, 17, 23, 24, 25):
        adjacent &= h[:-1, k] == h[1:, k]
    delta = np.diff(turns)
    group = np.cumsum(np.r_[True, ~(adjacent & (delta == 0))]) - 1
    tick = np.flatnonzero(adjacent & (delta == 1))
    # Pick the actual first combat screen, even if it is stale. Never substitute
    # another screen after the player has already played a card.
    reg = np.flatnonzero(regular)
    first = np.full(group[-1] + 1, n, np.int64)
    np.minimum.at(first, group[reg], reg)
    next_by_group = np.full_like(first, n)
    next_by_group[group[tick]] = first[group[tick + 1]]
    provisional = next_by_group[group[reg]]
    has_next = provisional < n
    src, dest = reg[has_next], provisional[has_next]
    invalid = np.cumsum(np.r_[0, ~ready])
    accept = invalid[dest + 1] == invalid[src]
    src, dest = src[accept], dest[accept]
    targets, index = np.unique(dest, return_inverse=True)
    hands, ok, unknown, overflow = observed_hands(data, targets, lookup)
    keep = ok[index]
    src, dest, index = src[keep], dest[keep], index[keep]
    total = int(ok.sum())
    counts = np.bincount(index, minlength=len(targets))
    require(np.array_equal(counts > 0, ok), 'missing hand target')
    cards = np.full((n, MAX_HAND), -1, np.int16)
    next_row = np.full(n, -1, np.int32)
    weights = np.zeros(n, np.float32)
    if total:
        next_row[src] = dest
        cards[src] = hands[index]
        weights[src] = 1. / (counts[index] * total)
        votes = np.bincount(index, weights=weights[src], minlength=len(targets))
        require(np.allclose(votes * total, ok, atol=0., rtol=2.e-7), 'unequal hand weights')
    require(np.all((src < dest) & (seg[src] == seg[dest]) & (turns[src] + 1 == turns[dest]) &
                   regular[src] & ready[src] & regular[dest] & ready[dest]), 'hand alignment')
    actual = hands[ok]
    size = (actual >= 0).sum(axis=1)
    freq = np.bincount(actual[actual >= 0], minlength=CARD_NAMES)
    repeated = (actual[:, 1:] >= 0) & (actual[:, 1:] == actual[:, :-1])
    estimate = h[src, 32] + h[src, 33]
    stats = dict(combat_rows=len(reg), eligible_rows=int(ready[reg].sum()), ticks=len(tick),
                 ticks_with_selector=int(np.sum((first[group[tick + 1]] > tick + 1) &
                                                 (first[group[tick + 1]] < n))),
                 rows_with_next=int(has_next.sum()), excluded_stale_or_forced=int((~accept).sum()),
                 excluded_unknown=unknown, excluded_large=overflow, used_turns=total, used_rows=len(src),
                 used_cards=int(size.sum()), unique_cards=int((freq > 0).sum()),
                 hand_max=int(size.max(initial=0)), empty=int((size == 0).sum()),
                 copies=int(repeated.sum()),
                 boss_turns=int((data.tok_feats[glob[targets[ok]], 14] == 3).sum()),
                 preview_mae=float(np.dot(weights[src].astype(np.float64),
                                          np.abs(estimate - (cards[src] >= 0).sum(axis=1)))) if total else None)
    sign = hashlib.sha256()
    for a in (next_row, cards, weights):
        sign.update(a.tobytes())
    return HandTargets(cards, weights, next_row, freq, stats, sign.hexdigest())
