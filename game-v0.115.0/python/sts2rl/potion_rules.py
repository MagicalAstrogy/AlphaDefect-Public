"""C33 learner-only credit for free post-combat potion receipts.

Only uses existing native run frames. No policy bias, actor state, random
numbers, private observations, or effect on assessment and practice.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import hashlib

import numpy as np

VOCAB = '3a7c9d5c3d464014fe0e5ab2971f07988b02598d3a817765b3fe70dc0db46850'
POTIONS = frozenset(range(1201, 1266)) | {1898, 2459, 2460, 2461}
CARD_GROUP, GOLD = 1865, 1866
REWARDS, CARD_SCREEN = 5, 3
USE, DROP, TAKE, LEAVE = 3, 4, 10, 11
GLOBAL, POTION, OPTION, ALLY, OFFER = 1, 6, 9, 1, 8


def bind(vocab):
    if (hashlib.sha256('\n'.join(vocab).encode()).hexdigest() != VOCAB
            or {i for i, v in enumerate(vocab) if v.startswith('POTION.')} != POTIONS
            or vocab[CARD_GROUP] != 'REWARD:CardReward' or vocab[GOLD] != 'REWARD:GoldReward'):
        raise ValueError('Unverified potion vocabulary')


def amount(step):
    """One-based accepted PPO update since the verified R37 handoff."""
    if type(step) is not int or step < 1:
        raise ValueError('Invalid potion step')
    return .02 if step <= 500 else (1500 - step) / 50000 if step < 1500 else 0.


def source(ent, item, idx):
    """Keep one flag per macro row before removing combat observations.

    The native winner counter is process-local. Match only adjacent
    observations from the same original game, not absolute counts.
    """
    h = item['ragged'].header
    n = len(h)
    seed = item.get('run_seed')
    ok = (ent.get('potion_valid', True) and n == item['len'] and item.get('mode') == 1
          and item.get('downfall_run') is True and item.get('shadowverse_bosses') is True
          and not item.get('downfall_combat') and not item.get('start_act')
          and isinstance(seed, str) and seed.startswith('DWF-RUN-TRAIN-')
          and ent.setdefault('potion_seed', seed) == seed
          and not item.get('value_probe') and not item.get('grp')
          and all(isinstance(item.get(key), np.ndarray) and item[key].dtype == np.bool_
                  and item[key].shape == (n,) and not item[key].any() for key in ('forced', 'det'))
          and h.shape == (n, 34) and np.all(h[:, 0] == 30)
          and np.all(np.diff(h[:, 13]) == 1))
    ent['potion_valid'] = bool(ok)
    starts = np.zeros(len(idx), dtype=bool)
    if not ok or not n:
        return starts
    reward = np.flatnonzero(h[idx, 1] == REWARDS)
    if reward.size:
        row = idx[reward]
        prev = h[row - 1]
        if row[0] == 0:
            prev[0] = ent.get('potion_last', h[0])
        now = h[row]
        starts[reward] = ((prev[:, 11] == 1) & (now[:, 11] == 0)
                          & (prev[:, 6] == now[:, 6]) & (prev[:, 7] == now[:, 7])
                          & (prev[:, 13] + 1 == now[:, 13]) & (prev[:, 12] + 1 == now[:, 12]))
    ent['potion_last'] = h[-1].copy()
    return starts


@dataclass(frozen=True)
class Page:
    room: int
    slots: int
    held: dict
    offers: tuple
    others: tuple
    action: int
    taken: int
    reference: tuple


def page(r, a, i):
    """Reject ambiguous, priced and linked rewards, including hidden alternatives."""
    h = r.header[i]
    start, end = r.tok_off[i:i+2]
    lo, hi = r.cand_off[i:i+2]
    if (h[1] != REWARDS or h[11] or h[4] or h[15] or h[8] <= 0
            or end - start != h[2] or hi - lo != h[3] or not 0 <= a[i] < hi - lo
            or end <= start or r.tok_ints[start, 0] != GLOBAL):
        return None
    g = r.tok_feats[start]
    if (g[14] not in (1, 2, 3) or g[13] or g[2] != 10 or g[0] != h[6] or g[1] != h[7]
            or not 1 <= g[11] <= 64 or int(g[11]) != g[11]):
        return None
    slots = int(g[11])
    ti = r.tok_ints[start:end]
    held, pot, seen, others = {}, {}, set(), []
    for ref in np.flatnonzero(ti[:, 0] == POTION).tolist():
        _, vid, zone, _, _ = ti[ref].tolist()
        f = r.tok_feats[start + ref]
        if vid not in POTIONS or f[2] != 0:
            return None
        if zone == ALLY and 0 <= f[0] < slots and int(f[0]) == f[0] and int(f[0]) not in held:
            held[int(f[0])] = vid
        elif zone == OFFER and f[0] == -1:
            pot[ref] = vid
        else:
            return None
    leave = cards = 0
    chosen = int(a[i])
    selected = ()
    ci = r.cand_ints[lo:hi]
    for k, (kind, ref, b, _, _) in enumerate(ci.tolist()):
        if kind == LEAVE and ref == b == -1:
            leave += 1
            continue
        if not 0 <= ref < len(ti) or b != -1:
            return None
        obj = tuple(ti[ref, :3].tolist())
        if kind in (USE, DROP) and obj[0] == POTION and obj[2] == ALLY:
            if kind == DROP and len(held) != slots:
                return None
            continue
        if kind != TAKE or ref in seen or r.cand_feats[lo+k, :3].any():
            return None
        seen.add(ref)
        if ref in pot:
            continue
        if obj[0] == OPTION and obj[1] == CARD_GROUP and obj[2] in (13, 14, 15):
            cards += 1
        elif not (obj[2] == OFFER and (obj[0] in (4, 5) or obj[:2] == (OPTION, GOLD))):
            return None
        others.append(obj)
        if k == chosen:
            selected = obj
    # When the last slot is filled, further potion objects remain visible
    # as Shown tokens, with no TakeReward action.
    if (leave != 1 or h[30] != cards
            or any((ref in seen) != (len(held) < slots) for ref in pot)):
        return None
    return Page(int(g[14]), slots, held, tuple(sorted(pot.values())), tuple(sorted(others)),
                int(ci[chosen, 0]), pot.get(int(ci[chosen, 1]), 0), selected)


def one_less(seq, entry):
    j = seq.index(entry)
    return seq[:j] + seq[j+1:]


def receipt(before, after):
    # An extra copy of an already held ID is acceptable only in a NEW slot.
    return (after is not None and before.taken and before.slots == after.slots
            and before.room == after.room and len(before.held) < before.slots
            and len(after.held) == len(before.held) + 1
            and before.held.items() <= after.held.items()
            and next(iter(after.held.items() - before.held.items()))[1] == before.taken
            and before.others == after.others
            and one_less(before.offers, before.taken) == after.offers)


def discard_replacement(r, chosen, drops, slot, row):
    """A vacancy created by discarding even in an earlier room is ineligible
    until that specific slot has been observed filled again. In C33 discards
    are only possible on shop / rewards pages, both on the macro chain.
    """
    for drop in reversed(drops):
        if drop >= row:
            continue
        ref = r.cand_ints[chosen[drop], 1]
        t = r.tok_off[drop] + ref
        if (ref < 0 or t >= r.tok_off[drop+1] or r.tok_ints[t, 0] != POTION
                or r.tok_ints[t, 2] != ALLY or not 0 <= r.tok_feats[t, 0] < 64):
            return True
        if r.tok_feats[t, 0] != slot:
            continue
        mark = slice(r.tok_off[drop+1], r.tok_off[row])
        ti = r.tok_ints[mark]
        return not np.any((ti[:, 0] == POTION) & (ti[:, 2] == ALLY)
                          & (r.tok_feats[mark, 0] == slot))
    return False


def inspect(r, actions, starts):
    """Return unique confirmed pickup rows and per-act opportunity counts.

    Follow the original batch across opening a card reward. Taking another
    reward must not create a fresh potion opportunity. Stop on any change of
    floor, cost, holdings or batch that cannot be attributed to this chain.
    """
    h = r.header
    chosen = r.cand_off[:-1] + actions
    commands = r.cand_ints[chosen, 0]
    drops = np.flatnonzero(commands == DROP).tolist()
    counts = [Counter() for _ in range(3)]
    hits = []
    for start in np.flatnonzero(starts).tolist():
        act, floor = h[start, 6:8].tolist()
        c = counts[act]
        c['won_to_reward'] += 1
        if not h[start, 30]:
            c['no_cards'] += 1
            continue
        if (start == 0 or h[start-1, 7] == floor or h[start-1, 1] != 11
                or commands[start-1] != 15):
            c['source_unknown'] += 1
            continue
        p = page(r, actions, start)
        if p is None:
            c['ambiguous'] += 1
            continue
        if not p.offers:
            continue
        if p.slots <= len(p.held):
            c['initially_full'] += 1
            continue
        c['open_batches'] += 1
        c['first_leave'] += int(p.action == LEAVE)
        c['first_take'] += int(bool(p.taken))
        single = int(len(p.offers) == 1)
        c['single'] += single
        c['capacity'] += min(len(p.offers), p.slots - len(p.held))
        i = start
        while p.offers and len(p.held) < p.slots:
            if p.action == LEAVE:
                c['leave'] += 1
                c['single_leave'] += single
                break
            if p.action != TAKE:
                c['trade'] += 1
                break
            if p.taken:
                c['take'] += 1
            j = i+1
            if (not p.taken and p.reference[:2] == (OPTION, CARD_GROUP)
                    and j < len(h) and h[j, 1] == CARD_SCREEN
                    and h[j, 6] == act and h[j, 7] == floor and h[j, 12] == h[i, 12]
                    and h[j, 13] == h[i, 13] + 1 and not h[j, 11]
                    and r.cand_ints[r.cand_off[j]+actions[j], 0] in (7, 8)):
                j += 1
            if (j == len(h) or h[j, 6] != act or h[j, 7] != floor or h[j, 12] != h[i, 12]
                    or h[j, 13] != h[i, 13]+j-i or h[j, 10] < h[i, 10]):
                c['unverified'] += 1
                break
            q = page(r, actions, j)
            if p.taken:
                if (not receipt(p, q) or h[j, 10] != h[i, 10]
                        or h[j, 8] < h[i, 8] or h[j, 9] < h[i, 9]):
                    c['failed_proof'] += 1
                    break
                c['confirmed'] += 1
                c['single_confirmed'] += single
                slot = next(iter(q.held.keys() - p.held.keys()))
                if drops and discard_replacement(r, chosen, drops, slot, i):
                    c['discard_refill'] += 1
                else:
                    hits.append(i)
                    c['received'] += 1
            elif (q is None or q.room != p.room or q.slots != p.slots or q.held != p.held
                    or q.offers != p.offers or q.others != one_less(p.others, p.reference)):
                c['changed'] += 1
                break
            p, i = q, j
    return np.asarray(hits, np.int64), counts
