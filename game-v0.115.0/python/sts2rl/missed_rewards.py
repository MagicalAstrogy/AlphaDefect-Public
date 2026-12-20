"""Deferred C33 macro shaping for leaving free rewards unopened.

The PPO learner calls inspect on the same complete, unforced original games
as potion_credit. No additions to actor or assessment rewards. The receipt
bonus and its clock remain independent of both costs here.
"""
from __future__ import annotations

from collections import Counter
import numpy as np

from . import potion_rules as pr


VIAL, CARDS = 1, 2
UNITS = (0, 10, 6, 16)  # thousandths, indexed by a two-bit reason mask
MAP, MOVE, PICK_CARD, ALT = 11, 15, 7, 8
CARD, RELIC, SOZU = 4, 5, 1794
REROLL, SACRIFICE, SKIP = 26, 27, 28
GROUP = (pr.OPTION, pr.CARD_GROUP)


def bind(vocab):
    pr.bind(vocab)
    if (vocab[SOZU] != 'RELIC.SOZU' or list(vocab[REROLL:SKIP+1]) !=
            ['ALT:REROLL', 'ALT:SACRIFICE', 'ALT:SKIP'] or
            vocab[1867] != 'REWARD:LinkedRewardSet'):
        raise ValueError('unverified reward vocabulary')


def checked_page(r, a, i):
    p = pr.page(r, a, i)
    if p is None or r.header[i, 5]:
        return None
    lo, hi = r.cand_off[i:i+2]
    if r.cand_ints[lo:hi, 3:].any() or r.cand_feats[lo:hi, :3].any():
        return None
    # ShowRewardCards uses the original zone even after other groups are
    # taken. The third and later groups share zone 15. Require visible
    # cards as well as the TakeReward option and header count.
    n = r.header[i, 30]
    if n:
        t, u = r.tok_off[i:i+2]
        ti = r.tok_ints[t:u]
        groups = [z for k, v, z in p.others if (k, v) == GROUP]
        shown = ti[(ti[:, 0] == CARD) & (ti[:, 1] > 1), 2].tolist()
        if any((z != 15 and groups.count(z) != 1) or
               shown.count(z) < groups.count(z) for z in set(groups)):
            return None
    return p


def blocked(r, i):
    # PendingRewards.Available only checks slots. Sozu can still veto
    # PotionCmd.TryToProcure. Exempt even an uncertain disabled copy.
    t, u = r.tok_off[i:i+2]
    ti = r.tok_ints[t:u]
    return bool(np.any((ti[:, 0] == RELIC) & (ti[:, 1] == SOZU) & (ti[:, 2] == pr.ALLY)))


def vacancy(p):
    return next((k for k in range(p.slots) if k not in p.held), -1)


def adjacent(h, i, j):
    return (j < len(h) and h[j, 6] == h[i, 6] and h[j, 7] == h[i, 7]
            and h[j, 12] == h[i, 12] and h[j, 13] == h[i, 13] + j - i
            and not h[j, 4] and not h[j, 5] and not h[j, 11] and not h[j, 15]
            and h[j, 8] > 0 and h[j, 10] >= h[i, 10])


def selection(r, chosen, i, c):
    """Walk the actual card selector, including a possible reroll."""
    h = r.header
    j = i + 1
    while adjacent(h, i, j) and h[j, 1] == pr.CARD_SCREEN and h[j, 30] + 1 == h[i, 30]:
        kind, ref, b, key, unused = r.cand_ints[chosen[j]].tolist()
        if b != -1 or unused:
            return None
        if kind == PICK_CARD:
            t, u = r.tok_off[j:j+2]
            if (key or ref < 0 or t+ref >= u or r.tok_ints[t+ref, 0] != CARD
                    or r.tok_ints[t+ref, 2] != pr.OFFER):
                return None
            c['picked'] += 1
            return j + 1
        if kind != ALT or ref != -1:
            return None
        if key == REROLL and j == i + 1:
            c['rerolled'] += 1
            j += 1
            continue
        if key in (SACRIFICE, SKIP):
            c['skipped' if key == SKIP else 'sacrificed'] += 1
            return j + 1
        return None
    return None


def transition(r, chosen, i, p, j, q):
    """Exactly one choice from this batch. Reject unexplained changes."""
    if q is None or p.room != q.room:
        return False
    if p.action == pr.TAKE:
        if p.taken:
            if r.header[j, 10] != r.header[i, 10]:
                return False
            if pr.receipt(p, q):
                return vacancy(p) in q.held
            # Vetoed vials can disappear without entering the bar. Do not
            # erase accountability for a different, still unopened group.
            return (blocked(r, i) and p.held == q.held and p.slots == q.slots
                    and p.others == q.others and pr.one_less(p.offers, p.taken) == q.offers)
        if not p.reference or pr.one_less(p.others, p.reference) != q.others or p.offers != q.offers:
            return False
        if p.reference[0] == RELIC:
            # Belt-type relics can grant new slots and generate potions.
            # Never treat these as pre-existing vacancies.
            return q.slots >= p.slots and p.held.items() <= q.held.items()
        return p.slots == q.slots and p.held == q.held
    if p.action in (pr.DROP, pr.USE):
        ref = r.cand_ints[chosen[i], 1]
        slot = int(r.tok_feats[r.tok_off[i]+ref, 0])
        return (p.slots == q.slots and p.offers == q.offers and p.others == q.others
                and slot in p.held and {k: v for k, v in p.held.items() if k != slot} == q.held)
    return False


def inspect(r, actions, starts):
    """Return unique Leave rows, reason masks, and separate act counters.

    starts is potion_rules.source after concatenation of all macro pieces.
    A map move before the battle excludes event, shop and bonus screens.
    No charge on an inner card selector or a potion discard.
    """
    h, t, b = r.header, r.tok_off, r.cand_off
    n = len(h)
    if (h.shape != (n, 34) or actions.shape != (n,) or actions.dtype.kind != 'i'
            or starts.shape != (n,) or starts.dtype != np.bool_
            or t.shape != (n+1,) or b.shape != (n+1,) or t.dtype.kind != 'i' or b.dtype.kind != 'i'
            or t[0] or b[0] or t[-1] != len(r.tok_ints) or b[-1] != len(r.cand_ints)
            or t[-1] != len(r.tok_feats) or b[-1] != len(r.cand_feats)
            or not n or h[0, 13] or np.any(np.diff(h[:, 13]) <= 0)
            or np.any(h[:, 0] != 30) or np.any((h[:, 6] < 0) | (h[:, 6] > 2))
            or np.any((actions < 0) | (actions >= np.diff(b))) or np.any(h[:, 2] <= 0)
            or not np.array_equal(np.diff(t), h[:, 2]) or not np.array_equal(np.diff(b), h[:, 3])):
        raise ValueError('misaligned macro reward trace')
    chosen = b[:-1] + actions
    commands = r.cand_ints[chosen, 0]
    drops = np.flatnonzero(commands == pr.DROP).tolist()
    counts = [Counter() for _ in range(3)]
    rows, reasons = [], []
    for start in np.flatnonzero(starts).tolist():
        c = counts[int(h[start, 6])]
        c['starts'] += 1
        if (not start or h[start-1, 1] != MAP or commands[start-1] != MOVE
                or h[start-1, 7] >= h[start, 7] or h[start, 13] <= h[start-1, 13]+1):
            c['source_unknown'] += 1
            continue
        first = checked_page(r, actions, start)
        if first is None:
            c['ambiguous'] += 1
            continue
        cards = int(h[start, 30])
        c['with_cards'] += int(bool(cards))
        c['groups'] += cards
        first_slot = vacancy(first) if first.offers else -1
        possible = first_slot >= 0 and not blocked(r, start)
        if first_slot >= 0 and not possible:
            c['veto'] += 1
        if possible:
            c['open_slot'] += 1
            c['without_cards'] += int(not cards)
        if not (cards or possible):
            continue
        i, p = start, first
        while True:
            if p.action == pr.LEAVE:
                left = int(h[i, 30])
                reason = CARDS if left else 0
                if left:
                    c['unopened'] += 1
                    c['unopened_groups'] += left
                    c['partial' if left < cards else 'none_opened'] += 1
                if possible and p.offers:
                    slot = vacancy(p)
                    if slot < 0 or slot >= first.slots or slot in first.held:
                        c['no_original_slot'] += 1
                    elif blocked(r, i) or (drops and pr.discard_replacement(r, chosen, drops, slot, i)):
                        c['ineligible_slot'] += 1
                    else:
                        c['missed_vial'] += 1
                        reason |= VIAL
                if reason:
                    rows.append(i)
                    reasons.append(reason)
                    c['both'] += int(reason == (VIAL | CARDS))
                c['left'] += 1
                break
            if p.action == pr.TAKE and p.reference[:2] == GROUP:
                c['opened'] += 1
                j = selection(r, chosen, i, c)
            else:
                j = i+1
            if j is None or not adjacent(h, i, j) or h[j, 1] != pr.REWARDS:
                c['unverified'] += 1
                break
            q = checked_page(r, actions, j)
            if not transition(r, chosen, i, p, j, q):
                c['changed'] += 1
                break
            i, p = j, q
    return np.asarray(rows, dtype=np.int64), np.asarray(reasons, dtype=np.uint8), counts


def debit(rewards, rows, reasons):
    """Charge once per page, only in the learner's private float64 macro R."""
    if (rewards.dtype != np.float64 or rewards.ndim != 1 or rows.dtype != np.int64
            or rows.ndim != 1 or reasons.dtype != np.uint8 or reasons.shape != rows.shape
            or (len(rows) and (rows[0] < 0 or rows[-1] >= len(rewards) or np.any(np.diff(rows) <= 0)
                                or np.any((reasons < 1) | (reasons > 3))))):
        raise ValueError('invalid missed reward rows')
    if len(rows):
        rewards[rows] -= np.asarray(UNITS, np.float64)[reasons] / 1000.
