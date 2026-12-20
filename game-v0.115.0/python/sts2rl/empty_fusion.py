"""Verify C33 zero-material fusion on a native combat segment.

Use public actions only. No source-card list. A hand right click is *not*
sufficient. The same physical card must lose its right-click candidate when
the selector closes, with the rest of the hand intact. The learner charges
the opening action once, after the independent macro return has been built.
"""
from __future__ import annotations

from collections import Counter
import numpy as np


COMBAT, CHOOSE = 1, 2
END_TURN, PICK, CONFIRM, LEAVE, RIGHT_CLICK = 1, 5, 6, 11, 19
GLOBAL, CARD, PROMPT, SELECTED, HAND = 1, 4, 12, 13, 3
COST = .005


def frame(r, i):
    t, u = r.tok_off[i:i+2]
    left, right = r.cand_off[i:i+2]
    h = r.header[i]
    if (h[0] != 30 or h[2] != u-t or h[3] != right-left or u <= t or right <= left
            or h[4] or h[5] or h[11] != 1 or h[15] or t < 0 or left < 0
            or u > len(r.tok_ints) or right > len(r.cand_ints)):
        return None
    ti, tf = r.tok_ints[t:u], r.tok_feats[t:u]
    g = tf[0]
    if ti[0, 0] != GLOBAL or g[13] != 1 or g[15] != 0:
        return None
    # Hand order is engine order. Token indices within a frame can shift.
    slots = np.flatnonzero((ti[:, 0] == CARD) & (ti[:, 2] == HAND))
    ids = tuple(ti[slots, 1].tolist())
    if len(ids) < 2 or min(ids) < 2:
        return None
    # Compare the turn, energy, room, health, floor, fight and chain indices.
    state = (tuple(h[6:13]), tuple(h[16:18]), tuple(h[23:26]), h[27],
             tuple(g[6:10]), g[14], ids)
    hand = dict(zip(slots.tolist(), range(len(ids))))
    return state, hand, ti, tf, r.cand_ints[left:right]


def right_clicks(hand, candidates):
    ready = set()
    can_pass = False
    for kind, a, b, _, _ in candidates.tolist():
        if kind == END_TURN:
            can_pass = True
        if kind == RIGHT_CLICK:
            if a not in hand or hand[a] in ready or b != -1:
                return None
            ready.add(hand[a])
    return ready if can_pass else None


def resolve(r, actions, i):
    """Classify one chosen right click. Only 'confirm' / 'cancel' incur cost."""
    j = i + 1
    h = r.header
    if j >= len(h):
        return 'incomplete'
    if h[i, 1] != COMBAT or h[j, 1] != CHOOSE:
        return 'no_prompt'
    first, pick = frame(r, i), frame(r, j)
    if not first or not pick or h[j, 13] != h[i, 13]+1 or first[0] != pick[0]:
        return 'unmatched'
    state, before, _, _, candidates = first
    source = before.get(int(candidates[actions[i], 1]))
    ready = right_clicks(before, candidates)
    if ready is None or source not in ready:
        return 'unmatched'
    _, hand, ti, tf, choices = pick
    prompts = np.flatnonzero(ti[:, 0] == PROMPT)
    if len(prompts) != 1 or np.any(ti[:, 0] == SELECTED):
        return 'unmatched'
    p = prompts[0]
    f = tf[p]
    # FromHand(..., new CardSelectorPrefs(DefaultPrompt, 0, limit), ..., Card).
    # Vocab.Id(source) names the initiating card, not the chosen material.
    if (ti[p, 1] != state[-1][source] or np.any(f[:8]) or f[9] != 0
            or f[10] not in (0, 1) or f[12] != 1 or np.any(f[13:16])):
        return 'unmatched'
    material, exits = set(), set()
    for kind, a, b, _, _ in choices.tolist():
        if b != -1:
            return 'unmatched'
        if kind == PICK and a in hand and hand[a] != source and a not in material:
            material.add(a)
        elif kind in (CONFIRM, LEAVE) and a == -1 and kind not in exits:
            exits.add(kind)
        else:
            return 'unmatched'
    if (not material or f[11] != len(material) or not 1 <= f[8] <= len(material)
            or int(f[8]) != f[8] or CONFIRM not in exits or LEAVE in exits and not f[10]):
        return 'unmatched'
    action = choices[actions[j], 0]
    if action == PICK:
        # May auto-submit at max, or confirm after more picks. Neither is empty.
        return 'picked'
    if j+1 >= len(h):
        return 'incomplete'
    if h[j+1, 1] != COMBAT or h[j+1, 13] != h[j, 13]+1:
        return 'unverified'
    last = frame(r, j+1)
    if not last or last[0] != state or right_clicks(last[1], last[4]) != ready - {source}:
        return 'unverified'
    # A loop cut can remove *all* legal alternatives. Do not infer a
    # particular rejected source if unrelated action kinds also disappear.
    other = [int(k) for k in candidates[:, 0] if k != RIGHT_CLICK]
    if other != [int(k) for k in last[4][:, 0] if k != RIGHT_CLICK]:
        return 'unverified'
    return 'confirm' if action == CONFIRM else 'cancel'


def inspect(item):
    """Return sorted opening row indices and a mutually exclusive event tally."""
    counts = Counter()
    hits = []
    if (item.get('deferred') or item.get('shadowverse_bosses') is not True
            or item.get('probe') or item.get('value_probe') or item.get('grp') or item.get('start_act')):
        return hits, counts
    if item['mode'] == 1:
        if (item.get('downfall_run') is not True or item.get('downfall_combat')
                or not str(item.get('run_seed')).startswith('DWF-RUN-TRAIN-')):
            return hits, counts
    elif (item['mode'] != 0 or item.get('downfall_run')
          or item.get('downfall_combat') is not True or not item.get('real')):
        return hits, counts
    r, a, n = item['ragged'], item['actions'], item['len']
    if (r.header.shape != (n, 34) or a.shape != (n,) or a.dtype.kind != 'i'
            or item['fresh'].dtype != np.bool_ or item['fresh'].shape != (n,)
            or r.cand_off.shape != (n+1,) or r.tok_off.shape != (n+1,)
            or r.cand_off.dtype.kind != 'i' or r.tok_off.dtype.kind != 'i'
            or r.cand_off[0] != 0 or r.cand_off[-1] != len(r.cand_ints)
            or r.tok_off[0] != 0 or r.tok_off[-1] != len(r.tok_ints)
            or np.any((a < 0) | (a >= np.diff(r.cand_off)))):
        raise ValueError('invalid combat segment')
    starts = np.flatnonzero(r.cand_ints[r.cand_off[:-1]+a, 0] == RIGHT_CLICK)
    for i in starts.tolist():
        label = resolve(r, a, i)
        if label in ('confirm', 'cancel'):
            if any(item.get(k) is None or item[k].shape != (n,) or item[k].dtype != np.bool_
                   or item[k][i:i+3].any() for k in ('det', 'forced', 'macro')):
                label = 'excluded'
            elif item['fresh'][i]:
                hits.append(i)
            else:
                label = 'stale'
        counts[label] += 1
    return hits, counts


def rewards(item, hits):
    """Private combat GAE input. The original reward array is never mutated."""
    original = item['rewards']
    if not hits:
        return original
    shaped = original.copy()
    shaped[hits] -= COST
    return shaped
