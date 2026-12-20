"""C33 training only. Slightly flatten the 7% warm branch on ordinary events.

The version belongs to each sampled decision, including decisions delayed for
cross-segment credit. The sparse receipt is an independent check on the host
classifier and version join. It never selects the PPO distribution.
"""
from __future__ import annotations

from time import perf_counter_ns

import numpy as np

KEY = 'ordinary_events'
RULE = 'native80-event-warm-1'
START = 238935
WARM = 5.
ZONE = 5
EVENT = 6
LABELS = ('base', 'warm', 'multi_relic', 'mixed', 'lethal')
SETTINGS = (.93, .38, .36, 'class_mass_v2', 'boss_class_v1', .8, .5,
            'build_class_v1', .8, .24, 'preview_class_v1', 16.,
            'choice_class_v5', 2., 8., 384.)


def require(ok, text):
    if not ok:
        raise ValueError(text)


def bind(cfg, settings):
    require(settings == SETTINGS and cfg.downfall_full_run and cfg.downfall_rotation
            and cfg.rotation_native80 and cfg.rotation_tiered_tests and cfg.downfall_class_sampling
            and cfg.rotation_mechanisms and cfg.macro_cross_segment and cfg.run_group == 1
            and not (cfg.macro_greedy or cfg.det_greedy_rooms or cfg.explore_probs or cfg.bridge_port
                     or cfg.macro_only_pi or cfg.combat_only_pi or cfg.macro_seg_adv),
            'Unexpected event sampling configuration')


def kind(header, candidates, tokens, features, groups):
    """0 ordinary, 2/3/4 excluded controls, -1 other. Public format 30 only."""
    n = len(candidates)
    if (n < 2 or header[0] != 30 or header[1] != EVENT or header[2] != len(tokens)
            or header[3] != n or len(features) != len(tokens) or features.shape[1] <= 22
            or n != len(groups) or not np.any(groups)):
        return -1
    option = candidates[:, 0] == 12
    if np.count_nonzero(option) < 2:
        return -1
    refs = candidates[option, 1]
    if refs.min() < 0 or refs.max() >= len(tokens):
        return -1
    t = tokens[refs]
    if not np.all((t[:, 0] == 9) & (t[:, 2] == 8) & (features[refs, 0] == 0)):
        return -1
    if np.count_nonzero(t[:, 4] > 0) >= 2:
        return 2
    if len(refs) != n:
        return 3
    if np.any(features[refs, 22] != 0):
        return 4
    return 0


def mark(obs, macro_run, classes, zones, version):
    """Called once on a CPU batch, before staging the existing zone field."""
    if version < START:
        return
    for i, o in enumerate(obs):
        if macro_run[i] and o.decision == EVENT and o.num_actions > 1:
            if kind(o.header, o.cand_ints, o.tok_ints, o.tok_feats, classes[i, :o.num_actions]) == 0:
                require(zones[i] == 0, 'Unexpected event sampling overlap')
                zones[i] = ZONE


def receipt(steps, start):
    return RULE, START, WARM, tuple(i-start for i in steps if i >= start)


def verify(item):
    """Reject old or mixed actors before any macro rows enter a pending game."""
    tag = item.get(KEY)
    require(type(tag) is tuple and len(tag) == 4 and tag[:3] == (RULE, START, WARM)
            and type(tag[3]) is tuple, 'Unexpected event actor')
    n = item['len']
    v = item['vers']
    require(v.shape == (n,) and v.dtype == np.int32, 'Missing sampling versions')
    mask = np.zeros(n, bool)
    previous = -1
    for i in tag[3]:
        require(type(i) is int and previous < i < n and v[i] >= START and item['macro'][i]
                and item['ragged'].header[i, 1] == EVENT, 'Invalid event actor index')
        mask[i] = True
        previous = i
    return mask


class Batch:
    """Add event zones and retain only small counters for the final update log."""

    def __init__(self, trajs, data, macro, classes, zones, eligible, use, current, anc):
        begin = perf_counter_ns()
        versions = np.concatenate([t['vers'] for t in trajs])
        issued = np.concatenate([t[KEY] if t['mode'] == 1 else np.zeros(t['len'], bool) for t in trajs])
        original = np.repeat([not t.get('deferred') for t in trajs], [t['len'] for t in trajs])
        n = len(data)
        require(versions.shape == issued.shape == original.shape == (n,) and issued.dtype == np.bool_
                and versions.dtype == np.int32 and not np.any(zones == ZONE), 'Invalid event batch')
        groups = np.full(n, -1, np.int8)
        rows = np.flatnonzero(macro & (data.modes() == 1) & (data.header[:, 1] == EVENT)
                              & (data.header[:, 3] > 1))
        for i in rows:
            a, b = data.cand_off[i:i+2]
            x, y = data.tok_off[i:i+2]
            groups[i] = kind(data.header[i], data.cand_ints[a:b], data.tok_ints[x:y],
                             data.tok_feats[x:y], classes[i, :b-a])
        changed = (groups == 0) & (versions >= START)
        ordinary = groups == 0
        require(np.array_equal(changed, issued) and not np.any(ordinary & (~eligible | anc | (zones != 0))),
                'Event law disagrees with sampled row')
        groups[changed] = 1
        zones[changed] = ZONE
        observed = np.zeros((n, 3), np.float32)
        if original.any():
            observed[original] = np.concatenate([t['choice_observed'] for t in trajs if not t.get('deferred')])
        measured = original & eligible & (groups >= 0)
        require(not np.any(measured[use]), 'Original macro draw entered PPO twice')
        self.stats = {}
        for j, name in enumerate(LABELS):
            idx = use[groups[use] == j]
            draws = measured & (groups == j)
            score, top, picked = observed[draws].astype(np.float64).T
            require(np.isfinite(score).all() and np.all((top > 0) & (top <= 1) & (picked >= 0) & (picked <= top))
                    and np.allclose(top+score, (score >= 0).astype(float), rtol=0., atol=1.e-6),
                    'Invalid sampled event probabilities')
            other = 1. - top
            self.stats[name] = dict(draws=len(top), alternatives=int((score < 0.).sum()),
                expected=float(other.sum()), variance=float(top @ other), locked=int((top >= .99).sum()),
                selected=len(idx), late=int((~current[idx]).sum()))
        self.groups = groups
        self.elapsed = perf_counter_ns() - begin

    def finish(self, applied):
        begin = perf_counter_ns()
        taken = self.groups[applied]
        for j, name in enumerate(LABELS):
            total = int((taken == j).sum())
            require(total <= self.stats[name]['selected'], 'Event selection mismatch')
            self.stats[name]['applied'] = total
        return dict(rule=RULE, start=START, warm=WARM, groups=self.stats,
                    milliseconds=round((self.elapsed + perf_counter_ns() - begin) / 1.e6, 3))
