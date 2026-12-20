"""Fixed C33 opportunity costs at the learner. No checkpoint or actor state.

The existing potion clock owns the completed-run join, accepted step number
and coverage checks. The missed-offer and empty-fusion counters below are
per batch. All amounts in the log are costs in thousandths of a reward.
"""
from __future__ import annotations

from collections import Counter
import hashlib
import json
from time import perf_counter_ns

import numpy as np

from . import empty_fusion, missed_rewards
from .potion_credit import contains
from .run_targets import require

KEY = 'action_costs'
RULE = 'native80-free-leave-and-empty-fusion-2'
LABELS = ('vial', 'cards', 'both', 'run', 'practice')
UNITS = (*missed_rewards.UNITS[1:], 5, 5)


def bind(cfg, vocab, clock):
    missed_rewards.bind(vocab)
    require(clock.step > 2000 and clock.birth['effective'] == 37665
            and UNITS == (10, 6, 16, 5, 5) and empty_fusion.COST == .005
            and cfg.downfall_split_combat_adv and cfg.gamma == 1.
            and not (cfg.macro_only_pi or cfg.combat_only_pi or cfg.macro_greedy
                     or cfg.combat_greedy or cfg.combat_fight_boot or cfg.luck_cv)
            and cfg.downfall_act3_pi_coef > 0., 'unverified action credit settings')


class Batch:
    def __init__(self, potions):
        require(potions.step > 2000 and not potions.units and not potions.bonus,
                'receipt bonus must be off')
        self.potions = potions
        self.acts = [Counter() for _ in range(3)]
        self.fusion = {'run': Counter(), 'practice': Counter()}
        self.macro_rows = {}
        self.combat_rows = {}
        self.timing = 0
        self.closed = False

    def macro(self, r, actions, starts, rewards):
        """After the existing receipt check, before any macro GAE."""
        key = id(actions)
        require(not self.closed and key not in self.macro_rows, 'duplicate macro credit')
        if key not in self.potions.indices:
            return
        now = perf_counter_ns()
        rows, reasons, acts = missed_rewards.inspect(r, actions, starts)
        require(len(rows) == sum(c['missed_vial'] + c['unopened'] - c['both'] for c in acts)
                and np.all(r.header[rows, 3] > 1) and np.all(r.header[rows, 1] == 5)
                and np.all(r.cand_ints[r.cand_off[rows]+actions[rows], 0] == 11),
                'expected voluntary Leave')
        missed_rewards.debit(rewards, rows, reasons)
        self.macro_rows[key] = (rows, reasons)
        for dest, src in zip(self.acts, acts, strict=True):
            dest.update(src)
        self.timing += perf_counter_ns()-now

    def combat(self, item):
        """A private combat GAE input. The run segments keep original rewards."""
        key = id(item)
        require(not self.closed and key not in self.combat_rows and not item.get('deferred'),
                'duplicate or deferred combat credit')
        now = perf_counter_ns()
        hits, counts = empty_fusion.inspect(item)
        require(len(hits) == counts['confirm'] + counts['cancel'], 'empty fusion count')
        run = item['mode'] == 1
        c = self.fusion['run' if run else 'practice']
        c.update(counts)
        c['segments'] += 1
        c['right_clicks'] += sum(counts.values())
        self.combat_rows[key] = (np.asarray(hits, np.int64), np.full(len(hits), 4 if run else 5, np.uint8))
        result = empty_fusion.rewards(item, hits)
        self.timing += perf_counter_ns()-now
        return result

    def finish(self, trajs, use, applied, advantages, weights, receipt):
        """Bind unique debits to PPO rows, including partially skipped updates."""
        now = perf_counter_ns()
        require(not self.closed and self.macro_rows.keys() == self.potions.indices.keys()
                and len(self.macro_rows) == receipt['complete'] and not receipt['units']
                and receipt['step'] == self.potions.step and receipt['phase'] == 'off'
                and bool(len(applied)) == receipt['accepted'], 'incomplete cost batch')
        self.closed = True
        # potion_credit.finish already validated use/applied ordering and subset.
        positions, codes, fresh, acts = [], [], [], []
        pos = 0
        for t in trajs:
            macro = bool(t.get('deferred'))
            pair = self.macro_rows.pop(id(t['actions']), None) if macro else self.combat_rows.pop(id(t))
            if pair is not None and len(pair[0]):
                rows, masks = pair
                if macro:
                    require(t['macro_outcome'] in ('win','loss','stuck') and len(t['completed_cuts']) == 1
                            and t['macro'].all() and not t['forced'].any(), 'not a complete macro release')
                else:
                    require(np.all(t['fresh'][rows]) and not t['macro'][rows].any()
                            and not t['forced'][rows].any() and not t['det'][rows].any(),
                            'not a sampled combat row')
                positions.append(pos+rows)
                codes.append(masks)
                fresh.append(t['fresh'][rows])
                acts.append(t['ragged'].header[rows, 6])
            pos += t['len']
        require(not self.macro_rows and not self.combat_rows and advantages.shape == weights.shape == (pos,),
                'unmatched PPO positions')
        intake = {k: dict(rows=0, selected=0, applied=0, negative=0, policy_sum=0.) for k in LABELS}
        check = hashlib.sha256()
        if positions:
            idx, code, eligible, act = map(np.concatenate, (positions, codes, fresh, acts))
            selected = contains(use, idx)
            taken = selected if use is applied else contains(applied, idx)
            require(np.all(np.diff(idx) > 0) and np.array_equal(selected, eligible)
                    and not (taken & ~selected).any() and np.all(weights[idx[selected]] > 0)
                    and np.all((act >= 0) & (act <= 2)), 'misaligned PPO costs')
            check.update(np.column_stack((idx, code, act, selected, taken)).astype('<i8').tobytes())
            for k, label in enumerate(LABELS, 1):
                m = code == k
                actual = idx[m & taken]
                policy = advantages[actual].astype(np.float64)
                intake[label].update(rows=int(m.sum()), selected=int((m & selected).sum()),
                                     applied=len(actual), negative=int((policy < 0.).sum()),
                                     policy_sum=round(float(policy.sum()), 7))
            for j, c in enumerate(self.acts):
                m = (act == j) & (code <= 3)
                require(int(m.sum()) == c['missed_vial'] + c['unopened'] - c['both'], 'missed reward act')
                for k, label in ((1, 'vial'), (2, 'cards'), (3, 'both')):
                    c[label+'_applied'] = int((m & (code == k) & taken).sum())
        for label, c in self.fusion.items():
            require(intake[label]['rows'] == c['confirm'] + c['cancel'] == intake[label]['selected'],
                    'fusion subtotal')
        costs = {key: sum(n*intake[k][key] for k, n in zip(LABELS, UNITS, strict=True))
                 for key in ('rows','selected','applied')}
        out = dict(rule=RULE, effective=receipt['effective'], complete=receipt['complete'],
                   accepted=receipt['accepted'], by_act=list(map(dict, self.acts)),
                   fusion={k:dict(c) for k,c in self.fusion.items()}, intake=intake,
                   cost_milli=costs, rows_sha256=check.hexdigest(),
                   milliseconds=round((self.timing+perf_counter_ns()-now)/1.e6, 3))
        json.dumps(out, allow_nan=False)
        return out
