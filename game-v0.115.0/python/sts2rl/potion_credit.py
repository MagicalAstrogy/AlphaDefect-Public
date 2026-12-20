"""One short-lived bonus in the deferred macro reward vector only.

This module has no model, game, sampler, optimizer or assessment dependencies.
'step' counts accepted PPO updates, not starts, games or actor versions.
"""
from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path
import re
from time import perf_counter_ns

import numpy as np

from . import potion_rules as rules
from .run_targets import require

KEY = 'potion_credit'
SCHEMA = 'native80-free-potion-1'
SCALE = 50000
PATH = '75c32455b518335fd92947ac614cffd7ad14fe4628fedf3f7c5459cd3dc6cb4a'
EXAM = 'e5710a0d467eef34167c5d997ab161cc948b3868cd62986c419d38cbfdf0bd7b'
ENGINE = '1e5e810318fe7fcbb72d5ae5dfa7853350a2dc2a891815d54e166de4914c9344'


def valid_int(x):
    return type(x) is int and 0 <= x < 2**53


def signature(obj):
    raw = json.dumps(obj, allow_nan=False, sort_keys=True, separators=(',', ':'))
    return hashlib.sha256(raw.encode()).hexdigest()


def contains(rows, indices):
    if not len(rows):
        return np.zeros(len(indices), dtype=bool)
    return rows[np.minimum(np.searchsorted(rows, indices), len(rows)-1)] == indices


def initial(folder, blob, effective, path):
    # A checkpoint missing this field can only be the exact R37 handoff.
    require(folder.name == 'R38', 'missing potion clock outside original handoff')
    note = json.loads((folder / 'learner-switch.json').read_text())
    require(note['parent'] == 'R37' and note['handoff_equal'] is True and
            note['version'] == blob['version'] and note['steps'] == blob['total_steps'] and
            note['effective'] == effective == blob['rotation_effective'] and
            note['pool'] == 'forestcraft-native-80-live-practice-v1' and
            note['trajectory'] == PATH and note['exam']['first'] == 30500 and
            note['exam']['engine'] == ENGINE and note['exam']['rules'] == EXAM,
            'potion handoff does not match predecessor')
    with Path(path).open('rb') as stream:
        require(note['checkpoint'] == hashlib.file_digest(stream, 'sha256').hexdigest(),
                'potion handoff checkpoint changed')
    return {k: note[k] for k in ('version', 'effective', 'checkpoint')}


def load(cfg, vocab, blob, effective, path):
    rules.bind(vocab)
    version = blob['version']
    aux = blob['run_auxiliary']
    require(cfg.rotation_native80 and cfg.rotation_tiered_tests and cfg.rotation_balance_starts and
            cfg.downfall_rotation and cfg.downfall_full_run and cfg.rotation_share_practice and
            cfg.macro_cross_segment and cfg.macro_release_at_cut and cfg.macro_choice_trace and
            cfg.run_group == 1 and cfg.combat_value_frac == 1. and cfg.macro_pi_coef > 0. and
            not (cfg.macro_seg_adv or cfg.value_probe or cfg.combat_only_pi or cfg.full_card_pool) and
            (cfg.run_potion_coef, cfg.potion_discard_penalty) == (.01, .1) and
            blob['obs_format'] == 30 and blob['rotation_effective'] == aux['effective'] == effective and
            version == aux['version'] and aux['origin']['effective'] == 33965,
            'unexpected potion learner settings')
    if KEY in blob:
        state = blob[KEY]
        clock = Clock(state['origin'])
        clock.version, clock.effective = version, effective
        clock.counts = dict(state['counts'])
        expected = clock.snapshot(version, effective)
        require(state == expected and signature(state) == signature(expected), 'mismatched potion receipt')
    else:
        clock = Clock(initial(Path(__file__).resolve().parents[3], blob, effective, path))
        clock.snapshot(version, effective)
    print(f'{SCHEMA} at {effective}, start {clock.birth["effective"]}, '
          f'next {rules.amount(clock.step)}', flush=True)
    return clock


class Clock:
    fields = ('complete', 'received', 'selected', 'applied', 'paid', 'units')

    def __init__(self, birth):
        require(set(birth) == {'version', 'effective', 'checkpoint'} and
                valid_int(birth['effective']) and valid_int(birth['version']) and
                birth['effective'] >= 36770 and birth['version'] >= birth['effective'] + 197435 and
                re.fullmatch('[a-f0-9]{64}', birth['checkpoint']), 'potion origin')
        self.birth = dict(birth)
        self.version, self.effective = birth['version'], birth['effective']
        self.counts = dict.fromkeys(self.fields, 0)

    @property
    def step(self):
        return self.effective - self.birth['effective'] + 1

    def snapshot(self, version, effective):
        c = self.counts
        elapsed, attempts = effective - self.birth['effective'], version - self.birth['version']
        require(valid_int(version) and valid_int(effective) and
                (version, effective) == (self.version, self.effective) and 0 <= elapsed <= attempts and
                set(c) == set(self.fields) and all(map(valid_int, c.values())) and
                (attempts or not any(c.values())) and (elapsed or not c['applied']) and
                (c['complete'] or not c['received']) and
                c['paid'] <= c['applied'] <= c['selected'] <= c['received'] and
                c['paid'] <= c['units'] <= c['paid'] * 1000 and
                (elapsed >= 1500 or c['paid'] == c['applied']) and
                (elapsed > 500 or c['units'] == c['paid'] * 1000), 'invalid potion ledger')
        obj = dict(rule=SCHEMA, origin=self.birth.copy(), version=version, effective=effective,
                   counts=c.copy())
        return dict(obj, sha256=signature(obj))

    def begin(self, version, effective):
        require((version, effective) == (self.version, self.effective), 'misaligned potion start')
        return Batch(self.step)

    def finish(self, batch, trajs, use, applied, version, effective, terminal_count):
        require(batch.step == self.step and version == self.version + 1 and
                effective == self.effective + int(bool(len(applied))), 'misaligned potion update')
        report = batch.report(trajs, use, applied, terminal_count)
        for k in self.fields:
            self.counts[k] += report[k]
        self.version, self.effective = version, effective
        report.update(rule=SCHEMA, start=self.birth['effective'], effective=effective,
                      accepted=bool(len(applied)), cumulative=self.counts.copy(),
                      sha256=self.snapshot(version, effective)['sha256'])
        return report


class Batch:
    """A single collection pass. No references to packed observations retained."""
    def __init__(self, step):
        self.step = step
        self.bonus = rules.amount(step)
        self.units = round(self.bonus * SCALE)
        require(self.units == max(0, min(1000, 1500-step)), 'potion decay')
        self.games = Counter()
        self.acts = [Counter() for _ in range(3)]
        self.bosses = [Counter() for _ in range(4)]
        self.indices = {}
        self.timing = 0
        self.check = hashlib.sha256()

    def source(self, ent, item, idx):
        now = perf_counter_ns()
        starts = rules.source(ent, item, idx)
        if ent['potion_valid']:
            # Counts include exempt items. These are action counts only.
            r = item['ragged']
            kinds = r.cand_ints[r.cand_off[:-1] + item['actions'], 0]
            seen = ent.setdefault('potion_events', [])
            for j in np.flatnonzero((kinds == rules.USE) | (kinds == rules.DROP)).tolist():
                key = ('drop' if kinds[j] == rules.DROP else
                       'combat_use' if r.header[j, 11] else 'other_use')
                seen.append((int(r.header[j, 6]), key))
        self.timing += perf_counter_ns() - now
        return starts

    def apply(self, item, ent, outcome, ragged, actions, starts, rewards):
        now = perf_counter_ns()
        if outcome not in ('win', 'loss', 'stuck'):
            self.games[outcome] += 1
        elif (not ent['potion_valid'] or ent.get('cut_receipts') or ragged.header[0, 13] != 0
              or item.get('boot') != 0 or item.get('start_act') != 0):
            self.games['invalid'] += 1
        else:
            self._complete(item, ent, outcome, ragged, actions, starts, rewards)
        self.timing += perf_counter_ns() - now

    def _complete(self, item, ent, outcome, r, a, starts, rewards):
        require(starts.shape == a.shape == rewards.shape == (len(r.header),) and
                starts.dtype == np.bool_ and rewards.dtype == np.float64 and
                id(a) not in self.indices, 'duplicate or misaligned potion release')
        rows, by_act = rules.inspect(r, a, starts)
        require(len(rows) == sum(x['received'] for x in by_act) and
                np.all(np.diff(rows) > 0) and np.all(r.header[rows, 3] > 1),
                'invalid potion receipt rows')
        # Actors, original return logs and combat GAE keep their own arrays.
        # This is the ONLY addition. All macro traces read the resulting R.
        if self.bonus and len(rows):
            rewards[rows] += self.bonus
        self.indices[id(a)] = rows
        self.check.update(item['gid'].encode('ascii'))
        self.check.update(r.header[rows, 13].astype('<i8').tobytes())
        self.games['complete'] += 1
        self.games[outcome] += 1
        self.games['with_receipt'] += int(bool(len(rows)))
        self.games['remote'] += int(bool(item.get('remote')))
        for dest, values in zip(self.acts, by_act, strict=True):
            dest.update(values)
        for act, name in ent['potion_events']:
            self.acts[act][name] += 1
        pots = item['boss_pots']
        results = item['fought_boss_results']
        if (len(pots) == len(results) <= 4 and
                [p[0] for p in pots] == [0, 1, 2, 2][:len(results)]):
            for c, (_, n), win in zip(self.bosses, pots, results):
                c['entered'] += 1
                c['empty'] += int(n == 0)
                c['held'] += int(n)
                c['won'] += int(bool(win))
                c['unknown'] += int(win is None)
        else:
            self.games['boss_unmatched'] += 1

    def report(self, trajs, use, applied, terminal_count):
        now = perf_counter_ns()
        require(len(use) and use.ndim == applied.ndim == 1 and
                np.all(np.diff(use) > 0) and (use is applied or
                (np.all(np.diff(applied) > 0) and contains(use, applied).all())),
                'potion row ordering')
        pos = 0
        pending = self.indices.copy()
        for t in trajs:
            rows = pending.pop(id(t['actions']), None)
            if rows is not None and len(rows):
                require(t.get('deferred') and t['macro_outcome'] in ('win', 'loss', 'stuck') and
                        len(t['completed_cuts']) == 1 and t['macro'].all() and not t['forced'].any(),
                        'potion bonus leaked outside original game')
                loci = pos + rows
                selected = contains(use, loci)
                taken = selected if use is applied else contains(applied, loci)
                require(np.array_equal(selected, t['fresh'][rows]) and not np.any(taken & ~selected),
                        'potion intake mismatch')
                acts = t['ragged'].header[rows, 6]
                for act in range(3):
                    c = self.acts[act]
                    c['selected'] += int(np.count_nonzero(selected & (acts == act)))
                    c['applied'] += int(np.count_nonzero(taken & (acts == act)))
            pos += t['len']
        require(not pending and use[0] >= 0 and use[-1] < pos, 'incomplete potion input')
        self.games['unreleased'] = terminal_count - (sum(self.games[k] for k in
            ('complete', 'invalid', 'partial', 'mid_win', 'mid_loss', 'mid_stuck')))
        require(self.games['unreleased'] >= 0, 'duplicate potion games')
        for c in self.acts:
            require(c['applied'] <= c['selected'] <= c['received'] <= c['confirmed'] <= c['take'] and
                    c['confirmed'] == c['received'] + c['discard_refill'] and
                    c['confirmed'] <= c['capacity'] and
                    c['single_leave'] + c['single_confirmed'] <= c['single'], 'potion coverage')
            c['paid'] = c['applied'] if self.units else 0
        totals = sum(self.acts, Counter())
        phase = ('constant' if self.step <= 500 else 'decay' if self.step <= 1500 else
                 'observe' if self.step <= 2000 else 'off')
        out = dict(step=self.step, phase=phase, bonus=self.bonus, complete=self.games['complete'],
                   received=totals['received'], selected=totals['selected'], applied=totals['applied'],
                   paid=totals['paid'], units=totals['paid'] * self.units,
                   target_sum=totals['received'] * self.units / SCALE,
                   applied_sum=totals['paid'] * self.units / SCALE, games=dict(self.games),
                   by_act=list(map(dict, self.acts)), bosses=list(map(dict, self.bosses)),
                   rows_sha256=self.check.hexdigest(),
                   milliseconds=round((self.timing + perf_counter_ns() - now) / 1.e6, 3))
        json.dumps(out, allow_nan=False)
        return out
