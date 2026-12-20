"""Learner-only long-horizon supervision for native Downfall PPO.

All label construction runs after GAE and returns separate minibatch columns.
Those columns are popped before forward, including teacher and EMA forwards.
The only connection to the policy/value model is the scaled derivative at
its public decision representation. No actor or assessment state is added.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import re
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from .run_targets import (CARD_NAMES, MAX_HAND, VOCAB_SHA, Receipts, card_index,
                          count_groups, next_hands, require)

KEY = 'run_auxiliary'
FIELD = '_training_only_native_targets'
SCHEMA = 'native80-public-clear-next-hand-2'
DIM = 256
CLEAR_COEF = .01
HAND_COEF = .005
DELAY = 2000
SIZES = MAX_HAND + 1
WEIGHT_DECAY = .01
CLEAR = (36001, 64, 1, .003)
HAND = (36002, 128, CARD_NAMES + SIZES, .0015)
SETTINGS = dict(schema=SCHEMA, dim=DIM, clear=CLEAR, hand=HAND, weight_decay=WEIGHT_DECAY,
                clear_share=CLEAR_COEF, hand_share=HAND_COEF, hand_delay=DELAY,
                hand_limit=MAX_HAND, card_terms=CARD_NAMES, vocab=VOCAB_SHA)


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def strict(a, b):
    if type(a) is not type(b):
        return False
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(strict(a[k], b[k]) for k in a)
    if isinstance(a, (tuple, list)):
        return len(a) == len(b) and all(strict(i, j) for i, j in zip(a, b))
    return a == b


def nonneg(i):
    return type(i) is int and 0 <= i < 2**48


class Branch:
    def __init__(self, config, device):
        seed, hidden, outputs, lr = config
        # No global reseeding, CUDA draws, or draws from the sampler's stream.
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            self.net = nn.Sequential(nn.Linear(DIM, hidden, device='cpu'), nn.GELU(),
                                     nn.Linear(hidden, outputs, device='cpu')).to(device)
        self.opt = torch.optim.AdamW(self.net.parameters(), lr=lr, weight_decay=WEIGHT_DECAY, foreach=False)
        self.steps = 0

    def forward(self, g, coef, weight, probe):
        x = g.detach().float()
        if coef:
            # Distinct edge for diagnostics: this hook cannot see PPO gradients.
            shared = g.float().view_as(x)
            if probe is not None:
                def record(grad):
                    norm = grad.detach().float().norm(dim=1)
                    probe.add_(torch.stack((norm.sum(), norm.masked_fill(weight > 0, 0.).sum(),
                                            (norm > 0).sum())))
                shared.register_hook(record)
            x = x + coef * (shared - x)
        return self.net(F.layer_norm(x, (DIM,)))

    def norm(self):
        grads = [p.grad for p in self.net.parameters()]
        require(all(x is not None for x in grads), 'missing auxiliary gradient')
        return torch.stack([x.detach().norm() for x in grads]).norm()

    def finite(self):
        return torch.stack([p.detach().isfinite().all() for p in self.net.parameters()]).all()

    def save(self):
        return dict(steps=self.steps, weights=copy.deepcopy(self.net.state_dict()),
                    opt=copy.deepcopy(self.opt.state_dict()))

    def restore(self, data):
        require(not self.steps and not self.opt.state, 'already started')
        ref = self.save()
        require(type(data) is dict and data.keys() == ref.keys(), 'invalid auxiliary state')
        k = data['steps']
        require(nonneg(k) and k < 2**24, 'invalid auxiliary update count')
        w, opt = data['weights'], data['opt']
        require(w.keys() == ref['weights'].keys() and opt.keys() == ref['opt'].keys() and
                strict(opt['param_groups'], ref['opt']['param_groups']), 'auxiliary optimizer settings')
        ids = ref['opt']['param_groups'][0]['params']
        require(set(opt['state']) == (set(ids) if k else set()), 'auxiliary optimizer rows')
        for i, (name, param) in zip(ids, ref['weights'].items(), strict=True):
            values = [w[name]]
            if k:
                s = opt['state'][i]
                require(s.keys() == {'step', 'exp_avg', 'exp_avg_sq'} and
                        isinstance(s['step'], torch.Tensor) and s['step'].shape == () and
                        s['step'].dtype == torch.float32 and s['step'].item() == k and
                        bool((s['exp_avg_sq'] >= 0).all()), 'auxiliary step or variance')
                values.extend([s['exp_avg'], s['exp_avg_sq']])
            require(all(isinstance(t, torch.Tensor) and t.shape == param.shape and t.dtype == param.dtype
                        and bool(t.isfinite().all()) for t in values), 'auxiliary tensor shape or value')
        self.net.load_state_dict(w, strict=True)
        opt = copy.deepcopy(opt)
        # map_location=cuda also moves the non-capturable optimizer's host counter.
        for s in opt['state'].values():
            s['step'] = s['step'].cpu()
        self.opt.load_state_dict(opt)
        self.steps = k


def origin(blob, effective, path, folder):
    """Only a verified same-state handoff can have no auxiliary checkpoint."""
    folder = Path(folder)
    note = json.loads((folder / 'learner-switch.json').read_text())
    require(folder.name == 'R36' and note['parent'] == 'R35' and note['handoff_equal'] is True and
            note['version'] == blob['version'] and note['steps'] == blob['total_steps'] and
            note['effective'] == effective == blob['rotation_effective'] and
            note['checkpoint'] == digest(path) and note['exam']['first'] == 30500 and
            note['trajectory'] == '75c32455b518335fd92947ac614cffd7ad14fe4628fedf3f7c5459cd3dc6cb4a' and
            note['exam']['rules'] == 'e5710a0d467eef34167c5d997ab161cc948b3868cd62986c419d38cbfdf0bd7b',
            'missing inherited auxiliary state or mismatched native checkpoint')
    return dict(version=note['version'], effective=effective, checkpoint=note['checkpoint'])


def expand_hand_170(state, vocab):
    """Upgrade exactly the 1.6.9 auxiliary output schema without modifying the saved state."""
    old_cards = 2893
    old_outputs = old_cards + SIZES
    old_vocab = '3d2e9245db2be1a43ad8b6ac7964ce44504b0f5fdfcc5ce5a89819592bc1078e'
    old_hand = (36002, 128, old_outputs, .0015)
    old_settings = dict(SETTINGS, schema='native80-public-clear-next-hand-1',
                        hand=old_hand, vocab=old_vocab, card_terms=old_cards)
    before = '\n'.join(vocab[:7188]) + '\n'
    require(len(vocab) == 7520 and vocab[-1] == '' and
            hashlib.sha256(before.encode()).hexdigest() == old_vocab and
            hashlib.sha256('\n'.join(vocab).encode()).hexdigest() == VOCAB_SHA and
            sum(name.startswith('CARD.') for name in vocab[:7188]) == old_cards and
            CARD_NAMES == 2915 and SIZES == 17 and
            type(state) is dict and strict(state['settings'], old_settings) and
            type(state['card_history']) is list and len(state['card_history']) == old_cards and
            state['origin']['effective'] == 33965 and state['effective'] >= 50000 and
            state['counts']['hand_shared'] > 0, 'unexpected 1.6.9 auxiliary checkpoint')
    hand = state['hand']
    prior = Branch(old_hand, 'cpu')
    prior.restore(hand)
    require(prior.steps > 0, 'empty pre-migration hand optimizer')
    moved = copy.deepcopy(hand)
    weights = moved['weights']
    opt = moved['opt']
    ids = opt['param_groups'][0]['params']
    require(list(weights) == ['0.weight', '0.bias', '2.weight', '2.bias'] and
            ids == [0, 1, 2, 3], 'changed hand layer layout')

    def insert(t, value=0.):
        require(t.shape[0] == old_outputs, 'unexpected auxiliary output size')
        new_rows = t.new_full((CARD_NAMES - old_cards, *t.shape[1:]), value)
        return torch.cat((t[:old_cards], new_rows, t[old_cards:]), dim=0)

    for i, key in ((2, '2.weight'), (3, '2.bias')):
        # Keep existing size logits intact. Start unseen cards with negligible mass.
        weights[key] = insert(weights[key], -12. if i == 3 else 0.)
        for k in ('exp_avg', 'exp_avg_sq'):
            opt['state'][ids[i]][k] = insert(opt['state'][ids[i]][k])
    return dict(state, settings=copy.deepcopy(SETTINGS), hand=moved,
                card_history=state['card_history'] + [0] * (CARD_NAMES - old_cards))


def load_for_training(cfg, device, vocab, blob, effective, path):
    require(all((cfg.rotation_tiered_tests, cfg.rotation_native80, cfg.downfall_full_run,
                 cfg.rotation_share_practice, cfg.downfall_rotation, cfg.macro_cross_segment,
                 cfg.macro_release_at_cut, cfg.rotation_balance_starts, cfg.learner_fast)) and
            not any((cfg.full_card_pool, cfg.model.future_head, cfg.model.recycle, cfg.learner_compile,
                     cfg.grad_decomp, cfg.long_keep_steps, cfg.macro_seg_adv, cfg.value_warmup_until)) and
            cfg.combat_value_frac == 1 and cfg.epochs == 2 and cfg.model.d == DIM and cfg.run_group == 1 and
            blob['obs_format'] == 30 and type(blob['vocab_n']) is int and blob['vocab_n'] in (7188, 7519) and blob['rotation_effective'] == effective and
            blob['boss_stage']['rotation_version'] == 197435 and blob['config'] == cfg.to_dict(),
            'unexpected learner settings')
    version = blob['version']
    require(KEY in blob, 'missing 1.7.0 migration input')
    aux = Learner(vocab, device, blob[KEY]['origin'])
    state = expand_hand_170(blob[KEY], vocab) if blob['vocab_n'] == 7188 else blob[KEY]
    aux.restore(state, version, effective)
    print(f'{SCHEMA} at {effective}, initialized at {aux.birth["effective"]}, '
          f'next upstream coefficients {CLEAR_COEF}/{aux.hand_coef}, '
          f'head steps {aux.clear.steps}/{aux.hand.steps}', flush=True)
    return aux


def encode(target, hand, header):
    require(not np.any((target.rows[:, 1] > 0) & (hand.weights > 0)), 'overlapping supervision')
    # All IDs and counts are exactly representable. Compact field to avoid
    # extra pinned-memory allocations on the main minibatch path.
    values = np.empty((len(header), 4 + MAX_HAND), dtype=np.float32)
    values[:, :2] = target.rows
    values[:, 2] = hand.weights
    values[:, 3] = header[:, 32] + header[:, 33]
    values[:, 4:] = hand.cards
    return values


def split_hand(logits, ids):
    """The two distributions imply E[count_i] = E[size] * share_i.

    Use the sum, not the per-hand mean, of card log probabilities. This
    recovers expected multiplicities when cards occur repeatedly and when
    hand size is unknown. The factor five is a constant scale only.
    """
    present = ids >= 0
    slots = ids.clamp_min(0)
    size = present.sum(1)
    logq = logits[:, :CARD_NAMES].log_softmax(1)
    card_ce = -(logq.gather(1, slots) * present).sum(1)
    logn = logits[:, CARD_NAMES:].log_softmax(1)
    size_ce = -logn.gather(1, size[:, None])[:, 0]
    return card_ce, size_ce, size, slots, present, logq, logn


def ratio(a, b):
    return a / b if b else None


def report(values):
    cm, cr, wins, pred, ce, br, hm, hr, n, nce, size_ce, mae, preview = values
    return dict(clear_mass=cm, clear_rows=int(cr), wins=ratio(wins, cm), predicted=ratio(pred, cm),
                bce=ratio(ce, cm), brier=ratio(br, cm), hand_mass=hm, hand_rows=int(hr),
                size=ratio(n, hm), card_ce=ratio(nce, n), size_ce=ratio(size_ce, hm),
                size_mae=ratio(mae, hm), preview_mae=ratio(preview, hm))


class Learner:
    """One learner owns both branches. Only complete update boundaries can be saved."""
    def __init__(self, vocab, device, birth):
        self.lookup = card_index(vocab)
        self.device = torch.device(device)
        require(set(birth) == {'version', 'effective', 'checkpoint'} and nonneg(birth['version']) and
                nonneg(birth['effective']) and birth['version'] >= birth['effective'] + 197435 and
                birth['effective'] >= 33400 and re.fullmatch('[0-9a-f]{64}', birth['checkpoint']),
                'invalid auxiliary parent')
        self.birth = dict(birth)
        self.version = birth['version']
        self.effective = birth['effective']
        self.clear = Branch(CLEAR, device)
        self.hand = Branch(HAND, device)
        self.size_index = torch.arange(SIZES, dtype=torch.float32, device=device)
        self.counts = dict(games=0, wins=0, turns=0, cards=0, groups=0, skipped=0,
                           clear_groups=0, hand_groups=0, hand_shared=0)
        self.card_history = np.zeros(CARD_NAMES, dtype=np.int64)
        self.size_history = np.zeros(SIZES, dtype=np.int64)
        self.busy = False
        self.in_group = False

    @property
    def hand_coef(self):
        return HAND_COEF if self.effective - self.birth['effective'] >= DELAY else 0.

    def prepare(self, per_step, receipts, trajs, data, use, macro, fresh, forced, legacy,
                det, version, effective, cfg, accum):
        clear = receipts.prepare(trajs, data, use, macro, fresh, forced, legacy,
                                 det, version, cfg.macro_defer_lag)
        hand = next_hands(trajs, data, macro, fresh, forced, legacy, det, self.lookup)
        require(FIELD not in per_step, 'duplicate auxiliary field')
        per_step[FIELD] = encode(clear, hand, data.header)
        self.start(version, effective, clear, hand, len(use), cfg.minibatch, accum)

    def start(self, version, effective, clear, hand, rows, minibatch, accum):
        require(not self.busy and not self.in_group and
                (version, effective) == (self.version, self.effective), 'unfinished or out-of-order PPO update')
        self.busy = True
        self.clear_data, self.hand_data = clear, hand
        self.ng = count_groups(rows, minibatch, accum)
        self.groups = self.skips = 0
        self.before = self.clear.steps, self.hand.steps
        self.probe = (version + 1) % 10 == 0
        self.trace = torch.zeros((2, 3), device=self.device)
        self.scores = torch.zeros((2, 13), device=self.device)
        self.references = torch.zeros(6, device=self.device)
        self.norms = torch.zeros(2, device=self.device)
        self.baseline = (self.counts['wins'] + 1.) / (self.counts['games'] + 2.)
        self.logq0 = self.prior(self.card_history)
        self.logn0 = self.prior(self.size_history)

    def prior(self, counts):
        return torch.as_tensor(np.log((counts + 1.) / (counts.sum() + len(counts))),
                               dtype=torch.float32, device=self.device)

    def begin(self):
        require(self.busy and not self.in_group, 'auxiliary gradient order')
        self.in_group = True
        self.mass = torch.zeros(2, device=self.device)
        self.clear.opt.zero_grad(set_to_none=True)
        self.hand.opt.zero_grad(set_to_none=True)

    def loss(self, g, field, group_size):
        require(self.busy and self.in_group and type(group_size) is int and group_size >= 1 and
                g.requires_grad and g.ndim == 2 and g.shape[1] == DIM and field.shape == (len(g), 4 + MAX_HAND)
                and not field.requires_grad and field.dtype == torch.float32, 'auxiliary batch layout')
        y, w, u, preview = field[:, :4].unbind(dim=1)
        trace = self.probe and self.groups < self.ng
        logit = self.clear.forward(g, CLEAR_COEF, w, self.trace[0] if trace else None)[:, 0]
        bce = F.binary_cross_entropy_with_logits(logit, y, reduction='none')
        cards = self.hand.forward(g, self.hand_coef, u, self.trace[1] if trace else None)
        ids = field[:, 4:].long()
        nll, size_ce, n, slots, present, logq, logn = split_hand(cards, ids)
        c, h = (w * bce).sum(), (u * (nll / 5. + .5 * size_ce)).sum()
        with torch.no_grad():
            p = logit.sigmoid()
            predicted = logn.exp() @ self.size_index
            step = torch.stack((w.sum(), (w > 0).sum(), (w*y).sum(), (w*p).sum(), c.detach(),
                                (w*(p-y).square()).sum(), u.sum(), (u > 0).sum(), (u*n).sum(),
                                (u*nll).sum(), (u*size_ce).sum(), (u*(predicted-n).abs()).sum(),
                                (u*(preview-n).abs()).sum()))
            self.mass[0].add_(step[0])
            self.mass[1].add_(step[6])
            self.scores[0].add_(step)
            if not self.groups:
                # Same random first accumulation group. Neither the heads nor
                # the trunk have seen any supervision from this batch yet.
                self.scores[1].add_(step)
                br0 = (w * (self.baseline-y).square()).sum()
                id_ce0 = -(self.logq0[slots] * present).sum(1)
                size_ce0 = -self.logn0[n]
                hit = (logq.argmax(1, keepdim=True) == ids).any(1)
                hit0 = (self.logq0.argmax() == ids).any(1)
                self.references.add_(torch.stack((br0, (u*id_ce0).sum(), (u*size_ce0).sum(),
                                                   (u*(n > 0)).sum(), (u*hit).sum(), (u*hit0).sum())))
        # PPO divides by group_size. This makes the average over all groups
        # exactly one vote per admitted original game or target turn per epoch.
        return (c + h) * (group_size * self.ng)

    def advance(self, bad):
        require(self.busy and self.in_group, 'missing auxiliary gradients')
        norms = torch.stack((self.clear.norm(), self.hand.norm()))
        a, b, nc, nh, skip = torch.cat((self.mass, norms, bad.detach().reshape(1))).tolist()
        require(skip in (0., 1.) and all(math.isfinite(k) and k >= 0 for k in (a, b, nc, nh)),
                'nonfinite auxiliary gradients')
        self.norms.add_(norms)
        if not skip:
            for branch, weight in ((self.clear, a), (self.hand, b)):
                if weight:
                    branch.opt.step()
                    branch.steps += 1
        self.groups += 1
        self.skips += int(skip)
        self.in_group = False

    def finish(self, epochs, groups, skipped, version, effective):
        require(self.busy and not self.in_group and type(epochs) is int and epochs > 0 and
                groups == self.groups == self.ng * epochs and self.skips == skipped and
                version == self.version + 1 and effective == self.effective + int(skipped < groups),
                'auxiliary / PPO count mismatch')
        require(bool(self.clear.finite() & self.hand.finite()), 'nonfinite auxiliary parameters')
        all_rows, probe = self.scores.tolist()
        br0, iid, isize, nonempty, hit, hit0 = self.references.tolist()
        cgn, hgn = self.norms.tolist()
        stats, check = report(all_rows), report(probe)
        check.update(prior_clear=self.baseline, prior_brier=ratio(br0, probe[0]),
                     prior_card_ce=ratio(iid, probe[8]), prior_size_ce=ratio(isize, probe[6]),
                     nonempty=nonempty, top_in_hand=ratio(hit, nonempty),
                     prior_top_in_hand=ratio(hit0, nonempty))
        cd, hd = self.clear_data, self.hand_data
        games = len(cd.games)
        wins = cd.stats.get('used_win', 0)
        turns, cards = hd.summary['used_turns'], hd.summary['used_cards']
        require(stats['clear_rows'] == cd.stats.get('used_rows', 0) * epochs and
                stats['hand_rows'] == hd.summary['used_rows'] * epochs and
                abs(all_rows[0] - epochs * bool(games)) < 1.e-5 and
                abs(all_rows[6] - epochs * bool(turns)) < 1.e-5 and
                abs(all_rows[2] * games - epochs * wins) < 1.e-3 and
                abs(all_rows[8] * turns - epochs * cards) < max(.001, epochs * cards * 2.e-6),
                'auxiliary label coverage')
        shared = self.hand_coef
        diagnostics = None
        if self.probe:
            cr, hr = self.trace.tolist()
            require(cr[1] == hr[1] == 0. and (shared or hr[0] == hr[2] == 0.) and
                    cr[2] <= cd.stats.get('used_rows', 0) and hr[2] <= hd.summary['used_rows'],
                    'auxiliary gradient outside selected rows')
            diagnostics = dict(clear_l2_sum=cr[0], clear_nonzero=int(cr[2]),
                               hand_l2_sum=hr[0], hand_nonzero=int(hr[2]), off_target=cr[1]+hr[1])
        dc, dh = self.clear.steps - self.before[0], self.hand.steps - self.before[1]
        require(0 <= dc <= groups-skipped and 0 <= dh <= groups-skipped and
                (skipped or (bool(dc) == bool(games) and bool(dh) == bool(turns))),
                'unexpected auxiliary updates')
        self.card_history += hd.frequencies
        # A target occurs at least once but may be predicted from many states.
        # Update frequency references once per target, including empty hands.
        index = np.flatnonzero(hd.next_row >= 0)
        _, unique = np.unique(hd.next_row[index], return_index=True)
        size = (hd.cards[index[unique]] >= 0).sum(1)
        require(len(size) == turns and int(size.sum()) == cards == int(hd.frequencies.sum()),
                'hand label multiplicity')
        self.size_history += np.bincount(size, minlength=SIZES)
        for k, v in dict(games=games, wins=wins, turns=turns, cards=cards, groups=groups, skipped=skipped,
                         clear_groups=dc, hand_groups=dh, hand_shared=dh if shared else 0).items():
            self.counts[k] += v
        self.version, self.effective = version, effective
        out = dict(rule=SCHEMA, start=self.birth['effective'], effective=effective,
                   elapsed=effective-self.birth['effective'], groups=groups, skipped=skipped,
                   clear_coef=CLEAR_COEF, hand_coef=shared, clear_steps=dc, hand_steps=dh,
                   clear_grad_norm=cgn/groups, hand_grad_norm=hgn/groups, gradients=diagnostics,
                   cumulative=self.counts.copy(), clear=cd.stats, hand=hd.summary,
                   clear_sha=cd.checksum, hand_sha=hd.checksum, fit=stats, before=check)
        # Ensure diagnostics are safe for the append-only standard log.
        json.dumps(out, allow_nan=False)
        self.clear_data = self.hand_data = None
        self.busy = False
        return out

    def aligned(self, version, effective):
        return (not self.busy and not self.in_group and self.version == version and self.effective == effective)

    def validate(self, version, effective):
        c = self.counts
        elapsed = effective - self.birth['effective']
        attempted = version - self.birth['version']
        require(self.aligned(version, effective) and nonneg(self.version) and nonneg(self.effective)
                and all(map(nonneg, c.values())) and 0 <= elapsed <= attempted <= c['groups']
                and elapsed <= c['groups'] - c['skipped'] and attempted - elapsed <= c['skipped']
                and c['clear_groups'] == self.clear.steps <= c['groups'] - c['skipped']
                and c['hand_shared'] <= c['hand_groups'] == self.hand.steps <= c['groups'] - c['skipped']
                and (elapsed > DELAY or not c['hand_shared']) and c['wins'] <= c['games']
                and c['cards'] <= MAX_HAND*c['turns']
                and c['cards'] == int(self.card_history.sum()) == int(self.size_history @ np.arange(SIZES))
                and c['turns'] == int(self.size_history.sum())
                and (not c['clear_groups'] or c['games']) and (not c['hand_groups'] or c['turns'])
                and (attempted or not any(c.values())), 'auxiliary history mismatch')

    def snapshot(self, version, effective):
        self.validate(version, effective)
        return dict(settings=copy.deepcopy(SETTINGS), origin=dict(self.birth),
                    version=version, effective=effective, counts=self.counts.copy(),
                    card_history=self.card_history.tolist(), size_history=self.size_history.tolist(),
                    clear=self.clear.save(), hand=self.hand.save())

    def restore(self, state, version, effective):
        require(self.aligned(self.birth['version'], self.birth['effective']) and
                type(state) is dict and state.keys() == self.snapshot(self.version, self.effective).keys() and
                strict(state['settings'], SETTINGS) and strict(state['origin'], self.birth) and
                state['version'] == version and state['effective'] == effective and
                type(state['counts']) is dict and state['counts'].keys() == self.counts.keys(),
                'changed auxiliary settings, state, or version')
        self.counts = dict(state['counts'])
        for key, dest in (('size_history', self.size_history), ('card_history', self.card_history)):
            v = state[key]
            require(type(v) is list and len(v) == len(dest) and all(map(nonneg, v)), 'invalid history')
            dest[:] = v
        self.clear.restore(state['clear'])
        self.hand.restore(state['hand'])
        self.version, self.effective = state['version'], state['effective']
        self.validate(version, effective)
