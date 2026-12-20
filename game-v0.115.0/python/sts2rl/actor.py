"""采集进程：管理一组引擎进程，用本地策略副本批量推理，把完整的对局轨迹送给学习进程。

两种对局：
- 战斗课程（mode 0）：按课程进度直接开一场战斗；终局奖励 = 胜负 + 血量变化 − 药水消耗，Boss 名额打赢再 +boss_win_bonus。
- 整局（mode 1）：A10 Defect 从 Neow 打到通关或死亡；每多到一层 +floor_reward，打过第一、二幕 Boss 各 +act1/act2_boss_reward，
  通关再 +victory_reward；血量势能（hp_potential，血量越低每点血越值钱）的变化记在导致变化的那一步（死时血量为 0，
  整局合计约为固定的 −run_hp_shaping，只是把“掉血不好、回血好”提前到发生的那一步）；
  非 Boss 战结束时按这场的净掉血再扣 combat_dmg_coef × 掉血 / 开打时最大生命，非 Boss 战里每用一瓶药水扣 run_potion_coef，
  遗物势能（每件 relic_coef）、牌组势能里的稀有卡（每张 rare_coef）的变化记在拿到（失去）遗物的那一步；
  deck_shaping > 0 时，同一幕内相邻两个非战斗决策之间牌组打分的变化 × deck_shaping 记在前一个决策上（现已关闭）。
每个采集进程中前 round(envs × run_fraction) 个引擎固定打整局，其余打战斗课程。
整局的引擎附带玩家快照（选路线时）和战斗信息（战斗开始时），攒进 SnapshotPools，战斗课程用来在真实牌组上练 Boss 和第二幕。
用真实快照练 Boss 的结果连同快照那一刻的局面视图一起送给学习进程，训练牌组打分头。
"""
from __future__ import annotations

import gzip
import hashlib
import json
import os
import queue
import time
import traceback
from collections import Counter, defaultdict, deque
from pathlib import Path
from types import SimpleNamespace
from typing import NamedTuple

import numpy as np
import torch

from sts2env import EngineError, VecEnv
from sts2env.protocol import ActionKind, DecisionKind, TokenKind, Zone, enemy_hp

from .archetypes import FORESTCRAFT_INITIAL_4, is_forestcraft, load_archetype_state, matching_snapshots, sample_train_archetypes, snapshot_archetypes
from .catalog import Catalog
from .config import BALANCED_CHOICES, deck_size_ref, deal_limits, practice_distribution, build_distribution
from .curriculum import CombatCurriculum, CurriculumConfig, SnapshotPools
from .downfall import (ACT_OF, FOCUS_KIND, RUN_KIND, RUN_TRAIN_SEED_PREFIX, TRAINING_BANK, DownfallPractice,
                       data_path, file_sha256, live_practice_ready, native_boss_matches,
                       native_run_route, practice_kind, whole_run_request)
from .features import Ragged, collate_ragged, deck_view
from .model import CO_POT_SLOTS, CombatOutcomeHeads, PolicyValueNet, held_potion_ids, load_state, use_tf32
from .replay import describe
from .room_log import RoomLog
from .archetypes import snapshot_uses_bosses, verified_boss_route
from .solver_pool import SolverPool
from . import winprob_online, rotation, mechanism, event_policy
from .value_probe import ActorProbe, reward_event

MODE_COMBAT, MODE_RUN = 0, 1


class GuardedValueActor(PolicyValueNet):
    """Training only. No parameter, buffer, public candidate or probability changes."""

    def forward_phi(self, batch):
        logits, value, phi, extra = self.forward_all(batch)
        value = rotation.guarded_baseline(value, extra["hl_logits"], self.hl_centers,
                                          self.cfg.hl_min, self.cfg.hl_max)
        return logits, value, phi


class _SentObservation(NamedTuple):
    """已提交的整局观测只需保留卡住日志的决策类型和通关余血奖励用的血量。"""
    decision: DecisionKind
    hp: int


class RunPolicyScore:
    """Local response of full-run wins to a logit shift on legal actions.

    For p_beta(a | x) proportional to p(a | x) exp(beta f(a, x)),
    the score at beta=0 is f(chosen) - E_p[f]. Aggregate at game level,
    not action level. This code never modifies the distribution or actions.
    """

    def __init__(self):
        self.rows = {}
        self.valid = True

    def indicator(self, key: str, chosen: bool, mass: float) -> None:
        if 1e-8 < mass < 1 - 1e-8:
            self._add(key, int(chosen) - mass, mass * (1 - mass))

    def _add(self, key: str, error: float, variance: float) -> None:
        r = self.rows.setdefault(key, [0., 0., 0])
        r[0] += float(error)
        r[1] += float(variance)
        r[2] += 1

    def measure(self, key, p, a, f):
        if len(f) <= 1 or max(f) - min(f) < 1e-8:
            return
        mean = sum(q * x for q, x in zip(p, f))
        var = sum(q * (x - mean) ** 2 for q, x in zip(p, f))
        if var > 1e-8:
            self._add(key, f[a] - mean, var)

    def actions(self, o, a, probabilities, vocab, room=None):
        if o.num_actions <= 1 or not self.valid:
            return
        A, D, T = ActionKind, DecisionKind, TokenKind
        d, ci = o.decision, o.cand_ints
        if d not in (D.MAP, D.SHOP, D.REST_SITE, D.REWARDS, D.CARD_REWARD, D.EVENT, D.COMBAT):
            return
        p = probabilities.tolist()
        ids = ci[:, 0].tolist()
        if not 0 <= a < len(p) or len(ids) != len(p) or not (0.99999 < sum(p) < 1.00001) or p[a] <= 0:
            self.valid = False
            return
        stage = str(o.act + 1)
        if d == D.COMBAT:
            groups = {}
            for option, prob in zip(ids, p):
                groups[option] = groups.get(option, 0.) + prob
            if len(groups) > 1:
                area = 'boss' + ('4' if o.act == 2 and o.header[24] else stage) if room == 'Boss' else 'other'
                for kind, mass in groups.items():
                    if kind != A.DISCARD_POTION and 1e-8 < mass < 1 - 1e-8:
                        self.indicator('combat/' + area + '/' + str(kind), ids[a] == kind, mass)
            return
        def categories(prefix, names):
            mass = {}
            for name, prob in zip(names, p):
                if name:
                    mass[name] = mass.get(name, 0.) + prob
            for name, total in mass.items():
                self.indicator(prefix + '/' + name, names[a] == name, total)

        if d == D.MAP:
            indices = ci[:, 2]
            if min(indices) < 0 or max(indices) >= len(o.tok_ints):
                return
            if not (o.tok_ints[indices, 0] == T.ROUTE_SUMMARY).all():
                return
            info = o.tok_feats[indices]
            prefix = 'map/' + stage + '/'
            for j, feature in ((2, 'monsters'), (3, 'elites'), (4, 'unknown'), (5, 'shops'), (6, 'fires'),
                               (10, 'camp_elite'), (18, 'elites_to_rest'), (19, 'fights_to_rest')):
                self.measure(prefix + feature, p, a, info[:, j].tolist())
            hp = o.hp / max(1, o.max_hp)
            prior = [2.55 * row[3] - 4 * max(0., row[18] + 0.3 * row[19] - 3.8 * hp) for row in info.tolist()]
            self.measure('route_prior', p, a, prior)
            categories('room/' + stage, [vocab[j].removeprefix('MAPNODE:') if 0 < j < len(vocab) else ''
                       for j in o.tok_ints[indices, 1].tolist()])
        elif d == D.EVENT:
            names = []
            for i, src in enumerate(ci[:, 1]):
                vid = int(o.tok_ints[src, 4]) if ids[i] == A.EVENT_OPTION and 0 <= src < len(o.tok_ints) else 0
                names.append(vocab[vid].removeprefix('RELIC.') if 0 < vid < len(vocab) and vocab[vid].startswith('RELIC.') else '')
            if sum(bool(x) for x in names) >= 2:
                categories('ancient', names)
        elif d == D.REST_SITE:
            band = 'low' if o.hp < .6 * o.max_hp else 'mid' if o.hp < .85 * o.max_hp else 'high'
            categories('rest/' + band, [cand_name(o, i, vocab).removeprefix('REST:') if k == A.REST_OPTION else ''
                                         for i, k in enumerate(ids)])
        elif d == D.REWARDS:
            labels = [cand_name(o, i, vocab) if k == A.TAKE_REWARD else 'leave' if k == A.LEAVE else '' for i, k in enumerate(ids)]
            categories('rewards/' + stage, [n if n in ('REWARD:CardReward', 'leave') else 'potion' if n.startswith('POTION.') else '' for n in labels])
        elif d in (D.SHOP, D.CARD_REWARD):
            names = [cand_name(o, i, vocab) for i in range(len(ids))]
            if d == D.SHOP:
                labels = [n.split('.')[0] if k == A.BUY else 'leave' if k == A.LEAVE else '' for k, n in zip(ids, names)]
                categories('shop/' + stage, labels)
                self.measure('route_prior', p, a, [2. if name == 'RELIC' else 0. for name in labels])
            else:
                self.indicator('reward_skip/' + stage, names[a] == 'ALT:SKIP',
                               sum(pi for pi, n in zip(p, names) if n == 'ALT:SKIP'))
            cards = [n.removeprefix('CARD.SHADOWVERSEBYDMOD_CARD_') if k in (A.BUY, A.PICK_CARD_REWARD)
                     and n.startswith('CARD.SHADOWVERSEBYDMOD_CARD_') else '' for k, n in zip(ids, names)]
            if any(cards):
                categories('card', cards)
                cats = {}
                for i, n in enumerate(cards):
                    j = ci[i, 1]
                    if n and 0 <= j < len(o.tok_ints) and o.tok_ints[j, 0] == T.CARD:
                        cats[i] = o.tok_feats[j]
                for j, k in ((0, 'cost'), (3, 'upgrade'), (5, 'has_attack'), (6, 'has_block'), (11, 'exhaust'), (15, 'innate')):
                    if j == 0:
                        f = [float(min(4, max(0, cats[i][j]))) if i in cats else 0. for i in range(len(ids))]
                    else:
                        f = [float(i in cats and cats[i][j] > 0) for i in range(len(ids))]
                    self.measure('draft/' + stage + '/' + k, p, a, f)

    def record(self, result, won):
        if not self.valid:
            result["skipped"] += 1
            return
        result["runs"] += 1
        result["wins"] += int(won)
        for key, (score, variance, count) in self.rows.items():
            values = result["data"].setdefault(key, [0, 0, 0., 0., 0., 0., 0.])
            values[0] += 1
            values[1] += count
            values[2] += score
            values[3] += score ** 2
            values[4] += variance
            values[5] += (int(won) - .5) * score
            values[6] += (int(won) - .5) * (score ** 2 - variance)


class RunPolicyReporter:
    """Append small, anonymous blocks of game-level sufficient statistics."""

    def __init__(self, folder, rank, size):
        self.size = size
        self.rank = rank
        self.path = Path(folder) / ("policy-response-rank-" + str(rank) + ".jsonl")
        self.block = None

    def finish(self, score, version, won):
        if self.block is None:
            self.block = dict(runs=0, wins=0, skipped=0, first=version, last=version, rank=self.rank, data={})
        self.block['first'] = min(version, self.block['first'])
        self.block['last'] = max(version, self.block['last'])
        score.record(self.block, won)
        if self.block["runs"] + self.block["skipped"] >= self.size:
            with self.path.open('a') as report:
                report.write(json.dumps(self.block, allow_nan=False, separators=(',', ':')) + '\n')
            self.block = None


class DownfallRematches:
    """Retry recent losses with fresh deals, inside the existing practice quotas only.

    Each actor owns a small, in-memory set per exercise. Only actual completed
    tower failures can populate it. A fresh seed is provided on every retry.
    No practiced game can recursively put itself back into the sampler.
    """
    def __init__(self, fraction, seed, capacity=64, uses=3, *, unseen_first=False, rotating=False,
                 limits=None, native80=False):
        if type(unseen_first) is not bool:
            raise ValueError("Expected a boolean rematch priority")
        self.unseen_first = unseen_first
        self.rotating = rotating
        self.native80 = native80
        if not 0 <= fraction <= 1 or capacity < 1 or uses < 1:
            raise ValueError("Invalid Downfall rematch settings")
        self.fraction = fraction
        self.capacity = capacity
        self.uses = uses
        self.limits = deal_limits({} if limits is None else limits)
        self.groups = defaultdict(list)
        self.rng = np.random.default_rng(seed)

    @staticmethod
    def remember(t, entry):
        """Called only for a current, direct map-to-combat transition."""
        slot = len(t.fought_bosses) - 1
        if (t.mode != MODE_RUN or not (t.req or {}).get(RUN_KIND)
                or not 0 <= slot <= 3 or entry.get("room") != "Boss"
                or not entry.get("snap") or entry.get("encounter") != t.fought_bosses[slot]
                or entry.get("act") != min(2, slot) or bool(entry.get("second")) != (slot == 3)):
            return
        if slot == 3 and entry.get("prev") != t.fought_bosses[2]:
            return
        if t.rematch_snapshots is None:
            t.rematch_snapshots = {}
        t.rematch_snapshots[slot] = entry["snap"]

    def record(self, t, final):
        from .downfall import native_run_result, FORESTCRAFT_ID
        req = t.req or {}
        seed = req.get("seed")
        if (not self.fraction or t.mode != MODE_RUN or not req.get(RUN_KIND)
                or t.spec.get("start_act") or not t.rematch_snapshots
                or final.stuck or final.victory or not getattr(final, "done", False)
                or not isinstance(seed, str) or not seed.startswith(RUN_TRAIN_SEED_PREFIX)
                or req.get("character") != FORESTCRAFT_ID or req.get("ascension") != 10
                or not req.get("shadowverse_bosses") or req.get("mode") != "run"
                or req.get("fixed_boss_hands") or req.get("bonus_hp")
                or (not self.rotating and tuple(req.get("archetypes") or ()) != tuple(FORESTCRAFT_INITIAL_4))
                or (self.rotating and (not req.get("archetypes") or req["archetypes"] != t.archetypes))
                or not native_run_result(t.boss_route, t.fought_bosses, False)):
            return ()
        last = len(t.fought_bosses) - 1
        results = dict(t.bosses)
        for i, enemy in enumerate(t.fought_bosses):
            if results.get(f"{min(2, i)}:{enemy}") is not (i < last):
                return ()
        added = []
        def store(kind, slot):
            snap = t.rematch_snapshots.get(slot)
            if not snap:
                return
            if self.rotating:
                rotation.native_pool(snap, t.archetypes, native80=self.native80)
            pool = self.groups[kind]
            if len(pool) >= self.capacity:
                pool.pop(0)
            # Snapshots are immutable serializations. No views or trajectories
            # are retained and no tower seed is copied into a retry.
            pool.append(dict(snap=snap, act=min(2, slot), enemy=t.fought_bosses[slot],
                             prev=t.fought_bosses[2] if slot == 3 else None,
                             following=t.boss_route[2][1] if kind == "chain" else None,
                             used=0))
            added.append(kind)
        if last >= 0:
            store(practice_kind(min(2, last), False, last == 3), last)
        if last >= 2:
            store("chain", 2)
        return tuple(added)

    def sample(self, request, version):
        """Replace only the sampled exercise with the same act and same type."""
        from .downfall import combat_spec
        key = practice_kind(request["act"], request.get("next_encounter"), request.get("second"))
        pool = self.groups.get(key)
        if (not self.fraction or not pool or request.get("second_fallback")
                or self.rng.random() >= self.fraction):
            return request, 0
        # The quota draw has already happened. Within it, give unused
        # starting states one chance before recycling previously seen states.
        # The original random draw remains uniform when the queue is caught up.
        unseen = [i for i, row in enumerate(pool) if row["used"] == 0] if self.unseen_first else None
        j = unseen[int(self.rng.integers(len(unseen)))] if unseen else int(self.rng.integers(len(pool)))
        entry = pool[j]
        fresh_seed = f"{request['seed']}-R{version}"
        spec = combat_spec(dict(act=entry["act"], player_snapshot=entry["snap"]),
                           entry["enemy"], fresh_seed, entry["following"])
        if self.rotating:
            spec["archetypes"], _ = rotation.native_pool(entry["snap"], native80=self.native80)
        if entry["prev"]:
            spec.update(second=True, prev_encounter=entry["prev"])
        entry["used"] += 1
        if entry["used"] >= self.limits.get(key, self.uses):
            pool.pop(j)
        return spec, entry["used"]


class Trajectory:
    __slots__ = ("mode", "obs", "actions", "logp", "logp_mu", "values", "rewards", "version", "vers", "hp_start", "max_hp", "potions", "spec", "floor", "act", "t0",
                 "snap", "snap_n", "view", "label_view", "phi", "phi_prev", "shaped", "hp_last", "hp_shaped", "choices", "pot_held", "pot_pending", "pot_wasted", "deck_phi", "deck_shaped",
                 "room", "cb_hp", "cb_max", "dmg_shaped", "pot_cost", "skip_cost", "relic_phi", "relic_shaped", "cb_key", "cb_floor", "bosses",
                 "elite_fights", "elite_pots", "boss_pots", "ancient", "cards", "req", "cb_log", "forced", "anc", "seg0", "stage2",
                 "wp_last", "wp_shaped", "wp_rows", "wp_deck", "wp_up", "wp_key",
                 "pg_last", "pg_shaped", "bv_last", "bv_shaped", "pq_v", "pq_entry", "tape", "cx_key", "probe", "gid", "sig", "ms_full",
                 "co_real", "cb_first", "co_pred", "seg_fill", "det", "srch_ctx", "srch_b3", "fight0", "nv", "archetypes",
                 "boss_route", "fought_bosses", "practice_kind", "practice_fractions", "policy_score", "rematch_snapshots", "rematch_attempt", "run_classes", "practice_law", "choice_observed", "control", "transition", "event_rows", "quest35", "pickers35")

    def __init__(self, mode: int, version: int, spec: dict):
        self.mode, self.version, self.spec = mode, version, spec
        self.archetypes = None  # 本局绑定的 4 体系列表（供 SnapshotPools 与开幕快照原样携带）
        self.boss_route = None
        self.fought_bosses = []
        self.practice_kind = self.practice_fractions = None
        self.policy_score = None
        self.rematch_snapshots = None
        self.rematch_attempt = 0
        self.run_classes = None
        self.practice_law = None
        self.choice_observed = []
        self.event_rows = []
        self.quest35 = None
        self.pickers35 = []
        self.control = False
        self.transition = None
        self.req = None     # 这一局的 reset 请求（卡住时记进 stuck.jsonl，照着重放可复现）
        self.cb_log = None  # 整局：当前战斗抽中要记房间结果时，开打时的那一半记录（room_log.py）
        self.obs, self.actions, self.logp, self.values, self.rewards = [], [], [], [], []
        self.logp_mu = []   # 每一步实际出手的概率（含强制探索，explore_logmu）的对数；logp 为策略自己的概率，只用来算 KL
        self.forced = []    # 每一步是否被强制探索改过（explore_probs）：这些步是离策略的，学习端特殊处理
        self.nv = []        # 运气校正（config.luck_cv）：这一步之后“平均运气下”的下一步价值 V̄，没算的为 nan；学习端算 δ 时代替真实下一步的价值
        self.det = []       # 每一步是不是照部署方式确定性出手的（search_collect_rooms 的战斗：不犹豫取最大、犹豫时搜索；学习端不进策略梯度）
        self.srch_ctx = None    # search_collect：当前战斗的上下文（第三幕第一个 Boss、开打层数），整局搜索的路上奖励要用
        self.srch_b3 = 0        # search_collect：这一局已开打的第三幕 Boss 场数
        self.anc = []       # 每一步是不是古神三选一的界面（只用于统计，决策记录 202）
        self.vers = []      # 每一步实际用的权重版本：长局跨好几个版本，学习端按步判断是否过旧
        self.tape = None    # 抽中另存回放的整局：每步的 replay.describe（config.run_replay_frac，决策记录 236）
        self.probe = None   # 只读价值诊断的整局标识与分段边界，不进动作或目标计算
        self.cx_key = None  # 战斗定向探索（决策记录 238）上一次抽签的（层数, 第几场, 回合）：每个回合只抽一次
        self.wp_last = None     # 胜率势能（决策记录 189）：上一步的势能 Φ；wp_shaped 为这一局势能塑形的合计
        self.wp_shaped = 0.0
        self.wp_rows = {}       # 胜率模型的训练样本：{层: [(数值特征, 袋子), ...]}，每层最多 wp_per_floor 步（蓄水池抽样）
        self.wp_deck, self.wp_up = [], 0    # 最近一次战斗外的牌组与升级张数（战斗中沿用）
        self.wp_key = None      # 上一次算势能的时刻（winprob_online.checkpoint）
        self.pg_last = None     # 进度势能（决策记录 191）：上一次的势能与这一局的塑形合计
        self.pg_shaped = 0.0
        self.gid = os.urandom(8).hex()     # 局编号：整局分段送出时学习端靠它把同一局的各段接起来（局外优势跨段计算，决策记录 255）
        self.ms_full = 0.0  # 里程碑奖励逐步撤掉（决策记录 271）：这一局按原系数本该拿到的里程碑合计（层数、各幕 Boss），通关时补回撤掉的部分
        self.sig = []       # 同种子成组采集（决策记录 267）：整局里局外决策那一帧的签名（frame_sig），其余步为 0；学习端据此找同组里走到同一局面的局
        self.bv_last = None     # 构筑价值势能（决策记录 252）：上一个战斗外决策的势能与这一局的塑形合计
        self.bv_shaped = 0.0
        self.pq_v = None        # 按学习潜力选题（决策记录 226）：练习用的快照入池时的价值估计
        self.pq_entry = None    # 整局里第三幕第一个 Boss 开打这一步：算完价值后记到池里的这一条上
        self.stage2 = None  # 连打练习（spec 带 next_encounter）：第二场开打后的第一步下标，没打到为 None
        self.seg0 = 0       # 整局分段提交（run_segment_steps）：还没送出的部分从这一步起；各列表仍存整局，下标不变
        self.hp_start = self.max_hp = None
        self.potions = 0
        self.floor = self.act = 0
        self.t0 = time.time()
        self.snap = None    # 整局：最近一次选路线时的玩家快照
        self.snap_n = -10   # 拿到这份快照时已有的步数（只收选路之后紧接着开打的战斗入练习池，决策记录 206）
        self.view = None    # 及那一刻的局面视图
        self.label_view = None   # 战斗课程：用真实快照练 Boss 时，快照那一刻的局面视图（结果是它的打分标签）
        self.phi = []       # 整局：每一步的牌组打分（战斗中的步为 nan）
        self.phi_prev = None     # 上一个非战斗决策的 (步下标, 幕, 打分)
        self.shaped = 0.0   # 牌组打分带来的奖励合计
        self.hp_last = None       # 整局：上一步的血量势能（hp_potential）
        self.hp_shaped = 0.0     # 血量塑形的奖励合计
        self.choices = Counter()  # 整局：局外决策选了什么（choice_key）
        self.pot_held = None      # 有未结清的弃药时，记录上一帧药水瓶数
        self.pot_pending = []     # 丢了药水、还没领到新药水的那几步（步下标）
        self.pot_wasted = 0       # 白丢的药水瓶数（受了惩罚的）
        self.deck_phi = None      # 整局：上一个战斗外决策时的牌组势能（deck_potential）
        self.deck_shaped = 0.0    # 牌组规模与升级塑形的奖励合计
        self.room = None          # 整局：当前战斗的房间类型（Monster、Elite、Boss），战斗外为 None
        self.fight0 = 0           # 整局：当前战斗开打时已有的步数（单场战斗步数上限 max_steps_fight 用）
        self.cb_hp = self.cb_max = 0   # 整局：当前战斗开打时的血量、最大生命
        self.dmg_shaped = 0.0     # 非 Boss 战掉血扣分合计
        self.pot_cost = 0.0       # 非 Boss 战用药水扣分合计
        self.skip_cost = 0.0      # 放弃无负面遗物、金币的扣分合计（决策记录 160）
        self.elite_fights = 0     # 整局：打了几场精英战
        self.elite_pots = 0       # 整局：精英战里用了几瓶药水
        self.boss_pots = []       # 整局：每场 Boss 战开打时 (幕, 手上的药水瓶数)
        self.ancient = {}           # 古神三选一遗物：{(层数, 提供的遗物): (幕, 选中的遗物或 None)}
        self.cards = {}             # 选牌奖励：{(层数, 提供的牌): (幕, 选中的牌或 None)}，同评测的 card_offer
        self.relic_phi = None     # 整局：上一步的遗物势能
        self.relic_shaped = 0.0   # 遗物塑形的奖励合计
        self.cb_key = None        # 整局：最近一场战斗（"幕:房间类型:遭遇"，幕从 0 起）及其所在层，用来记死因
        self.cb_floor = -1
        self.bosses = []          # 整局：打过的每场 Boss ["幕:遭遇", 是否打赢]；卡住时正在打的那场不计
        # 跳过稳赢战斗（config.skip_easy，reports/跳过稳赢战斗方案.md）
        self.co_real = False      # 这一局完全真打（开局时以 skip_real_runs 的概率指定），不跳过任何战斗
        self.cb_first = False     # 整局：下一次推理的这一帧是一场战斗的第一帧
        self.co_pred = None       # 整局：这场战斗够条件但真打了（或在完全真打的局里），开战时的预测，打完算校准残差
        self.seg_fill = 0         # 整局分段：这一段里跳过的战斗折合的步数（按这类战斗的平均步数补上，分段长度与原来一样）


_STOP = None


def run_actor(rank: int, cfg, weights_path: str, out_queue, stop_event) -> None:
    global _STOP
    _STOP = stop_event
    # 采集进程（连同之后创建的线程和引擎子进程，nice 按线程继承）让学习进程优先用 CPU：
    # 4090 机上 CPU 被 256 个引擎占满时，学习一次从 3.05 秒降到 2.89 秒，训练吞吐 +6.5%（2026-10-26 实测）
    if cfg.actor_nice:
        try:
            os.nice(cfg.actor_nice)
        except OSError:
            pass
    try:
        _actor_loop(rank, cfg, weights_path, out_queue, stop_event)
    except Exception:
        out_queue.put(("error", rank, traceback.format_exc()))
    finally:
        # 退出时不等待队列把剩余数据写完：学习进程可能已经不在，等待会让本进程永远挂住
        out_queue.cancel_join_thread()


def card_offer(o, a: int, vocab: list[str]) -> tuple[tuple[str, ...], str | None]:
    """选牌奖励界面（评测与训练整局都记，2026-10-29 起训练也记）：提供的牌（词表名去掉 CARD. 前缀，按候选顺序）与选中的牌（跳过等其他选项为 None）。"""
    names, picked = [], None
    for k in range(o.num_actions):
        if int(o.cand_ints[k][0]) == ActionKind.PICK_CARD_REWARD:
            n = cand_name(o, k, vocab).removeprefix("CARD.")
            names.append(n)
            if k == a:
                picked = n
    return tuple(names), picked


def ancient_offer(o, a: int, vocab: list[str]) -> tuple[tuple[str, ...], str | None] | None:
    """古神（先古）三选一遗物（2026-10-27 起记录）：事件里至少两个选项各附带一件遗物时，返回 (这些遗物，去掉 RELIC. 前缀、按候选顺序,
    选中的那件；选了不带遗物的选项为 None)；不是这种界面返回 None。涅奥与各幕开头的古神都是这样的界面。"""
    if o.decision != DecisionKind.EVENT:
        return None
    rel = {}
    for k in range(o.num_actions):
        if int(o.cand_ints[k][0]) == ActionKind.EVENT_OPTION and int(o.cand_ints[k][1]) >= 0:
            r = int(o.tok_ints[int(o.cand_ints[k][1]), 4])
            if 0 < r < len(vocab):
                rel[k] = vocab[r].removeprefix("RELIC.")
    if len(rel) < 2:
        return None
    return tuple(rel.values()), rel.get(a)


def ancient_rows(obs, modes, vocab: list[str]) -> np.ndarray:
    """先古界面是观测属性：无论强制探索关闭、过期或未配置先古概率，都要记录。"""
    return np.array([mode == MODE_RUN and is_macro(o) and ancient_offer(o, 0, vocab) is not None
                     for o, mode in zip(obs, modes)], dtype=bool)


EXPLORE_KINDS = {DecisionKind.CARD_REWARD: "card_reward", DecisionKind.SHOP: "shop", DecisionKind.REST_SITE: "rest",
                 DecisionKind.EVENT: "event", DecisionKind.CARD_SELECT: "card_select", DecisionKind.MAP: "map"}


def explore_spec(o, vocab: list[str], probs: dict, temper: dict | None = None) -> tuple | None:
    """这个界面的强制探索规则：(类别, 改选概率, 古神三选一时带遗物的选项掩码否则 None, 温度改选参数 (T, ε) 否则 None)；不会改选时返回 None。
    古神三选一（ancient_offer）只在带遗物的其他选项里选；其余类别在除抽中动作以外的全部合法选项里选。
    temper（config.explore_temper，决策记录 202）里有这个类别时，替代项按 swap_dist 抽，否则均匀抽。"""
    if o.num_actions < 2:
        return None
    if ancient_offer(o, 0, vocab) is not None:
        kind = "ancient"
        rel = np.array([int(o.cand_ints[k][0]) == ActionKind.EVENT_OPTION and int(o.cand_ints[k][1]) >= 0
                        and 0 < int(o.tok_ints[int(o.cand_ints[k][1]), 4]) < len(vocab) for k in range(o.num_actions)])
    else:
        kind, rel = EXPLORE_KINDS.get(o.decision), None
    p = probs.get(kind, 0.0) if kind else 0.0
    tp = (temper or {}).get(kind)
    return (kind, p, rel, None if tp is None else (float(tp[0]), float(tp[1]))) if p > 0 else None


def swap_dist(pi: np.ndarray, pool: list[int], tp: tuple[float, float]) -> np.ndarray:
    """温度改选（决策记录 202）：替代项 pool 上的抽取概率 = (1 − ε)·π^(1/T) 归一 + ε / |pool|。π 在 pool 上全为 0 时退为均匀。"""
    t, eps = tp
    w = np.power(np.maximum(pi[pool], 0.0), 1.0 / t)
    s = w.sum()
    base = w / s if s > 0 else np.full(len(pool), 1.0 / len(pool))
    return (1 - eps) * base + eps / len(pool)


def explore_choice(o, a: int, vocab: list[str], probs: dict, rng, spec=None, pi: np.ndarray | None = None) -> tuple[str, int] | None:
    """强制探索（config.explore_probs）：这一步要改选时返回 (类别, 改选的动作)，否则 None。spec 为 explore_spec 的结果（不给就现算，
    这时不用温度改选）。温度改选的类别要给 pi（策略在全部合法动作上的概率，与 explore_logmu 用的同一份）。"""
    spec = spec if spec is not None else explore_spec(o, vocab, probs)
    if spec is None:
        return None
    kind, p, rel, tp = spec
    pool = [k for k in range(o.num_actions) if k != a and (rel is None or rel[k])]
    if not pool or rng.random() >= p:
        return None
    if tp is None:
        return kind, int(pool[int(rng.integers(len(pool)))])
    return kind, int(pool[int(rng.choice(len(pool), p=swap_dist(np.asarray(pi, np.float64), pool, tp)))])


def explore_logmu(pi: np.ndarray, b: int, spec) -> float:
    """强制探索下动作 b 实际被选的概率（行为分布 μ）的对数（决策记录 197）。pi 为策略在全部合法动作上的概率。
    策略抽中 a 后以概率 p 换成 pool(a) 里按 q_a 抽的一个：μ(b) = Σ_a π(a)·[(1−p)·1(b = a) + p·q_a(b)]。
    均匀改选 q_a = 1 / |pool(a)|：一般类别 pool(a) 为 a 以外的全部选项，μ(b) = (1−p)π(b) + p(1−π(b))/(n−1)；古神三选一 pool(a) 为 a 以外带遗物的选项。
    温度改选（决策记录 202）q_a 为 swap_dist(π, pool(a))，逐个 a 加总（局外界面选项少，n² 的开销可以忽略）。"""
    _, p, rel, tp = spec
    n = len(pi)
    if tp is not None:
        mu = 0.0
        for a in range(n):
            pool = [k for k in range(n) if k != a and (rel is None or rel[k])]
            if not pool:
                mu += pi[a] * (a == b)
                continue
            mu += pi[a] * (1 - p) * (a == b)
            if b in pool:
                mu += pi[a] * p * swap_dist(pi, pool, tp)[pool.index(b)]
    elif rel is None:
        mu = (1 - p) * pi[b] + p * (1 - pi[b]) / (n - 1)
    else:
        size = rel.sum() - rel.astype(np.int64)         # 抽中 a 时可换的选项数
        share = np.where(size > 0, pi / np.maximum(size, 1), 0.0)
        stay = np.where(size > 0, 1 - p, 1.0)            # 没得换的（理论上不会有）原样保留
        mu = stay[b] * pi[b] + (p * (share.sum() - share[b]) if rel[b] else 0.0)
    return float(np.log(max(mu, 1e-12)))


def combat_explore_spec(o, t: "Trajectory", vocab: list[str], table: dict, room: str | None, gate: dict) -> tuple | None:
    """战斗定向探索（config.combat_explore，决策记录 238）这一步的规则：(名单牌名, 各自的出牌候选, 各自的举手概率)；不抽签时返回 None。
    名单牌按 table[牌][room] 取概率，只收只有一个出牌候选的（有目标的牌、手里同名的有两张都不收）。这一回合第一次有名单牌可打时记下
    t.cx_key（层数、第几场 header[23]、回合），同一回合后面的决策不再抽签；门关（现在结束回合预计掉血不低于当前生命的 loss_frac，或本回合能杀光
    全部敌人）时这一回合也算抽过、不改，返回 None。"""
    if not table or room is None or not o.in_combat or o.decision != DecisionKind.COMBAT:
        return None
    g = np.flatnonzero(o.tok_ints[:, 0] == TokenKind.GLOBAL)
    key = (int(o.floor), int(o.header[23]), int(o.tok_feats[g[0], 9]) if len(g) else -1)     # 回合数是全局记录的特征 9（回放里的 g[7]）
    if t.cx_key == key:
        return None
    cand: dict[str, list[int]] = {}
    for k in range(o.num_actions):
        if int(o.cand_ints[k, 0]) != ActionKind.PLAY_CARD:
            continue
        tok = int(o.cand_ints[k, 1])
        vid = int(o.tok_ints[tok, 1]) if tok >= 0 else 0
        name = vocab[vid] if 0 < vid < len(vocab) else None
        if name is not None and float((table.get(name) or {}).get(room, 0.0)) > 0:
            cand.setdefault(name, []).append(k)
    picks = [(n, ks[0]) for n, ks in cand.items() if len(ks) == 1]
    if not picks:
        return None
    t.cx_key = key
    kind, tf = o.tok_ints[:, 0], o.tok_feats
    cre = np.flatnonzero(kind == TokenKind.CREATURE)
    me = [j for j in cre if tf[j, 5]]
    if me and gate.get("loss_frac") is not None and tf[me[0], 17] >= float(gate["loss_frac"]) * tf[me[0], 0]:
        return None
    foes = [j for j in cre if int(o.tok_ints[j, 2]) == Zone.ENEMY and tf[j, 3]]
    if gate.get("kill") and foes and all(tf[j, 19] >= 1 for j in foes):
        return None
    names = [n for n, _ in picks]
    return names, np.array([k for _, k in picks], np.int64), np.array([float(table[n][room]) for n in names], np.float64)


def combat_explore_q(ps: np.ndarray) -> tuple[np.ndarray, float]:
    """举手抽签：每张牌独立以 ps[i] 举手，有人举手就在举手的牌里均匀选一张。返回 (q：最后选到各张牌的概率, q_any：有人举手的概率)。
    对举手集合 S 枚举：q_c = Σ_{S∋c} Π_{i∈S} p_i · Π_{i∉S} (1 − p_i) / |S|。名单牌只有几张，2^n 可以忽略。"""
    n = len(ps)
    q = np.zeros(n)
    for m in range(1, 1 << n):
        s = [i for i in range(n) if m >> i & 1]
        w = float(np.prod([ps[i] if m >> i & 1 else 1 - ps[i] for i in range(n)]))
        q[s] += w / len(s)
    return q, float(1 - np.prod(1 - ps))


def combat_explore_choice(a: int, spec, rng) -> tuple[str, int] | None:
    """战斗定向探索：要改选时返回 (牌名, 改选的动作)，否则 None。策略抽中的 a 已经是名单牌时不改（也不抽签）。"""
    names, ks, ps = spec
    if a in ks:
        return None
    up = np.flatnonzero(rng.random(len(ps)) < ps)
    if not len(up):
        return None
    j = int(up[int(rng.integers(len(up)))])
    return names[j], int(ks[j])


def combat_explore_logmu(pi: np.ndarray, b: int, spec) -> float:
    """战斗定向探索下动作 b 的行为概率 μ 的对数。π(P) 为名单牌候选的策略概率之和，q、q_any 见 combat_explore_q：
    b 在 P 里时 μ(b) = π(b) + (1 − π(P))·q_b，否则 μ(b) = π(b)·(1 − q_any)。"""
    _, ks, ps = spec
    q, q_any = combat_explore_q(ps)
    pp = float(pi[ks].sum())
    hit = np.flatnonzero(ks == b)
    mu = pi[b] + (1 - pp) * q[hit[0]] if len(hit) else pi[b] * (1 - q_any)
    return float(np.log(max(mu, 1e-12)))


def offer_counts(offers: dict) -> dict[str, list[int]]:
    """一局的三选一记录 → {名字: [第1/2/3幕提供次数, 第1/2/3幕选中次数]}；"_SCREEN" 记各幕界面数与没选的次数。
    offers 以 (层数, 提供的东西) 为键，同一界面离开又回来再选，只按最后一次算。选牌奖励（评测的 cards）与古神遗物都用它。"""
    out: dict[str, list[int]] = {}
    for (_, names), (act, picked) in offers.items():
        if not names:
            continue
        act = min(max(act, 0), 2)
        scr = out.setdefault("_SCREEN", [0] * 6)
        scr[act] += 1
        scr[3 + act] += picked is None
        for n in names:
            out.setdefault(n, [0] * 6)[act] += 1
        if picked is not None:
            out[picked][3 + act] += 1
    return out


def merge_counts(items) -> dict[str, list[int]]:
    out: dict[str, list[int]] = {}
    for c in items:
        for n, v in (c or {}).items():
            acc = out.setdefault(n, [0] * len(v))
            for j, x in enumerate(v):
                acc[j] += x
    return out


def frame_sig(o) -> int:
    """一帧的签名（决策记录 267）：记录、记录特征与候选三张表的 64 位摘要。引擎确定，同种子、同样的动作走到的同一局面签名相同；
    头部不算（第 12、14 项按进程累计）。0 留作“没有签名”。"""
    h = hashlib.blake2b(digest_size=8)
    for a in (o.tok_ints, o.tok_feats, o.cand_ints):
        h.update(np.ascontiguousarray(a).tobytes())
    return int.from_bytes(h.digest(), "little", signed=True) or 1


def downfall_temperatures(cfg):
    """Training sampling law, including practice only when explicitly enabled."""
    from .config import choice_temperatures, preview_distribution
    choice = choice_temperatures(cfg)
    preview = preview_distribution(cfg)
    practice = practice_distribution(cfg)
    build = build_distribution(cfg)
    control = validate_tempered_control(cfg)
    mix = float(getattr(cfg, "downfall_tempered_mix", 0.0))
    if not 0.0 <= mix <= 1.0:
        raise ValueError("downfall_tempered_mix must be in [0, 1]")
    if mix == 0:
        return None
    macro = float(cfg.downfall_macro_temperature)
    combat = float(cfg.downfall_combat_temperature)
    if not all(np.isfinite(t) and t > 0 for t in (macro, combat)):
        raise ValueError("Downfall temperatures must be finite and positive")
    if getattr(cfg, "downfall_opening_temperature", 1.0) != 1.0:
        raise ValueError("Use either whole-run temperature mixing or the opening experiment")
    if macro == combat == 1:
        return None
    if getattr(cfg, "downfall_class_sampling", False):
        return (mix, macro, combat, "class_mass_v2", *control, *practice, *build, *preview, *choice)
    return mix, macro, combat


def observe_choice(logp, groups, selected, *, probabilities=None):
    """A single mean-zero score for the greedily selected class plus its sampling mass.

    Only for training diagnostics after the action. Does not read the game, RNG,
    rewards or value. The score of a deterministic decision is exactly zero.
    """
    if len(groups) == 1:
        return 0., 1., 1.
    p = np.exp(logp.astype(np.float64)) if probabilities is None else probabilities
    mass = np.bincount(groups, weights=p)
    mass /= mass.sum()
    best = mass.argmax()
    prob = float(mass[best])
    picked = groups[selected]
    return float(picked == best) - prob, prob, float(mass[picked])


def sampling_fields(run, macro, classes, control):
    """One host matrix for the step flags and per-action equivalence map."""
    rows, width = classes.shape
    if len(run) != rows or len(macro) != rows or (control is not None and len(control) != rows):
        raise ValueError("Mismatched batch of Downfall sampling inputs")
    result = np.empty((rows, width + 3), np.int32)
    result[:, 0] = run
    result[:, 1] = macro
    result[:, 2] = False if control is None else control
    result[:, 3:] = classes
    return result


def has_upgrade_preview(o):
    """One public classification for the whole actor menu, including skip entries."""
    if o.decision != DecisionKind.CARD_SELECT or not is_macro(o):
        return False
    refs = o.cand_ints[:, 2]
    refs = refs[refs >= 0]
    if not len(refs):
        return False
    if refs.max() >= len(o.tok_ints):
        raise ValueError("Invalid preview reference")
    tokens = o.tok_ints[refs]
    # C33 event-effect previews point to the public SelectPrompt (always
    # after the global token). Keep the original collection temperature.
    return bool(((tokens[:, 0] == TokenKind.CARD) & (tokens[:, 2] == Zone.UPGRADE_PREVIEW)
                 & (tokens[:, 3] <= 0)).any())


def preview_rows(data, macro):
    """Vectorized actor predicate for ragged PPO samples, before the minibatch permutation."""
    keep = macro & (data.header[:, 1] == int(DecisionKind.CARD_SELECT))
    result = np.zeros(len(data), dtype=bool)
    if keep.any():
        rows = np.flatnonzero(keep)
        lengths = np.diff(data.cand_off)[rows]
        starts = data.cand_off[rows] - (np.cumsum(lengths) - lengths)
        indices = np.repeat(starts, lengths) + np.arange(lengths.sum())
        refs = data.cand_ints[indices, 2]
        valid = refs >= 0
        which = np.repeat(rows, lengths)[valid]
        tok = data.tok_off[which] + refs[valid]
        if np.any(tok >= data.tok_off[which + 1]):
            raise ValueError("Invalid preview reference in learner")
        tokens = data.tok_ints[tok]
        preview = ((tokens[:, 0] == TokenKind.CARD) & (tokens[:, 2] == Zone.UPGRADE_PREVIEW)
                   & (tokens[:, 3] <= 0))
        result[which[preview]] = True
    return result


DECK_CHOICE, PILE_CHOICE, DRAFT_CHOICE, SHOP_CHOICE = 1, 2, 3, 4
# CI[4] is the public C35 deck operation. Event menus use source 5.
ENCHANT_CHOICE = 6
ENCHANT_SHARE = .25
ENCHANT_TEMP = 64.
ENCHANT_SCALE = 384.
_COMBAT_PILES = (Zone.DRAW, Zone.DISCARD, Zone.EXHAUST)

CHEST_CHOICE, FORGE_CHOICE, FEATHER_CHOICE, BOARD_CHOICE = range(7,11)
_QUEST_SCREENS = (DecisionKind.TREASURE, DecisionKind.REST_SITE, DecisionKind.MAP, DecisionKind.REWARDS)


def quest_zone(decision, ci, cf, ti, tf):
    # Classify a whole decision, never an option. No state from extra,
    # rewards, RNG, policy logits or a previous frame. Both paths use the
    # same local token references, including after deferred macro slicing.
    if len(ci) < 2:
        return 0
    if decision == DecisionKind.TREASURE:
        if np.any((ci[:,0] == ActionKind.SKIP_RELIC) & (cf[:,0] == 1)):
            return CHEST_CHOICE
    elif decision == DecisionKind.MAP:
        refs = ci[ci[:,0] == ActionKind.MAP_MOVE,2]
        if len(refs) >= 2 and min(refs) >= 0 and tf.shape[1] > 20:
            if np.all(ti[refs,0] == TokenKind.ROUTE_SUMMARY):
                reach = tf[refs,20] == 1
                if np.any(reach) and not np.all(reach):
                    return FEATHER_CHOICE
    elif decision == DecisionKind.REST_SITE:
        if any(k == ActionKind.REST_OPTION and j >= 0 and ti[j,1] == 6786 for k,j,*_ in ci.tolist()):
            return FORGE_CHOICE
    elif decision == DecisionKind.REWARDS:
        if any(k == ActionKind.TAKE_REWARD and j >= 0 and ti[j,1] == 6731 for k,j,*_ in ci.tolist()):
            return BOARD_CHOICE
    return 0




def choice_zone(o, macro, preview, *, balanced=False):
    """Use the source (A) for the full menu. Upgrade previews on B take precedence."""
    if balanced and macro:
        if o.decision == DecisionKind.CARD_REWARD:
            return DRAFT_CHOICE
        if o.decision == DecisionKind.SHOP:
            return SHOP_CHOICE
        if o.decision in _QUEST_SCREENS:
            return quest_zone(o.decision, o.cand_ints, o.cand_feats, o.tok_ints, o.tok_feats)
    if o.decision != DecisionKind.CARD_SELECT or preview:
        return 0
    result = 0
    # Only a linked deck target, never an enchantment on an unrelated
    # source card, an event option, a forge or a combat pile.
    for action, j, target, _, purpose in o.cand_ints.tolist():
        if j < 0:
            continue
        if j >= len(o.tok_ints):
            raise ValueError("Invalid card selection source")
        z = o.tok_ints[j, 2]
        if macro and z == Zone.DECK:
            if balanced and purpose == 1 and action == ActionKind.SELECT_CARD and target >= 0:
                return ENCHANT_CHOICE
            result = DECK_CHOICE
        elif not macro and z in _COMBAT_PILES:
            result = PILE_CHOICE
    return result


def choice_zones(data, macro, previews, *, balanced=False):
    """Reconstruct the same menu code from local references after slicing or reordering."""
    rows = np.flatnonzero((data.header[:, 1] == DecisionKind.CARD_SELECT) & ~previews)
    result = np.zeros(len(data), dtype=np.int32)
    if balanced:
        result[macro & (data.header[:, 1] == DecisionKind.CARD_REWARD)] = DRAFT_CHOICE
        result[macro & (data.header[:, 1] == DecisionKind.SHOP)] = SHOP_CHOICE
        for i in np.flatnonzero(macro & np.isin(data.header[:,1], _QUEST_SCREENS)):
            c = slice(data.cand_off[i], data.cand_off[i+1])
            t = slice(data.tok_off[i], data.tok_off[i+1])
            result[i] = quest_zone(data.header[i,1], data.cand_ints[c], data.cand_feats[c],
                                   data.tok_ints[t], data.tok_feats[t])
    if len(rows):
        lengths = np.diff(data.cand_off)[rows]
        starts = data.cand_off[rows] - (np.cumsum(lengths) - lengths)
        idx = np.repeat(starts, lengths) + np.arange(lengths.sum())
        refs = data.cand_ints[idx, 1]
        valid = refs >= 0
        which = np.repeat(rows, lengths)[valid]
        ids = data.tok_off[which] + refs[valid]
        if np.any(ids >= data.tok_off[which + 1]):
            raise ValueError("Invalid card selection source in learner")
        zones = data.tok_ints[ids, 2]
        deck = macro[which] & (zones == Zone.DECK)
        result[which[deck]] = DECK_CHOICE
        if balanced:
            c = data.cand_ints[idx[valid]]
            tagged = (c[:, 4] == 1) & (c[:, 0] == ActionKind.SELECT_CARD) & (c[:, 2] >= 0)
            result[which[deck & tagged]] = ENCHANT_CHOICE
        result[which[~macro[which] & np.isin(zones, _COMBAT_PILES)]] = PILE_CHOICE
    return result


def build_rows(decision):
    """Use only the public screen type, never a score, item ID or action index."""
    return (decision == int(DecisionKind.CARD_REWARD)) | (decision == int(DecisionKind.SHOP))


def staged_run_logits(logits, run, macro, settings, classes, control, *, build=None, preview=None, zone=None):
    """Submit one non-blocking copy before sampling on the actor's stream.

    The CPU partition is retained separately for PPO. The PyTorch pinned
    allocator tracks the async tensor copy until its stream is done.
    """
    if not logits.is_cuda:
        return tempered_run_logits(logits, run, macro, settings, classes, control, build=build, preview=preview, zone=zone)
    if control is not None and build is not None:
        raise ValueError("Control and build sampling are mutually exclusive")
    # The optional fields never coexist. Keep the original single pinned transfer.
    field = control if build is None else build
    if preview is not None:
        if build is None or len(preview) != len(run) or len(settings) not in (12, 16):
            raise ValueError("Expected one upgrade flag per menu with build sampling")
        # One pinned transfer. The two bits are independent.
        field = np.asarray(build, np.int32) | (np.asarray(preview, np.int32) << 1)
    if zone is not None:
        if preview is None or len(zone) != len(run) or len(settings) != 16:
            raise ValueError("Expected one source code per menu with preview sampling")
        field |= np.asarray(zone, np.int32) << 2
        if (settings[12] in BALANCED_CHOICES and not np.any(build)
                and not (settings[12] == "choice_class_v5" and np.any(zone >= ENCHANT_CHOICE))):
            # No affected rows in this small actor batch. Keep the original GPU work.
            settings = (*settings[:12], "choice_class_v1", *settings[13:])
    host = torch.from_numpy(sampling_fields(run, macro, classes, field)).pin_memory()
    batch = host.to(logits.device, non_blocking=True)
    return tempered_run_logits(logits, batch[:, 0], batch[:, 1], settings, batch[:, 3:],
                               batch[:, 2] if control is not None else None,
                               build=batch[:, 2] & 1 if build is not None else None,
                               preview=batch[:, 2] & 2 if preview is not None else None,
                               zone=batch[:, 2] >> 2 if zone is not None else None,
                               event_batch=zone is not None and bool((zone == event_policy.ZONE).any()))


def sampling_control(gid, settings):
    """The trajectory ID is independently random. Assign once, before any action.

    Reconstruct on all segments, including independently sharded macro data.
    Neither training seed, deal, state, value nor game outcome is a feature.
    """
    if settings is None or len(settings) != 8:
        return False
    if not isinstance(gid, str) or len(gid) != 16 or any(x not in "0123456789abcdef" for x in gid):
        raise ValueError("Expected a random Downfall episode ID")
    return int(gid, 16) < int(settings[4] * (1 << 64))


def validate_tempered_control(cfg):
    control = getattr(cfg, "downfall_sampling_control", [])
    if not isinstance(control, list):
        raise ValueError("Expected a list for the Downfall control group")
    if not control:
        return ()
    if (len(control) != 4 or any(type(v) not in (int, float) or not np.isfinite(v) for v in control)
            or not 0 < control[0] < 1 or not 0 < control[1] < 1 or min(control[2:]) <= 0
            or not cfg.downfall_full_run or not getattr(cfg, "downfall_class_sampling", False)
            or not 0 < cfg.downfall_tempered_mix < 1
            or (cfg.downfall_macro_temperature == cfg.downfall_combat_temperature == 1.)):
        raise ValueError("Invalid Downfall control group for mixed categorical sampling")
    return tuple(map(float, control))


def pack_run_classes(rows, cand_off):
    """Retain the public choice partitions already used to sample each step."""
    sizes = np.diff(cand_off)
    if len(rows) != len(sizes) or not len(sizes) or sizes.min() < 1:
        raise ValueError("Invalid Downfall class-map segment")
    width = int(sizes.max())
    packed = np.broadcast_to(np.arange(width, dtype=np.int32), (len(rows), width)).copy()
    for i, row in enumerate(rows):
        if len(row) != sizes[i]:
            raise ValueError("Missing action class in segment")
        packed[i, :len(row)] = row
    return packed


def concat_run_classes(pieces, cand_off, *, allow_practice=False, group_practice=False):
    """Join actor segments and delayed macro rows in the order PPO consumes.

    Columns are local candidate slots, even after a macro prefix is sliced.
    Unused positions and ungrouped practice rows get the identity map. Validate together
    to keep the learner from rebuilding tens of thousands of observation views.
    """
    sizes = np.diff(cand_off)
    width = int(sizes.max(initial=1))
    slots = np.arange(width, dtype=np.int32)
    result = np.broadcast_to(slots, (len(sizes), width)).copy()
    offset = 0
    for piece in pieces:
        local = piece["ragged"]
        stop = offset + len(local)
        m = piece.get("run_classes")
        if m is None:
            if group_practice or not allow_practice or piece.get("mode") != MODE_COMBAT:
                raise ValueError("Missing Downfall action classes")
        else:
            if (not isinstance(m, np.ndarray) or m.ndim != 2 or m.dtype != np.int32 or m.shape[0] != len(local)
                    or m.shape[1] < sizes[offset:stop].max(initial=0)
                    or (piece.get("mode") == MODE_COMBAT and not (allow_practice and group_practice))):
                raise ValueError("Invalid Downfall action class map")
            end = min(width, m.shape[1])
            result[offset:stop, :end] = m[:, :end]
        offset = stop
    if offset != len(sizes) or np.any(result < 0) or np.any(result > slots):
        raise ValueError("Invalid Downfall class indices")
    if np.any((slots >= sizes[:, None]) & (result != slots)) or not np.array_equal(
            np.take_along_axis(result, result, axis=1), result):
        raise ValueError("Expected canonical Downfall class indices")
    return result


def run_action_classes(observations, active_run, width):
    """Public equivalence classes in the exact actor order, including a prefetched batch."""
    from .greedy import equivalence_classes
    ids = np.broadcast_to(np.arange(width, dtype=np.int32), (len(observations), width)).copy()
    for i, o in enumerate(observations):
        if not active_run[i] or o.num_actions <= 1:
            continue
        # Distinct partial keys prove distinct full keys. Any collision falls
        # back to the exact greedy partition, including attachments and features.
        seen = set()
        for kind, a, b, vid, _ in o.cand_ints.tolist():
            src = a if kind == ActionKind.RIGHT_CLICK_POWER else (o.tok_ints[a, 1] if a >= 0 else None)
            key = kind, b, vid, src
            if key in seen:
                ids[i, :o.num_actions] = equivalence_classes(o)
                break
            seen.add(key)
    return ids


def class_temperature_logits(logits, classes, temperature, *, scale=None, hot_factor=None, balanced=None, return_mass=False):
    """Adjust each action group's total mass while preserving its internal distribution.

    For class C with log mass L, add (1/T - 1) L to every member. Subtract
    a detached per-class maximum before exponentiation to keep tiny classes
    and their gradients finite. Empty (padding) groups have no contribution.
    """
    if return_mass and (balanced is None or scale is None or hot_factor is None):
        raise ValueError("Class scores require the balanced training distribution")
    raw = logits.float()
    raw = raw - raw.detach().amax(dim=1, keepdim=True)
    index = torch.as_tensor(classes, device=raw.device, dtype=torch.long)[:, :raw.shape[1]]
    if raw.shape != index.shape:
        raise ValueError("Expected the action-to-class map for each candidate")
    valid = ~torch.isneginf(raw)
    maxima = torch.full_like(raw, -torch.inf).scatter_reduce_(1, index, raw.detach(), 'amax', include_self=True)
    shift = maxima.gather(1, index).masked_fill(~valid, 0.)
    centered = raw - shift
    sums = torch.zeros_like(raw).scatter_add_(1, index, centered.exp())
    log_sums = sums.gather(1, index).masked_fill(~valid, 1.).log()
    log_mass = shift + log_sums
    cold = raw + (1. / temperature - 1.) * log_mass
    if scale is None:
        return cold
    # Adjust each class mass in both parts of the mixture. Factor the
    # conditional logit first to avoid cancellation at very large scores.
    heated = log_mass / scale
    if hot_factor is not None:
        # Subtract the class maximum first. Some pile scores are thousands
        # of units apart and raw - log_mass would lose the within-class odds.
        within = centered - log_sums
        warm = torch.where((scale > 1.) | (hot_factor > 1.), within + heated / hot_factor, logits.float())
        if balanced is not None:
            # Training only. The exponential temperature is scale * temperature.
            # On the warm branch b = 1.5 * scale. Compute the maximum over
            # classes (not slots) so ties split the gradient equally among groups.
            # Only the numerical centering constants above are detached.
            group_mass = maxima + sums.masked_fill(torch.isneginf(maxima), 1.).log()
            peak = group_mass.amax(dim=1, keepdim=True)
            # Mix on unique classes, then add the exact conditional log odds.
            # This avoids subtracting two huge, nearly equal slot log probabilities
            # in the backward pass when one member has negligible probability.
            gap = peak - group_mass
            tail = -3. * torch.log1p(gap / (4.5 * scale))
            warm = torch.where(balanced, tail, warm)
            cool = torch.where(scale > 1., within + heated / temperature, cold)
            result = torch.where(balanced, group_mass / (scale * temperature), cool), warm, index, within
            # Reuse the untempered class log masses only when the learner requests them.
            return (*result, group_mass) if return_mass else result
        return (torch.where(scale > 1., within + heated / temperature, cold), warm)
    within = raw - log_mass
    return (torch.where(scale > 1., within + heated / temperature, cold),
            torch.where(scale > 1., within + heated, logits.float()))


def tempered_run_logits(logits, run, macro, settings, classes=None, control=None, *, build=None, preview=None, zone=None, return_mass=False, event_batch=True):
    """Return the logits of a mixture of categorical laws, not a mixture of logits.

    Sampling, optional exploration, the PPO likelihood, clipping and entropy
    use this same function. All temperatures are chosen from public row
    categories before the action. A warmer component keeps support for
    training alternatives that the colder component rarely visits.
    """
    zoned = settings is not None and len(settings) == 16
    if return_mass and (not zoned or settings[12] not in BALANCED_CHOICES):
        raise ValueError("Expected balanced training scores")
    if zoned != (zone is not None):
        raise ValueError("Missing or unexpected source zone")
    accelerated = settings is not None and len(settings) in (12, 16)
    if accelerated != (preview is not None):
        raise ValueError("Missing or unexpected upgrade exploration mask")
    enabled = settings is not None and len(settings) in (10, 12, 16)
    if enabled != (build is not None):
        raise ValueError("Missing or unexpected build sampling mask")
    if settings is None:
        return logits
    enchant = None
    alpha, tm, tc = settings[:3]
    practice = len(settings) in (7, 10, 12, 16) and settings[4] == "boss_class_v1"
    if enabled and (not practice or settings[7] != "build_class_v1"
                    or not 0. < settings[8] < 1. or not .2 <= settings[9] < 1.):
        raise ValueError("Invalid training temperatures for Downfall builds")
    if practice and not (0 < alpha < 1 and 0 < settings[5] < 1 and .2 <= settings[6] < 1):
        raise ValueError("Invalid training temperatures for Downfall practice")
    grouped = (len(settings) in (4, 8) or practice) and settings[3] == "class_mass_v2"
    if (not grouped and len(settings) != 3) or grouped != (classes is not None):
        raise ValueError("Inconsistent Downfall sampling rule and action classes")
    if (len(settings) == 8) != (control is not None):
        raise ValueError("Missing or unexpected sampling control mask")
    run = torch.as_tensor(run, device=logits.device, dtype=torch.bool)
    macro = torch.as_tensor(macro, device=logits.device, dtype=torch.bool)
    raw = logits.float()
    temp = torch.where(macro, tm, tc)[:, None]
    if practice:
        temp = torch.where(run[:, None], temp, float(settings[6]))
    if enabled:
        build = torch.as_tensor(build, device=raw.device, dtype=torch.bool)
        if build.shape != run.shape:
            raise ValueError("Expected a build decision mask per step")
        active_build = (run & macro & build)[:, None]
        temp = torch.where(active_build, float(settings[9]), temp)
    if accelerated:
        if settings[10] != "preview_class_v1" or not 1. < settings[11] <= 32.:
            raise ValueError("Invalid upgrade class scale")
        preview = torch.as_tensor(preview, device=raw.device, dtype=torch.bool)
        if preview.shape != run.shape:
            raise ValueError("Expected one upgrade mask per step")
        active = (run & macro & preview & ~build)[:, None]
        scale = torch.where(active, float(settings[11]), 1.)
        hot_factor = balanced = None
        if zoned:
            rule, hot, deck, pile = settings[12:]
            if (rule not in ("choice_class_v1", *BALANCED_CHOICES) or not 1. < hot <= 4. or not 1. < deck <= 32. or not 1. < pile <= 1024.):
                raise ValueError("Invalid menu exploration multipliers")
            zone = torch.as_tensor(zone, device=raw.device)
            if zone.shape != run.shape or zone.dtype not in (torch.int32, torch.int64):
                raise ValueError("Expected one integer source code per decision")
            # The hot multiplier changes only the warm component. Deck and
            # pile scales apply equally to both temperatures of the mixture.
            special = active | active_build
            hot_factor = torch.where(special, hot, 1.)
            if event_batch:
                ordinary = ((zone == event_policy.ZONE) & run & macro)[:, None] & ~special
                hot_factor = torch.where(ordinary, event_policy.WARM, hot_factor)
            scale = torch.where(((zone == DECK_CHOICE) & run & macro)[:, None] & ~special, deck, scale)
            scale = torch.where(((zone == PILE_CHOICE) & ~macro)[:, None], pile, scale)
            if rule in BALANCED_CHOICES:
                if tuple(settings[8:10]) != (.8, .24):
                    raise ValueError("Unexpected build law")
                draft = (zone == DRAFT_CHOICE)[:, None]
                if not zone.is_cuda and not torch.equal(draft | (zone == SHOP_CHOICE)[:, None], active_build):
                    raise ValueError("Mismatched build decision and source")
                balanced = active_build
                scale = torch.where(active_build, torch.where(draft, 8., 2.), scale)
                if rule == "choice_class_v3":
                    # Change only the exponential component for card rewards.
                    # The tail, class membership and pressure use the original scale or scores.
                    temp = torch.where(active_build & draft, 4. * temp, temp)
                elif rule in ("choice_class_v4", "choice_class_v5"):
                    # T=10 for the 80% exponential component only. The 20% tail
                    # still uses scale 8 and class members keep their conditional odds.
                    temp = torch.where(active_build & draft, 10. / 8., temp)
                if rule == "choice_class_v5":
                    affected = (run & macro)[:, None] & ~special
                    # Expose native alternative actions without favoring
                    # either branch or changing the greedy assessment.
                    for code, factor in ((CHEST_CHOICE,128.),(FORGE_CHOICE,16.),
                                         (FEATHER_CHOICE,5.),(BOARD_CHOICE,32.)):
                        scale = torch.where(affected & (zone == code)[:,None], factor, scale)
                    # Exact mixture on classes, never on physical copies. Include
                    # confirm/cancel in the distribution when legally available.
                    enchant = ((zone == ENCHANT_CHOICE) & run & macro)[:, None] & ~special
                    balanced = active_build | enchant
                    # Keep a nonconstant derivative for low-ranked options.
                    # Class probabilities are .75 softmax(L/64) + .25 times
                    # the normalized (1+(max(L)-L)/1728)^-3 tail.
                    scale = torch.where(enchant, ENCHANT_SCALE, scale)
                    temp = torch.where(enchant, ENCHANT_TEMP / ENCHANT_SCALE, temp)
        parts = class_temperature_logits(raw, classes, temp, scale=scale, hot_factor=hot_factor,
                                         balanced=balanced, return_mass=return_mass)
        cold, raw = parts[:2]
    else:
        cold = class_temperature_logits(raw, classes, temp) if grouped else raw / temp
    if practice:
        log_hot = torch.where(run, float(np.log1p(-alpha)), float(np.log1p(-settings[5])))[:, None]
        log_cold = torch.where(run, float(np.log(alpha)), float(np.log(settings[5])))[:, None]
        if enabled:
            log_hot = torch.where(active_build, float(np.log1p(-settings[8])), log_hot)
            log_cold = torch.where(active_build, float(np.log(settings[8])), log_cold)
            if enchant is not None:
                log_hot = torch.where(enchant, float(np.log(ENCHANT_SHARE)), log_hot)
                log_cold = torch.where(enchant, float(np.log1p(-ENCHANT_SHARE)), log_cold)
    elif control is not None:
        control = torch.as_tensor(control, device=raw.device, dtype=torch.bool)
        if control.shape != run.shape:
            raise ValueError("Expected one control assignment per step")
        _, mix0, tm0, tc0 = settings[4:]
        cold = torch.where(control[:, None], raw / torch.where(macro, tm0, tc0)[:, None], cold)
        log_hot = torch.where(control, float(np.log1p(-mix0)), float(np.log1p(-alpha)))[:, None]
        log_cold = torch.where(control, float(np.log(mix0)), float(np.log(alpha)))[:, None]
    else:
        log_hot = np.log1p(-alpha) if alpha != 1. else -np.inf
        log_cold = np.log(alpha)
    if alpha == 1:
        return torch.where(run[:, None], cold, raw)
    # logaddexp(-inf, -inf) has an undefined derivative. Clear only the
    # padding entries before the blend and restore the mask afterwards.
    pad = torch.isneginf(raw)
    a = raw.log_softmax(-1).masked_fill(pad, 0.0)
    b = cold.log_softmax(-1).masked_fill(pad, 0.0)
    blend = torch.logaddexp(a + log_hot, b + log_cold)
    mixed = blend.masked_fill(pad, -torch.inf)
    if accelerated and balanced is not None:
        index, within = parts[2:4]
        mixed = torch.where(balanced, mixed.gather(1, index) + within, mixed)
        if return_mass:
            return mixed, parts[4]
    return mixed if practice else torch.where(run[:, None], mixed, raw)


def is_macro(o) -> bool:
    """整局里战斗之外的决策：选路线、抓牌、事件、商店、休息处等。"""
    return not o.in_combat and o.decision not in (DecisionKind.COMBAT, DecisionKind.GAME_OVER, DecisionKind.STUCK)


# 牌组大小分档的上界：≤15、16–20、21–25、26–30、31–35、≥36（Boss 练习胜率、评测的节点分布都按这一档）
DECK_BINS = (15, 20, 25, 30, 35)


def deck_bin(n: int) -> int:
    return int(np.searchsorted(DECK_BINS, n, side="left"))


def potions_held(o) -> int:
    return int(((o.tok_ints[:, 0] == TokenKind.POTION) & (o.tok_ints[:, 2] == Zone.ALLY)).sum())


def note_discard(t: "Trajectory", o) -> None:
    # Capture the count *before* stepping the engine, even on the first move.
    if not t.pot_pending:
        t.pot_held = potions_held(o)
    t.pot_pending.append(len(t.obs) - 1)


def settle_discards(cfg, t: "Trajectory", o, scene_over: bool) -> None:
    """白丢药水的惩罚：丢了之后药水瓶数回升（领到新药水）就抵掉一次；离开场景（下一个选路线决策或对局结束）时还没抵掉的，
    每瓶在丢药水的那一步记 −potion_discard_penalty。"""
    if not t.pot_pending:
        return
    h = potions_held(o)
    if t.pot_held is not None and h > t.pot_held:
        del t.pot_pending[:h - t.pot_held]
    t.pot_held = h
    if scene_over and t.pot_pending:
        for k in t.pot_pending:
            t.rewards[k] -= cfg.potion_discard_penalty
            reward_event(t, "potion_discard", -cfg.potion_discard_penalty, k)
        t.pot_wasted += len(t.pot_pending)
        t.pot_pending.clear()


def hp_potential(cfg, hp: float, max_hp: float, max_hp0: float) -> float:
    """血量势能 = run_hp_shaping × (当前最大生命 / 开局最大生命) × V(血量比例)，V(x) = x + hp_concavity × x(1 − x)。
    V(0) = 0、V(1) = 1，斜率从空血时的 1 + k 降到满血时的 1 − k：同样回 1 点血，血量越低加得越多；掉血同理。"""
    x = min(1.0, max(0.0, hp / max(1.0, max_hp)))
    return cfg.run_hp_shaping * max_hp / max_hp0 * (x + cfg.hp_concavity * x * (1.0 - x))


def boss_end_hp_cost(cfg, hp: float, max_hp: float) -> float:
    """Cost of surviving a boss with health above 30%, prorated per ten percentage points."""
    tenths = min(10.0, 10.0 * hp / max(1.0, max_hp))
    return cfg.boss_end_hp_penalty * max(0.0, tenths - 3.0)


def settle_run_boss(cfg, t, o) -> None:
    act, _, enc = t.cb_key.split(":", 2)
    t.bosses.append([f"{act}:{enc}", not o.done or o.victory])
    first_of_pair = False
    if act == "2":
        if t.boss_route is None:
            first_of_pair = not o.done and sum(b[0].startswith("2:") for b in t.bosses) == 1
        else:
            pair = t.boss_route[2]
            first_of_pair = (len(pair) == 2 and len(t.fought_bosses) == 3
                             and t.fought_bosses[-1] == enc == pair[0])
    if not first_of_pair:
        cost = boss_end_hp_cost(cfg, o.hp, o.max_hp)
        if cost:
            t.rewards[-1] -= cost
            reward_event(t, "boss_end_hp", -cost)
        return
    # 第三幕连战首战免余血惩罚，打赢并进入下一战时照常结算里程碑。
    if not o.done:
        ms = milestone_scale(cfg, t.version); t.ms_full += cfg.act3_boss_reward
        t.rewards[-1] += ms * cfg.act3_boss_reward
        reward_event(t, "boss3_first", ms * cfg.act3_boss_reward)
        # 第三幕中途余血奖励（config.boss3_hp_coef，铁甲战士决策记录第 25 条）：按进第二个 Boss 时“不加血时还剩几成血”给
        if cfg.boss3_hp_coef:
            bh = int((getattr(t, "req", None) or {}).get("bonus_hp", 0))
            frac = min(1.0, max(0.0, (int(o.hp) - bh) / max(1, int(o.max_hp) - bh)))
            t.rewards[-1] += cfg.boss3_hp_coef * frac
            reward_event(t, "boss3_hp", cfg.boss3_hp_coef * frac)
            t.choices["BOSS3_HP:n"] += 1; t.choices["BOSS3_HP:hp"] += int(o.hp); t.choices["BOSS3_HP:frac"] += frac


def relics_held(o) -> int:
    return int(((o.tok_ints[:, 0] == TokenKind.RELIC) & (o.tok_ints[:, 2] == Zone.ALLY)).sum())


_RARE = None


def rare_mask() -> np.ndarray:
    """词表编号 → 是否为稀有（金卡，目录里 rarity 为 Rare 的卡牌，含无色稀有）。"""
    global _RARE
    if _RARE is None:
        cat = Catalog()
        rare = {e["key"] for e in cat.of("CARD") if e.get("rarity") == "Rare"}
        _RARE = np.array([k in rare for k in cat.vocab], bool)
    return _RARE


def relic_potential(cfg, o) -> float:
    return cfg.relic_coef * relics_held(o) if cfg.relic_coef else 0.


def deck_potential(cfg, o) -> float:
    """牌组势能：超出当前层上限的牌数受罚，已升级的卡、稀有卡加分（只在战斗外算：牌组区域只在战斗外输出）。"""
    if not (cfg.deck_over_coef or cfg.upgrade_coef or cfg.rare_coef):
        return 0.
    g = o.tok_ints[:, 0] == TokenKind.GLOBAL
    size = float(o.tok_feats[g, 12][0]) if g.any() else 0.0
    limit = cfg.deck_size_limit
    if not limit:
        ref = deck_size_ref(cfg.character)
        limit = ref[min(int(o.floor), len(ref) - 1)] + cfg.deck_size_margin
    deck = (o.tok_ints[:, 0] == TokenKind.CARD) & (o.tok_ints[:, 2] == Zone.DECK)
    upgraded = int((o.tok_feats[deck, 3] > 0).sum())
    ids, mask = o.tok_ints[deck, 1], rare_mask()
    rare = int(mask[ids[(ids >= 0) & (ids < len(mask))]].sum())
    return -cfg.deck_over_coef * max(0.0, size - limit) + cfg.upgrade_coef * upgraded + cfg.rare_coef * rare


def choice_key(o, a: int, vocab: list[str]) -> str:
    """局外决策的选择归类成“决策:动作:对象类别”，如 REST_SITE:REST_OPTION:REST:HEAL、CARD_REWARD:CARD_REWARD_ALT:ALT:SKIP、
    MAP:MAP_MOVE:MAPNODE:Elite；卡牌、遗物、药水、事件选项只保留类别（CARD、RELIC、POTION、EVENTOPT），不展开到具体哪一张。"""
    name = cand_name(o, a, vocab)
    if name.startswith("EVENTOPT:"):
        name = "EVENTOPT"
    elif "." in name and ":" not in name:
        name = name.split(".")[0]
    return f"{o.decision.name}:{ActionKind(int(o.cand_ints[a][0])).name}:{name}"


# 无负面效果的遗物（决策记录 160、162）：名单在 engine/catalog/no_downside_relics.txt（引擎也读它，在奖励界面与宝箱里自动拿这些遗物），
# 91 件：奖励界面与宝箱能给故障机器人的 93 件遗物去掉佛珠手链、石化蟾蜍两件有取舍的。
NO_DOWNSIDE_RELICS = frozenset(
    l.strip() for l in (Path(__file__).resolve().parents[2] / "engine/catalog/no_downside_relics.txt").read_text(encoding="utf-8").splitlines()
    if l.strip() and not l.startswith("#"))


def skipped_free(o, a: int, vocab: list[str]) -> tuple[int, int]:
    """这一步主动放弃的无负面奖励（决策记录 160）：（无负面遗物件数，金币奖励份数）。奖励界面点离开时数还剩的，宝箱选跳过时数可拿的遗物；
    其他情况为 (0, 0)。"""
    d, kind = o.decision, int(o.cand_ints[a][0])
    if d == DecisionKind.REWARDS and kind == ActionKind.LEAVE:
        take = ActionKind.TAKE_REWARD
    elif d == DecisionKind.TREASURE and kind == ActionKind.SKIP_RELIC:
        take = ActionKind.PICK_RELIC
    else:
        return 0, 0
    names = [cand_name(o, k, vocab) for k in range(o.num_actions) if int(o.cand_ints[k][0]) == take]
    return (sum(n.startswith("RELIC.") and n[6:] in NO_DOWNSIDE_RELICS for n in names), sum(n == "REWARD:GoldReward" for n in names))


def milestone_scale(cfg, version: int) -> float:
    """里程碑奖励的系数（决策记录 271）：milestone_from 为 None 时为 1；否则从那一版起 milestone_ramp 版内由 1 线性降到 0。"""
    return 1.0 if cfg.milestone_from is None else 1.0 - ramp(cfg.milestone_from, cfg.milestone_ramp, version)


def ramp(start: int | None, span: int, version: int) -> float:
    """从 start 版起、span 版内由 0 线性升到 1（start 为 None 时为 0）。"""
    if start is None or version < start:
        return 0.0
    return 1.0 if span <= 0 else min(1.0, (version - start) / span)


def relic_offer(o, a: int, vocab: list[str]) -> tuple[list[str], list[int], str | None, bool] | None:
    """跳过遗物的探针（2026-10-28，决策记录 159）：奖励界面（领奖励 TAKE_REWARD 里的遗物）和宝箱（PICK_RELIC）这一步可拿的遗物，
    返回（遗物名列表〔去掉 RELIC.〕、对应候选下标、这一步拿的是哪件〔没拿为 None〕、这一步是否主动跳过〔奖励界面点离开、宝箱选跳过〕）；
    这一步没有可拿的遗物时为 None。商店不买、事件与古神的遗物不在此列（古神另见 ancient_offer）。"""
    d = o.decision
    if d == DecisionKind.REWARDS:
        take, leave = ActionKind.TAKE_REWARD, ActionKind.LEAVE
    elif d == DecisionKind.TREASURE:
        take, leave = ActionKind.PICK_RELIC, ActionKind.SKIP_RELIC
    else:
        return None
    ks = [k for k in range(o.num_actions) if int(o.cand_ints[k][0]) == take and cand_name(o, k, vocab).startswith("RELIC.")]
    if not ks:
        return None
    names = [cand_name(o, k, vocab).removeprefix("RELIC.") for k in ks]
    return names, ks, (names[ks.index(a)] if a in ks else None), int(o.cand_ints[a][0]) == leave


def relic_skip_detail(o, a: int, vocab: list[str], names: list[str], ks: list[int], probs) -> dict:
    """主动跳过遗物时的现场：局面、可拿的遗物、模型给每件遗物和“跳过”的概率、奖励界面上同时还剩什么。"""
    ti = o.tok_ints
    others = [cand_name(o, k, vocab) for k in range(o.num_actions) if k not in ks and k != a]
    return {"dec": o.decision.name, "act": int(o.act), "floor": int(o.floor), "hp": int(o.hp), "max_hp": int(o.max_hp), "gold": o.gold,
            "relics_held": relics_held(o), "potions": potions_held(o), "deck": int(((ti[:, 0] == TokenKind.CARD) & (ti[:, 2] == Zone.DECK)).sum()),
            "offered": names, "p_take": [round(float(probs[k]), 4) for k in ks] if probs is not None else None,
            "p_skip": round(float(probs[a]), 4) if probs is not None else None, "others": others}


def cand_name(o, a: int, vocab: list[str]) -> str:
    """候选 a 涉及对象的词表名（如 CARD.ZAP）；候选本身没有编号时取它引用的记录的编号，都没有为 "-"。"""
    ci = o.cand_ints[a]
    vid = int(ci[3])
    if vid == 0 and 0 <= ci[1] < len(o.tok_ints):
        vid = int(o.tok_ints[ci[1], 1])
    return vocab[vid] if 0 < vid < len(vocab) else "-"


_weights_mtime: dict[str, int] = {}
_cur_version = [-1]     # 这个采集进程当前用的权重版本：随轨迹送出（v_send），学习端把落后版本数拆成“采集时已落后”和“排队等待”两段（决策记录 196）


def load_weights(net: PolicyValueNet, path: str, current: int, wp: dict | None = None, use_ema: bool = False,
                 co: dict | None = None, policy_stage: dict | None = None) -> tuple[int, float, float]:
    """权重文件 = {"version", "progress", "shaping", "state"}；版本没变就不加载。shaping 为牌组打分奖励的系数（打分头还没训练好时为 0）。
    采集进程每秒查一次：文件修改时间没变就直接返回，不再每次整个读进来（原来这一项占采集进程约 13% 的 CPU）。"""
    try:
        mtime = os.stat(path).st_mtime_ns
        if current >= 0 and _weights_mtime.get(path) == mtime:
            return current, -1.0, -1.0
        blob = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
        _weights_mtime[path] = mtime
    except Exception:
        return current, -1.0, -1.0    # 还没有或正在被替换，下次再试
    if policy_stage is not None:
        policy_stage.clear()
        policy_stage.update(blob.get("boss_stage") or {})
    if blob["version"] != current:
        # use_ema：评测用学习端的滑动平均权重（决策记录 223），文件里没有就用当前参数
        load_state(net, blob["ema_state"] if use_ema and blob.get("ema_state") else blob["state"])
        # 胜率势能的模型与系数（决策记录 189）：wp 为 {"net", "coef", "device"}，随权重一起换
        if wp is not None and blob.get("winprob"):
            if wp.get("net") is None:
                wp["net"] = winprob_online.build(blob["winprob"]["args"]).to(wp["device"]).eval()
            wp["net"].load_state_dict(blob["winprob"]["model"])
            wp["coef"] = float(blob.get("wp_coef", 0.0))
        # 跳过稳赢战斗的结果头（model.CombatOutcomeHeads）：co 为 {"mod", "ok"}，随权重一起换；文件里没有时 ok 为假，不跳过
        if co is not None and blob.get("co_state"):
            co["mod"].load_state_dict(blob["co_state"]); co["ok"] = True
    return blob["version"], blob["progress"], blob.get("shaping", 0.0)


def _enemy_hp(o) -> dict:
    """敌方生物按怪物分组 → [（最大生命 + 后面形态的血量, 当前生命 + 后面形态的血量）, ...]（按出场顺序）；死了的当前算 0。
    多形态的怪（战斗计数记录子类型 1，所属记录为怪物）：特征 3 为后面形态的血量合计。"""
    ti, tf = o.tok_ints, o.tok_feats
    later = {int(ti[j, 3]): float(tf[j, 3]) for j in np.flatnonzero((ti[:, 0] == TokenKind.COMBAT_STAT) & (ti[:, 2] == Zone.ENEMY) & (tf[:, 0] == 1))}
    out: dict = {}
    for j in np.flatnonzero((ti[:, 0] == TokenKind.CREATURE) & (ti[:, 2] == Zone.ENEMY)):
        f = tf[j]; rest = later.get(int(j), 0.0)
        out.setdefault(int(ti[j, 1]), []).append((float(f[1]) + rest, (float(f[0]) if f[3] else 0.0) + rest))
    return out


def boss_score(t: "Trajectory", win: bool, dmg_weight: float, first: int = 0) -> float:
    """Boss 练习的成绩：打赢为 1，打输为 dmg_weight × 打掉的敌人血量比例。
    2026-10-29 起（决策记录 182）只算开场就在的敌人：每种怪最多算开场时的只数（按出场顺序；站位会因死亡、召唤错开，不用它认），
    中途召唤的其他怪分子分母都不算；多形态的怪按“当前生命 + 后面各形态的血量”算（原来打完第一形态后，
    第二形态的血量拿去和第一形态的最大生命比，部分分会失真）。first：从第几步算起（连打练习的第二场，决策记录 187）。"""
    if win:
        return 1.0
    start, end = _enemy_hp(t.obs[first]), _enemy_hp(t.obs[-1])
    total = sum(m for v in start.values() for m, _ in v)
    left = sum(c for k, v in start.items() for _, c in end.get(k, [])[:len(v)])
    return dmg_weight * float(np.clip(1 - left / total, 0, 1)) if total > 0 else 0.0


def luck_room(cfg, t: "Trajectory") -> bool:
    """运气校正（config.luck_cv）要不要管这一场战斗。luck_cv_rooms 为逗号分隔的房间类型（boss、elite、monster），或 "all" 为全部战斗。
    整局按当前战斗的房间类型；战斗练习按 spec：Boss 为 Boss 名额、Boss 房间、随机牌组的 boss 遭遇与连打（与结算时 is_boss 的判断相同），
    精英为精英房间与随机牌组的 elite 遭遇（同结算时的 is_elite），其余算普通战。"""
    kinds = {x.strip().lower() for x in str(cfg.luck_cv_rooms).split(",") if x.strip()}
    if "all" in kinds:
        return True
    if t.mode == MODE_RUN:
        return t.room is not None and t.room.lower() in kinds
    s = t.spec
    enc = str(s.get("encounter", "")).lower()
    if s.get("slot") == "boss" or s.get("room") == "Boss" or enc == "boss" or bool(s.get("next_encounter")):
        return "boss" in kinds
    if s.get("room") == "Elite" or enc == "elite":
        return "elite" in kinds
    return "monster" in kinds


def luck_ended(o) -> bool:
    """这一帧是不是已经打完了这场战斗（局结束、卡住、离开战斗或没有可选动作）：这样的推演或真实那一步不做运气校正。"""
    return bool(o.done or o.stuck or o.num_actions == 0 or not o.in_combat)


def _actor_loop(rank: int, cfg, weights_path: str, out_queue, stop_event) -> None:
    torch.set_num_threads(cfg.actor_threads); use_tf32()
    parent = os.getppid()
    if cfg.actor_device == "tpu":
        from .tpu_actor import TpuActorInference, open_tpu
        device = open_tpu(cfg.run_dir)
    else:
        device = torch.device(cfg.actor_device)
    group_small_cpu_batches = device.type == "cpu" and is_forestcraft(cfg.character)
    wp = {"net": None, "coef": 0.0, "device": device}     # 胜率势能的模型与系数（随权重换，决策记录 189）
    prog_on = cfg.prog_floor > 0 or any(float(x) > 0 for x in cfg.prog_boss)     # 进度势能（决策记录 191）
    bv_est = None       # 构筑价值势能（决策记录 252）：冻结的模型，采集进程各自在 CPU 上算
    if cfg.bv_shaping > 0 and cfg.bv_model:
        from .buildvalue_model import Estimator, obs_row as bv_row
        bv_est = Estimator(cfg.bv_model)
    rng = np.random.default_rng(cfg.seed * 1000 + rank)
    cat = Catalog()
    vocab = cat.vocab
    free_pots = {i for i, k in enumerate(vocab) if k.startswith("POTION.") and k[len("POTION."):] in set(cfg.potion_free)}
    exposure = mechanism.Exposure(vocab) if mechanism.active(cfg) else None
    run_temperatures = downfall_temperatures(cfg)
    event_policy.bind(cfg, run_temperatures)
    group_practice = bool(run_temperatures and len(run_temperatures) in (7, 10, 12, 16))
    build_enabled = bool(run_temperatures and len(run_temperatures) in (10, 12, 16))
    block_size = getattr(cfg, "downfall_response_block", 0)
    reporter = RunPolicyReporter(cfg.run_dir, rank, block_size) if block_size and cfg.downfall_full_run else None
    rematches = None
    retry_share = getattr(cfg, "downfall_rematch_fraction", 0.)
    if cfg.downfall_full_run and retry_share:
        if cfg.fixed_boss_hands:
            raise ValueError("Downfall rematches require fresh boss deals")
        rematches = DownfallRematches(retry_share, cfg.seed * 1000 + rank + 8_100_019,
                                        unseen_first=getattr(cfg, "downfall_unseen_first", False),
                                        rotating=cfg.downfall_rotation, native80=cfg.rotation_native80,
                                        limits=getattr(cfg, "rotation_deal_limits", {}))

    explore = {k: float(v) for k, v in (cfg.explore_probs or {}).items() if float(v) > 0}
    cexp = {k: dict(v) for k, v in (cfg.combat_explore or {}).items() if any(float(x) > 0 for x in (v or {}).values())}
    if cexp and not cfg.explore_offpolicy:
        raise ValueError("combat_explore 要求 explore_offpolicy 为开（改选的步要按行为分布 μ 记概率，决策记录 238）")
    cgate = dict(cfg.combat_explore_gate or {})
    temper = dict(cfg.explore_temper or {})
    cur = CombatCurriculum(cat, CurriculumConfig.for_character(cfg.character), seed=cfg.seed * 1000 + rank)
    w = np.asarray(cfg.boss_act_probs, dtype=float); cur.boss_act_probs = tuple(w / w.sum())
    cur.loss_power = cfg.boss_loss_power
    cur.pq_weight, cur.pq_power, cur.pq_drop, cur.pq_mix = cfg.boss_pq_weight, cfg.boss_pq_power, cfg.boss_pq_drop, cfg.boss_pq_mix
    policy_stage = {}
    downfall = None
    downfall_settings = None
    practice_events = defaultdict(Counter)
    snapshot_pools = {}

    def pools_for(bosses):
        if bosses not in snapshot_pools:
            snapshot_pools[bosses] = (SnapshotPools(cfg.snapshot_pool),
                                      {act: deque(maxlen=cfg.act_start_pool) for act in (1, 2)})
        return snapshot_pools[bosses]

    arch_state = {"epoch": -1, "phase": None, "mtime": None, "doc": None}
    if cfg.active_archetypes:
        cur.set_archetypes(cfg.active_archetypes, nostalgic_cards=True)

    def sync_archetypes() -> None:
        st, mt = load_archetype_state(cfg.run_dir)
        if st is None or mt == arch_state["mtime"]:
            return
        old_ep, old_ph = arch_state["epoch"], arch_state["phase"]
        new_ep = int(st.get("epoch", 0))
        new_ph = st.get("phase", "frontier")
        focus = list(st.get("focus") or st.get("active") or [])
        arch_state.update(epoch=new_ep, phase=new_ph, mtime=mt, doc=st)
        cur.set_archetypes(focus, nostalgic_cards=True)
        if old_ep >= 0 and (new_ep != old_ep or new_ph != old_ph):
            # 快照池与开幕池不清空：每份快照已绑定其录制时的 4 体系列表，重打时原样恢复
            print(f"采集进程 {rank} 更新卡牌体系课程（轮次 {old_ep}→{new_ep}, 阶段={new_ph}）："
                  f"focus={focus}, retired={st.get('retired')}, locked={st.get('locked')}", flush=True)

    sync_archetypes()
    start_p = np.asarray(cfg.run_start_probs, dtype=float); start_p = start_p / start_p.sum()
    solver = SolverPool(cfg, rank)
    # 房间结果记录（room_log.py）：单独的随机数，不改变课程抽样的随机数序列
    room_log = RoomLog(cfg.run_dir, rank, cfg.room_log, np.random.default_rng(cfg.seed * 1000 + rank + 7777))
    tape_rng = np.random.default_rng(cfg.seed * 1000 + rank + 9999)     # 整局回放的抽样，同样单独用一份随机数
    tape_dir = os.path.join(cfg.run_dir, "run_replays")
    value_probe = ActorProbe(cfg, rank) if cfg.value_probe else None
    policy = GuardedValueActor if cfg.rotation_robust_value else PolicyValueNet
    net = rotation.set_action_context(policy(cfg.model).eval(), cfg)
    # 跳过稳赢战斗（config.skip_easy，reports/跳过稳赢战斗方案.md）：结果头随权重换；判定、抽结果用单独的随机数，不改变课程抽样的随机数序列
    co = {"mod": CombatOutcomeHeads(cfg.model.d).eval(), "ok": False} if cfg.skip_easy else None
    skip_rng = np.random.default_rng(cfg.seed * 1000 + rank + 5555)
    skip_black = tuple(cfg.skip_blacklist or ())
    skip_off: dict = {}         # （幕, 房间）→ 掉血校准偏差：真打的够条件战斗里，实际战后血量比例减预测期望，按 skip_hp_ema 滚动
    skip_steps: dict = {}       # （幕, 房间）→ 真打这类战斗的平均步数（跳过时给整局分段补步），滚动估计；没数据时用下表（第 24,020 版实测）
    SKIP_STEPS0 = {(0, "Monster"): 26, (0, "Elite"): 34, (1, "Monster"): 34, (1, "Elite"): 37, (2, "Monster"): 36, (2, "Elite"): 49}
    _CO_LABELS[0] = bool(cfg.co_heads)
    _FH_LABELS[0] = int(cfg.fh_h) if cfg.model.future_head else 0
    version, progress, shaping = -1, cfg.progress_init, 0.0
    while version < 0 and not stop_event.is_set():
        version, p, sh = load_weights(net, weights_path, version, wp, co=co, policy_stage=policy_stage)
        _cur_version[0] = version
        if p >= 0:
            progress, shaping = p, sh
        if version < 0:
            time.sleep(0.2)
    if bool(policy_stage.get("rotation")) != cfg.downfall_rotation:
        raise ValueError("Actor and learner disagree on Downfall rotation")
    wheel = (rotation.Rotation(cfg.seed, rank, version, balance_starts=cfg.rotation_balance_starts,
                               native80=cfg.rotation_native80)
             if cfg.downfall_rotation else None)
    net.to(device)
    cuda_inference = None
    if device.type == "cuda" and is_forestcraft(cfg.character):
        if cfg.cuda_actor_mode not in ("eager", "indexed", "graph", "full_graph"):
            raise ValueError(f"Unknown CUDA actor mode: {cfg.cuda_actor_mode}")
        if cfg.cuda_actor_mode != "eager":
            from .cuda_actor import CudaActorInference
            cuda_inference = CudaActorInference(net, device, graphs=cfg.cuda_actor_mode == "graph",
                                                full_graphs=cfg.cuda_actor_mode == "full_graph")
    tpu_inference = TpuActorInference(net, device) if cfg.actor_device == "tpu" else None
    if tpu_inference:
        tpu_inference.weights_loaded()
    if co is not None:
        co["mod"].to(device)
    det_rooms = {r for r in cfg.det_greedy_rooms.split(",") if r}     # 整局里按贪心确定性出手的房间（det），默认空
    srch = None     # 采集端用搜索出手（2026-11-17，局外适应搜索战斗，sts2rl/actor_search.py）；默认关
    if cfg.search_collect_rooms:
        from .actor_search import ActorSearch
        srch = ActorSearch(cfg, net, device, rank, version)
        print(f"采集进程 {rank}：{cfg.search_collect_rooms} 的战斗照部署方式出手（犹豫时 {cfg.search_collect_sims} 次模拟的树搜索）", flush=True)

    n = cfg.envs_per_actor
    n_run = cfg.run_env_count(n)
    # 第三幕双 Boss 专项（决策记录 287）：题目文件按修改时间重读
    chain = {"path": (cfg.chain_problems if os.path.isabs(cfg.chain_problems) else os.path.join(cfg.run_dir, cfg.chain_problems)) if cfg.chain_problems else "",
             "mtime": None, "items": [], "w": None}

    def chain_reload() -> None:
        try:
            mt = os.path.getmtime(chain["path"])
        except OSError:
            return
        if mt == chain["mtime"]:
            return
        items = [json.loads(l) for l in open(chain["path"], encoding="utf-8") if l.strip()]
        items = [x for x in items if x.get("next") and x.get("snap") and float(x.get("w", 1.0)) > 0]
        if items:
            for item in items:
                item["archetypes"] = snapshot_archetypes(item["snap"], item.get("archetypes"))
                item["_boss_mode"] = snapshot_uses_bosses(item["snap"])
            w = np.array([float(x.get("w", 1.0)) for x in items])
            chain.update(mtime=mt, items=items, w=w / w.sum())
            print(f"采集进程 {rank} 读入专项题目 {len(items)} 道", flush=True)
    # 引擎的标准错误（卡住原因、异常堆栈）写到运行目录，便于事后查
    from .simulator_link import training_env
    env = training_env(cfg, rank, n, log=open(os.path.join(cfg.run_dir, "engine.log"), "ab"), engine=cfg.engine,
                 recycle_anon_mib=int(os.environ.get("STS2_ACTOR_ENGINE_RECYCLE_MIB", "0")),
                 trim_anon_mib=int(os.environ.get("STS2_ACTOR_ENGINE_TRIM_MIB", "0")),
                 adaptive_reset_gc=(cfg.actor_device == "cuda" and is_forestcraft(cfg.character)))
    trajs: list[Trajectory | None] = [None] * n
    ready_obs: dict[int, object] = {}
    # 运气校正（config.luck_cv）：在途的推演 {引擎下标: 状态}；推演都回来、真实那一步也回来的，等下一次凑批时一起算价值
    cv: dict[int, dict] = {}
    cv_ready: list[tuple] = []
    luck_rng = np.random.default_rng(cfg.seed * 1000 + rank + 7_000_003)      # 单独的随机数，不改变其余抽样的序列
    grp = {"seed": None, "left": 0}     # 同种子成组采集（决策记录 267）：当前在发的种子与还要发几局
    # 训练加血（config.train_bonus_hp，铁甲战士决策记录第 24 条）：只加在训练采集的 reset 上（整局与战斗练习），评测等别处不带
    bonus_flags = {"bonus_hp": int(cfg.train_bonus_hp)} if cfg.train_bonus_hp else {}

    def start(i: int):
        nonlocal downfall, downfall_settings
        bosses = bool(policy_stage)
        focused = policy_stage.get("kind") == FOCUS_KIND
        whole_run = policy_stage.get("kind") == RUN_KIND
        practice = policy_stage.get("boss_practice") if whole_run else None
        if practice:
            focused = i >= max(1, round(n * practice["run_fraction"]))
        pools, act_pools = pools_for(bosses)
        if focused and practice and cfg.rotation_native80:
            focused = live_practice_ready(pools.boss)
        if not focused and (whole_run or i < n_run):
            if whole_run:
                if not is_forestcraft(cfg.character) or cfg.skip_easy or cfg.train_bonus_hp:
                    raise ValueError("Downfall whole runs require Forestcraft and native fights and health")
                seed = f"{RUN_TRAIN_SEED_PREFIX}{rank}-{version}-{int(rng.integers(1 << 62))}"
                spec = dict(character=cfg.character, ascension=10, seed=seed)
            else:
                spec = {"character": cfg.character, "ascension": 10, "seed": f"R{rank}_{int(rng.integers(1 << 40))}"}
            if not whole_run and cfg.run_group > 1:       # 同一个种子连续发给 run_group 局（接着空出来的引擎），学习端按种子成组
                if grp["left"] <= 0:
                    grp["seed"], grp["left"] = spec["seed"], cfg.run_group
                spec["seed"] = grp["seed"]; spec["grp"] = cfg.run_group; grp["left"] -= 1
            a = int(rng.choice(len(start_p), p=start_p)) if not whole_run and start_p[0] < 1 else 0
            # privileged：只有训练采集要特权特征（抽牌顺序、预抽的遭遇、怪物抽签推演），只给价值网络；评测、实机、搜索都不要（决策记录 161）
            req = {"op": "reset", "mode": "run", "snapshots": True, "route_summary": cfg.route_summary, "privileged": True,
                   **{k: v for k, v in spec.items() if k != "grp"}}
            req.update(cfg.cut_flags())         # 局面重复截断、跨回合无进展判输（引擎 RunSession.LoopCut、StallTurns）
            if bosses:
                req["shadowverse_bosses"] = True
            if whole_run:
                ep_arch, arch_kind = list(FORESTCRAFT_INITIAL_4), "static"
                if wheel:
                    ep_arch, spec["rotation"] = wheel.draw()
                    arch_kind = "balanced"
                    spec["menus"] = []
                req.update(whole_run_request(spec["seed"], ep_arch))
                if run_temperatures is not None:
                    spec["run_temperatures"] = run_temperatures
                req["fixed_boss_hands"] = cfg.fixed_boss_hands
            else:
                req.update(bonus_flags)         # 训练加血（铁甲战士决策记录第 24 条），关闭时为空
                ep_arch, arch_kind = sample_train_archetypes(arch_state["doc"], rng) if arch_state["doc"] else (list(cfg.active_archetypes or []), "static")
            if cfg.model.future_content:
                req["future_content"] = True    # 整局预生成内容（决策记录 259）：战斗外的帧多出类型 17 的记录，只进价值头
            if cfg.model.oracle:
                req["oracle"] = True            # 预知记录（决策记录 280）：战斗外的帧多出类型 20 的记录，只进价值头
            if cfg.manual_gold_start is not None and rng.random() < ramp(cfg.manual_gold_start, cfg.manual_gold_span, version):
                req["auto_gold"] = False        # 金币改由策略领（决策记录 160），按版本逐步提高这样开局的比例
            pool = () if whole_run else matching_snapshots(act_pools.get(a, ()), ep_arch, "_archetypes")
            if pool:       # 没有本次四体系的开幕快照时，从第一层开局
                picked_ast = dict(pool[int(rng.integers(len(pool)))])
                ast_arch = picked_ast.pop("_archetypes", None)
                if ast_arch:
                    ep_arch, arch_kind = list(ast_arch), "act_start"
                req["act_start"] = picked_ast
                spec["start_act"] = a
            if ep_arch:
                req["archetypes"] = list(ep_arch)
                spec["archetypes"] = list(ep_arch)
            trajs[i] = Trajectory(MODE_RUN, version, spec)
            if exposure is not None and "rotation" in spec:
                trajs[i].transition = mechanism.Climb(trajs[i].gid, exposure, balanced=cfg.rotation_build_balance,
                                                      separated=cfg.rotation_probe_credit)
            if "run_temperatures" in spec and cfg.downfall_class_sampling:
                trajs[i].run_classes = []
                trajs[i].control = sampling_control(trajs[i].gid, run_temperatures)
            if reporter is not None and req.get(RUN_KIND) and not spec.get("start_act"):
                trajs[i].policy_score = RunPolicyScore()
            trajs[i].archetypes = list(ep_arch) if ep_arch else None
            if ep_arch:
                trajs[i].choices[f"ARCH:{arch_kind}"] += 1
            trajs[i].req = req
            if cfg.skip_easy and skip_rng.random() < cfg.skip_real_runs:
                trajs[i].co_real = True; trajs[i].choices["SKIP_REAL_RUN"] += 1    # 完全真打的局：不跳过任何战斗（对照与校准）
            if value_probe:
                value_probe.begin(trajs[i])
            if cfg.run_replay_frac > 0 and "start_act" not in spec and tape_rng.random() < cfg.run_replay_frac:
                trajs[i].tape = []
            env.send(i, req)
        else:
            cb_arch, _ = sample_train_archetypes(arch_state["doc"], rng) if arch_state["doc"] else (list(cfg.active_archetypes or []), "static")
            spec = None
            solver.shadowverse_bosses = bosses
            if focused:
                settings = practice or policy_stage
                signature = (settings["training_bank_sha256"], settings["chain_fraction"], settings.get("second_fraction", 0.0))
                if downfall_settings != signature:
                    bank = data_path(cfg.downfall_combat_bank or TRAINING_BANK)
                    if file_sha256(bank) != settings["training_bank_sha256"]:
                        raise ValueError("Actor's Downfall training bank differs from the learner's")
                    prior = getattr(cfg, "downfall_failure_prior", None) if practice else None
                    downfall = DownfallPractice(bank, rng, rank, signature[1], signature[2],
                                              failure_mix=cfg.downfall_failure_mix if practice else 0.,
                                              failure_prior=prior, live_only=cfg.rotation_native80)
                    if prior and version < prior["last"]:
                        raise ValueError("Practice history extends beyond the actor's policy")
                    downfall_settings = signature
                spec = downfall.sample(pools.boss if practice else None, pools.boss2 if practice else ())
                rematch_attempt = 0
                if rematches is not None and practice:
                    spec, rematch_attempt = rematches.sample(spec, version)
                if wheel:
                    # Both direct pool draws (including the second fight) and
                    # rematches must use the *snapshot's* selected four IDs.
                    ids, _ = rotation.native_pool(spec["player_snapshot"], native80=cfg.rotation_native80)
                    spec["archetypes"] = ids
                spec["fixed_boss_hands"] = cfg.fixed_boss_hands
            elif chain["path"]:
                chain_reload()
                choices = [it for it in chain["items"] if it["_boss_mode"] == bosses]
                if choices:
                    w = np.array([float(it.get("w", 1.0)) for it in choices])
                    spec = cur.chain_problem(choices, w / w.sum(), archetypes=cb_arch or None)
            if spec is None:
                spec = cur.sample(progress, cfg.boss_fraction, pools, cfg.boss_real_share, (cfg.act1_fraction, cfg.act2_fraction, cfg.act3_fraction),
                                  cfg.probe_share, (cfg.act1_elite_share, cfg.act2_elite_share, cfg.act3_elite_share),
                                  solver, cfg.solver_share, cfg.mix_fraction, cfg.mix_elite_share,
                                  cfg.second_boss_share, cfg.boss_chain_share, archetypes=cb_arch or None)
            spec.pop("_pid", None)
            view = spec.pop("_view", None)
            pv = spec.pop("_pv", None)
            trajs[i] = Trajectory(MODE_COMBAT, version, spec)
            if group_practice:
                if not focused or not practice:
                    raise ValueError("Missing native practice stage")
                trajs[i].run_classes = []
                trajs[i].practice_law = run_temperatures
            trajs[i].archetypes = spec.get("archetypes")
            trajs[i].label_view = view
            trajs[i].pq_v = pv
            trajs[i].req = {"op": "reset", "mode": "combat", "spec": spec, "privileged": True, **cfg.cut_flags()}
            if bosses:
                trajs[i].req["shadowverse_bosses"] = True
            if focused:
                trajs[i].req["downfall_combat"] = True
            else:
                trajs[i].req.update(bonus_flags)
            if value_probe:
                value_probe.begin(trajs[i])
            env.send(i, trajs[i].req)
            if focused:
                kind = practice_kind(spec["act"], spec.get("next_encounter"), spec.get("second"))
                trajs[i].practice_kind = kind
                trajs[i].practice_fractions = (downfall.chain_fraction, downfall.second_fraction)
                practice_events[kind]["starts"] += 1
                if rematch_attempt:
                    trajs[i].rematch_attempt = rematch_attempt
                    practice_events[kind]["rematch_starts"] += 1
                    practice_events[kind]["rematch_attempt_" + str(rematch_attempt)] += 1
                if spec.get("second_fallback"):
                    practice_events[kind]["second_fallbacks"] += 1

    def log_stuck(t: Trajectory, reason: str, detail: str = "") -> None:
        """卡住的局记一行到 run_dir/stuck.jsonl（2026-10-27 起）：原因、哪一版、开局请求原文、依次走过的动作、最后几步的决策类型，
        照着重放（reset 请求带 "replay": actions）就能复现。引擎判卡住、引擎报错的，引擎日志里另有带游戏报错全文的 [stuck-detail] / [error-detail]。"""
        try:
            with open(os.path.join(cfg.run_dir, "stuck.jsonl"), "a", encoding="utf-8") as f:
                f.write(json.dumps({"time": round(time.time(), 1), "rank": rank, "version": t.version, "reason": reason, "detail": detail[:500],
                                    "mode": "run" if t.mode == MODE_RUN else "combat", "act": int(t.act), "floor": int(t.floor), "steps": len(t.actions),
                                    "recent": [o.decision.name for o in t.obs[-30:]], "req": t.req, "actions": [int(a) for a in t.actions]},
                                   ensure_ascii=False, separators=(",", ":")) + "\n")
        except Exception as e:      # 记不下来不影响采集
            print(f"采集进程 {rank} 卡住记录写入失败：{e}", flush=True)

    def take_practice_events():
        events = {kind: dict(counts) for kind, counts in practice_events.items()}
        practice_events.clear()
        return events

    def end(t: Trajectory, final) -> None:
        if t.practice_kind:
            events = practice_events[t.practice_kind]
            events["episodes"] += 1
            reached = t.practice_kind == "chain" and (t.stage2 is not None or int(getattr(final, "header", [0] * 24)[23]) >= 1)
            if reached:
                events["chain_reached"] += 1
            won = final.victory and (t.practice_kind != "chain" or reached)
            outcome = "stuck" if final.stuck else "wins" if won else "losses"
            events[outcome] += 1
            if t.rematch_attempt:
                events["rematch_episodes"] += 1
                events["rematch_" + outcome] += 1
                if rematches.limits:
                    events[f"deal_{t.rematch_attempt}_{outcome}"] += 1
        elif rematches is not None and t.mode == MODE_RUN and t.rematch_snapshots:
            for kind in rematches.record(t, final):
                practice_events[kind]["rematch_candidates"] += 1
        # Send reset/step/terminal counts even for zero-action failures and unfinished
        # worlds, on the next trajectory with data. No terminal is counted as a reset.
        telemetry = take_practice_events() if t.obs and practice_events else None
        win = _finish(cfg, t, final, out_queue, rank, practice_events=telemetry)
        if t.policy_score is not None:
            reporter.finish(t.policy_score, t.version, win)
        if (downfall is not None and downfall.loss_sampler.mix and t.mode == MODE_RUN
                and (t.req or {}).get(RUN_KIND) and not final.stuck):
            downfall.loss_sampler.observe(t.fought_bosses, dict(t.bosses))
        if value_probe:
            value_probe.finish(t, final)
        if t.tape and not final.stuck:
            save_run_replay(tape_dir, cfg.run_replay_keep, t, win, final, tape_rng)
        if t.mode == MODE_COMBAT and t.spec.get("player_snapshot") and not final.stuck and t.hp_start is not None and room_log.sample():
            room_log.write({"src": "practice", "v": t.version, "slot": t.spec.get("slot"), "act": t.spec.get("act"), "room": t.spec.get("room"),
                            "enc": t.spec.get("encounter"), "probe": bool(t.spec.get("probe")), "snap": t.spec["player_snapshot"],
                            "hp0": int(t.hp_start), "max0": int(t.max_hp), "hp1": int(final.hp), "win": bool(win), "pots_used": int(t.potions),
                            "steps": len(t.obs)})
        if t.spec.get("cert"):
            solver.record(t.spec["cert"], win)
        if t.mode == MODE_COMBAT and not final.stuck:      # 第三幕 Boss 快照按输率加权（决策记录 187）
            if t.spec.get("next_encounter"):
                cur.record(("chain", t.spec["encounter"], t.spec["next_encounter"]), win)
                if cfg.boss_pq_weight and getattr(t, "pq_v", None) is not None:     # 按学习潜力选题的校准数据（决策记录 226）
                    try:
                        with open(os.path.join(cfg.run_dir, "boss_pq.jsonl"), "a", encoding="utf-8") as f:
                            f.write(json.dumps({"v": round(t.pq_v, 4), "win": bool(win), "ver": t.version}) + "\n")
                    except OSError:
                        pass
            elif t.spec.get("second"):
                cur.record(("b2", t.spec["encounter"]), win)

    def receive(i: int, o) -> None:
        t = trajs[i]
        bosses = bool(t.req.get("shadowverse_bosses"))
        pools, act_pools = pools_for(bosses)
        if bosses and t.hp_start is None and not isinstance(o, EngineError):
            route = (o.extra or {}).get("shadowverse_boss_route")
            if not (native_run_route(route) if t.req.get(RUN_KIND) else verified_boss_route(route)):
                raise RuntimeError("The sampling engine did not confirm the Shadowverse boss route")
            if t.req.get(RUN_KIND):
                if o.act != 0:
                    raise RuntimeError("The Downfall whole run did not start in Act 1")
                t.boss_route = route
            if t.req.get("downfall_combat") and not native_boss_matches(o, t.spec, vocab):
                raise RuntimeError(f"The sampling engine did not start the requested Downfall boss: {t.spec['encounter']}")
        if isinstance(o, EngineError):
            # 引擎报错：这一局按卡住结束（记为失败），开下一局；不让整个采集进程退出
            print(f"采集进程 {rank} 引擎 {i} 报错，本局按卡住结束：{str(o).splitlines()[0][:200]}", flush=True)
            log_stuck(t, "引擎报错", str(o))
            hp = t.hp_start if t.hp_start is not None else 0
            end(t, SimpleNamespace(victory=False, stuck=True, hp=hp, floor=t.floor, act=t.act))
            start(i)
            return
        if t.mode == MODE_RUN and t.req.get(RUN_KIND):
            frame = (o.extra or {}).get("beelzebub")
            previous = t.quest35
            if frame is not None or previous is None or o.done or o.stuck:
                t.quest35 = rotation.observe_quest(previous, frame, reset=previous is None,
                                                   required=bool(o.done or o.stuck))
                change = rotation.quest_credit(t.quest35) - rotation.quest_credit(previous)
                if change:
                    t.rewards[-1] += change
                    reward_event(t, "quest_progress", change)
        if t.mode == MODE_RUN and o.extra and "combat" in o.extra:
            c = o.extra["combat"]
            if t.boss_route is not None and c.get("scheduled_boss"):
                t.fought_bosses.append(c["encounter"])
            t.room, t.cb_hp, t.cb_max = c["room"], o.hp, o.max_hp
            t.fight0 = len(t.obs)
            if srch is not None:
                b3 = c["room"] == "Boss" and int(c.get("act", -1)) == 2
                t.srch_b3 += int(b3)
                t.srch_ctx = {"boss3_first": b3 and t.srch_b3 == 1, "floor0": int(o.floor)}
            if t.room == "Elite":
                t.elite_fights += 1
            elif t.room == "Boss" and c["encounter"] != rotation.BEELZEBUB:
                t.boss_pots.append((int(o.act), potions_held(o)))
            t.cb_key, t.cb_floor = f"{c['act']}:{c['room']}:{c['encounter']}", o.floor
            # 跳过稳赢战斗：标记下一次推理的是开战第一帧；"map" 为选路之后直接开打（上一步是地图决策），其余（事件里开的战等）不跳
            if cfg.skip_easy:
                t.cb_first = "map" if (t.obs and t.obs[-1].decision == DecisionKind.MAP) else "other"
                if c["room"] == "Boss" and int(c["act"]) == 2 and not any(b[0].startswith("2:") for b in t.bosses):
                    # 进第三幕第一个 Boss 时的血量比例与药水瓶数，按局的类别记（护栏：允许跳过的局与完全真打的局差多少）
                    kind = "real" if t.co_real else "skip"
                    t.choices[f"B3_N:{kind}"] += 1; t.choices[f"B3_HP:{kind}"] += o.hp / max(1, o.max_hp)
                    t.choices[f"B3_POT:{kind}"] += potions_held(o)
            t.cb_log = ({"src": "run", "v": t.version, "act": int(c["act"]), "floor": int(o.floor), "room": c["room"], "enc": c["encounter"],
                         "snap": t.snap, "hp0": int(o.hp), "max0": int(o.max_hp), "pots0": potions_held(o), "step0": len(t.obs)}
                        if t.snap and room_log.sample() else None)
            if t.cb_log is not None and "rotation" in t.spec:
                # Training log only. The player snapshot is valid for a direct transition.
                t.cb_log.update(gid=t.gid, direct=len(t.obs) == t.snap_n + 1,
                                scheduled=bool(c.get("scheduled_boss")),
                                ordinal=len(t.fought_bosses) if c.get("scheduled_boss") else 0,
                                combination=t.spec["rotation"]["combination"])
        if o.extra and "act_start" in o.extra:
            ast = dict(o.extra["act_start"])
            recorded = snapshot_archetypes(ast.get("Player"), t.archetypes)
            if recorded:
                ast["_archetypes"] = recorded
            if ast.get("Act") in act_pools:
                act_pools[ast["Act"]].append(ast)
        if o.extra:
            if "snapshot" in o.extra:
                t.snap, t.view, t.snap_n = o.extra["snapshot"], deck_view(o), len(t.obs)
                if "rotation" in t.spec and not t.spec["rotation"]["checksum"]:
                    _, t.spec["rotation"]["checksum"] = rotation.native_pool(
                        t.snap, t.archetypes, native80=cfg.rotation_native80)
                if rng.random() < cfg.probe_prob:
                    pools.add_probe(o.act, t.snap, t.view, archetypes=t.archetypes)
            elif "combat" in o.extra and t.snap and len(t.obs) != t.snap_n + 1:
                # 快照只在选路线时导出：选路之后先经过事件（问号房里的事件开战、事件里回血或加最大生命等）才开打的战斗，
                # 快照已经不是开战时的状态，不进练习池（第十三份外部评审，决策记录 206）；只收选路之后紧接着开打的
                t.choices["SNAP_STALE"] += 1
            elif "combat" in o.extra and t.snap and o.extra["combat"]["encounter"] != rotation.BEELZEBUB:
                # 同一幕已经打过一个 Boss：这是 A10 最后一幕的第二个 Boss，带着第一场打完后的血量
                c = o.extra["combat"]
                second = c["room"] == "Boss" and any(b[0].startswith(f"{c['act']}:") for b in t.bosses)
                # 第三幕第一个 Boss 的快照记下紧接着的第二个 Boss（头部 17），连打练习用（决策记录 187）
                nxt = vocab[int(o.header[17])] if c["room"] == "Boss" and not second and 0 < int(o.header[17]) < len(vocab) else None
                # 第二个 Boss 的快照记下本幕已经打赢的第一个 Boss（单打时填进观测头部 16，与整局对齐，观测格式 15）
                prev = next((b[0].split(":", 1)[1] for b in t.bosses if b[0].startswith(f"{c['act']}:")), None) if second else None
                if second and t.boss_route is not None:
                    pair = t.boss_route[2]
                    scheduled_second = (c.get("scheduled_boss") and len(t.fought_bosses) == 4
                                        and t.fought_bosses[2:] == pair and [f"2:{pair[0]}", True] in t.bosses)
                    prev = pair[0] if scheduled_second else None
                ent = pools.add(c, t.snap, t.view, second=second, next_encounter=nxt, prev_encounter=prev, archetypes=t.archetypes)
                if rematches is not None and c.get("scheduled_boss"):
                    rematches.remember(t, ent)
                # 第三幕第一个 Boss：这一步算完价值后记到池里的这一条上（按学习潜力选题，决策记录 226）
                t.pq_entry = ent if (cfg.boss_pq_weight and nxt) else None
                solver.maybe_export(o.extra["combat"], t.snap)
        if t.hp_start is None:
            t.hp_start, t.max_hp, t.floor = o.hp, max(1, o.max_hp), o.floor
            t.hp_last = hp_potential(cfg, o.hp, o.max_hp, t.max_hp)
            t.relic_phi = relic_potential(cfg, o)
        elif t.mode == MODE_RUN:
            phi = hp_potential(cfg, o.hp, o.max_hp, t.max_hp)
            if phi != t.hp_last:                                          # 血量塑形：势能变化记在导致变化的那一步
                reward_event(t, "hp_potential", phi - t.hp_last)
                t.rewards[-1] += phi - t.hp_last; t.hp_shaped += phi - t.hp_last; t.hp_last = phi
            phi = relic_potential(cfg, o)
            if phi != t.relic_phi:                                        # 遗物势能：记在拿到（失去）遗物的那一步
                reward_event(t, "relic_potential", phi - t.relic_phi)
                t.rewards[-1] += phi - t.relic_phi; t.relic_shaped += phi - t.relic_phi; t.relic_phi = phi
            if t.room is not None and (not o.in_combat or o.done):        # 战斗结束：非 Boss 战按净掉血扣分，记在最后一步
                if t.co_pred is not None:       # 跳过稳赢战斗：够条件但真打了的战斗，打完更新校准偏差、平均步数与药水头的校准统计
                    key, pm, mx0, vids, pps, step0 = t.co_pred
                    t.co_pred = None
                    rk = f"{key[0]}:{key[1]}"
                    if o.done and not o.victory:
                        t.choices[f"SKIP_ELIG_LOST:{rk}"] += 1
                    elif not o.stuck:
                        res = o.hp / max(1, mx0) - pm
                        skip_off[key] = (1 - cfg.skip_hp_ema) * skip_off.get(key, 0.0) + cfg.skip_hp_ema * res
                        t.choices[f"SKIP_RES_N:{rk}"] += 1; t.choices[f"SKIP_RES_SUM:{rk}"] += float(res)
                        skip_steps[key] = 0.98 * skip_steps.get(key, SKIP_STEPS0.get(key, 35)) + 0.02 * (len(t.obs) - step0)
                        if not o.done:
                            left_pots = Counter(int(x) for x in held_potion_ids(o) if x > 0)     # 不能叫 end：会遮住这里的 end() 函数
                            for v, q in zip(vids, pps):
                                if v <= 0:
                                    continue
                                kept = left_pots.get(int(v), 0) > 0
                                if kept:
                                    left_pots[int(v)] -= 1
                                t.choices["SKIP_POT_N"] += 1; t.choices["SKIP_POT_P"] += float(q); t.choices["SKIP_POT_Y"] += int(not kept)
                if t.room == "Boss" and not o.stuck and t.cb_key.split(":",2)[-1] != rotation.BEELZEBUB:
                    settle_run_boss(cfg, t, o)
                if t.room != "Boss":
                    r = cfg.combat_dmg_coef * max(0, t.cb_hp - o.hp) / max(1, t.cb_max)
                    t.rewards[-1] -= r; t.dmg_shaped -= r
                    reward_event(t, "combat_damage", -r)
                if t.cb_log is not None and not o.stuck:
                    rec, t.cb_log = t.cb_log, None
                    rec.update(hp1=int(o.hp), max1=int(o.max_hp), pots1=potions_held(o), win=bool(not o.done or o.victory), steps=len(t.obs) - rec.pop("step0"))
                    room_log.write(rec)
                t.room = None
            if o.floor > t.floor:
                ms = milestone_scale(cfg, t.version); t.ms_full += cfg.floor_reward * (o.floor - t.floor)
                t.rewards[-1] += ms * cfg.floor_reward * (o.floor - t.floor)   # 记在导致爬层的那一步
                reward_event(t, "floor", ms * cfg.floor_reward * (o.floor - t.floor))
                t.floor = o.floor
            for a in range(t.act + 1, o.act + 1):                         # 进入下一幕 = 打过了上一幕的 Boss
                r_ = {1: cfg.act1_boss_reward, 2: cfg.act2_boss_reward}.get(a, 0.0); ms = milestone_scale(cfg, t.version); t.ms_full += r_
                t.rewards[-1] += ms * r_
                reward_event(t, f"boss{a}", ms * r_)
        t.act = o.act
        if t.mode == MODE_RUN:
            settle_discards(cfg, t, o, o.done or o.stuck or o.num_actions == 0 or o.decision == DecisionKind.MAP)
            if not o.in_combat and not o.done and o.num_actions > 0:
                phi = deck_potential(cfg, o)
                if t.deck_phi is not None and t.rewards:
                    reward_event(t, "deck_potential", phi - t.deck_phi)
                    t.rewards[-1] += phi - t.deck_phi; t.deck_shaped += phi - t.deck_phi
                t.deck_phi = phi
        if o.done or o.stuck or o.num_actions == 0:
            if o.stuck:
                log_stuck(t, "引擎判卡住")
            end(t, o)
            start(i)
        elif len(t.obs) >= (cfg.max_steps_run if t.mode == MODE_RUN else cfg.max_steps_combat):
            # 来回打转：按卡住结束（记为失败），引擎直接开下一局
            log_stuck(t, "超过步数上限", f"{len(t.obs)} 步")
            end(t, SimpleNamespace(victory=False, stuck=True, hp=o.hp, floor=o.floor, act=o.act))
            start(i)
        elif t.mode == MODE_RUN and cfg.max_steps_fight and t.room is not None and len(t.obs) - t.fight0 >= cfg.max_steps_fight:
            # 整局里单场战斗打转（亡灵契约师决策记录第 4 条补记二：十足蜈蚣节段反复接回，无进展判输判不下来）：按卡住结束（记为失败）。
            # 整局只在选路前切段提交，不截的话这一场几千步、每帧越来越大的数据会一次交给学习端
            log_stuck(t, "单场战斗超过步数上限", f"{len(t.obs) - t.fight0} 步")
            end(t, SimpleNamespace(victory=False, stuck=True, hp=o.hp, floor=o.floor, act=o.act))
            start(i)
        else:
            ready_obs[i] = o

    def luck_req(st: dict, j: int) -> dict:
        """第 j 个推演：恢复到选“结束回合”之前的局面，按公开信息换随机数（保留已知的抽牌堆顶，不换战后奖励），走同一个动作。"""
        return {"op": "restore", "slot": cfg.luck_cv_slot, "reseed": st["seeds"][j], "first": st["a"], "keep_top": True, "rewards": False}

    def reply(i: int, o) -> None:
        """引擎回复的分流：运气校正的推演回复先收下，推演齐了再恢复局面走真实的那一步；真实那一步的回复照常交给 receive。"""
        st = cv.get(i)
        if st is None:
            receive(i, o)
            return
        if isinstance(o, EngineError) or st["sent_real"]:
            del cv[i]
            if not isinstance(o, EngineError):
                t_ = st["t"]
                ends = [luck_ended(b) for b in st["obs"]] + [luck_ended(o)]
                if any(ends):
                    t_.choices["LUCK_SKIP"] += 1
                    t_.choices["LUCK_MIXED"] += int(not all(ends))     # 推演与真实那一步有的打完了、有的没打完
                else:
                    cv_ready.append((t_, st["step"], st["obs"]))
            receive(i, o)
            return
        st["obs"].append(o)
        if len(st["obs"]) < cfg.luck_cv_k:
            env.send(i, luck_req(st, len(st["obs"])))
        else:
            st["sent_real"] = True
            env.send(i, {"op": "restore", "slot": cfg.luck_cv_slot, "first": st["a"]})

    for i in range(n):
        start(i)
    last_check = last_labels = time.time()
    prefetched = []
    next_input = None
    try:
        while not stop_event.is_set():
            prepared = None
            if prefetched:
                for i, o in prefetched:
                    reply(i, o)
                if (next_input is not None and list(ready_obs) == [i for i, _ in prefetched]
                        and all(ready_obs[i] is o for i, o in prefetched) and not cv_ready and shaping <= 0):
                    prepared = next_input
                prefetched = []
                next_input = None
            # Send a full TPU batch back to its engines while other games are still advancing.
            limit = tpu_inference.rows if tpu_inference else None
            if prepared is None and (limit is None or len(ready_obs) < limit):
                for i, o in env.recv_ready(timeout=0.0 if ready_obs else 0.5):
                    reply(i, o)
            if prepared is None and ready_obs and env.pending:
                deadline = time.time() + cfg.infer_wait_ms / 1000
                while env.pending and (limit is None or len(ready_obs) < limit) and time.time() < deadline:
                    for i, o in env.recv_ready(timeout=max(0.0, deadline - time.time())):
                        reply(i, o)
            if ready_obs:
                ids = list(ready_obs)[:limit]
                obs = [ready_obs.pop(i) for i in ids]
                modes = np.array([trajs[i].mode for i in ids])
                # 整局里的非战斗决策：局面视图拼在同一批后面，一遍前向同时得到打分；
                # 同一幕内与上一个非战斗决策相比的变化记为上一个决策的奖励
                macro = [k for k, i in enumerate(ids) if trajs[i].mode == MODE_RUN and is_macro(obs[k])] if shaping > 0 else []
                views = [deck_view(obs[k]) for k in macro]
                # 运气校正的推演帧（config.luck_cv）拼在局面视图之后，同一遍前向得到它们的价值
                cvo = [b for e in cv_ready for b in e[2]]
                cvm = np.array([e[0].mode for e in cv_ready for _ in e[2]], dtype=modes.dtype)
                if prepared is None:
                    ragged = Ragged.from_obs(obs + views + cvo, np.concatenate([modes, np.full(len(views), MODE_RUN), cvm]))
                with torch.no_grad():
                    if cuda_inference is not None:
                        if prepared is None:
                            prepared = cuda_inference.prepare(ragged)
                        logits, values, z = cuda_inference.forward(prepared)
                    elif tpu_inference:
                        logits, values, z = tpu_inference.forward(ragged)
                    else:
                        batch = collate_ragged(ragged, group_small_cpu_batches=group_small_cpu_batches).to(device)
                        logits, values, z = net.forward_phi(batch)
                    values_cv = values[len(ids) + len(views):].float().cpu().numpy() if cvo else None
                    logits, values = logits[:len(ids)], values[:len(ids)]
                    if run_temperatures is not None:
                        active_run = np.array([bool(trajs[i].req.get(RUN_KIND)) for i in ids])
                        macro_mask = np.array([is_macro(o) for o in obs])
                        classes = control = None
                        if cfg.downfall_class_sampling:
                            need = np.ones_like(active_run) if group_practice else active_run
                            if len(run_temperatures) == 8:
                                control = np.asarray([trajs[i].control for i in ids], dtype=bool)
                                need = active_run & ~control
                            classes = run_action_classes(obs, need, logits.shape[1])
                            build = build_rows(np.fromiter((o.header[1] for o in obs), np.int32, count=len(obs))) if build_enabled else None
                            preview = zone = None
                            if len(run_temperatures) in (12, 16):
                                preview = np.fromiter((has_upgrade_preview(o) for o in obs), bool, count=len(obs))
                            if len(run_temperatures) == 16:
                                macro_mask &= active_run
                                balanced = run_temperatures[12] in BALANCED_CHOICES
                                zone = np.fromiter((choice_zone(o, m, p, balanced=balanced)
                                                    for o, m, p in zip(obs, macro_mask, preview)),
                                                   np.int32, count=len(obs))
                                event_policy.mark(obs, macro_mask, classes, zone, version)
                            logits = staged_run_logits(logits, active_run, macro_mask, run_temperatures,
                                                       classes, control, build=build, preview=preview, zone=zone)
                        else:
                            logits = tempered_run_logits(logits, active_run, macro_mask, run_temperatures)
                    if cuda_inference is None:
                        dist = torch.distributions.Categorical(logits=logits)
                        acts = dist.sample()
                    else:
                        # An exponential race samples the same categorical distribution in one pass.
                        log_probs = logits.float().log_softmax(-1)
                        noise = torch.empty_like(log_probs).exponential_()
                        acts = (log_probs.exp() / noise).argmax(-1)
                    if cfg.combat_greedy:       # 只训局外（决策记录 267）：整局里的战斗取概率最大的动作，局外照常采样
                        gm = torch.tensor([trajs[i].mode == MODE_RUN and not is_macro(o) for i, o in zip(ids, obs)], device=logits.device)
                        acts = torch.where(gm, logits.argmax(-1), acts)
                    if cfg.macro_greedy:        # 战斗阶段（决策记录 270）：整局里的局外决策取概率最大的动作，战斗照常采样
                        gm = torch.tensor([trajs[i].mode == MODE_RUN and is_macro(o) for i, o in zip(ids, obs)], device=logits.device)
                        acts = torch.where(gm, logits.argmax(-1), acts)
                    logp = (dist.log_prob(acts) if cuda_inference is None else
                            log_probs.gather(1, acts[:, None]).squeeze(1))
                lsm = None
                if cuda_inference is None:
                    acts, logp, values = acts.cpu().numpy(), logp.cpu().numpy(), values.cpu().numpy()
                else:
                    need_macro = explore and not cfg.macro_greedy and (cfg.explore_until is None or version < cfg.explore_until)
                    need_combat = cexp and (cfg.combat_explore_until is None or version < cfg.combat_explore_until)
                    need_distribution = wheel is not None or reporter is not None or any(mode == MODE_RUN and ((need_macro and is_macro(o)) or
                                            (need_combat and o.in_combat)) for mode, o in zip(modes, obs))
                    with torch.no_grad():
                        output = cuda_inference.readback(acts, logp, values, logits, return_distribution=need_distribution,
                                                        log_probs=log_probs)
                    # Decode ready pipes while the action batch is in flight. Apply replies on the
                    # next turn so resets, exploration and trajectory accounting remain ordered.
                    if env.pending:
                        prefetched = env.recv_ready(timeout=0.0)
                        if (len(prefetched) >= max(2, (n + 1) // 2) and shaping <= 0 and not cfg.luck_cv
                                and all(not isinstance(o, EngineError) and not o.done and not o.stuck and o.num_actions
                                        for _, o in prefetched)):
                            frames = [o for _, o in prefetched]
                            frame_modes = np.array([trajs[i].mode for i, _ in prefetched])
                            next_input = cuda_inference.prepare(Ragged.from_obs(frames, frame_modes))
                    acts, logp, values, lsm = cuda_inference.results(output)
                if cvo:
                    j = 0
                    for t_, step, bobs in cv_ready:
                        vs = values_cv[j:j + len(bobs)]; j += len(bobs)
                        if t_.seg0 <= step < len(t_.nv):
                            t_.nv[step] = float(vs.mean()); t_.choices["LUCK_N"] += 1
                    cv_ready.clear()
                if exposure is not None:
                    mechanism.act(ids, trajs, obs, classes, acts, logp, lsm)
                forced = np.zeros(len(ids), bool); logp_mu = logp.copy()
                anc_step = ancient_rows(obs, modes, vocab)  # 统计识别独立于强制探索开关
                if explore and not cfg.macro_greedy and (cfg.explore_until is None or version < cfg.explore_until):
                    for k, i in enumerate(ids):
                        if trajs[i].mode != MODE_RUN or not is_macro(obs[k]) or (spec := explore_spec(obs[k], vocab, explore, temper)) is None:
                            continue
                        if lsm is None:
                            lsm = torch.log_softmax(logits.float(), -1).cpu().numpy()
                        pi_k = np.exp(lsm[k, :obs[k].num_actions].astype(np.float64))
                        if (ex := explore_choice(obs[k], int(acts[k]), vocab, explore, rng, spec, pi_k)) is not None:
                            acts[k], logp[k], forced[k] = ex[1], lsm[k, ex[1]], True
                            trajs[i].choices["EXPLORE:" + ex[0]] += 1
                        # 行为概率：会改选的界面上每一步（改没改都算）都按 μ 记，学习端用它算重要性比率（决策记录 197）
                        logp_mu[k] = explore_logmu(pi_k, int(acts[k]), spec)
                # 战斗定向探索（决策记录 238）：整局里的战斗与战斗练习都做，房间取整局当前战斗的 t.room 或练习题的 spec["room"]
                if cexp and (cfg.combat_explore_until is None or version < cfg.combat_explore_until):
                    for k, i in enumerate(ids):
                        tr = trajs[i]
                        room = tr.room if tr.mode == MODE_RUN else tr.spec.get("room")
                        if (spec := combat_explore_spec(obs[k], tr, vocab, cexp, room, cgate)) is None:
                            continue
                        if lsm is None:
                            lsm = torch.log_softmax(logits.float(), -1).cpu().numpy()
                        pi_k = np.exp(lsm[k, :obs[k].num_actions].astype(np.float64))
                        if (ex := combat_explore_choice(int(acts[k]), spec, rng)) is not None:
                            acts[k], logp[k], forced[k] = ex[1], lsm[k, ex[1]], True
                            tr.choices["EXPLORE:combat:" + ex[0]] += 1
                        logp_mu[k] = combat_explore_logmu(pi_k, int(acts[k]), spec)
                # 胜率势能（决策记录 189）：整局的每一步算特征，抽样留作胜率模型的训练样本；有模型、系数大于 0 时算势能
                det = np.zeros(len(ids), bool)
                if srch is not None or det_rooms:     # 照部署方式出手（覆盖采样与战斗定向探索），记为 det：search_collect_rooms 做搜索，det_greedy_rooms 只取最大
                    pr_all = None
                    for k, i in enumerate(ids):
                        tr = trajs[i]
                        if tr.mode != MODE_RUN or not obs[k].in_combat:
                            continue
                        use_s = srch is not None and srch.wants(tr, obs[k])
                        if not use_s and tr.room not in det_rooms:
                            continue
                        if pr_all is None:
                            pr_all = torch.softmax(logits.float(), -1).double().cpu().numpy()
                        nk = int(obs[k].num_actions)
                        a_k, did = srch.decide(tr, obs[k], pr_all[k, :nk], version) if use_s else (int(np.argmax(pr_all[k, :nk])), False)
                        acts[k] = a_k; logp[k] = float(np.log(max(pr_all[k, a_k], 1e-30))); logp_mu[k] = logp[k]; forced[k] = False; det[k] = True
                        tr.choices["SEARCH:det"] += 1
                        if did:
                            tr.choices["SEARCH:searched"] += 1
                            tr.choices["SEARCH:changed"] += int(a_k != int(np.argmax(pr_all[k, :nk])))
                wp_phi, pg_phi = {}, {}
                if cfg.wp_shaping > 0 or prog_on:
                    run_k = []
                    rows = []
                    for k, i in enumerate(ids):
                        t, o = trajs[i], obs[k]
                        if t.mode != MODE_RUN:
                            continue
                        key = winprob_online.checkpoint(o)      # 只在战斗外的决策、战斗中每回合第一步算
                        if key == t.wp_key and key[2] < 0:
                            continue
                        t.wp_key = key; run_k.append(k)
                        if prog_on:     # 进度势能：层数、打过的幕末 Boss（进到第二、三幕）、打过的第三幕第一个 Boss
                            b3 = any(b[0].startswith("2:") and b[1] for b in t.bosses)
                            pg_phi[k] = (cfg.prog_floor * float(o.floor) + cfg.prog_boss[0] * (o.act >= 1) + cfg.prog_boss[1] * (o.act >= 2)
                                         + cfg.prog_boss[2] * b3)
                        if cfg.wp_shaping <= 0:
                            continue
                        dk = winprob_online.deck_of(o)
                        if dk is not None:
                            t.wp_deck, t.wp_up = dk, winprob_online.upgraded(o)
                        row = winprob_online.features(o, t.wp_deck, t.wp_up)
                        rows.append(row)
                        fl = t.wp_rows.setdefault(int(o.floor), [0, []])
                        fl[0] += 1
                        if len(fl[1]) < cfg.wp_per_floor:
                            fl[1].append(row)
                        elif (j := int(rng.integers(fl[0]))) < cfg.wp_per_floor:
                            fl[1][j] = row
                    if wp.get("net") is not None and wp["coef"] > 0 and run_k:
                        p_win = winprob_online.predict(wp["net"], rows, wp["device"])
                        wp_phi = {k: float(wp["coef"] * p) for k, p in zip(run_k, p_win)}
                bv_phi = {}
                if bv_est is not None:      # 构筑价值势能：整局里每个战斗外的决策算一次
                    bv_c = cfg.bv_shaping if cfg.bv_start is None else cfg.bv_shaping * float(np.clip((version - cfg.bv_start) / max(1, cfg.bv_ramp), 0, 1))
                    bk, brows = [], []
                    for k, i in enumerate(ids):
                        if trajs[i].mode == MODE_RUN and bv_c > 0 and (bv_r := bv_row(obs[k])) is not None and bv_r[5] not in (0, 12):
                            bk.append(k); brows.append(bv_r)
                    if bk:
                        bv_phi = {k: float(bv_c * pb) for k, pb in zip(bk, bv_est(brows))}
                phi = np.full(len(ids), np.nan, np.float32)
                if macro:
                    phi[macro] = torch.sigmoid(z[len(ids):len(ids) + len(views)]).cpu().numpy()
                for k in macro:
                    t, o = trajs[ids[k]], obs[k]
                    if not np.isnan(phi[k]):
                        if t.phi_prev is not None and t.phi_prev[1] == o.act:
                            r = shaping * (float(phi[k]) - t.phi_prev[2])
                            t.rewards[t.phi_prev[0]] += r; t.shaped += r
                            reward_event(t, "learned_deck_potential", r, t.phi_prev[0])
                        t.phi_prev = (len(t.obs), o.act, float(phi[k]))
                # 跳过稳赢战斗（config.skip_easy）：开战第一帧够条件的，以 skip_prob 的概率不打，发 resolve 直接结束（这一帧不进轨迹）
                skip_k = {}
                if co is not None:
                    firsts = []
                    for k, i in enumerate(ids):
                        t = trajs[i]
                        if t.mode == MODE_RUN and t.cb_first:
                            # 第一帧要是普通的出牌决策：开战时就要选牌的（遗物、效果让开局先选牌）引擎的 resolve 不接，照常打
                            if (t.cb_first == "map" and obs[k].decision == DecisionKind.COMBAT and t.room in cfg.skip_rooms and co["ok"] and t.cb_key
                                    and (cfg.skip_from is None or version >= cfg.skip_from)
                                    and not t.cb_key.split(":", 2)[2].startswith(skip_black)):
                                firsts.append(k)
                            t.cb_first = False
                    if firsts:
                        sub = [obs[k] for k in firsts]
                        with torch.no_grad():
                            ragged = Ragged.from_obs(sub, np.full(len(sub), MODE_RUN))
                            bt = collate_ragged(ragged, group_small_cpu_batches=group_small_cpu_batches).to(device)
                            _, _, _, ex = net.forward_all(bt)
                            co_pw = torch.sigmoid(ex["aux"][:, 0].float()).cpu().numpy()
                            co_vid = np.stack([held_potion_ids(o_) for o_ in sub])
                            hl, pl = co["mod"](ex["g"], net.id_emb, torch.from_numpy(co_vid).to(device))
                            hp_pr = torch.softmax(hl.float(), -1).double().cpu().numpy(); pot_pr = torch.sigmoid(pl.float()).cpu().numpy()
                        cen = co["mod"].centers.double().cpu().numpy(); edg = co["mod"].edges.double().cpu().numpy()
                        for j, k in enumerate(firsts):
                            t, o = trajs[ids[k]], obs[k]
                            if co_pw[j] < cfg.skip_p:
                                continue
                            key = (int(o.act), t.room); rk = f"{key[0]}:{key[1]}"
                            t.choices[f"SKIP_ELIG:{rk}"] += 1
                            pm = float(hp_pr[j] @ cen)
                            has_pot = bool((co_vid[j] > 0).any())
                            go = (not t.co_real and skip_rng.random() < cfg.skip_prob
                                  and (not has_pot or cfg.skip_pot_from is None or version >= cfg.skip_pot_from))
                            if not go:      # 真打：打完拿来校准
                                t.co_pred = (key, pm, int(o.max_hp), co_vid[j].copy(), pot_pr[j].copy(), len(t.obs))
                                continue
                            pb = hp_pr[j] / hp_pr[j].sum()
                            b_ = int(skip_rng.choice(len(pb), p=pb))
                            frac = edg[b_] + skip_rng.random() * (edg[b_ + 1] - edg[b_]) + skip_off.get(key, 0.0)
                            mx = max(1, int(o.max_hp))
                            hp_new = int(min(max(1, round(frac * mx)), mx))
                            used = [vocab[int(v)] for v, q in zip(co_vid[j], pot_pr[j]) if v > 0 and skip_rng.random() < q]
                            skip_k[k] = {"op": "resolve", "hp": hp_new, "potions": used}
                            t.choices[f"SKIP_DONE:{rk}"] += 1
                            t.choices[f"SKIP_DHP_SUM:{rk}"] += (hp_new - int(o.hp)) / mx      # 抽到的血量变化（负为掉血），看板对照真打
                            t.choices["SKIP_POT_USED"] += len(used)
                            t.seg_fill += int(round(skip_steps.get(key, SKIP_STEPS0.get(key, 35))))
                pr = None       # 抽中另存回放的局要每步的出手概率，一批里有才算一次
                for k, i in enumerate(ids):
                    o, t, a = obs[k], trajs[i], int(acts[k])
                    probabilities = None
                    if wheel and "menus" in t.spec and is_macro(o) and o.num_actions > 1:
                        if lsm is None:
                            lsm = torch.log_softmax(logits.float(), -1).cpu().numpy()
                        probabilities = np.exp(lsm[k, :o.num_actions].astype(np.float64))
                        rotation.track_menu(t, o, a, probabilities,
                                            classes[k,:o.num_actions] if t.run_classes is not None else None)
                    if t.policy_score is not None:
                        if (k in skip_k or forced[k] or det[k] or explore or cexp or cfg.combat_greedy or cfg.macro_greedy
                                or abs(logp[k] - logp_mu[k]) > 1e-5):
                            t.policy_score.valid = False
                        elif o.num_actions > 1 and t.policy_score.valid:
                            if lsm is None:
                                lsm = torch.log_softmax(logits.float(), -1).cpu().numpy()
                            if abs(lsm[k, a] - logp[k]) > 1e-5:
                                t.policy_score.valid = False
                            else:
                                if probabilities is None:
                                    probabilities = np.exp(lsm[k, :o.num_actions].astype(np.float64))
                                t.policy_score.actions(o, a, probabilities, vocab, t.room)
                    if k in skip_k:
                        env.send(i, skip_k[k])
                        continue
                    if t.tape is not None:
                        if pr is None:
                            pr = torch.softmax(logits.float(), -1).cpu().numpy()
                        t.tape.append(json.dumps(describe(o, a, pr[k, :o.num_actions]), separators=(",", ":")))
                    # 整局分段提交：在选路线决策前切。白丢药水到这时已结算（settle_discards），牌组打分奖励记在上一个局外决策上、
                    # 它总在没送出的部分里，所以切开后不会再改已送出的步
                    if k in wp_phi:      # 胜率势能塑形：这一步的势能减上一步的，记在上一步（要在分段送出之前）
                        if t.wp_last is not None and t.rewards:
                            reward_event(t, "winprob_potential", wp_phi[k] - t.wp_last)
                            t.rewards[-1] += wp_phi[k] - t.wp_last; t.wp_shaped += wp_phi[k] - t.wp_last
                        t.wp_last = wp_phi[k]
                    if k in pg_phi:      # 进度势能塑形，同上
                        if t.pg_last is not None and t.rewards:
                            reward_event(t, "progress_potential", pg_phi[k] - t.pg_last)
                            t.rewards[-1] += pg_phi[k] - t.pg_last; t.pg_shaped += pg_phi[k] - t.pg_last
                        t.pg_last = pg_phi[k]
                    if k in bv_phi:      # 构筑价值势能塑形，同上
                        if t.bv_last is not None and t.rewards:
                            reward_event(t, "buildvalue_potential", bv_phi[k] - t.bv_last)
                            t.rewards[-1] += bv_phi[k] - t.bv_last; t.bv_shaped += bv_phi[k] - t.bv_last
                        t.bv_last = bv_phi[k]
                    if (cfg.run_segment_steps and t.mode == MODE_RUN and o.decision == DecisionKind.MAP
                            and len(t.obs) - t.seg0 + t.seg_fill >= cfg.run_segment_steps):
                        send_segment(t, float(values[k]), out_queue, rank, o,
                                     practice_events=take_practice_events() if practice_events else None)
                    t.phi.append(float(phi[k]))
                    # 连打练习：头部 23（引擎记的第几场）到 1，就是第二场开打了
                    if t.stage2 is None and t.spec.get("next_encounter") and int(o.header[23]) >= 1:
                        t.stage2 = len(t.obs)
                    if t.run_classes is not None:
                        t.run_classes.append(classes[k, :o.num_actions].copy())
                        if group_practice:
                            if lsm is None:
                                lsm = torch.log_softmax(logits.float(), -1).cpu().numpy()
                            if zone is not None and zone[k] == event_policy.ZONE:
                                t.event_rows.append(len(t.obs))
                            t.choice_observed.append(observe_choice(
                                lsm[k, :o.num_actions], t.run_classes[-1], a, probabilities=probabilities))
                    t.obs.append(o); t.actions.append(a); t.logp.append(float(logp[k])); t.logp_mu.append(float(logp_mu[k])); t.values.append(float(values[k])); t.rewards.append(0.0); t.vers.append(version); t.nv.append(float("nan"))
                    if t.practice_kind:
                        practice_events[t.practice_kind]["env_steps"] += 1
                        if t.rematch_attempt:
                            practice_events[t.practice_kind]["rematch_env_steps"] += 1
                    elif (t.req or {}).get(RUN_KIND):
                        practice_events["whole_run"]["env_steps"] += 1
                    if getattr(t, "pq_entry", None) is not None:
                        t.pq_entry["v"] = float(values[k]); t.pq_entry = None
                    t.forced.append(bool(forced[k])); t.anc.append(bool(anc_step[k])); t.det.append(bool(det[k]))
                    t.sig.append(frame_sig(o) if cfg.run_group > 1 and t.mode == MODE_RUN and is_macro(o) else 0)
                    if o.cand_ints[a, 0] == ActionKind.USE_POTION:
                        # 免扣的药水（config.potion_free，如药水形状的石头）：整局与战斗课程里用了都不扣分
                        pa = int(o.cand_ints[a, 1])
                        free = pa >= 0 and int(o.tok_ints[pa, 1]) in free_pots
                        t.potions += not free
                        t.elite_pots += t.mode == MODE_RUN and o.in_combat and t.room == "Elite"
                        # 非 Boss 战用药水扣分；elite_potion_free 时精英战也不扣（2026-10-27 起的对照实验）
                        if not free and t.mode == MODE_RUN and o.in_combat and t.room not in (None, "Boss") and not (cfg.elite_potion_free and t.room == "Elite"):
                            t.rewards[-1] -= cfg.run_potion_coef; t.pot_cost -= cfg.run_potion_coef
                            reward_event(t, "potion_use", -cfg.run_potion_coef)
                    if t.mode == MODE_RUN and is_macro(o):
                        t.choices[choice_key(o, a, vocab)] += 1
                        if (ro := relic_offer(o, a, vocab)) is not None:     # 跳过遗物的探针：训练里只计次数（采样的动作，详情看评测）
                            t.choices[f"RELIC_OFFER:{o.decision.name}"] += 1
                            if ro[3]:
                                t.choices[f"RELIC_SKIP:{o.decision.name}"] += 1
                        if o.decision == DecisionKind.REWARDS and any(cand_name(o, k, vocab) == "REWARD:GoldReward" for k in range(o.num_actions)):
                            t.choices["GOLD_OFFER"] += 1
                        nr, ng = skipped_free(o, a, vocab)
                        if nr or ng:        # 放弃无负面遗物、金币：衰减的惩罚（决策记录 160）
                            t.choices["FREE_SKIP:RELIC"] += nr; t.choices["FREE_SKIP:GOLD"] += ng
                            left = 1.0 - ramp(cfg.skip_penalty_start, cfg.skip_penalty_span, version) if cfg.skip_penalty_start is not None else 0.0
                            r = left * (cfg.relic_skip_penalty * nr + cfg.gold_skip_penalty * ng)
                            t.rewards[-1] -= r; t.skip_cost -= r
                            reward_event(t, "skip", -r)
                        if (anc := ancient_offer(o, a, vocab)) is not None:
                            t.ancient[(int(o.floor), anc[0])] = (int(o.act), anc[1])
                        if o.decision == DecisionKind.CARD_REWARD:
                            names, picked = card_offer(o, a, vocab)
                            t.cards[(int(o.floor), names)] = (int(o.act), picked)
                    if t.mode == MODE_RUN and o.cand_ints[a, 0] == ActionKind.DISCARD_POTION:
                        note_discard(t, o)
                    if (cfg.luck_cv and o.in_combat and not o.done and int(o.cand_ints[a, 0]) == ActionKind.END_TURN
                            and luck_room(cfg, t)):
                        # 运气校正：存下这一刻的局面，先走 luck_cv_k 个换了随机数的推演，齐了再恢复局面走真实的一步（reply 里接着发）
                        try:
                            env.envs[i].snapshot(cfg.luck_cv_slot)
                        except Exception as e:     # 存不下（引擎出错）：这一步不校正，照常走
                            print(f"采集进程 {rank} 引擎 {i} 运气校正存局面失败，这一步不校正：{str(e).splitlines()[0][:200]}", flush=True)
                            env.send_step(i, a)
                        else:
                            st = {"t": t, "step": len(t.obs) - 1, "a": a, "obs": [], "sent_real": False,
                                  "seeds": [int(x) for x in luck_rng.integers(1, 1 << 32, cfg.luck_cv_k)]}
                            cv[i] = st
                            env.send(i, luck_req(st, 0))
                    else:
                        env.send_step(i, a)
            if time.time() - last_check > 1.0:
                last_check = time.time()
                sync_archetypes()
                if last_check - last_labels > 30:
                    last_labels = last_check
                    solver.refresh()
                if os.getppid() != parent:       # 学习进程已退出（含被强行终止），不再空转
                    break
                v, p, sh = load_weights(net, weights_path, version, wp, co=co, policy_stage=policy_stage)
                if v != version:
                    version = v; _cur_version[0] = v
                    net.to(device)
                    if cuda_inference is not None:
                        cuda_inference.weights_loaded()
                    if tpu_inference:
                        tpu_inference.weights_loaded()
                    if co is not None:
                        co["mod"].to(device)
                if p >= 0:
                    progress, shaping = p, sh
    finally:
        env.close()
        if srch is not None:
            srch.close()
        if value_probe:
            value_probe.writer.close()


def save_run_replay(rec_dir: str, keep: int, t: Trajectory, win: bool, final, rng) -> None:
    """抽中的整局存成回放（格式同 evaluator.save_replay：第一行概要，之后每行一步），先写临时文件再改名；
    约每 200 局按修改时间删掉最旧的，目录里只留最近 keep 局（几个采集进程都会删，删重了就跳过）。存不下不影响采集。"""
    try:
        os.makedirs(rec_dir, exist_ok=True)
        seed = t.spec.get("seed")
        head = {"version": t.version, "seed": seed, "time": time.time(), "win": win, "floor": int(final.floor), "act": int(final.act),
                "combats": [], "steps": len(t.tape), "src": "train", "auto_gold": t.req.get("auto_gold", True) if t.req else True}
        if (t.req or {}).get("shadowverse_bosses"):
            head["shadowverse_bosses"] = True
        name = f"v{t.version}_{seed}"
        tmp = os.path.join(rec_dir, f".{name}.tmp")
        with gzip.open(tmp, "wt", encoding="utf-8") as f:
            f.write(json.dumps(head, ensure_ascii=False) + "\n")
            for s in t.tape:
                f.write(s + "\n")
        os.replace(tmp, os.path.join(rec_dir, f"{name}.jsonl.gz"))
        if rng.random() < 1 / 200:
            fs = []
            for e in os.scandir(rec_dir):
                try:
                    if e.name.endswith(".jsonl.gz"):
                        fs.append((e.stat().st_mtime, e.path))
                except FileNotFoundError:
                    pass
            for _, path in sorted(fs)[:max(0, len(fs) - keep)]:
                try:
                    os.remove(path)
                except FileNotFoundError:
                    pass
    except Exception as e:
        print(f"整局回放保存失败：{e}", flush=True)


def _put(out_queue, item) -> None:
    """队列满时阻塞（反压），但每秒检查一次是否要停止。"""
    while True:
        try:
            out_queue.put(item, timeout=1.0)
            return
        except queue.Full:
            if (_STOP is not None and _STOP.is_set()) or os.getppid() == 1:
                return


def combat_aux_labels(obs: list, after, header=None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Label each contiguous native fight with its result and remaining HP loss."""
    n = len(obs)
    mask = np.zeros(n, bool)
    wins = np.zeros(n, np.float32)
    loss = np.zeros(n, np.float32)
    if n == 0:
        return mask, wins, loss

    if header is None:
        # Standalone callers may supply observations from an older protocol.
        def column(index):
            return np.array([o.header[index] if getattr(o, "header", None) is not None
                             and len(o.header) > index else 0 for o in obs])
        combat, floor, stage = column(11) != 0, column(7), column(23)
    else:
        combat = header[:, 11] != 0
        floor = header[:, 7]
        stage = header[:, 23] if header.shape[1] > 23 else np.zeros(n, np.int32)

    same_fight = combat[1:] & combat[:-1] & (floor[1:] == floor[:-1]) & (stage[1:] == stage[:-1])
    starts = np.flatnonzero(combat & np.r_[True, ~same_fight])
    stops = np.flatnonzero(combat & np.r_[~same_fight, True]) + 1
    for start, stop in zip(starts, stops):
        nxt = obs[stop] if stop < n else after
        if nxt is None or getattr(nxt, "stuck", False) or getattr(nxt, "hp", None) is None:
            continue
        lost = bool(getattr(nxt, "done", False)) and not bool(getattr(nxt, "victory", False))
        end_hp = 0 if lost else int(nxt.hp)
        if header is None:
            hp = np.array([int(o.hp) for o in obs[start:stop]], dtype=np.float64)
            max_hp = np.array([int(o.max_hp) for o in obs[start:stop]])
        else:
            hp = header[start:stop, 8].astype(np.float64)
            max_hp = header[start:stop, 9]
        mask[start:stop] = True
        wins[start:stop] = float(not lost)
        loss[start:stop] = np.clip((hp - end_hp) / np.maximum(max_hp, 1), -1., 1.)
    return mask, wins, loss


def _enemy_left(o) -> float:
    """活着的敌人剩余生命占最大生命的比例（同 tools/sim_pimc.enemy_left）；没有敌人记录时为 0。"""
    ti, tf = getattr(o, "tok_ints", None), getattr(o, "tok_feats", None)
    if ti is None or tf is None or not len(ti):
        return 0.0
    hp, mx = enemy_hp(o)
    return hp / mx if mx > 0 else 0.0


_FH_LABELS = [0]        # 候选未来读数头（model.future_head）打开时为读数的步数 fh_h（采集进程开头设置），0 为不算标签


def future_labels(obs: list, values, rewards, boot: float, after, H: int) -> tuple[np.ndarray, np.ndarray]:
    """候选未来读数头的标签（愚者决策记录第 25 条）：逐步 [有没有标签]、[走这一步之后 H 步的读数]。只给战斗步（头部 11），
    一场战斗的划分同 combat_aux_labels。第 t 步的窗口为 t … e，e = min(t + H − 1, 这场最后一步)：
      0 窗口优势：rewards[t..e] 之和 + 末端价值 − values[t]（末端价值：窗口没到这场结束取 values[e+1]；这场在窗口内结束时取这场之后下一步的价值，
        对局已结束为 0、下一步不在这一段里取 boot——同战斗收尾用战后价值自举）；
      1 血量变化 / 这一步的最大生命；2 敌人剩余生命比例的变化（这场在窗口内打赢时末端为 0、输掉时取这场最后一步的）；3 其间打赢；4 其间输掉。
    这场之后的下一步不明（卡住、缺血量）时这场不给标签。"""
    n = len(obs)
    m = np.zeros(n, bool); y = np.zeros((n, 5), np.float32)
    if not n or H <= 0:
        return m, y

    def h(o, i: int) -> int:
        hd = getattr(o, "header", None)
        return int(hd[i]) if hd is not None and len(hd) > i else 0
    cum = np.concatenate([[0.0], np.cumsum(np.asarray(rewards, np.float64))])
    left = [None] * n
    i = 0
    while i < n:
        if not h(obs[i], 11):
            i += 1; continue
        key = (h(obs[i], 7), h(obs[i], 23)); j = i
        while j + 1 < n and h(obs[j + 1], 11) and (h(obs[j + 1], 7), h(obs[j + 1], 23)) == key:
            j += 1
        nxt = obs[j + 1] if j + 1 < n else after
        if nxt is not None and not getattr(nxt, "stuck", False) and getattr(nxt, "hp", None) is not None:
            lost = bool(getattr(nxt, "done", False)) and not bool(getattr(nxt, "victory", False))
            v_end = 0.0 if bool(getattr(nxt, "done", False)) else (float(values[j + 1]) if j + 1 < n else float(boot))
            for k in range(i, j + 1):
                if left[k] is None:
                    left[k] = _enemy_left(obs[k])
            for t in range(i, j + 1):
                e = min(t + H - 1, j)
                mx = max(int(obs[t].max_hp), 1)
                if e < j:
                    o2 = obs[e + 1]
                    y[t] = (cum[e + 1] - cum[t] + float(values[e + 1]) - float(values[t]), (int(o2.hp) - int(obs[t].hp)) / mx,
                            left[e + 1] - left[t], 0.0, 0.0)
                else:
                    hp_end = 0 if lost else int(nxt.hp)
                    l_end = left[j] if lost else 0.0
                    y[t] = (cum[j + 1] - cum[t] + v_end - float(values[t]), (hp_end - int(obs[t].hp)) / mx, l_end - left[t],
                            0.0 if lost else 1.0, 1.0 if lost else 0.0)
                m[t] = True
        i = j + 1
    return m, y


_CO_LABELS = [False]    # 学习端训练跳过稳赢战斗的结果头（config.co_heads）时，逐步数据另带结果头的标签（采集进程开头设置）


def co_labels(obs: list, after) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """跳过稳赢战斗的结果头（model.CombatOutcomeHeads）的标签：每场赢下的整局战斗，在开战第一帧上记
    [有没有标签, 战后血量 / 开战时最大生命（截到 0–1）, 开战时的药水词表 ID（按帧里的先后，补 0 到 CO_POT_SLOTS）, 每瓶打完后用掉没有（1 / 0，不明为 −1）]。
    一场战斗的划分同 combat_aux_labels；战后那一帧是这场之后的下一步（没有就是 after），输了、卡住、缺血量的不给标签，
    整局结束的终局帧不看药水（药水标签记为不明）。"""
    n = len(obs)
    m = np.zeros(n, bool); hp = np.zeros(n, np.float32)
    vid = np.zeros((n, CO_POT_SLOTS), np.int64); y = np.full((n, CO_POT_SLOTS), -1.0, np.float32)

    def h(o, i: int) -> int:
        hd = getattr(o, "header", None)
        return int(hd[i]) if hd is not None and len(hd) > i else 0
    i = 0
    while i < n:
        if not h(obs[i], 11):
            i += 1; continue
        key = (h(obs[i], 7), h(obs[i], 23)); j = i
        while j + 1 < n and h(obs[j + 1], 11) and (h(obs[j + 1], 7), h(obs[j + 1], 23)) == key:
            j += 1
        nxt = obs[j + 1] if j + 1 < n else after
        if (nxt is not None and not getattr(nxt, "stuck", False) and getattr(nxt, "hp", None) is not None
                and not (bool(getattr(nxt, "done", False)) and not bool(getattr(nxt, "victory", False)))):
            m[i] = True
            hp[i] = float(np.clip(int(nxt.hp) / max(int(obs[i].max_hp), 1), 0.0, 1.0))
            vid[i] = held_potion_ids(obs[i])
            if not bool(getattr(nxt, "done", False)) and getattr(nxt, "tok_ints", None) is not None:
                end = Counter(int(x) for x in held_potion_ids(nxt) if x > 0)
                for s_, v in enumerate(vid[i]):
                    if v <= 0:
                        continue
                    kept = end.get(int(v), 0) > 0
                    if kept:
                        end[int(v)] -= 1
                    y[i, s_] = 0.0 if kept else 1.0
        i = j + 1
    return m, hp, vid, y


def _steps(t: Trajectory, boot: float, after=None) -> dict:
    """还没送出的那一段（t.seg0 起）的逐步数据；boot 为这一段之后下一步的价值（局末为 0），学习端算优势时自举用。
    after 为这一段之后的那一帧（分段时的选路线帧、局末的终局帧），算战斗辅助头的标签用。"""
    s = t.seg0
    frames = t.obs[s:]
    ragged = Ragged.from_obs(frames, np.full(len(frames), t.mode))
    aux_m, aux_win, aux_hp = combat_aux_labels(frames, after, ragged.header)
    co = {}
    if _FH_LABELS[0]:       # 候选未来读数头的标签（愚者决策记录第 25 条）
        fm, fy = future_labels(frames, t.values[s:], t.rewards[s:], boot, after, _FH_LABELS[0])
        co = {"fh_m": fm, "fh_y": fy}
    if _CO_LABELS[0] and t.mode == MODE_RUN:     # 跳过稳赢战斗的结果头的标签（只用整局里的战斗）
        cm, ch, cv, cy = co_labels(frames, after)
        co = {**co, "co_m": cm, "co_hp": ch, "co_vid": cv, "co_y": cy}
    stage = {key: True for key in ("shadowverse_bosses", "downfall_combat") if (t.req or {}).get(key)}
    if t.transition is not None:
        stage.update(t.transition.collect(t, frames, ragged, np.asarray(t.actions[s:], np.int64)))
    if t.choice_observed:
        stage["choice_observed"] = np.asarray(t.choice_observed[s:], dtype=np.float32)
    if t.practice_law is not None:
        if t.mode != MODE_COMBAT or not stage.get(FOCUS_KIND) or t.run_classes is None:
            raise ValueError("Unexpected grouped practice trajectory")
        stage["practice_law"] = t.practice_law
        stage["run_classes"] = pack_run_classes(t.run_classes[s:], ragged.cand_off)
    if (t.req or {}).get(RUN_KIND):
        if "run_temperatures" in t.spec:
            stage["run_temperatures"] = t.spec["run_temperatures"]
            stage[event_policy.KEY] = event_policy.receipt(t.event_rows, s)
            if t.run_classes is not None:
                stage["run_classes"] = pack_run_classes(t.run_classes[s:], ragged.cand_off)
                stage["sampling_control"] = t.control
        stage.update({RUN_KIND: True, "shadowverse_boss_route": t.boss_route, "run_seed": t.spec["seed"]})
        if "rotation" in t.spec:
            stage.update(rotation=dict(t.spec["rotation"]), run_archetypes=list(t.archetypes))
    return {**co, **stage, "aux_m": aux_m, "aux_win": aux_win, "aux_hp": aux_hp, "mode": t.mode, "macro": np.array([t.mode == MODE_RUN and is_macro(o) for o in frames], bool),
            "phi": np.array(t.phi[s:], np.float32), "ragged": ragged,
            "actions": np.array(t.actions[s:], np.int64), "logp": np.array(t.logp[s:], np.float32),
            "logp_mu": np.array(t.logp_mu[s:], np.float32), "forced": np.array(t.forced[s:], bool), "anc": np.array(t.anc[s:], bool),
            "det": np.array(t.det[s:], bool),
            "values": np.array(t.values[s:], np.float32), "rewards": np.array(t.rewards[s:], np.float32), "vers": np.array(t.vers[s:], np.int32),
            **({"nv": nv} if np.isfinite(nv := np.array(t.nv[s:], np.float32)).any() else {}),
            "len": len(t.obs) - s, "boot": float(boot), "v_send": _cur_version[0], "t_send": time.time(), "gid": t.gid,
            "sig": np.array(t.sig[s:], np.int64), "grp": [t.spec["seed"], int(t.spec["grp"])] if t.spec.get("grp") else None,
            **({"value_probe": {"episode_id": t.probe["episode_id"], "root_id": t.probe["root_id"],
                               "split": t.probe["split"], "start": s, "segment_id": len(t.probe["segments"])}} if t.probe else {})}


def send_segment(t: Trajectory, boot: float, out_queue, rank: int, after=None, *, practice_events=None) -> None:
    """整局中途送出一段（run_segment_steps）：只有逐步数据，不计入对局统计；结局和整局统计随最后一段送。after 为这一段之后的选路线帧。"""
    item = {**_steps(t, boot, after), "segment": True, "version": t.version}
    if practice_events:
        item["downfall_events"] = practice_events
    _put(out_queue, ("traj", rank, item))
    if t.probe:
        t.probe["segments"].append({"start": t.seg0, "end": len(t.obs), "boot": float(boot), "terminal": False})
    if t.mode == MODE_RUN and not (t.probe and t.probe["selected"]):
        # _steps 已将这一段复制进 Ragged；抽中的价值诊断在局末仍要读取完整帧。
        t.obs[t.seg0:] = [_SentObservation(o.decision, o.hp) for o in t.obs[t.seg0:]]
        if t.run_classes is not None:
            t.run_classes[t.seg0:] = [None] * len(item["actions"])
    t.seg0 = len(t.obs)
    t.seg_fill = 0


def practice_health_delta(start_hp, start_max, final_hp, *, won, stuck):
    """An unfinished fight has no surviving HP. Growth cannot exceed one starting bar.

    Preserve the historical health term for ordinary wins, including healing.
    For a failed or interrupted exercise use the same terminal health as death.
    This is only a reward term. Never change the engine or pass it to policy inputs.
    """
    if start_max <= 0 or not 0 <= start_hp <= start_max:
        raise ValueError("Invalid health at start of native exercise")
    end = min(start_max, max(0, final_hp)) if won and not stuck else 0
    return (end - start_hp) / start_max


def _finish(cfg, t: Trajectory, final, out_queue, rank: int, *, practice_events=None) -> bool:
    """对局结束：补上终局奖励，把轨迹打包送出；返回是否打赢。"""
    win = bool(final.victory) and not final.stuck
    if not t.obs:
        return win
    if t.mode == MODE_RUN and cfg.skip_easy:     # 跳过稳赢战斗：按局的类别（完全真打 / 允许跳过）记局数与通关，看板对照
        kind = "real" if t.co_real else "skip"
        t.choices[f"SKIPRUN_N:{kind}"] += 1; t.choices[f"SKIPRUN_WIN:{kind}"] += int(win)
    if t.mode == MODE_RUN:
        if t.wp_last is not None:       # 胜率势能：对局结束时 Φ = 0
            reward_event(t, "winprob_potential_terminal", -t.wp_last)
            t.rewards[-1] -= t.wp_last; t.wp_shaped -= t.wp_last
        if t.pg_last is not None:       # 进度势能：对局结束时（输赢都算）Φ = 0
            reward_event(t, "progress_potential_terminal", -t.pg_last)
            t.rewards[-1] -= t.pg_last; t.pg_shaped -= t.pg_last
        if t.bv_last is not None:       # 构筑价值势能：对局结束时（输赢都算）Φ = 0
            reward_event(t, "buildvalue_potential_terminal", -t.bv_last)
            t.rewards[-1] -= t.bv_last; t.bv_shaped -= t.bv_last
        # Entering the legal fifth fight has already required four wins.
        # Keep a reason to finish the tower even after a missed objective.
        fourth = bool(t.quest35 and t.quest35["Met"] and not final.stuck)
        if win or fourth:
            # 打赢第三幕第二个 Boss 就是通关：通关奖励之外另加一笔里程碑（2026-10-26 起，用户决定单列；默认 0）
            credit = (.75 if t.quest35 else 1.) * cfg.victory_reward
            t.rewards[-1] += credit + cfg.act3_boss2_reward
            reward_event(t, "victory", credit)
            if win and t.quest35 and t.quest35["Killed"]:
                t.rewards[-1] += 1.5
                reward_event(t, "beelzebub_kill", 1.5)
            reward_event(t, "boss3_second", cfg.act3_boss2_reward)
            # 通关余血奖励（config.victory_hp_bonus，铁甲战士决策记录第 24 条）：通关时余血大于门槛才给。
            # 终局帧的血量恒为 0（胜利后剧情“击杀”玩家，见引擎 GameShim 记胜负处的注释；评测逐局 hp_delta 全是 −0.8），
            # 所以取终局前最后一个血量大于 0 的决策帧（通关局是最后那场 Boss 战里打出致命一击之前的那一帧；之后的燃烧之血回血不算）
            if win and cfg.victory_hp_bonus:
                hp_end = next((int(o.hp) for o in reversed(t.obs) if int(o.hp) > 0), 0)
                ok = hp_end > cfg.victory_hp_margin
                t.choices["VICTORY_HP:ok" if ok else "VICTORY_HP:low"] += 1
                t.choices["VICTORY_HP:sum"] += hp_end
                if ok:
                    t.rewards[-1] += cfg.victory_hp_bonus
                    reward_event(t, "victory_hp", cfg.victory_hp_bonus)
            back = (1.0 - milestone_scale(cfg, t.version)) * t.ms_full     # 撤掉的里程碑在通关时补回（决策记录 271），通关局的回报不变
            if back:
                t.rewards[-1] += back
                reward_event(t, "milestone_back", back)
    elif t.spec.get("next_encounter"):
        # 连打练习（决策记录 187）：只按两场的总结果结算。两场都赢 = 这一幕打完（即通关），同 Boss 打赢；
        # 输了按进度给部分分：（打过的场数 + 输的那场打掉的血量比例）/ 2 × boss_dmg_coef，死在第二场总比死在第一场高。
        # 中途不扣血、不计药水：第一场省下的血和药水值多少，由第二场的胜负直接定价
        if t.stage2 is None and int(getattr(final, "header", [0] * 24)[23]) >= 1:
            t.stage2 = len(t.obs)       # 第二场一开打就死了（没有决策点）：算打到了第二场，部分分为 0
        if win:
            t.rewards[-1] += cfg.win_reward + cfg.boss_win_bonus
        else:
            done = 0.0 if t.stage2 is None else 1.0
            part = boss_score(t, False, 1.0, first=t.stage2) if t.stage2 is not None and t.stage2 < len(t.obs) else \
                (0.0 if t.stage2 is not None else boss_score(t, False, 1.0))
            t.rewards[-1] += cfg.lose_reward + cfg.boss_dmg_coef * (done + part) / 2
    else:
        if win and t.spec.get("slot") == "boss":
            t.rewards[-1] += cfg.boss_win_bonus
        # Boss 战用药水不扣分（2026-10-25 起，用户决定：药水一般留到 Boss 战用）；Boss 名额、真实快照与按进度抽到的 Boss 遭遇都算
        is_boss = t.spec.get("slot") == "boss" or t.spec.get("room") == "Boss" or str(t.spec.get("encounter", "")).lower() == "boss"
        is_elite = t.spec.get("room") == "Elite" or str(t.spec.get("encounter", "")).lower() == "elite"
        # 打输的 Boss 战按打掉的敌人血量比例给部分分（见 boss_score），让输局之间也分得出好坏
        if is_boss and not win and cfg.boss_dmg_coef > 0:
            t.rewards[-1] += cfg.boss_dmg_coef * boss_score(t, False, 1.0)
        health = (final.hp - t.hp_start) / t.max_hp
        if cfg.downfall_rotation and (t.req or {}).get(FOCUS_KIND):
            health = practice_health_delta(t.hp_start, t.max_hp, final.hp, won=win, stuck=final.stuck)
        t.rewards[-1] += (cfg.win_reward if win else cfg.lose_reward) + cfg.hp_coef * health \
            - (0.0 if is_boss or (cfg.elite_potion_free and is_elite) else cfg.potion_coef * t.potions)
    phi_label = None
    deck_n = None       # 真实快照的 Boss 练习：快照那一刻的牌组张数（含诅咒）
    if t.label_view is not None:
        v = t.label_view
        deck_n = int(((v.tok_ints[:, 0] == TokenKind.CARD) & (v.tok_ints[:, 2] == Zone.DECK)).sum())
    if t.label_view is not None and not final.stuck:
        phi_label = {"view": Ragged.from_obs([t.label_view], np.full(1, MODE_RUN)), "act": int(t.spec["act"]),
                     "y": (boss_score(t, win, cfg.phi_dmg_weight) if not t.spec.get("next_encounter") or win       # 连打：按两场的进度
                           else cfg.phi_dmg_weight * ((t.stage2 is not None)
                                                      + (boss_score(t, False, 1.0, first=t.stage2 or 0) if (t.stage2 or 0) < len(t.obs) else 0.0)) / 2),
                     "probe": bool(t.spec.get("probe"))}
    run_evidence = {}
    if (t.req or {}).get(RUN_KIND):
        outcomes = dict(t.bosses)
        run_evidence = {"fought_bosses": t.fought_bosses, "fought_boss_results": [
            True if win else outcomes.get(f"{ACT_OF.get(boss)}:{boss}") for boss in t.fought_bosses]}
        q = t.quest35
        result = rotation.quest_result(q, run_evidence["fought_boss_results"], bool(win), bool(final.stuck))
        run_evidence.update(beelzebub=q, quest_result=result, pickers35=t.pickers35)
    if "rotation" in t.spec:
        run_evidence["menus"] = t.spec["menus"]
    steps = _steps(t, 0.0, final)
    if t.transition is not None:
        run_evidence.update(t.transition.finish(t))
    _put(out_queue, ("traj", rank, {
        **steps,
        **run_evidence,
        **({"downfall_events": practice_events} if practice_events else {}),
        **({"practice_fractions": t.practice_fractions} if t.practice_kind else {}),
        "shaped": t.shaped, "phi_label": phi_label, "hp_shaped": t.hp_shaped, "choices": dict(t.choices),
        "pot_wasted": t.pot_wasted, "deck_shaped": t.deck_shaped,
        "dmg_shaped": t.dmg_shaped, "pot_cost": t.pot_cost, "skip_cost": t.skip_cost, "relic_shaped": t.relic_shaped,
        "elite_fights": t.elite_fights, "elite_pots": t.elite_pots, "boss_pots": t.boss_pots, "ancient": offer_counts(t.ancient), "cards": offer_counts(t.cards),
        "reward": float(sum(t.rewards)),
        # len 为这最后一段的步数（学习用），run_len 为整局步数（统计用）
        "version": t.version, "win": win, "stuck": bool(final.stuck), "run_len": len(t.obs), "seconds": time.time() - t.t0,
        **({"probe_terminated": bool(getattr(final, "done", final.victory)) and not final.stuck} if t.probe else {}),
        # For diagnostics keep the observed HP separately from the bounded reward.
        "hp_delta": (final.hp - t.hp_start) / t.max_hp,
        # 战斗课程
        "act": t.spec.get("act", final.act), "encounter": t.spec.get("encounter", "run"), "slot": t.spec.get("slot"),
        "room": t.spec.get("room"), "real": "player_snapshot" in t.spec, "probe": bool(t.spec.get("probe")), "deck_n": deck_n,
        "cert": t.spec.get("cert"), "second": bool(t.spec.get("second")),
        "chain": bool(t.spec.get("next_encounter")), "chain_reached": t.stage2 is not None,
        # 胜率势能（决策记录 189）：这一局的塑形合计；整局（没卡住）的抽样步与标签（是否通关）、权重（1 / 这一层留下的步数）
        "wp_shaped": t.wp_shaped, "pg_shaped": t.pg_shaped, "bv_shaped": t.bv_shaped,
        "wp": [(r[0], r[1], float(win), 1.0 / len(v[1])) for v in t.wp_rows.values() for r in v[1]] if t.mode == MODE_RUN and not final.stuck else None,
        # 整局
        "floor": int(final.floor), "final_act": int(final.act), "start_act": int(t.spec.get("start_act", 0)),
        # 死因：输掉的局死在哪场战斗（键同评测的 deaths；死在战斗之外记“非战斗”，打赢或卡住为 None）；打过的 Boss 及胜负
        "death": None if win or final.stuck or t.mode != MODE_RUN else (t.cb_key if t.cb_key and t.cb_floor == final.floor else "非战斗"),
        "bosses": t.bosses,
    }))
    return win
