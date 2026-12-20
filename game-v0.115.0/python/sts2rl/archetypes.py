"""卡牌体系（CardArchetypes）四阶段防遗忘课程管理（始终含怀旧体系、启用怀旧与完整牌池）。

课程四规则：
1. 拓荒轮换期（phase="frontier"）：
   - 初始解锁 4 个体系作为当前主攻组合（focus）；
   - 当主攻 4 体系在固定种子评测胜率 >= 70% 时，从待解锁队列（locked）解锁 1 个新体系加入 focus，
     并将 focus 中最早的 1 个体系移入“已解锁旧体系池”（retired，不永久丢弃）。
2. 防遗忘混合采样：
   - 当 retired 非空时，训练采集按 80% 跑当前主攻 4 体系（focus），
     20% 从“全部已解锁体系”（retired + focus）中均匀随机抽 4 个（必含至少 1 个 retired 旧体系）做复习局；
   - 拓荒轮换期的固定种子评测只测当前主攻 4 体系（focus），以判定是否达标轮换。
3. 快照绑定当局体系：
   - SnapshotPools 中每份快照记录其生成时的 4 体系列表，重打陪练时原样带上该快照自己的 4 体系，轮换时不清空快照池。
4. 全解锁混训期（phase="all_unlocked"）：
   - 当全部 10 个体系（含怀旧体系）都轮换达标过一轮后，进入 all_unlocked 期；
   - 训练与评测每局都从全部 10 个体系中随机抽取 4 个体系组合，直到任意 4 体系组合整体胜率稳定 >= 70%（连续 mastery_target_streak 轮评测达标）。
"""
from __future__ import annotations

import itertools
import math
import json
import os
import random
import time
from pathlib import Path
from typing import Any

FORESTCRAFT_ID = "SHADOWVERSEBYDMOD_CHARACTER_FORESTCRAFT_CHARACTER"

# 妖精全部 10 个可选体系（始终包含标准 7 个 + 怀旧 3 个：自然 natura、机械 machina、密林 wood）
FORESTCRAFT_INITIAL_4 = ["combo", "fairy", "evolution", "unkilling"]
FORESTCRAFT_LOCKED_6 = ["beast", "condemned", "utopia", "natura", "machina", "wood"]
FORESTCRAFT_ALL_10 = FORESTCRAFT_INITIAL_4 + FORESTCRAFT_LOCKED_6

PHASE_FRONTIER = "frontier"
PHASE_ALL_UNLOCKED = "all_unlocked"
PHASE_SHADOWVERSE_BOSSES = "shadowverse_bosses"
MIXED_PHASES = (PHASE_ALL_UNLOCKED, PHASE_SHADOWVERSE_BOSSES)

STATE_FILENAME = "archetypes_state.json"
ROTATIONS_FILENAME = "archetype_rotations.jsonl"


def snapshot_archetypes(snapshot, fallback=None):
    """Use the selection saved with the resolved native card pool, including older untagged entries."""
    if isinstance(snapshot, str):
        player = json.loads(snapshot) if '"archetype_run_data"' in snapshot else {}
    else:
        player = snapshot
    data = (player or {}).get("archetype_run_data") or {}
    selected = data.get("SelectedArchetypeIds") or fallback
    return list(selected) if selected else None


def matches_archetypes(recorded, requested):
    return not requested or recorded == requested or (
        recorded is not None and len(recorded) == len(requested) and set(recorded) == set(requested)
    )


def matching_snapshots(entries, requested, field="archetypes"):
    if not requested:
        return entries
    return [entry for entry in entries if matches_archetypes(entry.get(field), requested)]


def normalize_character(character: str) -> str:
    if is_forestcraft(character):
        return FORESTCRAFT_ID
    return character


def is_forestcraft(character: str) -> bool:
    u = character.upper()
    return u == "FORESTCRAFT" or u == FORESTCRAFT_ID


def default_archetype_plan(character: str) -> tuple[list[str], list[str], list[str]]:
    """返回 (初始主攻 4 体系, 待解锁体系队列, 全部体系全集)。始终包含怀旧体系。"""
    if is_forestcraft(character):
        return list(FORESTCRAFT_INITIAL_4), list(FORESTCRAFT_LOCKED_6), list(FORESTCRAFT_ALL_10)
    return [], [], []


def state_path(run_dir: str | Path) -> Path:
    return Path(run_dir) / STATE_FILENAME


def rotations_path(run_dir: str | Path) -> Path:
    return Path(run_dir) / ROTATIONS_FILENAME


def _atomic_write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def load_archetype_state(run_dir: str | Path) -> tuple[dict | None, float | None]:
    p = state_path(run_dir)
    try:
        mt = p.stat().st_mtime
        doc = json.loads(p.read_text(encoding="utf-8"))
        return doc, mt
    except (OSError, ValueError):
        return None, None


def ensure_archetype_state(run_dir: str | Path, cfg) -> dict | None:
    """训练启动时初始化或读取体系状态文件；未开启体系课程的角色返回 None。"""
    existing, _ = load_archetype_state(run_dir)
    if existing is not None and (existing.get("focus") or existing.get("active")):
        # 兼容升级旧结构字段
        character = normalize_character(cfg.character)
        previous = existing.get("character")
        if previous is None:
            old_config = Path(run_dir) / "config.json"
            if old_config.exists():
                previous = json.loads(old_config.read_text(encoding="utf-8")).get("character")
            if previous is None and set(existing.get("focus") or existing.get("active") or []) <= set(FORESTCRAFT_ALL_10):
                previous = FORESTCRAFT_ID
        if previous is None or normalize_character(previous) != character:
            raise ValueError(f"Archetype state belongs to {previous}, requested {character}")
        changes = dict(character=character, review_prob=cfg.archetype_review_prob, rotate_winrate=cfg.archetype_rotate_winrate,
                       mastery_target_streak=cfg.archetype_mastery_streak)
        if any(existing.get(k) != changes[k] for k in ("rotate_winrate", "mastery_target_streak")):
            changes.update(mastery_streak=0, mastered=False)
        changed = any(existing.get(k) != v for k, v in changes.items())
        existing.update(changes)
        if "phase" not in existing:
            existing["phase"] = PHASE_FRONTIER
            changed = True
        if "focus" not in existing:
            existing["focus"] = list(existing.get("active") or [])
            changed = True
        if "retired" not in existing:
            existing["retired"] = []
            changed = True
        if "locked" not in existing:
            existing["locked"] = list(existing.get("queue") or [])
            changed = True
        if not existing.get("nostalgic_cards", False) or not existing.get("full_card_pool", False):
            existing["nostalgic_cards"] = True
            existing["full_card_pool"] = True
            changed = True
        if is_forestcraft(cfg.character):
            known = list(dict.fromkeys(list(existing.get("all_archetypes") or []) + FORESTCRAFT_ALL_10))
            if existing.get("all_archetypes") != known:
                existing["all_archetypes"] = known
                changed = True
            present = set(existing["focus"]) | set(existing["retired"]) | set(existing["locked"])
            missing = [x for x in known if x not in present]
            if missing and existing["phase"] == PHASE_FRONTIER:
                existing["locked"].extend(missing)
                changed = True
        existing["active"] = list(existing["all_archetypes"] if existing["phase"] in MIXED_PHASES else existing["focus"])
        if changed:
            _atomic_write_json(state_path(run_dir), existing)
        return existing

    focus = list(cfg.active_archetypes or [])
    locked = list(cfg.archetype_queue or [])
    def_focus, def_locked, def_all = default_archetype_plan(cfg.character)
    if not focus and getattr(cfg, "rolling_archetypes", False):
        focus = def_focus
    if not focus:
        return None
    all_arch = list(dict.fromkeys(def_all or (focus + locked)))
    if not locked and getattr(cfg, "rolling_archetypes", False):
        locked = [x for x in all_arch if x not in focus]

    phase = PHASE_FRONTIER if getattr(cfg, "rolling_archetypes", False) and locked else (
        PHASE_ALL_UNLOCKED if getattr(cfg, "rolling_archetypes", False) and len(all_arch) > len(focus) else PHASE_FRONTIER
    )
    doc = {
        "character": normalize_character(cfg.character),
        "eval_cursor": 0,
        "phase": phase,
        "epoch": 0,
        "focus": focus,
        "active": list(focus),
        "retired": [],
        "locked": locked,
        "all_archetypes": all_arch,
        "nostalgic_cards": True,
        "full_card_pool": True,
        "review_prob": float(getattr(cfg, "archetype_review_prob", 0.20)),
        "rotate_winrate": float(getattr(cfg, "archetype_rotate_winrate", 0.70)),
        "mastery_streak": 0,
        "mastery_target_streak": int(getattr(cfg, "archetype_mastery_streak", 3)),
        "mastered": False,
        "updated_version": 0,
        "updated_time": round(time.time(), 1),
        "history": [],
    }
    _atomic_write_json(state_path(run_dir), doc)
    return doc


def _sample_k(rng: Any, n: int, k: int) -> list[int]:
    if hasattr(rng, "sample"):
        return list(rng.sample(range(n), k))
    return [int(i) for i in rng.choice(n, size=k, replace=False)]


def _rand_int(rng: Any, n: int) -> int:
    if hasattr(rng, "integers"):
        return int(rng.integers(n))
    return int(rng.randrange(n))


def sample_train_archetypes(state: dict | None, rng: Any) -> tuple[list[str], str]:
    """为单局训练（整局或合成战斗）抽取 4 个体系，返回 (archetypes_4, 类别标签)。
    - frontier 期无旧体系：100% 返回 (focus, "focus")
    - frontier 期有旧体系：80% 返回 (focus, "focus")；20% 从 retired+focus 随机抽 4 个且必含 >=1 个 retired，返回 (picked, "review")
    - all_unlocked 期：100% 从 all_archetypes 均匀随机抽 4 个，返回 (picked, "mix_all")
    """
    if not state:
        return [], "none"
    phase = state.get("phase", PHASE_FRONTIER)
    focus = list(state.get("focus") or state.get("active") or [])
    retired = [x for x in (state.get("retired") or []) if x not in focus]
    all_arch = list(state.get("all_archetypes") or list(dict.fromkeys(retired + focus + list(state.get("locked") or []))))
    order_idx = {name: i for i, name in enumerate(all_arch)}

    if phase in MIXED_PHASES and len(all_arch) >= 4:
        idxs = _sample_k(rng, len(all_arch), 4)
        picked = sorted((all_arch[i] for i in idxs), key=lambda x: order_idx.get(x, 999))
        return picked, "mix_all"

    if not focus:
        return [], "none"
    review_prob = float(state.get("review_prob", 0.20))
    if not retired or review_prob <= 0.0 or float(rng.random()) >= review_prob:
        return list(focus), "focus"

    unlocked = retired + focus
    if len(unlocked) <= 4:
        return list(focus), "focus"

    # unlocked 大小 >= 5，其中不含任何 retired 元素的 4 元子集只有 set(focus) 唯一一个；
    # 拒绝采样在所有“含至少 1 个旧体系”的 4 元子集上严格均匀（首次命中率 >= 80%）。
    focus_set = set(focus)
    for _ in range(64):
        idxs = _sample_k(rng, len(unlocked), 4)
        cand = [unlocked[i] for i in idxs]
        if set(cand) != focus_set:
            cand.sort(key=lambda x: order_idx.get(x, 999))
            return cand, "review"

    one_old = retired[_rand_int(rng, len(retired))]
    rest_pool = [x for x in unlocked if x != one_old]
    rest_idxs = _sample_k(rng, len(rest_pool), 3)
    cand = [one_old] + [rest_pool[i] for i in rest_idxs]
    cand.sort(key=lambda x: order_idx.get(x, 999))
    return cand, "review"


def evaluation_seeds(cfg, state):
    seeds = list(cfg.eval_seeds) if cfg.eval_seeds else [f"EVAL{k:03d}" for k in range(cfg.eval_runs)]
    if state and state["phase"] in MIXED_PHASES:
        combinations = math.comb(len(state["all_archetypes"]), 4)
        count = math.ceil(len(seeds) / combinations) * combinations
        # Equal numbers per combination while preserving user-specified fixed seeds.
        return ([seeds[k % len(seeds)] for k in range(count)] if cfg.eval_seeds
                else [f"EVAL{k:03d}" for k in range(count)])
    return seeds


def sample_eval_archetypes(state: dict | None, n_runs: int, version: int) -> tuple[list[list[str]], str]:
    """生成本轮评测每局对应的 4 体系列表，返回 (per_run_archetypes, phase)。
    - frontier 期：全部评测局只测当前主攻 focus 4 体系，用于判定是否达标轮换；
    - all_unlocked 期：从全部 C(N, 4) 种组合中分层无放回随机抽取，评测任意 4 体系组合的整体胜率。
    """
    if not state:
        return [[] for _ in range(n_runs)], "none"
    phase = state.get("phase", PHASE_FRONTIER)
    focus = list(state.get("focus") or state.get("active") or [])
    if phase not in MIXED_PHASES:
        return [list(focus) for _ in range(n_runs)], PHASE_FRONTIER

    all_arch = list(state.get("all_archetypes") or list(dict.fromkeys(list(state.get("retired") or []) + focus)))
    if len(all_arch) < 4:
        return [list(focus) for _ in range(n_runs)], phase
    combos = [list(c) for c in itertools.combinations(all_arch, 4)]
    # Each complete cycle visits every combination once. Only a completed
    # evaluation advances the persistent cursor; restarts replay the same schedule.
    cursor = int(state.get("eval_cursor", 0))
    out = []
    while len(out) < n_runs:
        cycle, offset = divmod(cursor, len(combos))
        perm = list(combos)
        random.Random(f"forestcraft-eval-{cycle}").shuffle(perm)
        batch = perm[offset:offset + n_runs - len(out)]
        out.extend(batch)
        cursor += len(batch)
    return out, phase


def verified_boss_route(route):
    """Validate the native new-run receipt, including the two distinct A10 final bosses."""
    if not isinstance(route, list) or len(route) != 3:
        return False
    if not all(isinstance(act, list) and len(act) == n for act, n in zip(route, (1, 1, 2))):
        return False
    scheduled = [boss for act in route for boss in act]
    return (all(isinstance(boss, str) and boss.startswith("SHADOWVERSEBYDMOD_ENCOUNTER_DOWNFALL_") for boss in scheduled)
            and len(set(scheduled)) == 4)


def verified_boss_run(row):
    route = row.get("shadowverse_boss_route")
    if not verified_boss_route(route):
        return False
    scheduled = [boss for act in route for boss in act]
    fought = row.get("fought_bosses")
    return (isinstance(fought, list) and fought == scheduled[:len(fought)]
            and (not row["win"] or fought == scheduled))


def snapshot_uses_bosses(snapshot):
    if isinstance(snapshot, str):
        if '"shadowverse_bosses"' not in snapshot:
            return False
        snapshot = json.loads(snapshot)
    return bool(snapshot and snapshot.get("shadowverse_bosses"))


def _log_rotation(run_dir, event):
    path = rotations_path(run_dir)
    # State keeps the event as well. Replaying the transaction repairs a missing log entry.
    if path.exists():
        with path.open("rb+") as f:
            while line := f.readline():
                if not line.endswith(b"\n"):
                    f.truncate(f.tell() - len(line))
                    break
                row = json.loads(line)
                if (row["version"], row["event"]) == (event["version"], event["event"]):
                    return
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(event, ensure_ascii=False) + "\n")


def _complete_round(cfg, st, rec):
    n = int(rec["runs"])
    seeds = evaluation_seeds(cfg, st)
    if n < cfg.archetype_min_eval_runs or n != len(seeds) or n != rec.get("expected_runs", n):
        return False
    rows = rec.get("archetype_results")
    if rows is None:  # pre-journal frontier rows still identify each fixed seed by its position
        res = rec.get("res") or ""
        return (st["phase"] == PHASE_FRONTIER and rec.get("archetypes") == st["focus"]
                and not rec.get("stuck") and len(res) == n and set(res) <= {"0", "1"}
                and abs(res.count("1") / n - rec["win_rate"]) < 1e-8)
    planned, phase = sample_eval_archetypes(st, n, rec["version"])
    if len(rows) != n or sorted(r["tag"] for r in rows) != list(range(n)):
        return False
    if not all(r.get("finished") and r.get("seed") == seeds[r["tag"]] and r["archetypes"] == planned[r["tag"]] for r in rows):
        return False
    if abs(sum(r["win"] for r in rows) / n - rec["win_rate"]) > 1e-8:
        return False
    if phase == PHASE_SHADOWVERSE_BOSSES:
        if (rec.get("boss_source_sha256") != st.get("standard_snapshot_sha256")
                or not all(verified_boss_run(row) for row in rows)):
            return False
    if phase in MIXED_PHASES:
        return (rec.get("eval_cursor") == st.get("eval_cursor", 0)
                and {a for r in rows for a in r["archetypes"]} == set(st["all_archetypes"]))
    return rec.get("archetypes") == st["focus"]


def _enter_boss_course(st, rec):
    digest = rec["snapshot_sha256"]
    if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
        raise ValueError("The standard mastery evaluation is missing its policy digest")
    event = dict(event="standard_mastered", mastery_streak=st["mastery_streak"], snapshot_sha256=digest)
    st.update(phase=PHASE_SHADOWVERSE_BOSSES, epoch=st["epoch"] + 1, eval_cursor=0, mastery_streak=0,
              mastered=False, standard_mastered_version=rec["version"], standard_snapshot_sha256=digest)
    st.pop("mastered_version", None)
    st.pop("mastered_time", None)
    return event


def maybe_rotate_archetypes(run_dir: str | Path, cfg, eval_rec: dict) -> dict | None:
    if not cfg.rolling_archetypes:
        return None
    st, _ = load_archetype_state(run_dir)
    if not st:
        return None
    version = int(eval_rec["version"])
    history = st.get("history") or []
    for event in reversed(history):
        if event["version"] == version:
            if (event["event"] == "all_unlocked_mastered" and cfg.shadowverse_boss_curriculum
                    and st["phase"] == PHASE_ALL_UNLOCKED and st.get("mastered")):
                # A saved first-stage completion can be resumed after installing the extended course.
                event.update(_enter_boss_course(st, eval_rec), phase=st["phase"], epoch=st["epoch"], legacy_mastery_file=True)
                _atomic_write_json(state_path(run_dir), st)
            _log_rotation(run_dir, event)
            if event["event"] in ("all_unlocked_mastered", "shadowverse_bosses_mastered") and not st.get("mastered"):
                return None
            return event
    if (st.get("mastered") or version <= max(st.get("last_eval_version", -1), st.get("last_mix_version", -1))
            or eval_rec.get("archetype_epoch") != st["epoch"] or eval_rec.get("archetype_phase") != st["phase"]):
        return None
    complete = _complete_round(cfg, st, eval_rec)
    rate = eval_rec["win_rate"]
    threshold = cfg.archetype_rotate_winrate
    passed = complete and rate >= threshold
    st["last_eval_version"] = version
    event = None
    if st["phase"] == PHASE_FRONTIER:
        if passed and (not history or version - st["updated_version"] >= cfg.archetype_min_versions):
            st["epoch"] += 1
            if st["locked"]:
                old = st["focus"].pop(0)
                new = st["locked"].pop(0)
                st["retired"].append(old)
                st["focus"].append(new)
                st["active"] = list(st["focus"])
                event = dict(event="frontier_rotate", moved_to_unlocked=old, added_to_focus=new,
                             focus=list(st["focus"]), retired=list(st["retired"]), locked=list(st["locked"]))
            else:
                st.update(phase=PHASE_ALL_UNLOCKED, retired=list(st["all_archetypes"]), active=list(st["all_archetypes"]),
                          eval_cursor=0, mastery_streak=0)
                event = dict(event="enter_all_unlocked", all_archetypes=st["all_archetypes"])
    else:
        if complete:
            st["eval_cursor"] = st.get("eval_cursor", 0) + eval_rec["runs"]
        st.update(mastery_streak=st["mastery_streak"] + 1 if passed else 0,
                  last_mix_win_rate=rate, last_mix_version=version)
        if st["mastery_streak"] >= cfg.archetype_mastery_streak:
            if st["phase"] == PHASE_ALL_UNLOCKED and cfg.shadowverse_boss_curriculum:
                event = _enter_boss_course(st, eval_rec)
            else:
                st.update(mastered=True, mastered_version=version, mastered_time=eval_rec["time"])
                name = "shadowverse_bosses_mastered" if st["phase"] == PHASE_SHADOWVERSE_BOSSES else "all_unlocked_mastered"
                event = dict(event=name, mastery_streak=st["mastery_streak"], all_archetypes=list(st["all_archetypes"]))
    if event:
        event.update(time=eval_rec["time"], version=version, phase=st["phase"], epoch=st["epoch"],
                     runs=eval_rec["runs"], trigger_win_rate=rate, threshold=threshold)
        st.update(history=(history + [event])[-100:], updated_version=version, updated_time=event["time"])
    _atomic_write_json(state_path(run_dir), st)
    if event:
        _log_rotation(run_dir, event)
        print(f"[体系课程] {event['event']} v{version}, 胜率 {rate:.1%}", flush=True)
    return event
