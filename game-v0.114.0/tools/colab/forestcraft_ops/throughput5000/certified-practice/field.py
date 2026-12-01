"""Measure the one-donor treatment, then restore its original service and label file."""
import collections
import fcntl
import gzip
import io
import itertools
import json
import statistics
import subprocess
import sys
import time
from pathlib import Path

from donor import call, here, t, run, read, record, m, start, restore, digest
from lesson_field import segment

ranks = ("500", "501", "502")


def recent(path, count):
    with subprocess.Popen(["tail", "-n", str(count), str(path)], stdout=subprocess.PIPE) as process:
        for row in process.stdout:
            if row.endswith(b"\n"):
                yield json.loads(row)
        if process.wait():
            raise RuntimeError("Unable to read " + path.name)


def logs_from(lo, hi=None):
    current = read(run / "status.json")["version"]
    # Tail from the greater of the mirror's status and its committed log.
    last = next(recent(run / "log.jsonl", 1), None)
    width = max(current, last["version"] if last else 0) - lo + 120
    return {r["version"]: r for r in recent(run / "log.jsonl", max(300, width))
            if r["version"] >= lo and (hi is None or r["version"] <= hi)}


def bounds(logs, first, seconds, end=None):
    if end is not None:
        stop = logs[end]["time"]
        pivots = [v for v in logs if v < end and logs[v]["time"] <= stop - seconds]
        return (max(pivots) + 1, end) if pivots else None
    if first - 1 not in logs:
        return None
    threshold = logs[first - 1]["time"] + seconds
    values = [v for v in logs if v >= first and logs[v]["time"] >= threshold]
    return (first, min(values)) if values else None


def window(lo, hi, logs):
    result = segment(lo, hi)
    fields = {}
    for r in ranks:
        lag = [logs[v]["rank_lag"].get(r, [0, 0, 0]) for v in range(lo, hi + 1)]
        rows = result["ranks"][r]
        fields[r] = dict(received=sum(l[0] for l in lag), stale=sum(l[1] for l in lag),
                         used=rows, used_per_s=rows / result["seconds"])
    result["trial_ranks"] = fields
    result["trial_used_per_s"] = sum(v["used_per_s"] for v in fields.values())
    return result


def load_stream():
    raw = call("receipts", timeout=80)
    temp = here / "wire-order.pending"
    temp.write_bytes(gzip.compress(raw, compresslevel=2, mtime=0))
    temp.replace(here / "wire-order.jsonl.gz")
    return [json.loads(row) for row in io.BytesIO(raw)]


def join_stream(rows, logs, rank, cut, end, on_packet=None):
    """Locate the new FIFO stream after process warmup and check every batch size and stale count."""
    seq = [r for r in rows if str(r[0]) == rank]
    if not seq:
        return None
    # An empty per-rank receive interval separates the old process from this new process.
    zeros = [v for v in range(cut, end) if logs[v]["time"] < seq[0][3] - 5
             and logs[v]["rank_lag"].get(rank, [0])[0] == 0]
    if not zeros:
        return None
    gap = max(zeros)
    idx = 0
    battles = []
    for version in range(gap + 1, end + 1):
        wanted, stale = logs[version]["rank_lag"].get(rank, [0, 0])[:2]
        used = old = 0
        while used < wanted:
            if idx == len(seq):
                return None
            r = seq[idx]
            idx += 1
            by_version = {int(v): n for v, n in r[2].items()}
            assert sum(by_version.values()) == r[1] and all(n > 0 for n in by_version.values())
            keep = sum(n for v, n in by_version.items() if 0 <= version - 1 - v <= 6)
            old += r[1] - keep
            used += r[1]
            if on_packet is not None:
                on_packet(version, r, by_version, keep)
            if r[-1] is not None:
                cert, win, stuck, encounter, real, probe, second, chain, gid = r[-1]
                battles.append(dict(version=version, rank=rank, gid=gid, cert=cert, real=real, encounter=encounter,
                                    probe=probe, second=second, chain=chain, win=win, stuck=stuck,
                                    length=r[1], fresh=keep))
        if (used, old) != (wanted, stale):
            raise ValueError(f"Unmatched FIFO for rank {rank} at {version} from gap {gap}, got {(used,old)} expected {(wanted,stale)}")
    return dict(first_version=gap + 1, matched_packets=idx, battles=battles)


def exposure(last):
    cut = read(here / "cut.json")["version"]
    logs = logs_from(cut, last)
    assert set(range(cut, last + 1)) <= logs.keys()
    rows = load_stream()
    streams = {k: join_stream(rows, logs, k, cut, last) for k in ranks}
    assert all(streams.values())
    owner = m.current_learner()
    assert owner["pid"] == read(here / "cut.json")["learner"]
    path = run / "native_updates" / Path(owner["stage"]).name / "ppo-ranks.jsonl"
    audit = {r["version"]:r for r in recent(path, max(200, read(run / "status.json")["version"] - cut + 180))}
    bank = {json.loads(line)["id"] for line in (here / "bank.jsonl").open()}
    battles = list(itertools.chain.from_iterable(v["battles"] for v in streams.values()))
    groups = {}
    receipts = []
    for b in battles:
        v = b["version"]
        a, l = audit[v], logs[v]
        assert a["total_steps"] == l["total_steps"] and a["epochs"] == l["epochs"] and a["nan_skipped"] == l["nan_skipped"]
        assert a["rows"] == sum(z["used"] for z in a["ranks"].values()) == l["total_steps"] - logs[v - 1]["total_steps"]
        assert not b["cert"] or (b["cert"] in bank and b["real"] and not any((b["probe"], b["second"], b["chain"])))
        key = "certified" if b["cert"] else "ordinary_real" if b["real"] and not any((b["probe"], b["second"], b["chain"])) else "other"
        good = a["epochs"] > 0 and a["nan_skipped"] == 0
        # The live PPO audit explicitly requires exactly the selected rows to finish an optimizer pass.
        # These combat packets have no macro deferral or combat value subsampling.
        kept = b["fresh"] if good else 0
        assert kept <= a["ranks"].get(b["rank"], {}).get("used", 0)
        group = groups.setdefault(key, collections.Counter())
        group.update(dict(battles=1, wins=int(b["win"]), stuck=int(b["stuck"]), rows=b["length"], optimized=kept,
                          optimized_winning=kept if b["win"] else 0))
        if b["cert"]:
            receipts.append(dict(**b, optimized=kept))
    tmp = here / "ppo-certified.pending"
    tmp.write_text("".join(json.dumps(r) + "\n" for r in receipts))
    tmp.replace(here / "ppo-certified.jsonl")
    return dict(learner_pid=owner["pid"],through_version=last,groups=groups,
                ranks={k:{q:v[q] for q in ("first_version","matched_packets")} for k,v in streams.items()},
                certified_ranks=sorted({b["rank"] for b in receipts if b["optimized"]}),
                distinct_optimized_certified=len({b["cert"] for b in receipts if b["optimized"]}),
                exact_receipts=digest((here / "ppo-certified.jsonl").read_bytes()), at=time.time())


def wait_windows():
    plan = read(here / "design.json")
    cut = read(here / "cut.json")["version"]
    deadline = read(here / "started.json")["at"] + plan["cap_seconds"]
    while time.time() < deadline:
        if read(run / "archetypes_state.json")["mastered"]:
            return
        logs = logs_from(cut - 280)
        if cut not in logs:
            time.sleep(15)
            continue
        if not (here / "baseline.json").exists():
            span = bounds(logs, None, plan["window_seconds"], end=cut)
            if span:
                record("baseline", window(*span, logs))
        admit = read(here / "admission.json")
        first = next((v + 1 for v in sorted(logs) if logs[v]["time"] >= admit["at"] + plan["warmup_seconds"]), None)
        widths = []
        for k in range(1, plan["windows"] + 1):
            span = bounds(logs, first, plan["window_seconds"]) if first is not None else None
            if span is None:
                break
            name = "window-" + str(k)
            if not (here / (name + ".json")).exists():
                record(name, window(*span, logs))
            widths.append(read(here / (name + ".json")))
            first = span[1] + 1
        audit_at = max(logs) - 12
        if audit_at > cut + 100 and not (here / "first-intake.json").exists():
            doc = exposure(audit_at)
            if doc["groups"].get("certified", {}).get("optimized", 0):
                record("first-intake", doc)
        if len(widths) == plan["windows"]:
            doc = exposure(widths[-1]["range"][1])
            record("intake", doc)
            result = dict(seconds=sum(w["seconds"] for w in widths),cluster_used=sum(w["used"] for w in widths),
                          cluster_intervals=[w["valid_sps"] for w in widths],gce_intervals=[w["trial_used_per_s"] for w in widths],
                          peak_board_gib=max(w["hardware"]["board_peak_gib"] for w in widths),exposure=doc,
                          old_gce_used_per_s=read(here / "baseline.json")["trial_used_per_s"],
                          decision="Finish this bounded one-donor experiment and restore its prior profile.",at=time.time())
            record("result", result)
            return
        time.sleep(25)
    raise TimeoutError("Certified practice reached its fixed one-hour limit")


def restored_ranks():
    cut = m.native(2**31, node=m.leader)["version"]
    from donors import hits
    for _ in range(75):
        state = call("live")
        if (not state["trial"] and state["pid"] == read(here/"restored.json")["pid"]
                and state["count"] == state["mapped"] == 30 and state["policy"] > cut and state["route"] == "direct"):
            ranks_back = hits(ranks, cut)
            if len(ranks_back) == 3:
                record("restored-admission", dict(**state,cut=cut,ranks=ranks_back,at=time.time()))
                return
        time.sleep(8)
    raise RuntimeError("Fresh learner intake from the restored GCE collector is pending")


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "exposure":
        print(json.dumps(exposure(int(sys.argv[2]))))
    else:
        with (here / "trial.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if not (here / "restored.json").exists():
                try:
                    start()
                    if (here / "admission.json").exists():
                        limit = read(here / "started.json")["at"] + read(here / "design.json")["cap_seconds"]
                        while True:
                            try:
                                wait_windows()
                                break
                            except (AssertionError, KeyError, ValueError, OSError, RuntimeError) as exc:
                                print("Field verification pending", type(exc).__name__, str(exc)[:400], flush=True)
                                if time.time() + 15 >= limit:
                                    raise
                                time.sleep(15)
                finally:
                    restore()
            if not (here / "restored-admission.json").exists():
                restored_ranks()
