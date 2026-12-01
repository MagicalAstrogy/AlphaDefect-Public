"""Run a reversible practice trial on the existing Europe West 4 collector."""
import gzip
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tarfile
import time

here = Path(__file__).resolve().parent
t = here.parent
b = t / "boss-confirmation"
sys.path[:0] = [str(b), str(t / "puppet-revival")]
import practice_intake
from stage_puppets import m, read, run, save, overlay
from donors import hits
from role_stage import cpu_role

out = run / "performance_5000/certified-practice"
out.mkdir(exist_ok=True)
west = t.parent / "gce-west4"
entry = "tools/remote/remote_actors.py"
entry_member = "game-v0.114.0/" + entry
incumbent = read(t / "puppet-revival/gce-admission.json")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def record(name, doc):
    save(out / (name + ".json"), doc)
    save(here / (name + ".json"), doc)


def prepare():
    control = read(west / "release.json")
    loaded = read(run / "config.json")
    assert loaded["combat_value_frac"] == 1 and loaded["max_policy_lag"] == 6 and not loaded["long_keep_steps"]
    results = read(practice_intake.out / "result.json")
    assert len({v["decisions"] for v in results.values()}) == 1 and results["cert-mixed"]["wins_per_1000_rows"] > results["real"]["wins_per_1000_rows"]
    _, labels = practice_intake.data()
    assert len(labels) == 139
    bank = b"".join(json.dumps({k: labels[x][k] for k in ("id", "act", "spec", "win", "end_hp")},
                               ensure_ascii=False, separators=(",", ":")).encode() + b"\n" for x in sorted(labels))
    split = read(practice_intake.reports / "solver-practice-donors/split.json")
    assert not set(labels).intersection(split["reserved"]) and len(split["reserved"]) == 88
    for label in labels.values():
        sp = label["spec"]
        assert label["act"] == sp["act"] == 2 and sp["seed"] == "V" + label["id"] and sp["ascension"] == 10
        st = json.loads(sp["player_snapshot"])["archetype_run_data"]
        assert st["FullCardPoolEnabled"] and st["NostalgicCardsEnabled"] and st["ResolvedPoolChecksum"]
    original = (t.parent / "gce-credit/train-config.json").read_bytes()
    assert digest(original) == incumbent["config"] == control["config_sha"]
    cfg = json.loads(original)
    assert cfg["solver_share"] == 0 and cfg["solver_same_seed"] == .5 and cfg["solver_pool"] >= len(labels)
    cfg["solver_share"] = .5
    profile = (json.dumps(cfg, ensure_ascii=False, indent=2) + "\n").encode()
    with tarfile.open(west / "runtime.tar.gz") as arc:
        script = arc.extractfile(entry_member).read()
    assert digest(script) == read(west / "file-hashes.json")[entry_member][0]
    src = script.decode()
    old = "target=traj_loop, args=(a.host, a.port, token, q, stop_t, status,"
    assert src.count(old) == 1 and src.count("def main()") == 1
    updated = src.replace("def main()", (here / "receipt_queue.py").read_text() + "\n\ndef main()").replace(
        old, old.replace("token, q,", "token, ReceiptQueue(q, run_dir),"))
    compile(updated, entry, "exec")
    files = {"remote_actors.py": updated.encode(), "train-config.json": profile, "bank.jsonl": bank}
    role = read(west / "active-stage.json")["updated_project"]
    plan = dict(parent=control["bundle"], role_dir=role, entry=entry, original_entry=digest(script), original_cfg=digest(original),
                native=incumbent["native"], ritsu=incumbent["ritsu"], source_pid=incumbent["pid"], boot=incumbent["boot"],
                files={n: digest(data) for n, data in files.items()}, rows=len(labels), heldout=len(split["reserved"]),
                stage="/content/sv_rl/throughput5000/certified-practice-" + digest(bank)[:12],
                unit="forestcraft-gce-collector.service", ranks=[500, 501, 502],
                observed_baseline=results["real"]["wins_per_1000_rows"], observed_mixed=results["cert-mixed"]["wins_per_1000_rows"],
                warmup_seconds=150, window_seconds=600, windows=3, cap_seconds=3600)
    for name, data in files.items():
        dest = here / name
        if dest.exists():
            assert dest.read_bytes() == data
        else:
            dest.write_bytes(data)
    prior = here / "design.json"
    if prior.exists():
        assert read(prior) == plan
    else:
        record("design", plan)
    return plan


def call(action, data=b"", timeout=50):
    plan = read(here / "design.json")
    code = "plan=" + repr(plan) + "\naction=" + repr(action) + "\n" + (here / "guest.py").read_text()
    for attempt in range(5):
        try:
            raw = m.remote("gce", code, data, timeout=timeout)
            break
        except (RuntimeError, subprocess.TimeoutExpired) as exc:
            connection_error = isinstance(exc, subprocess.TimeoutExpired) or any(
                msg in str(exc) for msg in ("Connection timed out", "Connection reset", "Connection closed", "Broken pipe"))
            if not connection_error or attempt == 4:
                raise
            time.sleep(2 + attempt * 2)
    if action == "receipts":
        return gzip.decompress(raw)
    return json.loads(raw)


def stage():
    plan = prepare()
    payload = overlay({n: (here / n).read_bytes() for n in plan["files"]})
    result = call("stage", payload, timeout=85)
    assert result["verified"] == plan["rows"] and result["cfg_delta"] == ["solver_share"]
    assert result["entry"] == plan["files"]["remote_actors.py"] and result["bank"] == plan["files"]["bank.jsonl"]
    record("preflight", result)
    return result


def start():
    if (here / "restored.json").exists():
        return
    if read(run / "archetypes_state.json")["mastered"]:
        return
    plan = read(here / "design.json")
    assert read(here / "preflight.json")["boot"] == plan["boot"]
    if not (here / "started.json").exists():
        if not (here / "cut.json").exists():
            current = m.native(2**31, node=m.leader)
            assert current["pid"] == m.current_learner()["pid"]
            record("cut", dict(version=current["version"], learner=current["pid"], at=time.time()))
        launch = call("start", timeout=170)
        assert launch["pid"] != plan["source_pid"] and launch["boot"] == plan["boot"]
        record("started", launch)
    launch = read(here / "started.json")
    if (here / "admission.json").exists():
        return
    cut = read(here / "cut.json")["version"]
    for _ in range(75):
        try:
            state = call("live", timeout=30)
            if state["pid"] == launch["pid"] and state["count"] == state["mapped"] == 30 and (
                    state["alive"] == 3 and state["policy"] > cut and state["route"] == "direct"):
                # Records under the same rank from before the restart must never count toward admission.
                if not (here / "mapped.json").exists():
                    sample = m.native(2**31, node=m.leader)
                    record("mapped", dict(version=sample["version"], at=time.time(), **state))
                bound = read(here / "mapped.json")["version"]
                proofs = hits([str(r) for r in plan["ranks"]], bound)
                if len(proofs) == 3:
                    record("admission", dict(**state, cut=bound, ranks=proofs, at=time.time(), role_dir=plan["stage"],
                                           config=plan["files"]["train-config.json"], bank=plan["files"]["bank.jsonl"]))
                    return
        except (OSError, ValueError, AssertionError, subprocess.SubprocessError, RuntimeError):
            pass
        time.sleep(6)
    raise RuntimeError("Missing fresh native learner updates for the trial collector")


def restore():
    if not (here/"preflight.json").exists():
        return
    state = call("restore", timeout=170)
    assert state["cfg"] == incumbent["config"] and state["boot"] == incumbent["boot"]
    record("restored", dict(**state, at=time.time()))


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "prepare":
        prepare()
    elif mode == "stage":
        stage()
    elif mode == "start":
        start()
    elif mode == "restore":
        restore()
    else:
        print(json.dumps(call(mode)))
