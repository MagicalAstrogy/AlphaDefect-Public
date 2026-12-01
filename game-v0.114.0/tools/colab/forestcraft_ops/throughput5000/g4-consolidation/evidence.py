"""Retain the measured G4 updates, native evaluations and per-rank contributions before releasing the pilot."""
import json

from controller import name, out, remote, remote_program, save

program = remote_program(r'''
def appended(path, base_size=0):
    if not path.is_file():
        return []
    with path.open("rb") as stream:
        stream.seek(base_size)
        return [json.loads(line) for line in stream if line.endswith(b"\n")]

def keep(record, keys):
    return {k: record[k] for k in keys if k in record}

base_run = b/"runs/forestcraft"
updates_base = (base_run/"log.jsonl").stat().st_size
eval_base = (base_run/"eval.jsonl").stat().st_size
update_fields = ("time", "version", "total_steps", "t_collect", "t_learn", "t_ppo", "t_prep", "t_mb_wait",
                 "epochs", "nan_skipped", "stale_steps", "remote_used", "rank_lag")
eval_fields = ("time", "version", "seconds", "runs", "win_rate", "stuck", "expected_runs", "weights",
               "seed_set", "archetype_phase", "archetype_epoch", "archetypes", "combat_win_rate", "res")
evidence = {}
for label in ("layout-1", "layout-2", "steady", "expanded", "hybrid", "pinned-208", "pinned-240"):
    folder = w/label
    if not (folder/"process.json").is_file():
        continue
    official = [keep(r, update_fields) for r in appended(folder/"run/log.jsonl", updates_base)]
    source = appended(folder/"ppo-ranks.jsonl")
    evaluated = [keep(r, eval_fields) for r in appended(folder/"run/eval.jsonl", eval_base)]
    entry = dict(updates=official, optimizer=source, evaluations=evaluated)
    for filename, key in (("process.json", "process"), ("loaded-checkpoint.json", "loaded"), ("result.json", "measured")):
        path = folder/filename
        if path.is_file():
            entry[key] = json.loads(path.read_text())
    evidence[label] = entry
print(json.dumps(dict(at=time.time(), boot=boot, experiments=evidence)))
''')

if __name__ == "__main__":
    data = json.loads(remote(name, program, timeout=60))
    for label, experiment in data["experiments"].items():
        rows = {r["version"]: r for r in experiment["optimizer"]}
        updates = experiment["updates"]
        assert all(u["remote_used"] == 0 for u in updates)
        for update in updates:
            optimizer = rows[update["version"]]
            assert optimizer["total_steps"] == update["total_steps"]
            assert optimizer["epochs"] == update["epochs"] and optimizer["nan_skipped"] == update["nan_skipped"]
            assert optimizer["rows"] == sum(contribution["used"] for contribution in optimizer["ranks"].values())
        print(label, len(updates), "committed updates,", len(experiment["evaluations"]), "complete evaluations")
    save(out/"optimizer-evidence.json", data)
