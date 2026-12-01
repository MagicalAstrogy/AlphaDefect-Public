"""Archive available diagnostic inputs from the previous assignments separately from the live log."""
import os
import gzip
import hashlib
import json
from pathlib import Path

PROJECT_ROOT = Path(
    os.environ.get("FORESTCRAFT_PROJECT_ROOT") or Path(__file__).resolve().parents[5]
).expanduser().resolve()

here = Path(__file__).resolve().parent
t = here.parent
run = PROJECT_ROOT / "python/runs/forestcraft_colab"
out = run / "performance_5000" / here.name
raw = t / "native-incidents-late"


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write(path, data):
    if path.is_file():
        assert path.read_bytes() == data
    else:
        tmp = path.with_suffix(".incoming")
        tmp.write_bytes(data)
        tmp.replace(path)


def validate_current():
    cases = [r for group in ("same-zone-h-40963-41021","same-zone-h-41190-41197")
             for r in json.loads((raw / group / "result.json").read_bytes())]
    comparisons = json.loads((raw / "same-zone-fragrantwood-40963-41197/result.json").read_bytes())
    wanted = {q["version"] for q in comparisons}
    inputs = out/"matched-g4-homecoming-inputs.jsonl"
    with (inputs if inputs.is_file() else run/"stuck.jsonl").open("rb") as stream:
        records = [line for line in stream if (row:=json.loads(line))["version"] in wanted]
    assert len(records) == len(wanted) == len(cases) == 4
    write(inputs,b"".join(records))
    evidence = []
    for saved, base, candidate in zip(records,cases,comparisons,strict=True):
        request = json.loads(saved)
        assert len(request["actions"]) == base["action_index"] == base["actions_expected"]
        assert request["version"] == base["version"] and base["stuck"] and not base["done"]
        assert all(base[k] == candidate[k] for k in base if k != "messages")
        assert len(base["messages"]) == len(candidate["messages"]) == 1
        left, right = base["messages"][0], candidate["messages"][0]
        assert left["context"] == right["context"]
        def methods(error):
            return [line.partition(" in /")[0] if "/candidate/engine/Sts2Headless/" in line else line for line in error.splitlines()]
        assert methods(left["error"]) == methods(right["error"])
        assert "Homecoming.RerollLivingEnemyIntents" in left["error"]
        evidence.append({k:base[k] for k in ("version","rank","seed","mode","action_index","floor","hp")})
    write(out/"matched-g4-homecoming-replays.json",(json.dumps(dict(cases=evidence,inputs=sha(out/"matched-g4-homecoming-inputs.jsonl"),
          original=json.loads((t/"alberta-additional-hooks/g4-release.json").read_bytes())["native"],
          comparison=json.loads((t/"fragrantwood-selection/g4-release.json").read_bytes())["native"],
          exception="No valid followup state.",operation="Homecoming.RerollLivingEnemyIntents"),indent=2)+"\n").encode())


def main():
    previous = t / "g4-replacement"
    first = json.loads((previous / "g4-started.json").read_bytes())
    cut = json.loads((here / "source-fenced.json").read_bytes())
    assert first["boot"] == cut["boot"]
    rows = {}
    def add(version, rank, seed, req, actions, origin):
        assert first["version"] <= version <= cut["version"] and (req.get("seed") or req.get("spec", {}).get("seed")) == seed
        assert req.get("op") == "reset" and all(type(a) is int and a >= 0 for a in actions)
        key = (version, rank, seed)
        if key in rows:
            assert rows[key]["req"] == req and rows[key]["actions"] == actions
            rows[key]["sources"].append(origin)
        else:
            rows[key] = dict(version=version,rank=rank,seed=seed,req=req,actions=actions,sources=[origin])
    bundle = raw / "model-saved-data/rank0-cases.json.gz"
    for q in json.loads(gzip.decompress(bundle.read_bytes())):
        add(q["version"],q["rank"],q["seed"],q["req"],q["actions"],str(bundle.relative_to(t)))
    source_hashes = {str(bundle.relative_to(t)):sha(bundle)}
    for group in ("rank0-28600-fresh","boss-course-600m-ordinary","panel-38386-38900-deployed"):
        folder = raw / group
        for row in json.loads((folder / "result.json").read_bytes()):
            log = folder / row["log"]
            for line in log.read_text(errors="replace").splitlines():
                if not line.startswith(("[stuck-detail]","[error-detail]")):
                    continue
                item = json.loads(line.partition(" ")[2])
                req = json.loads(item["reset"])
                actions = item["actions"]
                assert len(actions) == row["actions_expected"] == row["action_index"]
                origin = str(log.relative_to(t))
                source_hashes[origin] = sha(log)
                add(row["version"],row["rank"],row["seed"],req,actions,origin)

    earlier = previous / "released-branch/stuck.jsonl"
    archive = run / "log_history/stuck"
    archive.mkdir(exist_ok=True, parents=True)
    retained = archive / (sha(earlier)+".jsonl")
    write(retained,earlier.read_bytes())
    assert sha(earlier) == sha(retained)
    old_rows = [json.loads(l) for l in earlier.read_bytes().splitlines()]
    data = sorted(rows.values(),key=lambda r:(r["version"],str(r["rank"]),r["seed"]))
    casefile = out / "previous-g4-replay-inputs.json.gz"
    write(casefile, gzip.compress(json.dumps(data,separators=(",",":"),sort_keys=True).encode(),mtime=0))
    report = dict(earlier_assignment=dict(boot=first["source_boot"],journal=str(retained.relative_to(run)),
                  sha256=sha(retained),records=len(old_rows),first_version=old_rows[0]["version"],last_version=old_rows[-1]["version"]),
                  previous_assignment=dict(boot=cut["boot"],cut_version=cut["version"],checkpoint=cut["sha"],
                  replay_inputs=len(data),requested_actions=sum(len(r["actions"]) for r in data),
                  sha256=sha(casefile),file=casefile.name,source_files_sha256=source_hashes,complete_diagnostic_journal=False),
                  note="The first assignment's journal is complete as archived. The next assignment's selected native replays preserve the listed requests and actions. The live diagnostic journal starts at the matched-zone assignment. The complete pre-move training and evaluation journals are held in the checkpoint generation.")
    write(out / "diagnostic-history.json",(json.dumps(report,indent=2)+"\n").encode())
    print(len(old_rows),len(data),report["previous_assignment"]["requested_actions"])


if __name__ == "__main__":
    main()
    validate_current()
