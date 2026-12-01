"""Select the physically tested native revision for the existing natural-limit continuation."""
import json
import subprocess
import time
from pathlib import Path

from build_roles import c, cap, l, w, read, record, save, sha
from role_stage import checks, g4, m


def main():
    candidate = checks()
    prior = read(cap / "release.json")
    snapshot = cap / "config-only-release.json"
    if not snapshot.is_file():
        assert prior["native"] == candidate["source_native"]
        save(snapshot, prior)
        save(cap / "config-only-staging.json", read(cap / "staging.json"))
    original = read(snapshot)
    assert prior["release"] in (original["release"], candidate["bundle"])
    assert candidate["parent"] == original["source"] and candidate["config_sha"] == original["config_sha"]
    passed = read(w / "g4-preflight.json")
    assert passed["bundle"] == candidate["bundle"] and passed["native"] == candidate["native"]
    index = read(Path(candidate["directory"]) / "file-hashes.json")
    source = read(l / "g4-release.json")
    old_index = read(Path(source["directory"]) / "file-hashes.json")
    diff = {n: v[0] for n, v in index.items() if old_index.get(n) != v}
    assert set(old_index) <= set(index) and diff == candidate["changed"] and len(diff) == 5
    spec = dict(original, release=candidate["bundle"], directory=candidate["directory"], stage=candidate["runtime_stage"],
                native=candidate["native"], unchanged_files=len(index)-len(diff), total_files=len(index),
                changed=diff, preflight_seed=passed["probe"]["seed"], at=time.time())
    assert not (cap / "started.json").is_file()
    body = """
target=b/spec["stage"];origin=b/spec["source_stage"];live=b/"runs/forestcraft";tree=target/"release"
def read(p):return json.loads(p.read_text())
assert read(origin/"manifest.json")["bundle"]==spec["source"] and read(target/"manifest.json")["bundle"]==spec["release"]
assert int((b/"forestcraft-job.pid").read_text())==pid and read(live/"status.json")["pid"]==pid
assert Path("/proc",str(pid),"cmdline").is_file() and read(live/"status.json")["total_steps"]<spec["prior_cap"]-1_000_000
assert sha(b/"memory-update/train-config.json")==spec["previous_config"]
old=read(b/"memory-update/train-config.json");new=read(tree/spec["config_path"])
assert new==dict(old,total_steps=spec["next_cap"]) and sha(tree/spec["config_path"])==spec["config_sha"]
entries=read(target/"file-hashes.json");assert len(entries)==spec["total_files"]
for name,(h,mode) in entries.items():
 path=tree/name;assert sha(path)==h and path.stat().st_mode&0o111==mode&0o111,name
receipt=dict(source_pid=pid,boot=boot,source=spec["source"],release=spec["release"],native=spec["native"],
             files=len(entries),unchanged_files=spec["unchanged_files"],cap=spec["next_cap"],prior_cap=spec["prior_cap"],
             cfg_sha=spec["config_sha"],preflight_seed=spec["preflight_seed"],at=time.time())
dst=target/"staged.json";tmp=dst.with_suffix(".prepared");tmp.write_text(json.dumps(receipt));os.replace(tmp,dst)
print(json.dumps(receipt))
"""
    params = g4.remote_program(body, spec=spec, pid=passed["source_pid"])
    staged = json.loads(m.remote(m.leader, params, timeout=75))
    assert staged["release"] == spec["release"] and staged["native"] == spec["native"]
    # Both files are complete before the local waiter reloads them. The remote training process continues.
    for name, value in (("staging", staged), ("release", spec)):
        save(cap / (name+".json"), value)
        save(m.report.parent / "step-continuation" / (name+".json"), value)
    unit = "forestcraft-step-continuation.service"
    subprocess.run(["systemctl", "--user", "restart", unit], check=True, timeout=40)
    subprocess.run(["systemctl", "--user", "is-active", "--quiet", unit], check=True, timeout=15)
    record("natural-continuation", dict(source=spec["source"], selected=spec["release"],
           previously_staged=original["release"], verified_files=staged["files"], cap=spec["next_cap"],
           native=spec["native"], source_pid=staged["source_pid"], at=time.time()))


if __name__ == "__main__":
    main()
