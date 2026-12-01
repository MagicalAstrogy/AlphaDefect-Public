"""Observe the production relay's actual memory charges, kernel limits and delivered publications."""
import os
import json
import re
import statistics
import subprocess
import time
from pathlib import Path

PROJECT_ROOT = Path(
    os.environ.get("FORESTCRAFT_PROJECT_ROOT") or Path(__file__).resolve().parents[4]
).expanduser().resolve()

d = Path(__file__).resolve().parent
c = d.parent
out = PROJECT_ROOT / "python/runs/forestcraft_colab/weight_transport"
unit = "forestcraft-weight-relay-disk"
cut = json.loads((d / "cutover.json").read_text())
pid = str(cut["new_pid"])
proc = Path("/proc") / pid


def property_value(name):
    return subprocess.check_output(["systemctl", "--user", "show", unit, "-p", name, "--value"], text=True).strip()


def table(path):
    return {k: int(v) for k, v in (line.split() for line in path.read_text().splitlines())}


cg = Path("/sys/fs/cgroup" + property_value("ControlGroup"))
initial_events = table(cg / "memory.events")
start = time.time()
samples = []
while True:
    assert property_value("MainPID") == pid and any(arg.endswith(b"/disk-relay/serve.py")
               for arg in (proc / "cmdline").read_bytes().split(bytes(1)))
    ps = dict(line.split(":", 1) for line in (proc / "status").read_text().splitlines())
    stats = table(cg / "memory.stat")
    samples.append(dict(time=time.time(), rss_kib=int(ps["VmRSS"].split()[0]), rss_anon_kib=int(ps["RssAnon"].split()[0]),
                        charged_bytes=int((cg / "memory.current").read_text()), anon_bytes=stats["anon"], file_bytes=stats["file"]))
    if samples[-1]["time"] - start >= 600:
        break
    time.sleep(10)
versions = []
for line in (d / "active.log").read_text().splitlines():
    m = re.match(r"Received v(\d+), (\d+) bytes in ([\d.]+)s \((\w+), raw=(\d+)\)", line)
    if m and int(m[1]) > cut["serving"]["have"]:
        versions.append(dict(version=int(m[1]), bytes=int(m[2]), seconds=float(m[3]), encoding=m[4]))
events = table(cg / "memory.events")
assert events["oom_kill"] == initial_events["oom_kill"] == 0
assert int(property_value("NRestarts")) == 0
previous = subprocess.check_output(["journalctl", "--since", "2026-11-27 22:58", "--until", "2026-11-27 23:05",
                 "--no-pager", "-o", "short-iso", "--grep=forestcraft-weight-relay-delta.service: Failed with result 'oom-kill'"], text=True)
proof = json.loads((d / "live-canary.json").read_text())
assert sum(v["exact_native_match"] and v["delta"] for v in proof) >= 3 and versions
report = dict(cutover=cut, samples=samples, seconds=samples[-1]["time"] - start, previous_oom_records=previous.splitlines(),
              maximum_rss_mib=max(s["rss_kib"] for s in samples)/1024, maximum_anonymous_mib=max(s["rss_anon_kib"] for s in samples)/1024,
              peak_cgroup_bytes=int((cg / "memory.peak").read_text()), memory_high=property_value("MemoryHigh"),
              memory_max=property_value("MemoryMax"), events=events, restarts=0, post_cutover_versions=versions,
              median_receive_s=statistics.median(v["seconds"] for v in versions), wire_proof=proof,
              codec_benchmark=json.loads((d / "memory-benchmark.json").read_text()))
path=out/"disk-cache.json"
tmp=path.with_suffix(".pending")
tmp.write_text(json.dumps(report,indent=2)+"\n")
tmp.replace(path)
print("Verified",len(samples),"samples over",round(report["seconds"]), "seconds; peak RSS MiB",
      report["maximum_rss_mib"],"delta publications",sum(v["encoding"]=="delta" for v in versions),flush=True)
