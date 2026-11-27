"""Compare the production Forestcraft actor, inference, learner and evaluator workloads on Colab.

Run via Colab SSH in the root cgroup. Each point starts a separate fresh run.
The timed window begins after two learner updates, with at least three more
updates and 30 seconds of training. The production configuration uses the fastest
point meeting the CPU and GPU targets. A failed target remains visible in the report.
"""
import argparse
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

PY_DIR = Path(__file__).resolve().parents[2] / "python"
sys.path.insert(0, str(PY_DIR))
from sts2rl.resources import _cpu_times, _gpu


def read_json(path):
    try:
        return json.loads(path.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


def write_json(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2))
    os.replace(tmp, path)


def benchmark(base, actors, per_actor, directory):
    # The trainer runs in PY_DIR, so the config and run directory must be absolute.
    directory = directory.resolve()
    directory.mkdir(parents=True, exist_ok=False)
    config = dict(base, run_dir=str(directory), actors=actors, envs_per_actor=per_actor)
    write_json(directory / "input.json", config)
    with (directory / "train.log").open("w") as log:
        proc = subprocess.Popen([sys.executable, "-I", "-u", "train_defect.py", "--config", str(directory / "input.json")],
                                cwd=PY_DIR, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        start = last_progress = time.monotonic()
        begin = None
        peak = 0.
        version = -1
        try:
            while True:
                if proc.poll() is not None:
                    raise RuntimeError(f"Trainer exited {proc.returncode}, see {directory / 'train.log'}")
                now = time.monotonic()
                memory = _gpu().get("gpu_mem_gb")
                if memory is None:
                    raise RuntimeError("GPU memory unavailable")
                peak = max(peak, memory)
                record = read_json(directory / "status.json")
                v = record.get("version", -1)
                if v > version:
                    version, last_progress = v, now
                    if v >= 2 and begin is None:
                        begin = now, record["total_steps"], v, _cpu_times()
                    elif begin and v - begin[2] >= 3 and now - begin[0] >= 30:
                        ticks, idle = _cpu_times()
                        cpu = 100 * (1 - (idle - begin[3][1]) / (ticks - begin[3][0]))
                        return dict(actors=actors, envs_per_actor=per_actor, engines=actors*per_actor,
                                    version_start=begin[2], version_end=v, warmup_s=round(begin[0]-start, 1),
                                    measured_s=round(now-begin[0], 1), sps=round((record["total_steps"]-begin[1])/(now-begin[0]), 1),
                                    cpu_util=round(cpu, 1), peak_gpu_gib=peak)
                if now - last_progress > 1200:
                    raise RuntimeError(f"No learner update for 20 minutes, see {directory / 'train.log'}")
                time.sleep(1)
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=50)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid, signal.SIGKILL)
                    proc.wait()
            # The trainer's finally can leave Python queue feeder/worker children
            # waiting on a full pipe after their parent exits. Only its own group.
            try:
                os.killpg(proc.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("config", type=Path)
    parser.add_argument("results", type=Path)
    parser.add_argument("--points", type=int, nargs="+", default=[18, 28, 36])
    args = parser.parse_args()
    if Path("/proc/self/cgroup").read_text().strip() != "0::/":
        raise RuntimeError("Run via colab ssh in the runtime root cgroup")
    base = json.loads(args.config.read_text())
    args.results.mkdir(exist_ok=True, parents=True)
    report_path = args.results / "scaling.json"
    results = read_json(report_path).get("points", [])
    layouts = {18:(3,6), 28:(4,7), 30:(3,10), 32:(4,8), 36:(3,12)}
    for n in args.points:
        if any(r["engines"] == n for r in results):
            continue
        actors, per_actor = layouts[n]
        result = benchmark(base, actors, per_actor, args.results / f"engines-{n}-{time.time_ns()}")
        results.append(result)
        write_json(report_path, dict(points=results))
        print(json.dumps(result), flush=True)
    suitable = [r for r in results if 85 <= r["cpu_util"] <= 95 and r["peak_gpu_gib"] < 19]
    if suitable:
        best = max(suitable, key=lambda r: r["sps"])
        write_json(args.results / "train_config.json", dict(base, actors=best["actors"], envs_per_actor=best["envs_per_actor"]))
        write_json(report_path, dict(points=results, selected=best))
    else:
        print("No measured point met both resource targets", flush=True)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
