"""Reserve physical cores for a Linux learner and place its local simulation workers on the other cores."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import shutil


def partition_cores(cpus, reserve: int, topology=Path("/sys/devices/system/cpu")):
    cpus = set(cpus)
    siblings = {}
    for cpu in sorted(cpus):
        core = topology / f"cpu{cpu}" / "topology"
        key = (int((core / "physical_package_id").read_text()), int((core / "core_id").read_text()))
        siblings.setdefault(key, []).append(cpu)
    if not 0 < reserve < len(siblings):
        raise ValueError(f"Requested {reserve} learner cores from {len(siblings)} available physical cores")
    learner = sorted(cpu for key in sorted(siblings)[-reserve:] for cpu in siblings[key])
    return learner, sorted(set(cpus) - set(learner))


def _run_on_cpus(target, args, cpus):
    desired = set(cpus)
    os.sched_setaffinity(0, desired)
    if os.sched_getaffinity(0) != desired:
        raise RuntimeError("The host CPU allocation changed before sampler startup")
    # Native libraries may already have created threads during spawn. Children and future threads inherit the mask.
    tasks = Path("/proc/self/task")
    for _ in range(4):
        changed = False
        for task in tasks.iterdir():
            tid = int(task.name)
            try:
                if os.sched_getaffinity(tid) != desired:
                    os.sched_setaffinity(tid, desired)
                    changed = True
            except ProcessLookupError:
                continue
        if not changed:
            return target(*args)
    raise RuntimeError("Local worker threads did not acquire the sampler CPU mask")


def local_process(context, target, args, *, daemon):
    configured = os.environ.get("STS2RL_LOCAL_SAMPLER_CPUS")
    if configured:
        cpus = tuple(int(cpu) for cpu in configured.split(","))
        return context.Process(target=_run_on_cpus, args=(target, args, cpus), daemon=daemon)
    return context.Process(target=target, args=args, daemon=daemon)


def main():
    parser = argparse.ArgumentParser(description="Launch a learner with separate physical cores for its local simulations")
    parser.add_argument("--reserve-cores", type=int, required=True)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    options = parser.parse_args()
    command = options.command[1:] if options.command[:1] == ["--"] else options.command
    if not command:
        parser.error("Supply a learner command after --")
    numactl = shutil.which("numactl")
    if not numactl or not hasattr(os, "sched_getaffinity"):
        parser.error("CPU reservation requires Linux and numactl")
    learner, samplers = partition_cores(os.sched_getaffinity(0), options.reserve_cores)
    env = dict(os.environ, STS2RL_LOCAL_SAMPLER_CPUS=",".join(map(str, samplers)))
    os.execve(numactl, [numactl, "--physcpubind=" + ",".join(map(str, learner)), *command], env)


if __name__ == "__main__":
    main()
