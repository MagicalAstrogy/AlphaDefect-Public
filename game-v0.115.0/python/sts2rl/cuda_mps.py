"""Run a private NVIDIA MPS control daemon for one learner or collector and its CUDA children."""

import json
import os
from pathlib import Path
import select
import shutil
import signal
import subprocess
import sys
import tempfile
import time


def _serve(owner_fd: int) -> None:
    # The learner already reserved its own cores. Give the shared server the full job allocation.
    extra = os.environ.get("STS2RL_LOCAL_SAMPLER_CPUS")
    if extra:
        os.sched_setaffinity(0, os.sched_getaffinity(0) | {int(cpu) for cpu in extra.split(",")})
    with tempfile.TemporaryDirectory(prefix="sts2-mps-") as directory:
        root = Path(directory)
        pipes, logs = root / "pipe", root / "log"
        pipes.mkdir(mode=0o700)
        logs.mkdir(mode=0o700)
        settings = {"CUDA_MPS_PIPE_DIRECTORY": str(pipes), "CUDA_MPS_LOG_DIRECTORY": str(logs)}
        env = dict(os.environ, **settings)
        control = ["nvidia-cuda-mps-control"]
        subprocess.run([*control, "-d"], env=env, stdout=sys.stderr, check=True, timeout=20)
        try:
            print(json.dumps(settings), flush=True)
            poll = select.poll()
            poll.register(owner_fd, select.POLLIN)
            poll.poll()
        finally:
            subprocess.run(
                control, input="quit\n", text=True, env=env, stdout=sys.stderr, check=True, timeout=120
            )


def enable(run_dir: str | Path) -> None:
    """Set the MPS environment before the process creates its first CUDA context."""
    if os.environ.get("CUDA_MPS_PIPE_DIRECTORY"):
        return  # A launcher can supply an existing job-scoped MPS daemon.
    if not shutil.which("nvidia-cuda-mps-control") or not hasattr(os, "pidfd_open"):
        raise RuntimeError("CUDA MPS requires Linux pidfds and nvidia-cuda-mps-control")
    torch = sys.modules.get("torch")
    if torch is not None and torch.cuda.is_initialized():
        raise RuntimeError("Start the MPS-enabled job before creating a CUDA context")
    run = Path(run_dir)
    run.mkdir(parents=True, exist_ok=True)
    owner_fd = os.pidfd_open(os.getpid())
    try:
        with (run / "cuda-mps.log").open("ab") as log:
            guard = subprocess.Popen(
                [sys.executable, "-I", str(Path(__file__).resolve()), str(owner_fd)],
                pass_fds=(owner_fd,),
                start_new_session=True,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=log,
                text=True,
            )
    finally:
        os.close(owner_fd)
    with guard.stdout as ready:
        if not select.select([ready], [], [], 25)[0]:
            guard.terminate()
            raise RuntimeError(f"MPS startup timed out. See {run / 'cuda-mps.log'}")
        line = ready.readline()
    if not line:
        raise RuntimeError(f"MPS startup failed. See {run / 'cuda-mps.log'}")
    settings = json.loads(line)
    os.environ.update(settings)
    record = dict(pid=os.getpid(), guard=guard.pid, at=time.time(), **settings)
    with tempfile.NamedTemporaryFile("w", dir=run, delete=False) as f:
        json.dump(record, f)
    os.replace(f.name, run / "cuda-mps.json")


if __name__ == "__main__":

    def terminate(*_):
        raise SystemExit(0)

    signal.signal(signal.SIGTERM, terminate)
    _serve(int(sys.argv[1]))
