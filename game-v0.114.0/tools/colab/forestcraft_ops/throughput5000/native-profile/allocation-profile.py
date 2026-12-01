"""Sample a single local native engine during the fixed observed winning games."""
import os
import subprocess
import sys
import time
from pathlib import Path

w=Path(__file__).resolve().parent
output=w/"alloc-profile";output.mkdir(exist_ok=True)
with (output/"replay.log").open("wb") as log:
    simulator=subprocess.Popen(["nice","-n","15",sys.executable,"-I","-u",str(w/"replay-winners.py"),"--out",str(output),"--dll",str(w/"candidate/publish/Sts2Headless.dll"),"--passes","1"],stdout=log,stderr=log)
try:
    engine=None;limit=time.monotonic()+15
    while engine is None and simulator.poll() is None and time.monotonic()<limit:
        children=Path("/proc",str(simulator.pid),"task",str(simulator.pid),"children")
        for pid in children.read_text().split() if children.exists() else ():
            cmd=Path("/proc",pid,"cmdline")
            if cmd.is_file() and b"serve" in cmd.read_bytes().split(bytes(1)) and list(Path("/tmp").glob(f"dotnet-diagnostic-{pid}-*-socket")):
                engine=pid
        if engine is None:time.sleep(.05)
    assert engine is not None
    ready=output/"pass-0.log";deadline=time.monotonic()+60
    while not ready.is_file() or "[serve]" not in ready.read_text(errors="replace"):
        if time.monotonic()>deadline:raise RuntimeError("Runtime did not finish startup")
        time.sleep(.1)
    tracer=w/"tools/dotnet-trace"
    with (output/"trace.log").open("wb") as log:
        run=subprocess.run(["nice","-n","15",str(tracer),"collect","--process-id",engine,"--profile","gc-verbose",
                            "--duration","00:00:00:18","--buffersize","32","--output",str(output/"forest.nettrace")],
                           stdin=subprocess.DEVNULL,stdout=log,stderr=log,timeout=60)
    assert run.returncode==0 and (output/"forest.nettrace").is_file()
finally:
    rc=simulator.wait(timeout=90)
assert rc==0
