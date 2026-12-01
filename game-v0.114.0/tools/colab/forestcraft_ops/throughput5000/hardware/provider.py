"""Inspect Colab capacity and request one named GPU replacement using the existing account."""
import argparse
import fcntl
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

h=Path(__file__).resolve().parent;c=h.parent.parent
sys.path.insert(0,str(c/"ritsu-06161"))
from stage import root,save

cli=str(Path.home()/".local/bin/colab")
cli_python=str(Path(cli).resolve().parent/"python")
env=dict(os.environ,COLAB_CLI_REQUEST_TIMEOUT="30",NO_COLOR="1")
campaign=root/"python/runs/forestcraft_colab"
report=campaign/"performance_5000/hardware"
name="sv-elf-gpu1"
known_variants=("L4","G4","A100","H100","T4")


def read(p):return json.loads(p.read_text())


def official(command,timeout=45):
    result=subprocess.run([cli,"--auth=adc",*command],capture_output=True,text=True,env=env,timeout=timeout)
    if result.returncode:raise RuntimeError("Colab "+command[0]+" failed with exit "+str(result.returncode))
    return re.sub(r"\x1b\[[\d;]*[A-Za-z]","",result.stdout)


def inventory():
    sessions=official(["sessions"])
    usage=official(["usage"])
    return dict(active_names=re.findall(r"\[([^\[\]]+)\](?=\s)",sessions),active_assignments=int(re.search(r"Active assignments:\s*(\d+)",usage)[1]),
                rate_cu_per_hour=float(re.search(r"Usage rate:\s*([\d.]+)",usage)[1]),
                balance=float(re.search(r"Current balance:\s*([\d.]+)",usage)[1]),time=time.time())


def gate():
    decision=read(campaign/"performance_5000/learning-decision.json")
    assert decision["study_complete"] and (campaign/"performance_5000/hardware/baseline.json").is_file()
    state=read(campaign/"archetypes_state.json")
    if state["mastered"]:raise RuntimeError("The canonical model already mastered the curriculum")
    return decision


def request(variant, *, name=name, h=h, report=report, high_mem=False, measured_request=False):
    gate()
    assert variant in known_variants
    lock=(h/"request.lock").open("a");fcntl.flock(lock,fcntl.LOCK_EX)
    before=inventory()
    pending=h/"allocation-intent.json"
    if name in before["active_names"]:
        existing=h/"allocation.json"
        if existing.is_file():return read(existing)
        if not pending.is_file():raise RuntimeError("Existing candidate requires ownership reconciliation")
        prior=read(pending)
        assert prior["name"]==name and name not in prior["before"]["active_names"]
        rec=dict(candidate=name,variant_requested=prior["variant"],successful=True,exit=None,before=prior["before"],after=before,
                 error=None,observed_rate_delta=before["rate_cu_per_hour"]-prior["before"]["rate_cu_per_hour"])
        save(existing,rec);save(report/"allocation.json",rec);return rec
    if (h/"allocation.json").exists():
        raise RuntimeError("A previous allocation under this identity has already ended")
    save(pending,dict(name=name,variant=variant,before=before,high_mem=high_mem))
    # The CLI gets assignments from the account; creating a GPU must never start a CPU-only runtime.
    try:
        wrapper=Path(__file__).resolve().parent/"provider-diagnostics.py" if measured_request else c/"allocate.py"
        request_env=dict(env,COLAB_CLI_REQUEST_TIMEOUT="100",COLAB_CLI_ASSIGN_RETRIES="0") if measured_request else env
        proc=subprocess.run([cli_python,str(wrapper),"--auth=adc","new","-s",name,"--gpu",variant,*(["--high-mem"] if high_mem else [])],env=request_env,capture_output=True,text=True,timeout=260 if measured_request else 160)
        status=proc.returncode
        errors=[line.strip() for line in (proc.stdout+"\n"+proc.stderr).splitlines() if re.match(r"(?:HTTP \d{3}:|PROVIDER )",line.strip())]
        if status and not errors:
            raw=re.sub(r"\x1b\[[\d;]*[A-Za-z]","",proc.stdout+"\n"+proc.stderr)
            lines=[line.strip() for line in raw.splitlines() if line.strip() and "Creating session" not in line and ("[colab]" in line or "Error" in line or "Timeout" in line)]
            errors=[re.sub(r"\S+@\S+|https?://\S+|[A-Za-z0-9_.:/+=-]{30,}","[redacted]",line)[:340] for line in lines]
    except subprocess.TimeoutExpired:
        status=124;errors=["Allocation response timed out"]
    after=inventory()
    success=name in after["active_names"]
    rec=dict(candidate=name,variant_requested=variant,successful=success,exit=status,before=before,after=after,high_mem=high_mem,measured_request=measured_request,
             error=errors[-1][:340] if errors and not success else None,
             observed_rate_delta=after["rate_cu_per_hour"]-before["rate_cu_per_hour"])
    with (h/"allocation-attempts.jsonl").open("a") as f:f.write(json.dumps(rec)+"\n")
    if success:
        save(h/"allocation.json",rec);save(report/"allocation.json",rec)
    return rec


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("command",choices=["inventory","request"])
    parser.add_argument("--gpu",choices=known_variants)
    args=parser.parse_args()
    if args.command=="inventory":
        result=inventory()
    else:
        if not args.gpu:parser.error("A GPU class is required")
        result=request(args.gpu)
    print(json.dumps(result,ensure_ascii=False))
