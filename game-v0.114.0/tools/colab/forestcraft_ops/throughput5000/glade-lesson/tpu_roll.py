"""Switch the existing TPU actor to the tested native game and late-act sampling configuration."""
import fcntl
import importlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from role_stage import w, u, t, c, checks, m, one, read, record, sha

sys.path.insert(0,str(c))
from direct_routing import direct_data_only

pipeline = importlib.import_module("pipeline-trial")
adaptive = importlib.import_module("adaptive-activate")
direct = t / "tpu-direct-serving"


def management():
    expected = read(c / "campaign-ownership.json")["colab"][m.name]["boot"]
    limit = time.monotonic() + 240
    while time.monotonic() < limit:
        if not (direct / "active.json").is_file():
            try:
                result = m.call('print(json.dumps(dict(boot=expected_boot,root=Path("/proc/self/cgroup").read_text().strip())))')
                if result["boot"] == expected and result["root"] == "0::/":
                    return
            except (OSError, RuntimeError, ValueError, subprocess.SubprocessError):
                pass
        time.sleep(3)
    raise RuntimeError("The assigned TPU management session did not return")


def current(probe=None):
    return (probe or m.call)("""
shape=json.loads((w/'shape.json').read_text())
rec=json.loads((w/'collector-start.json').read_text())
pid=int((b/'collector.pid').read_text());p=Path('/proc')/str(pid)/'cmdline'
args=[os.fsdecode(x) for x in p.read_bytes().split(bytes(1)) if x] if p.is_file() else []
entry=next((x for x in args if x.endswith('/tools/remote/remote_actors.py')),None)
if entry:
 assert rec['pid']==pid and rec['release']==shape['release_field']
 assert os.getsid(pid)==pid and args[args.index('--device')+1]=='tpu'
 assert args[args.index('--rank0')+1]=='900' and int(args[args.index('--envs')+1])==shape['envs']==rec['envs']
 cfg=Path(args[args.index('--config')+1])
else:cfg=None
print(json.dumps(dict(pid=pid,release=rec['release'],entry=entry,shape=shape,boot=expected_boot,
                      config_sha=sha(cfg) if cfg else None,config_name=cfg.name if cfg else None)))
""")


def mappings(probe=None):
    return (probe or m.call)("""
import psutil
rec=json.loads((w/'collector-start.json').read_text());rt=w/('standby-'+rec['release'][:12])/'game-v0.114.0'
native=rt/'engine/Sts2Headless/bin/Release/net9.0/Sts2Headless.dll'
ritsu=rt/'game/v0.114.0/mods/STS2-RitsuLib/compat/0.114.0/STS2-RitsuLib.Runtime.dll'
by_inode={(str(f),f.stat().st_ino) for f in (native,ritsu)}
valid=0;seen=0
for p in psutil.Process(rec['pid']).children(recursive=True):
 try:
  if p.name()!='dotnet' or str(native) not in p.cmdline():continue
  seen+=1
  paths={ (parts[5],int(parts[4])) for line in (Path('/proc')/str(p.pid)/'maps').read_text().splitlines()
          if len(parts:=line.split(maxsplit=5))==6 and parts[5] in {str(native),str(ritsu)} }
  valid+=by_inode<=paths
 except (FileNotFoundError,ProcessLookupError,psutil.NoSuchProcess):pass
print(json.dumps(dict(pid=rec['pid'],seen=seen,both_mapped=valid,ritsu=sha(ritsu),native=sha(native),at=time.time())))
""")


def roll(receipts, candidate, check, write_receipt, returning_from=None):
    assert check["bundle"] == candidate["bundle"]
    source_release = candidate["parent"]
    if returning_from is not None:
        source = read(u / returning_from["package"] / "release.json")
        target = read(u / candidate["package"] / "release.json")
        assert source["bundle"] == returning_from["bundle"] and source["parent"] == target["bundle"] == candidate["bundle"]
        assert source["native"] == target["native"] == candidate["native"]
        source_release = source["bundle"]
    actual = current()
    origfile = receipts / "tpu-incumbent.json"
    if not origfile.is_file():
        oldprof = read(u / "active-collector.json")
        assert actual["entry"] and actual["release"] == oldprof["release_field"] == source_release
        write_receipt("tpu-incumbent", dict(profile=oldprof, actual=actual, time=time.time()))
    before = read(origfile)
    original = before["actual"]
    assert original["release"] == source_release and original["boot"] == actual["boot"] and actual["release"] in (source_release, candidate["bundle"])
    m.transfer("tpu_host.py", u/"tpu_host.py")
    assert m.call("print(json.dumps(sha(w/'tpu_host.py')))") == sha(u/"tpu_host.py")
    if actual["release"] != candidate["bundle"] or not actual["entry"]:
        if actual["entry"]:
            prior_pids = {original["pid"]}
            recovered = receipts / "tpu-recovered-source.json"
            if recovered.is_file():
                prior_pids.add(read(recovered)["pid"])
            assert actual["pid"] in prior_pids and actual["entry"] == original["entry"]
            drained = adaptive.wait_empty(actual["pid"], actual["entry"])
            assert drained["old_session_empty"]
            write_receipt("tpu-drained", drained)
        cut = m.native(2**31, node=m.leader)["version"]
        proposed = dict(original["shape"], release_field=candidate["bundle"], lesson_enabled=True,
                        baseline_version=cut, time=time.time())
        try:
            process = pipeline.activate(proposed, candidate["package"])
        except (OSError, RuntimeError, subprocess.SubprocessError):
            # Activation is idempotent across a lost management acknowledgement.
            actual = current()
            if actual["entry"] and actual["release"] == candidate["bundle"]:
                process = dict(pid=actual["pid"], time=time.time())
            else:
                prior = pipeline.activate(original["shape"], before["profile"]["package"])
                write_receipt("tpu-recovered-source", prior)
                raise
        write_receipt("tpu-process", process)
    end = time.monotonic() + 125
    while time.monotonic() < end:
        actual = current()
        if actual["entry"] and actual["release"] == candidate["bundle"]:
            assert actual["config_sha"] == candidate["config_sha"] and actual["config_name"] == candidate["config_member"]
            break
        time.sleep(3)
    else:
        raise RuntimeError("The new TPU process did not load its verified sampling configuration")
    cut_path = receipts / "tpu-cut.json"
    if not cut_path.is_file():
        write_receipt("tpu-cut", dict(version=m.native(2**31,node=m.leader)["version"], pid=actual["pid"], time=time.time()))
    cut = read(cut_path)
    assert cut["pid"] == actual["pid"]
    probe = None
    if direct_data_only(c, m.name):
        marker = direct / "maintenance"
        assert marker.read_text().strip() == "forestcraft-" + receipts.name
        marker.unlink()
        probe = m.inspect_direct
    admit(receipts,candidate,check,write_receipt,actual,source_release,before,cut,probe)


def admit(receipts,candidate,check,write_receipt,actual,source_release,before,cut,probe):
    assert (actual["pid"],actual["release"],actual["config_sha"])==(cut["pid"],candidate["bundle"],candidate["config_sha"])
    proof = pipeline.live_proof(actual["pid"], cut["version"], 570, probe=probe)
    assert proof["native_sha"] == candidate["native"] and proof["first_ppo"]["ranks"]["900"][0] > 0
    until=time.monotonic()+240
    while time.monotonic()<until:
        try:
            count = mappings(probe=probe)
            if count["pid"]==actual["pid"] and count["both_mapped"] == count["seen"] == 240:
                break
        except (OSError,RuntimeError,ValueError,subprocess.SubprocessError):
            pass
        time.sleep(4)
    else:
        raise RuntimeError("The verified simulator and RitsuLib are not mapped by all 240 native engines")
    assert count["native"] == candidate["native"] and count["ritsu"] == check["probe"]["ritsu"]
    proof.update(native_mappings=count, config_sha=actual["config_sha"], shape=actual["shape"])
    prof = dict(before["profile"], package=candidate["package"], release_field=candidate["bundle"], native=candidate["native"],
                config_sha256=candidate["config_sha"], first_ppo=proof["first_ppo"]["version"], selection_time=time.time(),
                lesson_enabled=True)
    m.record("active-collector", prof)
    owner = read(c / "campaign-ownership.json")
    registered = owner["colab"][m.name]
    assert registered["rank"] == 900 and registered["release"] in (source_release, candidate["bundle"])
    registered["release"] = candidate["bundle"]
    m.save(c/"campaign-ownership.json", owner)
    write_receipt("tpu-admission", proof)


def manage(receipts, candidate, validate, write_receipt, *, returning_from=None, after_admission=None, on_failure=None):
    lock = (receipts/"tpu-roll.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    admitted = (receipts/"tpu-admission.json").is_file()
    if admitted and after_admission is None:
        return
    marker = direct/"maintenance"
    owner = "forestcraft-" + receipts.name
    def take_management():
        if marker.is_file():
            assert marker.read_text().strip() == owner
        else:
            with marker.open("x") as output:
                output.write(owner+"\n")
        management()
    def running_candidate():
        if (not direct_data_only(c,m.name) or not (receipts/"tpu-cut.json").is_file()
                or not (receipts/"tpu-preflight.json").is_file()):
            return None
        if marker.is_file():
            assert marker.read_text().strip()==owner
            marker.unlink()
        # A retry after a guest telemetry timeout can use the existing data channel.
        # Only a missing or different collector calls for a workload handoff.
        actual=current(probe=m.inspect_direct)
        cut=read(receipts/"tpu-cut.json")
        if actual["entry"] and (actual["pid"],actual["release"])==(cut["pid"],candidate["bundle"]):
            return actual
        return None
    if not admitted:
        live=running_candidate()
        if live is not None:
            before=read(receipts/"tpu-incumbent.json")
            check=read(receipts/"tpu-preflight.json")
            source_release=returning_from["bundle"] if returning_from is not None else candidate["parent"]
            assert check["bundle"]==candidate["bundle"] and live["boot"]==before["actual"]["boot"]
            assert before["actual"]["release"]==source_release and live["config_name"]==candidate["config_member"]
            admit(receipts,candidate,check,write_receipt,live,source_release,before,read(receipts/"tpu-cut.json"),m.inspect_direct)
            admitted=True
            if after_admission is None:return
    try:
        take_management()
        if not admitted:
            roll(receipts, candidate, validate(), write_receipt, returning_from)
        if after_admission is not None:
            take_management()
            actual = current()
            assert actual["entry"] and actual["release"] == candidate["bundle"] and actual["config_sha"] == candidate["config_sha"]
            after_admission()
    except BaseException:
        # If the tested launcher exits before exec, restore the previously verified collector.
        # A running collector remains available to complete any delayed proof.
        source = receipts/"tpu-incumbent.json"
        if source.is_file() and (receipts/"tpu-drained.json").is_file():
            prior = read(source)
            if direct_data_only(c,m.name) and (receipts/"tpu-cut.json").is_file():
                live=current(probe=m.inspect_direct)
            else:
                take_management()
                live=current()
            if not live["entry"] and live["boot"] == prior["actual"]["boot"]:
                take_management()
                live=current()
                if not live["entry"] and live["boot"]==prior["actual"]["boot"]:
                    established = pipeline.activate(prior["actual"]["shape"], prior["profile"]["package"])
                    write_receipt("tpu-recovered-source", established)
        if on_failure is not None:
            on_failure()
        raise
    finally:
        if marker.is_file() and marker.read_text().strip() == owner:
            marker.unlink()


def main():
    checks()
    manage(w, read(w/"tpu-release.json"), lambda: one("tpu"), record)


if __name__ == "__main__":
    main()
