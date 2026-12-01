"""Stage only the G4 learner revision, then resume at an externally verified commit."""
import fcntl
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

from release_cut import here, t, p, out, pred, origin, root, run, read, save, sha, record
sys.path.insert(0, str(p))
import primary_roll as previous
from stage_puppets import CALAMITY, GLADE, overlay, g4, m
from verify_primary import check_eval, freeze_kit

spec = read(here/"g4-release.json")
c = t.parent
assert spec["previous_primary"] == spec["parent"] == origin["release"] == pred["bundle"]
assert spec["native"] == origin["native"] and spec["previous_config"] == origin["config_sha"]


def call(body, payload=b"", timeout=70, **params):
    setup = """
work=b/'throughput5000'/handoff_name
work.mkdir(mode=0o700,exist_ok=True)
def value(path):return json.loads(path.read_text())
def atom(path,doc):
 tmp=path.with_suffix('.incoming');tmp.write_text(json.dumps(doc,indent=2));tmp.replace(path)
"""
    return json.loads(m.remote(m.leader, g4.remote_program(setup+body, handoff_name=here.name+"-handoff", **params), payload, timeout=timeout))


def stage():
    for role in ("g4", "public"):
        assert read(here/(role+"-suite.json"))["bundle"] == spec["bundle"]
    assert read(here/"smoke.json")["prefix_rows"] > 0
    before = read(p/"g4-preflight.json")["probe"]
    if (here/"g4-preflight.json").exists():
        receipt = read(here/"g4-preflight.json")
        assert receipt["bundle"] == spec["bundle"] and receipt["probe"] == before
        return
    folder = Path(spec["directory"])
    image = folder/"extracted"
    evidence = {"native_probe.py":t/"glade-lesson/native_probe.py",
                "probe_previews.py":t/"forest-training-mix/probe_previews.py", "probe_reward.py":t/"calamity-rewards/probe_reward.py",
                "probe_puppets.py":p/"probe.py", "puppet-cases.json":p/"cases.json", CALAMITY:image/CALAMITY,
                GLADE:image/GLADE,"manifest.json":folder/"manifest.json","file-hashes.json":folder/"file-hashes.json"}
    evidence.update({name:image/name for name in spec["changed"]})
    files = {k:f.read_bytes() for k,f in evidence.items()}
    plan = dict(role="g4", native=spec["native"], old_native=pred["native"], ritsu=before["ritsu"], boot=origin["boot"],
                pid=origin["pid"], stage=spec["runtime_stage"], source_stage=origin["stage"], parent=pred["bundle"],
                file_count=spec["files"], changes=spec["changed"], bundle=spec["bundle"], preview_expected=before["previews"],
                reward_fixture=CALAMITY, reward_expected=before["calamity"], puppet_cases=before["puppets"],
                payload={k:hashlib.sha256(v).hexdigest() for k,v in files.items()})
    probe = g4.remote_program((t/"glade-lesson/stage_guest.py").read_text(), plan=plan)
    receipt = json.loads(m.remote(m.leader, probe, overlay(files), timeout=330))
    assert receipt["source_pid"] == origin["pid"] and receipt["bundle"] == spec["bundle"] and receipt["probe"] == before
    record("g4-preflight", receipt)


def prepare(config_changes=None, *, use_configured_cuda=False, observer_revision=None):
    # The checkpoint gate checks the entire configuration against this release's declared changes.
    if config_changes is None:
        config_changes = {"macro_release_at_cut": True}
    gate = (p/"primary_guest.py").read_text()
    guard = "read(next_cfg)==dict(cfg,total_steps=plan[\"next_cap\"])"
    assert gate.count(guard) == 1
    gate = gate.replace(guard, "read(next_cfg)==dict(cfg,**"+repr(config_changes)+")")
    if use_configured_cuda:
        line = ' next_profile["config_sha256"]=plan["next_cfg_sha"]'
        assert gate.count(line) == 1
        gate = gate.replace(line, line+'\n assert next_profile["argv"][-2:]==["--learner-device","cuda:0"] and cfg["learner_device"]=="cuda"\n del next_profile["argv"][-2:]')
    if observer_revision:
        verify_pair = 'sha(src/"ppo-audit.py")==sha(dst/"ppo-audit.py")'
        assert gate.count(verify_pair) == 1
        gate = gate.replace(verify_pair, '(sha(src/"ppo-audit.py"),sha(dst/"ppo-audit.py"))==(plan["old_observer"],plan["new_observer"])')
    compile(gate, "primary_guest.py", "exec")
    files = {"primary_guest.py":gate.encode(), "resource_guard.py":(t/"lycoris-rewards/resource_guard.py").read_bytes()}
    if observer_revision:
        assert observer_revision["release"]==spec["bundle"] and sha(here/"outcome-ppo-audit.py")==observer_revision["candidate"]
        files["outcome-ppo-audit.py"]=(here/"outcome-ppo-audit.py").read_bytes()
    cfg_src = Path(spec["directory"])/"extracted"/spec["config_member"]
    cfg_copy = c/"recover-primary/configurations"/(spec["config_sha"]+".json")
    if not cfg_copy.exists():
        tmp = cfg_copy.with_suffix(".pending")
        tmp.write_bytes(cfg_src.read_bytes())
        tmp.replace(cfg_copy)
    assert sha(cfg_copy) == spec["config_sha"]
    desc = call("""
import io,psutil,tarfile
assert boot==old['boot']
p=psutil.Process(old['pid']);assert p.pid==int((b/'forestcraft-job.pid').read_text())==os.getpgid(p.pid)==os.getsid(p.pid)
src=b/old['stage'];dst=b/spec['runtime_stage'];args=p.cmdline()
entry=next(a for a in args if a.endswith('/train_defect.py'))
assert entry==str(src/'release/game-v0.114.0/python/train_defect.py')
cfg=Path(args[args.index('--config')+1]);future=dst/'release'/spec['config_member']
assert cfg==b/'memory-update/train-config.json' and sha(cfg)==old['config_sha'] and sha(future)==spec['config_sha']
assert value(future)==dict(value(cfg),**cfg_changes) and value(cfg)['total_steps']==old['cap']
assert sha(b/'recovery/profile.json')==old['profile_sha'] and psutil.virtual_memory().available>8*2**30
assert value(dst/'manifest.json')['previous_primary']==value(src/'manifest.json')['bundle']==old['release']
with tarfile.open(fileobj=io.BytesIO(sys.stdin.buffer.read())) as arc:
 assert set(arc.getnames())==digests.keys()
 for name,digest in digests.items():
  buf=arc.extractfile(name).read();assert hashlib.sha256(buf).hexdigest()==digest;compile(buf,name,'exec')
  path=work/name
  if path.is_file():assert sha(path)==digest
  else:path.write_bytes(buf)
plan=dict(boot=boot,source_pid=p.pid,source_birth=p.create_time(),entry=entry,previous=old['stage'],previous_sha=old['release'],
 stage=spec['runtime_stage'],bundle=spec['bundle'],native=spec['native'],file_count=spec['files'],worlds=old['worlds'],
 recycle_mib=old['recycle_mib'],source_recycle_mib=old['recycle_mib'],source_profile_sha=old['profile_sha'],
 cfg_sha=old['config_sha'],next_cfg_sha=spec['config_sha'],config_member=spec['config_member'],cap=old['cap'],next_cap=spec['next_cap'])
if observer_pins:
 before,after=observer_pins
 assert src!=dst and sha(src/'ppo-audit.py')==before and sha(dst/'ppo-audit.py') in (before,after)
 assert sha(work/'outcome-ppo-audit.py')==after
 observer=dst/'ppo-audit.py'
 if sha(observer)!=after:
  temp=observer.with_suffix('.prepared');temp.write_bytes((work/'outcome-ppo-audit.py').read_bytes());temp.replace(observer)
 assert sha(observer)==after
 plan.update(old_observer=before,new_observer=after)
path=work/'plan.json'
if path.exists():assert value(path)==plan
else:atom(path,plan)
print(json.dumps(plan))
""", overlay(files), old=origin, cfg_changes=config_changes,
                observer_pins=[observer_revision["parent"],observer_revision["candidate"]] if observer_revision else None, spec={k:spec[k] for k in ("config_member","runtime_stage","bundle","native","files","next_cap","config_sha")},
                digests={k:hashlib.sha256(v).hexdigest() for k,v in files.items()})
    record("g4-plan", desc)


def activate():
    ctl = previous.primary
    if not (here/"g4-plan.json").is_file():
        prepare()
    current = ctl.get("started.json", call)
    if current["error"]:
        raise RuntimeError(str(current["error"]))
    if current["result"]:
        started = current["result"]
    else:
        assert spec["next_cap"] == previous.spec["next_cap"] == origin["cap"]
        funding = previous.funding(read(run/"status.json")["total_steps"])
        record("funding", funding)
        if not ctl.get("fenced.json", call)["result"]:
            record("g4-gate-process", ctl.gate(call))
        proof = ctl.wait_for("fenced.json",1560,call)
        record("g4-fenced", proof)
        if (here/"g4-fenced-local.json").is_file():
            pin = read(here/"g4-fenced-local.json")
        else:
            pin = ctl.backup(proof,here,spec["runtime_stage"],record)
        assert all(proof[k] == pin[k] for k in ("sha","version","total_steps","course"))
        if time.time()-funding["official"]["time"] > 180:
            record("funding-at-checkpoint", previous.funding(proof["total_steps"]))
        call("assert value(work/'fenced.json')['sha']==pin['sha'] and not (work/'gate-error.json').exists();atom(work/'permit.json',pin);print(json.dumps(True))", pin=pin)
        started = ctl.wait_for("started.json",200,call)
    assert started["release"] == spec["bundle"] and started["config_sha"] == spec["config_sha"] and started["cap"] == origin["cap"]
    record("g4-started", started)
    return started


def verify(start):
    profile = m.remote(m.leader, g4.remote_program("sys.stdout.buffer.write((b/'recovery/profile.json').read_bytes())"))
    assert hashlib.sha256(profile).hexdigest() == start["profile_sha"] and json.loads(profile)["config_sha256"] == spec["config_sha"]
    dest = c/"recover-primary"/("profile-"+spec["package"]+".json")
    tmp = dest.with_suffix(".incoming")
    tmp.write_bytes(profile)
    tmp.replace(dest)
    if not (here/"g4-admission.json").exists():
        for _ in range(85):
            try:
                live = m.native(2**31, node=m.leader)
                if live["pid"] == start["pid"] and live["native"]:
                    break
            except (OSError, RuntimeError, subprocess.SubprocessError):
                pass
            time.sleep(3)
        else:
            raise RuntimeError("The resumed learner did not reach its training entry")
        record("g4-guard", previous.primary.monitor(start,call))
        previous.primary.admit(start,spec,lambda d:record("g4-admission",d))
        subprocess.run(["systemctl","--user","restart","forestcraft-colab-monitor.service"],check=True,timeout=55)
    sys.path.insert(0,str(root/"tools/colab"))
    from sync_forestcraft import sync_once
    forced = False
    while not all((here/(name+".json")).is_file() for name in ("g4-first-eval","g4-cold-restore")):
        if not (here/"g4-first-eval.json").is_file():
            check_eval(start,record)
        if not (here/"g4-cold-restore.json").is_file():
            generation = read(run.parent/".forestcraft_recovery/current/recovery.json")
            if generation["runtime_release"] == start["release"] and generation["version"] >= start["version"]+5:
                freeze_kit(start,here,spec["files"],record)
            elif not forced and read(run/"status.json")["version"] >= start["version"]+8:
                sync_once(m.leader,run,force=True,control_socket=c/(m.leader+".sock"))
                subprocess.run([sys.executable,str(c/"freeze-recovery.py")],check=True,timeout=180)
                forced = True
        time.sleep(12)
    subprocess.run([sys.executable,str(t/"tpu-v6e1/update-accepted-modules.py")],check=True,timeout=140)


def main():
    with (here/"primary.lock").open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX|fcntl.LOCK_NB)
        while not all((here/(n+".json")).is_file() for n in ("g4-suite","public-suite","smoke")):
            if read(run/"archetypes_state.json")["mastered"]:
                return
            time.sleep(15)
        stage()
        if sys.argv[-1] == "stage":
            return
        while not (p/"terminal-intake-1200.json").is_file():
            if read(run/"archetypes_state.json")["mastered"]:
                return
            time.sleep(20)
        if read(run/"archetypes_state.json")["mastered"]:
            return
        baseline = read(p/"terminal-intake-1200.json")
        assert baseline["release"] == origin["release"] and read(p/"field-throughput.json")["pid"] == origin["pid"]
        if (here/"g4-started.json").is_file():
            started = read(here/"g4-started.json")
        else:
            started = activate()
        verify(started)


if __name__ == "__main__":
    main()
