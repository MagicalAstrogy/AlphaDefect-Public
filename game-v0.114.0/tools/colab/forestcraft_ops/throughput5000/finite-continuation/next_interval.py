"""Continue the current G4 run after its natural sample limit, within the live CU balance."""
import argparse
import fcntl
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
import time

from package_limit import here,t,m,run,public,incumbent,build,verify,work_dir,native_path
sys.path.insert(0,str(t/"step-continuation"))
import advance
from stage_continuation import g4,overlay
import verify_primary


def estimate(start):
    # Use real completed updates, including observed wall time between them.
    rows=[]
    with (run/"log.jsonl").open("rb") as stream:
        for line in stream:
            if line.endswith(b"\n"):
                r=json.loads(line)
                if r["version"]>start["version"]:
                    rows.append((r["time"],r["total_steps"],r["epochs"]>0 and not r["nan_skipped"]))
    end=rows[-1][0]
    rates=[]
    for width in (1800,3600):
        indices=[i for i,v in enumerate(rows) if v[0]<=end-width]
        if indices:
            i=indices[-1]
        else:
            i=0
        elapsed=end-rows[i][0];assert elapsed>0
        steps=sum(b[1]-a[1] for a,b in zip(rows[i:],rows[i+1:]) if b[2])
        assert steps>0
        rates.append(dict(seconds=elapsed,steps=steps,sps=steps/elapsed))
    unit_rate=m.live_rates()
    assert unit_rate["count"]>=1 and unit_rate["rate"]>0 and time.time()-unit_rate["time"]<180
    rate=min(q["sps"] for q in rates)
    # Reserve the measured equivalent of the last same-host checkpoint handoff, then budget the next interval.
    start_gap=public/"arrow-release/field-restart.json"
    transition=m.read(start_gap)["seconds"]
    seconds=unit_rate["balance"]/unit_rate["rate"]*3600-transition
    capacity=min(200_000_000,math.floor(max(0,seconds)*rate*.95))
    return dict(official=unit_rate,windows=rates,rate=rate,restart_seconds=transition,affordable_steps=capacity,at=time.time())


def registrar(start,limit):
    work=work_dir(start,limit)
    report=public/f"continuation-{start['cap']}-{start['release'][:8]}-{limit}"
    def write(name,data):
        m.save(work/(name+".json"),data);m.save(report/(name+".json"),data)
    return work,write


def transport(start,spec):
    common="""
assert Path('/proc/self/cgroup').read_text().strip()=='0::/' and Path('/proc/sys/kernel/random/boot_id').read_text().strip()==expected_boot
src=b/source_stage;dst=b/target_stage;control=b/'throughput5000'/control_name
control.mkdir(mode=0o700,parents=True,exist_ok=True);work=control
def read(p):return json.loads(p.read_text())
def put(p,v):
 temp=p.with_suffix('.incoming');temp.write_text(json.dumps(v,ensure_ascii=False,indent=2));os.replace(temp,p)
value=read
atom=put
"""
    def invoke(body,data=b"",timeout=85,**kwargs):
        program=g4.remote_program(common+body,expected_boot=start["boot"],source_stage=start["stage"],
                  target_stage=spec["runtime_stage"],control_name="limit-"+spec["bundle"][:12],**kwargs)
        return json.loads(m.remote(m.leader,program,data,timeout=timeout))
    return invoke


def stage(start,spec,invoke):
    folder=Path(spec["directory"]);key=spec["config_member"]
    parts={n:(folder/n).read_bytes() for n in ("manifest.json","file-hashes.json")}
    parts.update({name:(folder/"extracted"/name).read_bytes() for name in spec["changed"]})
    parts["resource_guard.py"]=(t/"lycoris-rewards/resource_guard.py").read_bytes()
    revision_file=t/"shadowverse-bosses/observer-revision.json"
    revision=m.read(revision_file) if revision_file.is_file() else {}
    if revision.get("parent_release")==start["release"]:
        parts["ppo-audit.py"]=(revision_file.parent/revision["filename"]).read_bytes()
        assert hashlib.sha256(parts["ppo-audit.py"]).hexdigest()==revision["candidate"] and revision["rows"]>0
    else:
        revision={}
    helper=(t/"glade-lesson/stage_guest.py").read_text().split("def main(plan):")[0]
    body=helper+"""
assert int((b/'forestcraft-job.pid').read_text())==old['pid']
assert read(src/'manifest.json')['bundle']==old['release'] and sha(b/'recovery/profile.json')==old['profile_sha']
assert sha(b/'memory-update/train-config.json')==old['config_sha']
with tarfile.open(fileobj=sys.stdin.buffer,mode='r|gz') as arc:files={v.name:arc.extractfile(v).read() for v in arc if v.isfile()}
assert {k:hashlib.sha256(v).hexdigest() for k,v in files.items()}==digests
index=json.loads(files['file-hashes.json']);before=read(src/'file-hashes.json')
assert set(index)==set(before) and {k for k in index if index[k]!=before[k]}==set(changes)
assert all(index[k][0]==h and hashlib.sha256(files[k]).hexdigest()==h for k,h in changes.items())
assert index[member][0]==cfgsha and index[exe][0]==old['native']
cfg=read(src/'release'/member);candidate=json.loads(files[member])
assert cfg['total_steps']==old['cap'] and candidate==dict(cfg,total_steps=limit)
manifest=json.loads(files['manifest.json']);assert manifest['bundle']==new and manifest['previous_primary']==old['release']
stage_tree(src/'release',dst/'release',index,changes,files)
for n in ('manifest.json','file-hashes.json'):install_file(dst/n,files[n])
observer=dst/'ppo-audit.py'
if revision:
 assert sha(src/'ppo-audit.py')==revision['parent'] and hashlib.sha256(files['ppo-audit.py']).hexdigest()==revision['candidate']
 if observer.exists():assert sha(observer) in (revision['parent'],revision['candidate'])
 if not observer.exists() or sha(observer)!=revision['candidate']:
  tmp=observer.with_suffix('.revision');tmp.write_bytes(files['ppo-audit.py']);os.replace(tmp,observer)
else:install_file(observer,(src/'ppo-audit.py').read_bytes())
install_file(control/'resource_guard.py',files['resource_guard.py'])
result=dict(boot=expected_boot,previous=old['release'],release=new,source_pid=old['pid'],native=sha(dst/'release'/exe),
            files=len(index),changed=member,changed_members=changes,cfg_sha=cfgsha,cap=limit,observer_sha=sha(observer),at=time.time())
put(dst/'staged.json',result);print(json.dumps(result))
"""
    q=invoke(body,overlay(parts),timeout=150,old=start,new=spec["bundle"],member=key,cfgsha=spec["config_sha"],
             limit=spec["next_cap"],exe=native_path,revision=revision,changes=spec["changed"],digests={k:hashlib.sha256(v).hexdigest() for k,v in parts.items()})
    assert q["release"]==spec["bundle"] and q["native"]==start["native"] and q["files"]==spec["files"]
    return q


def preserve_profile(start,spec):
    path=Path(spec["directory"])/"extracted"/spec["config_member"]
    local=m.c/"recover-primary"
    cfg=local/"configurations"/(spec["config_sha"]+".json")
    if not cfg.exists():
        tmp=cfg.with_suffix(".new");tmp.write_bytes(path.read_bytes());tmp.replace(cfg)
    assert m.sha(cfg)==spec["config_sha"]
    if start is None:return
    data=m.remote(m.leader,g4.remote_program("sys.stdout.buffer.write((b/'recovery/profile.json').read_bytes())"))
    assert hashlib.sha256(data).hexdigest()==start["profile_sha"] and json.loads(data)["config_sha256"]==spec["config_sha"]
    target=local/("profile-"+spec["package"]+".json")
    tmp=target.with_suffix(".pending");tmp.write_bytes(data);tmp.replace(target)


def switch(start,spec,work,write):
    invoke=transport(start,spec)
    if not (work/"staged.json").exists():
        write("staged",stage(start,spec,invoke))
    preserve_profile(None,spec)
    legacy=dict(prior_cap=spec["prior_cap"],next_cap=spec["next_cap"],previous_config=spec["previous_config"],
                config_sha=spec["config_sha"],config_path=spec["config_member"],native=spec["native"],
                release=spec["bundle"],total_files=spec["files"])
    while True:
        state=advance.resolved_checkpoint(start,legacy,invoke=invoke)
        if state["state"]=="mastered":return
        if state["state"]=="started":
            new=state["record"];break
        if state["state"]=="stopped-before-limit":raise RuntimeError("The canonical learner stopped before its sample limit")
        if state["state"] in ("running","finishing"):
            time.sleep(18);continue
        assert state["state"]=="checkpoint"
        proof=state["record"]
        assert proof["source"]==start["release"] and proof["steps"]>=start["cap"]
        write("natural-limit",proof)
        idx=m.read(work/"backup.json") if (work/"backup.json").exists() else advance.backup(proof,work,write)
        assert idx["checkpoint_sha256"]==proof["sha"] and m.sha(work/"source-generation/state.tar")==idx["state_sha256"]
        cost=estimate(start)
        projected_seconds=(spec["next_cap"]-proof["steps"])/cost["rate"]+cost["restart_seconds"]
        if projected_seconds/3600*cost["official"]["rate"]>=cost["official"]["balance"]:
            write("funding-changed",cost)
            return "resize"
        advance.funds(proof,legacy,write,measured_sps=cost["rate"])
        new=advance.launch(proof,legacy,idx,invoke=invoke)
        if new.get("wait_sampler"):time.sleep(4);continue
        break
    assert new["cap"]==spec["next_cap"] and new["recycle_mib"]==start["recycle_mib"] and new["native"]==spec["native"]
    new=dict(new,config_sha=spec["config_sha"],write_ahead=start["write_ahead"])
    write("g4-started",new);preserve_profile(new,spec)
    return new


def accept(new,spec,work,write,invoke):
    if not (work/"g4-admission.json").exists():
        limit=time.monotonic()+180
        while True:
            try:
                state=m.native(2**31,node=m.leader)
                if state["pid"]==new["pid"] and state["native"]:break
            except (OSError,RuntimeError,ValueError,subprocess.SubprocessError):
                pass
            if time.monotonic()>=limit:raise RuntimeError("The continued learner did not start")
            time.sleep(3)
        write("guard",advance.primary.monitor(new,invoke))
        advance.primary.admit(new,spec,lambda q:write("g4-admission",q))
        subprocess.run(["systemctl","--user","restart","forestcraft-colab-monitor"],check=True,timeout=50)
    restored=False
    while not all((work/(k+".json")).is_file() for k in ("g4-cold-restore","g4-first-eval")):
        if not (work/"g4-first-eval.json").exists():verify_primary.check_eval(new,write)
        if not (work/"g4-cold-restore.json").exists():
            ver=m.read(run.parent/".forestcraft_recovery/current/recovery.json")
            if ver["runtime_release"]==spec["bundle"] and ver["version"]>=new["version"]+5:
                verify_primary.freeze_kit(new,work,spec["files"],write)
            elif not restored and m.read(run/"status.json")["version"]>=new["version"]+12:
                subprocess.run([sys.executable,str(m.root/"tools/colab/sync_forestcraft.py"),"--session",m.leader,"--out",str(run),
                                "--force-checkpoint","--control-socket",str(m.c/(m.leader+".sock"))],check=True,timeout=260)
                subprocess.run([sys.executable,str(m.c/"freeze-recovery.py")],check=True,timeout=200)
                restored=True
        if m.read(run/"archetypes_state.json")["mastered"]:return
        time.sleep(20)
    subprocess.run([sys.executable,str(t/"tpu-v6e1/update-accepted-modules.py")],check=True,timeout=180)
    if not (work/"field-throughput.json").exists():
        # Steady-state throughput is an independent measurement. Its threshold can take
        # longer than the next finite training interval, particularly on a cross-region pair.
        name="forestcraft-interval-field-"+str(new["pid"])
        if subprocess.run(["systemctl","--user","is-active","--quiet",name]).returncode:
            subprocess.run(["systemd-run","--user","--collect","--unit="+name,
                "-p","StandardOutput=append:"+str(work/"field.log"),"-p","StandardError=inherit",
                sys.executable,"-u",str(Path(__file__).resolve()),str(spec["prior_cap"]),"--field",str(work)],check=True)


def supervise(cap):
    with (here/f"limit-{cap}.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        # A completed remote launch survives a lost workstation acknowledgement.
        for path in sorted(here.glob("from-*/incumbent.json"),key=lambda f:f.stat().st_mtime,reverse=True):
            work=path.parent;spec=m.read(work/"g4-release.json")
            if spec["prior_cap"]!=cap:continue
            old=m.read(path)
            current=m.current_learner()
            if old["boot"]!=current["boot"]:continue
            if old["pid"]!=current["pid"] and not (work/"g4-started.json").is_file():continue
            work,write=registrar(old,spec["next_cap"]);invoke=transport(old,spec)
            if (work/"g4-started.json").exists():
                new=m.read(work/"g4-started.json");write("g4-started",new)
                if all((work/(name+".json")).exists() for name in ("g4-admission","g4-first-eval","g4-cold-restore")):return
                preserve_profile(new,spec);accept(new,spec,work,write,invoke);return
            if not (work/"staged.json").exists():continue
            remote=invoke("f=control/'started.json';print(f.read_text() if f.exists() else 'null')")
            if remote or (m.current_learner()["pid"]==old["pid"] and not (work/"funding-changed.json").exists()):
                new=switch(old,spec,work,write)
                if new=="resize":continue
                if new:accept(new,spec,work,write,invoke)
                return
        while not m.read(run/"archetypes_state.json")["mastered"]:
            st=m.read(run/"status.json")
            if st["total_steps"]<cap-2_500_000:
                time.sleep(45);continue
            old,previous=incumbent()
            if old["cap"]>cap:return
            assert old["cap"]==cap and old["pid"]==st["pid"] and old["worlds"]==240 and old["cores"]==2
            budget=estimate(old)
            if budget["affordable_steps"]<m.read(run/"config.json")["batch_steps"]:
                m.save(here/f"insufficient-funding-{cap}.json",budget)
                print("Current CU balance cannot fund another checkpoint handoff and PPO batch",flush=True)
                return
            # Round a partially funded cap down so ordinary usage between staging and launch fits.
            extra=budget["affordable_steps"]
            if extra<200_000_000 and extra>=1_000_000:extra=extra//1_000_000*1_000_000
            spec=build(old,previous,cap+extra)
            work,write=registrar(old,spec["next_cap"]);write("incumbent",old);write("g4-release",spec)
            write("packaged",verify(old,spec));write("funding-before-limit",budget)
            new=switch(old,spec,work,write)
            if new=="resize":continue
            if new:accept(new,spec,work,write,transport(old,spec))
            return


def follow(cap):
    # Leave the runtime lock free while the current paid interval is training.
    zone=t/"tpu-zone-replacement"
    with (zone/"runtime-handoff.lock").open("a") as fence:
        while not m.read(run/"archetypes_state.json")["mastered"]:
            current=m.current_learner()
            status=m.read(run/"status.json")
            if current["cap"]==cap and status["total_steps"]<cap-2_500_000:
                time.sleep(35)
                continue
            # A candidate already staged on a different boot owns its pending checkpoint transfer.
            # The replacement starts this same supervisor with its own management connection.
            fcntl.flock(fence,fcntl.LOCK_EX)
            try:
                staged=zone/"g4-staged.json"
                pending=m.read(staged)["source"] if staged.is_file() and not (zone/"routing-before-g4.json").is_file() else {}
                current=m.current_learner()
                retry=(pending.get("boot"),pending.get("pid"))==(current["boot"],current["pid"])
                if not retry:
                    supervise(cap)
                    active=m.current_learner()
                    # Mastery and insufficient funding both leave the current limit in place.
                    if active["cap"]<=cap:return
                    cap=active["cap"]
            finally:
                fcntl.flock(fence,fcntl.LOCK_UN)
            if retry:time.sleep(15)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("cap",type=int)
    mode=parser.add_mutually_exclusive_group()
    mode.add_argument("--inspect",action="store_true")
    mode.add_argument("--verify-stage",action="store_true")
    mode.add_argument("--follow",action="store_true",help="Recheck the live CU balance at each subsequent finite limit")
    mode.add_argument("--field",type=Path,help="Measure the already accepted learner's throughput")
    args=parser.parse_args()
    if args.inspect or args.verify_stage:
        start,_=incumbent()
        assert start["cap"]==args.cap
        if args.inspect:print(json.dumps(estimate(start)))
        else:
            start,previous=incumbent();spec=build(start,previous,args.cap+200_000_000)
            verified=verify(start,spec);invoke=transport(start,spec)
            q=stage(start,spec,invoke)
            state=advance.resolved_checkpoint(start,dict(prior_cap=start["cap"]),invoke=invoke)
            assert state["state"]=="running" and state["steps"]<args.cap
            receipt=dict(verified=verified,physical=q,canonical=state,at=time.time())
            m.save(work_dir(start,spec["next_cap"])/"physical-preview.json",receipt)
            m.save(public/"finite-continuation/physical-preview.json",receipt)
            print(json.dumps(dict(files=q["files"],candidate=spec["bundle"],canonical_pid=start["pid"],canonical_version=state["version"])))
    elif args.field:
        old=m.read(args.field/"incumbent.json")
        new=m.read(args.field/"g4-started.json")
        work,write=registrar(old,new["cap"])
        assert old["cap"]==args.cap and work.resolve()==args.field.resolve()
        sys.path.insert(0,str(t/"checkpoint-io"))
        import field
        gap_path=public/"shadowverse-bosses/initial-training-summary.json"
        gap=m.read(gap_path) if gap_path.is_file() else None
        if gap and (gap["pid"],gap["successor_pid"],gap["restored_at_natural_limit"])!=(old["pid"],new["pid"],new["sha"]):
            gap=None
        field.main(work,write,board_limit_bytes=19_000_000_000,previous_rank_gap=gap)
    elif args.follow:follow(args.cap)
    else:supervise(args.cap)
