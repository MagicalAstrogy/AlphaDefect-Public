"""Restore this GCE sampler's measured application-only weight channel and compare fresh PPO intake."""
import contextlib
import datetime
import fcntl
import hashlib
import importlib
import json
from pathlib import Path
import signal
import statistics
import subprocess
import sys
import time

here=Path(__file__).resolve().parent
t=here.parent
sys.path[:0]=[str(t/"tpu-v6e1"),str(t/"checkpoint-io")]
m=importlib.import_module("tpu-control")
x=importlib.import_module("gce-own-weights")
guard=importlib.import_module("retain-gce-own")
import field

run=field.run
public=run/"performance_5000/gce-weight-restoration"
capacity=t/"tpu-capacity"
zone=t/"tpu-zone-replacement"
pre=m.read(here/"preflight.json")
learner=pre["learner"]
donor=pre["collector"]
budget=m.read(m.c/"gce-west4/budget.json")
limit=int(datetime.datetime.fromisoformat(budget["termination_utc"]).timestamp())
x.prof=dict(boot=learner["boot"])
x.marker="forestcraft-own-weights-"+learner["boot"].split("-")[0]


def record(name,data):
    for path in (here,public):
        m.save(path/(name+".json"),data)
    return data


def active():
    owner=m.read(m.c/"campaign-ownership.json")
    source=owner.get("learner_session")
    gce=m.read(m.c/"gce-west4/created.json")
    return (source==m.leader and owner["colab"][source]["boot"]==learner["boot"] and
            owner.get("gce",{}).get("id")==gce["id"] and owner["gce"]["zone"]==gce["zone"]
            and not m.read(run/"archetypes_state.json")["mastered"] and time.time()<limit)


def migrating():
    return (zone/"matched-g4.json").is_file() and not (zone/"same-zone-direct-measured.json").is_file()


def status():
    row=x.gce.status()
    assert row["pid"]==donor["pid"] and row["config_sha"]==donor["config"]
    return row["status"]


def radio_window(name,when,start=None):
    path=here/(name+".json")
    if path.is_file():
        return m.read(path)
    while active() and not migrating():
        if m.read(run/"status.json")["time"]<when+600:
            time.sleep(16);continue
        stamps={r["version"]:r["time"] for r in field.records(run/"log.jsonl")
                if r["time"]>=when-10}
        lo=start if start is not None else next((k for k,v in stamps.items() if v>=when),None)
        if lo in stamps:
            end=next((k for k,v in stamps.items() if v>=stamps[lo]+600),None)
            if end is not None:
                try:
                    result=field.measure(name,lo+1,end,here,record)
                except (AssertionError,KeyError,ValueError,FileNotFoundError):
                    time.sleep(12);continue
                assert len(result["learners"])==1 and result["learners"][0]["pid"]==learner["pid"]
                return result
        time.sleep(12)
    return None


def local_installs(window):
    rows=[]
    with (run/"collectors/gce-europe-west4/history.jsonl").open() as stream:
        for line in stream:
            if line.endswith("\n"):
                row=json.loads(line)
                if row.get("pid")==donor["pid"] and window["start"]<=row["observed_at"]<=window["end"]:
                    rows.append(row)
    stamps={s["version"]:s for row in rows if (s:=row.get("status")) and
            s.get("weights_t") and window["start"]<=s["weights_t"]<=window["end"]}
    elapsed=rows[-1]["observed_at"]-rows[0]["observed_at"] if len(rows)>1 else 0
    return dict(observations=len(rows),versions=sorted(stamps),
        median_weight_s=statistics.median(v["weight_transfer_s"] for v in stamps.values()) if stamps else None,
        routes=sorted({(v["weight_route"],v["weight_port"]) for v in stamps.values()}),
        tx_gib_h=(rows[-1]["tx_bytes"]-rows[0]["tx_bytes"])*3600/(2**30*elapsed) if elapsed else None)


VERSION_READER="""
import pickletools,zipfile
def version_of(file):
    with zipfile.ZipFile(file) as archive:
        key=next(k for k in archive.namelist() if k.endswith('/data.pkl'))
        ops=iter(pickletools.genops(archive.read(key)))
        next(rec for rec in ops if rec[1]=='version')
        return next(arg for op,arg,_ in ops if op.name in ('BININT','BININT1','BININT2'))
"""


def installed_digest(route="direct",port=47324,cut=None):
    latest=x.gce.node(x.gce.inspect_code+VERSION_READER+"""
p=process();assert p['pid']==expected_pid and p['config_sha']==config
file=Path('/dev/shm/sts2rl_remote.pt')
for attempt in range(65):
    q=json.loads((Path(p['run_dir'])/'collector.json').read_bytes())
    if q.get('connected') and q.get('weight_route')==route and q.get('weight_port')==sample_port:
        with file.open('rb') as f:
            version=version_of(f)
            if version==q['version'] and version>cut:
                f.seek(0);digest=hashlib.file_digest(f,'sha256').hexdigest()
                print(json.dumps(dict(version=version,sha=digest,size=os.fstat(f.fileno()).st_size,weights_t=q['weights_t'],
                   wire=q['weight_wire_bytes'],transfer_s=q['weight_transfer_s'],codec=q['weight_codec'])));break
    time.sleep(.35)
else:print(json.dumps(None))
""",expected_pid=donor["pid"],config=donor["config"],route=route,sample_port=port,cut=m.read(here/"start.json")["cut"] if cut is None else cut)
    if latest is None:
        return None
    source=x.g4(VERSION_READER+"""
work=base/'throughput5000/weight-origin-recovery'
launch=json.loads((work/'source.json').read_bytes());pid=launch['pid'];proc=Path('/proc')/str(pid)
args=[os.fsdecode(v) for v in (proc/'cmdline').read_bytes().split(bytes(1)) if v]
assert launch['boot']==boot and launch['entry'] in args and args[args.index('--listen-port')+1]=='47325'
cache=Path(args[args.index('--cache-dir')+1])
assert cache.is_relative_to(base/'throughput5000')
match=None
for fd in (proc/'fd').iterdir():
    try:
        if not os.readlink(fd).startswith(str(cache)+'/'):continue
        with fd.open('rb') as f:
            if os.fstat(f.fileno()).st_size!=sample['size'] or version_of(f)!=sample['version']:continue
            f.seek(0);digest=hashlib.file_digest(f,'sha256').hexdigest()
            assert digest==sample['sha']
            match=dict(origin_pid=pid,version=sample['version'],sha=digest,bytes=sample['size'])
            break
    except (FileNotFoundError,zipfile.BadZipFile,StopIteration):continue
print(json.dumps(match))
""",sample=latest)
    return dict(receiver=latest,origin=source,at=time.time()) if source is not None else None


def certify():
    end=time.monotonic()+420
    while active() and not migrating() and time.monotonic()<end:
        try:
            cert=installed_digest()
        except (OSError,RuntimeError,ValueError,subprocess.SubprocessError):
            cert=None
        if cert:
            record("installed",cert);return cert
        time.sleep(3)
    raise RuntimeError("No installed GCE snapshot matched the live G4 origin during admission.")


def admit(cut):
    end=time.monotonic()+420
    while active() and not migrating() and time.monotonic()<end:
        try:
            report=m.native(cut+1,node=m.leader)
        except (RuntimeError,OSError,ValueError,subprocess.SubprocessError):
            time.sleep(5)
            continue
        assert report["pid"]==learner["pid"]
        first={}
        for row in report["records"]:
            if not row["epochs"] or row["skipped"] or row["rows"]!=sum(z[0] for z in row["ranks"].values()):
                continue
            for rank in ("500","501","502","900"):
                size,low,high=row["ranks"].get(rank,(0,-1,-1))
                if size and low>cut:
                    first.setdefault(rank,dict(version=row["version"],used=size,oldest=low,newest=high))
        if len(first)==4:
            z=status()
            if z.get("alive")==3 and z.get("connected") and z.get("weight_route")=="direct" and z.get("weight_port")==47324:
                return record("admission",dict(cut=cut,learner=learner["pid"],gce_pid=donor["pid"],
                       tpu_pid=m.read(capacity/"active.json")["pid"],first=first,at=time.time()))
        time.sleep(8)
    raise RuntimeError("The real PPO ranks did not pass direct admission.")


def verify_return():
    if not active() or migrating():
        return
    cut=m.native(2**31,node=m.leader)["version"]
    deadline=time.monotonic()+300
    while active() and not migrating() and time.monotonic()<deadline:
        try:
            st=status()
            if st.get("alive")==3 and st.get("weight_route")=="relay" and st.get("weight_port")==47321:
                ledger=m.native(cut+1,node=m.leader)
                confirmed={}
                for row in ledger["records"]:
                    if row["epochs"] and not row["skipped"]:
                        for rank,val in row["ranks"].items():
                            if rank in ("500","501","502") and val[0]>0 and val[1]>cut:
                                confirmed.setdefault(rank,dict(version=row["version"],used=val[0],min_policy=val[1]))
                if len(confirmed)==3:
                    return record("relay-restored",dict(cut=cut,rank_commits=confirmed,gce_pid=donor["pid"],at=time.time()))
        except (RuntimeError,OSError,ValueError,subprocess.SubprocessError):
            pass
        time.sleep(6)
    if active() and not migrating():
        raise RuntimeError("Waiting for all three GCE ranks on their original relay.")


def keep_link():
    """Renew only this source-bound application identity while both funded roles still exist."""
    while active() and not migrating():
        state=m.read(here/"gce-own-link-state.json")
        if time.time()>=state["until"]:
            return
        try:
            guard.start_guard();chan=x.start_link();assert chan["boot"]==learner["boot"]
            if time.time()>=state["until"]-1800 and state["until"]<limit:
                z=status()
                if z.get("alive")==3 and z.get("weight_port")==47324 and z.get("connected"):
                    guard.extend(state,limit,here,record)
        except (RuntimeError,OSError,ValueError,subprocess.SubprocessError) as exc:
            print("Weight route observation",type(exc).__name__,flush=True)
        time.sleep(40)


def main():
    with (here/"operation.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if (here/"cloud-cutover.json").is_file():return
        if (here/"closed.json").is_file():
            if not (here/"relay-restored.json").is_file():verify_return()
            return
        while not (capacity/"completed.json").is_file():
            if not active() or migrating():return
            time.sleep(12)
        if not active() or migrating():return
        shape=m.read(capacity/"active.json")
        anchor=here/"baseline-start.json"
        if not anchor.is_file():
            direct=Path(m.read(m.c/"active-direct-state.json")["directory"])
            while active() and not migrating():
                try:
                    link=m.read(direct/"serving.json")
                    live=m.read(direct/"active.json")
                    if (link["pair"]==live["pair"] and link["device"]["pid"]==shape["pid"]
                            and link["device"]["worlds"]==shape["worlds"] and link["first_ppo"]["ranks"]["900"][0]>0):
                        break
                except FileNotFoundError:
                    pass
                time.sleep(5)
            else:return
            record("baseline-start",dict(at=max(shape["accepted"]+180,link["connected"]),
                collector=shape["pid"],worlds=shape["worlds"],pair=link["pair"],direct_commit=link["first_ppo"]["version"]))
        baseline=radio_window("before",m.read(anchor)["at"])
        if not baseline:return
        services=local_installs(baseline)
        if not (here/"baseline-receiver.json").is_file():
            assert services["routes"]==[("relay",47321)] and services["observations"]>=4
            record("baseline-receiver",services)
        try:
            if not (here/"start.json").is_file():
                with (zone/"runtime-handoff.lock").open("a") as fence:
                    fcntl.flock(fence,fcntl.LOCK_EX)
                    if not active() or migrating():return
                    h=m.native(2**31,node=m.leader);assert h["pid"]==learner["pid"]
                    z=status();assert z["weight_port"]==47321 and z.get("alive")==3 and not z.get("restarts")
                    record("start",dict(cut=h["version"],at=time.time(),physical=pre["learner"]["boot"],
                        decision="Keep the direct weight path if GCE contributes more committed rows per second, the cluster improves, and receiver egress stays within its 2 GiB/h budget."))
            if not (here/"gce-own-weight-lease.json").exists():
                x.enroll(here,record,limit)
            guard.start_guard()
            channel=x.start_link();assert channel["boot"]==learner["boot"]
            if not (here/"channel.json").is_file():record("channel",channel)
            if not (here/"installed.json").is_file():certify()
            if not (here/"admission.json").is_file():
                current=m.native(2**31,node=m.leader);assert current["pid"]==learner["pid"]
                admit(current["version"])
            proof=m.read(here/"admission.json")
            last=None;windows=[]
            for i in range(1,4):
                stop=last["range"][1] if last else None
                w=radio_window("after-"+str(i),last["end"] if last else proof["at"]+120,stop)
                if not w:return
                stats=local_installs(w)
                record("receiver-"+str(i),stats)
                if stats["tx_gib_h"] is not None and stats["tx_gib_h"]>2:
                    record("budget-stop",stats);return
                windows.append(w);last=w
            seconds=sum(w["seconds"] for w in windows)
            group=sum(w["used"] for w in windows)/seconds
            gce=sum(w["contributions"]["GCE"]["used"] for w in windows)/seconds
            readings=[m.read(here/("receiver-"+str(i)+".json")) for i in range(1,4)]
            kept=(group>baseline["valid_sps"] and gce>baseline["contributions"]["GCE"]["sps"]
                  and all(w["hardware"]["board_peak_gib"]*2**30<19_000_000_000 and not w["skipped"] for w in windows)
                  and all(z["routes"]==[["direct",47324]] and z["tx_gib_h"] is not None and z["tx_gib_h"]<=2 for z in readings))
            record("comparison",dict(before_cluster=baseline["valid_sps"],before_gce=baseline["contributions"]["GCE"]["sps"],
                   after_cluster=group,after_gce=gce,windows=[w["valid_sps"] for w in windows],keep=kept,at=time.time()))
            if kept:keep_link()
        finally:
            if (here/"gce-own-link-state.json").is_file():
                try:x.revert_key(here,record)
                except (OSError,RuntimeError,subprocess.SubprocessError):
                    if not (here/"gce-own-revocation.json").is_file():raise
                record("closed",dict(at=time.time(),source=learner["boot"],receiver=donor["boot"]))
                verify_return()


if __name__=="__main__":
    signal.signal(signal.SIGTERM,lambda *_:sys.exit(0))
    main()
