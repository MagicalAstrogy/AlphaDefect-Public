"""Compare verified deltas over one or two logical streams on the existing cross-region direct connection."""
import fcntl
import hashlib
import importlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile
import time
from locate import here,t,read,record,run
sys.path.insert(0,str(t/"tpu-v6e1"))
m=importlib.import_module("tpu-control")
area=t/"saved-property-registration"
guest=(here/"weight_stream_guest.py").read_text()
order=(1,2,2,1)
DURABLE_ENTRY="""    import contextlib, io, signal
    def expired(signum,frame):
        raise TimeoutError("Weight measurement reached its 60 second wall limit")
    signal.signal(signal.SIGALRM,expired)
    signal.alarm(60)
    out=io.StringIO()
    try:
        with contextlib.redirect_stdout(out):
            main(int(sys.argv[1]),sys.argv[2],int(sys.argv[3]))
        sample=json.loads(out.getvalue())
    except Exception as exc:
        sample=dict(error=type(exc).__name__+": "+str(exc)[:180])
    finally:
        signal.alarm(0)
    receipt=Path(sys.argv[4])
    temp=receipt.with_suffix(".next")
    temp.write_text(json.dumps(sample));os.replace(temp,receipt)
"""


def active():
    bind=read(m.c/"active-direct-state.json")
    route=Path(bind["directory"])
    grant=read(route/"authorization.json")
    proof=read(route/"serving.json")
    assert read(route/"active.json")["pair"]==proof["pair"] and not (route/"maintenance").exists()
    source=m.current_learner()
    assert grant["regions"][0]!=grant["regions"][1] and bind["g4_boot"]==source["boot"]
    assert grant["authorization_reference"]==read(m.c/"campaign-direct-policy.json")["authorization_reference"]
    assert proof["device"]["boot"]==bind["tpu_boot"] and proof["device"]["worlds"]==240
    assert (source["pid"],proof["device"]["pid"])==(read(area/"g4-admission.json")["pid"],read(area/"tpu-admission.json")["ppid"])
    return dict(source=source["boot"],peer=bind["tpu_boot"],learner=source["pid"],pid=proof["device"]["pid"],
                pair=proof["pair"],regions=grant["regions"])


def control(code,**options):
    for retry in range(3):
        try:
            return m.inspect_direct(code,**options)
        except (OSError,subprocess.TimeoutExpired):
            if retry==2:raise
            time.sleep(3)


def install_receiver(binding):
    program=guest.replace('    main(int(sys.argv[1]),sys.argv[2],int(sys.argv[3]))',DURABLE_ENTRY)
    assert program!=guest
    digest=hashlib.sha256(program.encode()).hexdigest()
    remote_path="/content/sv_rl/throughput5000/weight-stream-measure-"+digest[:16]+".py"
    check="""path=Path(target);assert path.parent==b/'throughput5000'
path.parent.mkdir(exist_ok=True,mode=0o700)
print(json.dumps(sha(path) if path.is_file() else None))"""
    proof=control(check,target=remote_path)
    if proof is None:
        with tempfile.NamedTemporaryFile(mode="w",suffix=".py") as local:
            local.write(program);local.flush()
            result=subprocess.run([str(Path.home()/".local/bin/colab"),"--auth=adc","upload","-s",m.name,local.name,remote_path],
                    env=dict(os.environ,COLAB_CLI_REQUEST_TIMEOUT="30"),capture_output=True,timeout=55)
        # The Contents API accepts the absolute notebook path once its parent exists.
        # An upload whose reply was lost is complete when the on-host digest matches.
        proof=control(check,target=remote_path)
        if proof!=digest:
            raise RuntimeError("TPU receiver did not match after the Contents upload (exit "+str(result.returncode)+")")
    assert proof==digest and active()==binding
    return remote_path,digest


def trial(count,binding,slot,support,digest):
    # A short notebook control request starts one bounded diagnostic process. Its receipt
    # survives a management timeout, so a retry observes the same transfer.
    leaf=f"weight-probe-{binding['source'][:8]}-{binding['pid']}-{slot}"
    directory="/content/sv_rl/throughput5000/"+leaf
    code=r"""
import fcntl,hashlib
rec=json.loads((w/'collector-start.json').read_bytes());assert rec['pid']==pid
args=os.fsdecode((Path('/proc')/str(pid)/'cmdline').read_bytes()).rstrip(chr(0)).split(chr(0))
assert args[args.index('--device')+1]=='tpu' and args[args.index('--rank0')+1]=='900'
area=Path(directory)
assert area.parent==b/'throughput5000' and area.name.startswith('weight-probe-')
area.mkdir(parents=True,mode=0o700,exist_ok=True)
verified=Path(support)
assert verified.parent==area.parent and sha(verified)==digest
result=area/'result.json';started=area/'started.json';script=area/'measure.py'
with (area/'submit.lock').open('a') as guard:
 fcntl.flock(guard,fcntl.LOCK_EX)
 if result.is_file():
  print(json.dumps(dict(done=json.loads(result.read_bytes()))))
 else:
  if started.is_file():
   saved=json.loads(started.read_bytes())
   assert saved['source']==digest and saved['actor']==pid and saved['count']==count
   proc=Path('/proc')/str(saved['worker'])/'cmdline'
   live=proc.exists() and str(script).encode() in proc.read_bytes().split(bytes(1))
   print(json.dumps(dict(pending=live,age=time.time()-saved['at'],lost=not live)))
  else:
   if script.is_file():assert hashlib.sha256(script.read_bytes()).hexdigest()==digest
   else:os.link(verified,script)
   with (area/'measure.log').open('ab') as log:
    worker=subprocess.Popen([args[0],'-I','-B','-u',str(script),str(pid),expected_boot,str(count),str(result)],
        cwd=area,stdin=subprocess.DEVNULL,stdout=log,stderr=log,start_new_session=True)
   info=dict(actor=pid,count=count,worker=worker.pid,at=time.time(),source=digest)
   tmp=started.with_suffix('.new');tmp.write_text(json.dumps(info));os.replace(tmp,started)
   print(json.dumps(dict(pending=True,age=0,lost=False)))
"""
    # The worker writes only in its own diagnostic directory. It never starts a game or a learner.
    limit=time.monotonic()+145
    while time.monotonic()<limit:
        try:
            state=m.inspect_direct(code,directory=directory,pid=binding["pid"],count=count,support=support,digest=digest)
        except (OSError,RuntimeError,subprocess.SubprocessError) as exc:
            print("Measurement control",type(exc).__name__,str(exc)[:90] if isinstance(exc,RuntimeError) else "",flush=True)
            time.sleep(4)
            continue
        if "done" in state:
            sample=state["done"]
            if "error" in sample:raise RuntimeError(sample["error"])
            assert active()==binding and sample["pid"]==binding["pid"] and sample["streams"]==count
            return sample
        if state.get("lost"):raise RuntimeError("The bounded diagnostic exited without a receipt")
        time.sleep(4)
    raise RuntimeError("The diagnostic receipt could not be retrieved before the management deadline")


def main():
    with (here/"weight-stream-study.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        while not (area/"field-window-3.json").is_file():
            if (here/"matched-g4.json").exists() or read(run/"archetypes_state.json")["mastered"]:
                return
            time.sleep(15)
        if (here/"matched-g4.json").exists() or read(run/"archetypes_state.json")["mastered"]:
            return
        local=read(here/"weight-stream-local.json")
        assert local["guest_sha"]==hashlib.sha256(guest.encode()).hexdigest() and local["streams"]==2
        bind=active()
        key="weight-streams-"+bind["source"][:8]
        plan=dict(order=list(order),source_boot=bind["source"],peer_boot=bind["peer"],learner=bind["learner"],
                  tpu=bind["pid"],guest=hashlib.sha256(guest.encode()).hexdigest(),
                  baseline=read(area/"field-window-3.json")["range"],
                  measurement="One or two independent verified actor deltas alongside the live actor. Compare aggregate body goodput and complete SHA-256 verification. The two-stream arm requests the same payload on both streams.")
        if (here/(key+"-design.json")).is_file():assert read(here/(key+"-design.json"))==plan
        else:record(key+"-design",plan)
        support,digest=install_receiver(bind)
        results=[]
        for index,count in enumerate(order):
            name=f"{key}-{index+1}"
            if not (here/(name+".json")).exists():
                if (here/"matched-g4.json").exists() or read(run/"archetypes_state.json")["mastered"]:
                    return
                current=active()
                assert (current["source"],current["peer"],current["pid"])==(bind["source"],bind["peer"],bind["pid"])
                result=trial(count,current,index+1,support,digest)
                record(name,dict(result,route=current))
            result=read(here/(name+".json"))
            if not result["same_response"]:
                raise RuntimeError("The simultaneous transfers crossed an origin publication")
            results.append(result)
            print("Verified",count,"streams",round(result["body_mb_s"],2),"MB/s",flush=True)
            if index+1<len(order):time.sleep(10)
        arms={}
        for count in (1,2):
            rows=[q for q in results if q["streams"]==count]
            arms[count]=dict(samples=len(rows),bytes=sum(q["bytes"] for q in rows),
                             **{k:statistics.median(q[k] for q in rows) for k in ("body_mb_s","end_to_end_mb_s","verified_mb_s")})
        record(key+"-result",dict(arms=arms,aggregate_body_ratio=arms[2]["body_mb_s"]/arms[1]["body_mb_s"],
                                  transfers=sum(q["streams"] for q in results),bytes=sum(q["bytes"] for q in results),at=time.time()))


if __name__=="__main__":
    main()
