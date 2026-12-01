"""Check a named v6e-1 assignment against the current G4's official region and backend zone label."""
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

here=Path(__file__).resolve().parent
t=here.parent
sys.path.insert(0,str(t/"g4-replacement"))
from prepare import read, save, run
from request import provider, list_now, live_rates
public=run/"performance_5000/tpu-zone-replacement"
public.mkdir(exist_ok=True)
leader="sv-elf-g4-one";active="sv-elf-tpu-v6e1";candidate="sv-elf-tpu-zone"
def record(k,obj):
    for directory in (here,public):save(directory/(k+".json"),obj)
def ident(name, *, require_region=True):
    script=r"""import hashlib,json,re,sys
from urllib.parse import urlsplit
from colab_cli.common import state
from colab_cli.auth import AuthProvider
state.auth_provider=AuthProvider.ADC
q=state.store.get(sys.argv[1]);assert q and q.name==sys.argv[1]
region=re.search(r"(?<![a-z])(?:asia|africa|australia|europe|me|northamerica|southamerica|us)-[a-z]+\d+",(urlsplit(q.url).hostname or "").lower())
if sys.argv[2]=="required":assert region
region_name=region.group() if region else None
parts=[m.groups() for x in q.endpoint.lower().split("-") if (m:=re.fullmatch(r"([a-z]{2,8}\d+)([a-z])(\d+)",x))]
label=parts[0] if len(parts)==1 else None
print(json.dumps(dict(endpoint_sha=hashlib.sha256(q.endpoint.encode()).hexdigest(),kind=q.accelerator,region=region_name,
  backend_zone_code="".join(label[:2]) if label else None,zone_from_backend=region_name+"-"+label[1] if label and region_name else None)))
"""
    return json.loads(subprocess.check_output([provider.cli_python,"-I","-c",script,name,"required" if require_region else "optional"],stderr=subprocess.PIPE,timeout=14))
gpu_candidate="sv-elf-g4-zone"

def metadata_zone(name):
    # Colab usually supplies a backend zone code. Query the VM's zone only when that code is absent.
    script="""import urllib.request,re
try:
 r=urllib.request.Request('http://metadata.google.internal/computeMetadata/v1/instance/zone',headers={'Metadata-Flavor':'Google'})
 with urllib.request.urlopen(r, timeout=3) as f:
  v=f.read(512).decode().strip().split('/')[-1]
  if f.headers.get('Metadata-Flavor')=='Google' and re.fullmatch('[a-z]+-[a-z]+[0-9]+-[a-z]',v):print('FORESTCRAFT_ZONE '+v)
except OSError:pass
"""
    path=here/"region_metadata_probe.py"
    if not path.exists():path.write_text(script)
    q=subprocess.run([provider.cli,"--auth=adc","exec","-s",name,"--timeout","15","-f",str(path)],
          capture_output=True,text=True,timeout=28,env=dict(os.environ,COLAB_CLI_REQUEST_TIMEOUT="20"))
    return next((x.split(" ",1)[1].strip() for x in q.stdout.splitlines() if x.startswith("FORESTCRAFT_ZONE ")),None)

def phase():
    promoted_tpu=(here/"tpu-promoted.json").is_file()
    promoted_g4=(here/"g4-promoted.json").is_file()
    if promoted_tpu and (promoted_g4 or (here/"matched.json").is_file()):return "complete"
    if not promoted_tpu and any((here/n).is_file() for n in ("matched.json","anchor-tpu.json")):return "handoff"
    if not promoted_g4 and (here/"matched-g4.json").is_file():return "handoff"
    if promoted_tpu:return "seek-g4"
    if promoted_g4:return "seek-tpu"
    return "seek-either"

def log_attempt(q):
    with (here/"requests.jsonl").open("a") as f:f.write(json.dumps(q)+"\n")
    record("last-request",q)

def run_one(kind="V6E1"):
    assert kind in ("G4","V6E1")
    with (here/"locate.lock").open("a") as h:
        fcntl.flock(h,fcntl.LOCK_EX)
        mode=phase()
        if mode in ("handoff","complete") or read(run/"archetypes_state.json")["mastered"]:return
        if mode=="seek-g4":kind="G4"
        if mode=="seek-tpu":kind="V6E1"
        incumb_g4=gpu_candidate if (here/"g4-promoted.json").exists() else leader
        incumb_tpu=candidate if (here/"tpu-promoted.json").exists() else active
        names=list_now()
        if "?" in names:
            # The official GET for this exact notebook can recover a reply lost in transit.
            # During reconciliation the client is incapable of sending an allocation POST.
            for pending,pending_kind in ((candidate,"V6E1"),(gpu_candidate,"G4")):
                if pending in names or not (here/("handle-"+pending_kind.lower())).is_file():continue
                flag="--gpu" if pending_kind=="G4" else "--tpu"
                env=dict(os.environ,FORESTCRAFT_LOOKUP_PENDING="1",COLAB_CLI_ASSIGN_RETRIES="0",COLAB_CLI_REQUEST_TIMEOUT="25")
                subprocess.run([provider.cli_python,str(here/"assign_request.py"),"--auth=adc","new","-s",pending,flag,pending_kind],
                    env=env,capture_output=True,text=True,timeout=55)
                names=list_now()
                if "?" not in names:break
            if "?" in names:raise RuntimeError("Unlabelled account assignment needs reconciliation")
        assert incumb_g4 in names
        primary=ident(incumb_g4)
        source=read(here/"g4-hardware.json" if incumb_g4==gpu_candidate else t/"g4-replacement/hardware.json")
        assert primary["kind"]=="G4" and primary["endpoint_sha"]==source["endpoint_sha"]
        original=read(t/"tpu-v6e1/allocation.json")
        previous=ident(incumb_tpu) if incumb_tpu in names else None
        if previous:
            target_tpu=read(here/"tpu-hardware.json")["endpoint_sha"] if incumb_tpu==candidate else original["endpoint_sha"]
            assert previous["endpoint_sha"]==target_tpu
        authority=read(here/"migration-authority.json")
        assert authority["max_extra_assignments"]==1
        if incumb_g4==leader:assert authority["current_g4"]==primary
        allowed={leader,active,candidate,gpu_candidate}
        if not set(names)<=allowed:raise RuntimeError("An additional unrelated assignment appeared")
        live_pair={incumb_tpu,incumb_g4}
        extras=[n for n in names if n not in live_pair]
        assert len(extras)<=1
        if extras:kind="G4" if extras[0]==gpu_candidate else "V6E1"
        if kind=="G4" and previous is None:
            if gpu_candidate in extras:return
            kind="V6E1"
        name=gpu_candidate if kind=="G4" else candidate
        sense="g4-" if kind=="G4" else ""
        limit=here/(sense+"account-limit.json")
        intent=here/(sense+"intent.json")
        if name not in names:
            if limit.exists():
                denied=read(limit)
                hard=any(x.get("http") in (401,403) for x in denied.get("provider",[]))
                if hard or set(names)==set(denied.get("active_after_request",())):return
                limit.rename(here/(sense+"previous-account-limit-"+str(int(denied["time"]))+".json"))
            if (here/"last-request.json").exists() and time.time()<read(here/"last-request.json")["next_attempt"]:return
            assert set(names).issubset(live_pair) and not extras
            before=live_rates();assert before["count"]==len(names) and before["balance"]>0
            request=dict(candidate=name,kind=kind,g4=primary,before_names=names,before=before,at=time.time())
            save(intent,request)
            timeout=330 if kind=="V6E1" else 125
            env=dict(os.environ,COLAB_CLI_ASSIGN_RETRIES="0",COLAB_CLI_REQUEST_TIMEOUT=str(timeout))
            try:
                flag="--gpu" if kind=="G4" else "--tpu"
                cmd=[provider.cli_python,str(here/"assign_request.py"),"--auth=adc","new","-s",name,flag,kind]
                q=subprocess.run(cmd,env=env,text=True,capture_output=True,timeout=timeout+105)
                codes=[json.loads(l.partition(" ")[2]) for l in (q.stdout+"\n"+q.stderr).splitlines() if l.startswith("FORESTCRAFT_PROVIDER ")]
                result=dict(exit=q.returncode,provider=codes)
            except subprocess.TimeoutExpired:result=dict(timeout=True,provider=[])
            names=list_now()
        else:
            assert intent.exists() and name not in read(intent)["before_names"]
            request=read(intent);assert request["g4"]==primary
            result=dict(reconciled=True,provider=[])
        result.update(candidate=name,kind=kind,requested=request["at"],time=time.time(),active_before=request["before_names"],
            active_after_request=names,next_attempt=time.time()+max([180]+[int(x.get("retry_after_s") or 0) for x in result["provider"]]))
        if name in names:
            acquired=ident(name);rates=live_rates()
            assert acquired["kind"]==kind and name not in request["before_names"]
            assert acquired["endpoint_sha"] not in (original["endpoint_sha"],primary["endpoint_sha"])
            result.update(assigned=acquired,usage=rates,increment_cu_h=rates["rate"]-request["before"]["rate"])
            target=previous if kind=="G4" else primary
            assigned_zone=acquired.get("zone_from_backend")
            target_zone=target.get("zone_from_backend") if target else None
            if target and acquired["region"]==target["region"] and (not assigned_zone or not target_zone):
                assigned_zone=assigned_zone or metadata_zone(name)
                target_zone=target_zone or metadata_zone(incumb_tpu if kind=="G4" else incumb_g4)
                result["confirmed_zones"]=[assigned_zone,target_zone]
            same=bool(target and acquired["region"]==target["region"] and assigned_zone and assigned_zone==target_zone)
            accepted=None
            if same:accepted="matched-g4" if kind=="G4" else "matched"
            elif kind=="V6E1" and mode=="seek-either" and acquired["zone_from_backend"] in read(here/"published-zones.json")["both"]:accepted="anchor-tpu"
            if accepted:
                record(accepted,dict(result,g4=primary,old_tpu=previous,matched_collector=incumb_tpu,needs_native_and_zone_check=True))
            else:
                assert ident(name)==acquired and ident(incumb_g4)==primary
                provider.official(["stop","-s",name],timeout=70)
                after=list_now();assert name not in after and incumb_g4 in after
                result.update(released_mismatched=True,active_after_release=after)
                handle=here/("handle-"+kind.lower())
                if handle.exists():handle.rename(here/(handle.name+"-released-"+acquired["endpoint_sha"][:16]))
        elif any(q.get("http") in (401,403,412) or set(q.get("classes",()))&{"quota","concurrent"} for q in result["provider"]):
            record(sense+"account-limit",result)
        log_attempt(result)
        print(json.dumps({k:result[k] for k in ("kind","provider","assigned","released_mismatched") if k in result}),flush=True)

def watch():
    while phase()!="complete" and not read(run/"archetypes_state.json")["mastered"]:
        if phase()=="handoff":
            time.sleep(20)
            continue
        last=read(here/"last-request.json") if (here/"last-request.json").exists() else {}
        kind="G4" if last.get("kind","V6E1")=="V6E1" else "V6E1"
        if (here/"g4-account-limit.json").exists():kind="V6E1"
        if (here/"account-limit.json").exists():kind="G4"
        if all((here/n).exists() for n in ("account-limit.json","g4-account-limit.json")):
            now_names=set(list_now())
            same=all(set(read(here/n).get("active_after_request",()))==now_names for n in ("account-limit.json","g4-account-limit.json"))
            if same:
                time.sleep(55)
                continue
        try:run_one(kind)
        except (OSError,RuntimeError,subprocess.SubprocessError) as exc:print("Reconciliation:",type(exc).__name__,flush=True)
        if phase()!="complete":
            q=read(here/"last-request.json")
            time.sleep(max(10,min(55,q["next_attempt"]-time.time())))
if __name__=="__main__":
    if "--watch" in sys.argv:watch()
    else:run_one("G4" if "--g4" in sys.argv else "V6E1")
