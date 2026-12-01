"""Replace the released learner with one equivalent G4 through the official account assignment interface."""
import fcntl
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
here=Path(__file__).resolve().parent;t=here.parent
sys.path.insert(0,str(t/"g4-consolidation"))
from provision import list_now,live_rates,read,save,endpoint_identity,provider,name
prior=read(t/"g4-consolidation/allocation.json")
assert name=="sv-elf-g4-one" and prior["variant"]=="G4" and not prior["high_mem"]
def main():
    with (here/"request.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if (here/"allocation.json").is_file():return
        end=read(t/"tpu-direct-serving/assignment-ended.json")
        start=read(t/"closed-hand/g4-started.json")
        kit=read(t/"closed-hand/restore-kit/index.json")
        assert kit["version"]>=start["version"] and end["at"]>start["at"]
        names=list_now(); rates=live_rates()
        if name not in names:
            assert names==["sv-elf-tpu-v6e1"] and rates["count"]==1 and rates["balance"]>0
            if not (here/"released.json").exists():
                save(here/"released.json",dict(prior_boot=start["boot"],prior_endpoint=prior["endpoint_sha256"],last_learner=start,
                     observed=time.time(),official_names=names,official_usage=rates,direct_authorization_ended=end,
                     recovery=kit))
            last=here/"last-request.json"
            if last.is_file() and time.time()<read(last)["next_request"]:return
            # One ordinary allocation, matching the previous 11.2 CU/h learner and its standard memory shape.
            intent=dict(name=name,requested=time.time(),before=rates,active=names,prior_rate=prior["marginal_cu_h"],next_request=time.time()+180)
            save(last,intent)
            env=dict(os.environ,COLAB_CLI_REQUEST_TIMEOUT="75",COLAB_CLI_ASSIGN_RETRIES="0")
            try:
                proc=subprocess.run([provider.cli_python,str(t/"g4-consolidation/observe-provider.py"),"--auth=adc","new","-s",name,"--gpu","G4"],
                                        capture_output=True,text=True,timeout=205,env=env)
                status=[]
                for line in (proc.stdout+"\n"+proc.stderr).splitlines():
                    if line.startswith("FORESTCRAFT_PROVIDER "):
                        data=json.loads(line.partition(" ")[2])
                        status.append({k:v for k,v in data.items() if k in ("http","status","codes","retry_after_s","code","provider_code","classes","operation","network")})
                intent.update(exit_code=proc.returncode,provider=status)
                intent["next_request"]=time.time()+max([175]+[float(v.get("retry_after_s") or 0) for v in status])
            except subprocess.TimeoutExpired:
                intent.update(timed_out=True,next_request=time.time()+180)
            save(last,intent)
            with (here/"requests.jsonl").open("a") as f:f.write(json.dumps(intent)+"\n")
            names=list_now()
        if name in names:
            assert (here/"last-request.json").is_file() and (here/"released.json").is_file()
            identity=endpoint_identity();assert identity!=prior["endpoint_sha256"]
            after=live_rates();assert after["count"]==2 and set(names)=={name,"sv-elf-tpu-v6e1"}
            record=dict(name=name,endpoint_sha=identity,baseline=read(here/"released.json")["official_usage"],active=names,
                        actual=after,delta_cu_h=after["rate"]-read(here/"released.json")["official_usage"]["rate"],at=time.time())
            save(here/"allocation.json",record);print(record,flush=True)
        else:print("G4 not present in the current official assignment inventory",flush=True)
if __name__=="__main__":
    while True:
        try:
            main()
        except (subprocess.SubprocessError,OSError,RuntimeError) as exc:
            print("Official reconciliation:",type(exc).__name__,flush=True)
        if (here/"allocation.json").exists() or "--watch" not in sys.argv:break
        if (here/"last-request.json").is_file():
            last=read(here/"last-request.json")
            hard=any(x.get("http") in (401,403) for x in last.get("provider",[]))
            if hard:raise SystemExit("Official account authorization needs attention")
            delay=max(15,last["next_request"]-time.time())
        else:delay=50
        time.sleep(delay)

