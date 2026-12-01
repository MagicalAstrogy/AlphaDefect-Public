"""Observe the serving learners, named application routes, actual listeners and adopted codec."""
import concurrent.futures
import importlib
import json
import os
import sys
import time
from pathlib import Path

a=importlib.import_module("topology")
d=Path(__file__).resolve().parent;out=a.out
program=a.program.replace("in (22,47321,47322)","in (22,47321,47322,47324,47325,47327,47329)")
program=program.replace("if s.laddr.port==47322","if s.laddr.port==47325")
point='            weight_version=st.get("version"),'
program=program.replace(point,'''            weight_route=st.get("weight_route","relay"),weight_port=st.get("weight_port"),weight_codec=st.get("weight_codec"),
            transport_wheel_requested=args[args.index("--weight-codec")+1] if "--weight-codec" in args else None,
            preferred_weight_port=args[args.index("--weight-port")+1] if "--weight-port" in args else None,
            selected_native_engine=(q.environ().get("STS2_DLL")),weight_version=st.get("version"),''')
assert "weight_route=" in program
a.program=program
def main():
    nodes=[*json.loads((a.c/"campaign-ownership.json").read_text())["colab"],"gce","aws"]
    with concurrent.futures.ThreadPoolExecutor(4) as pool:roles=dict(pool.map(a.check,nodes))
    head=json.loads((d/"management/head.json").read_text());ports=json.loads((a.c/"ports.json").read_text());span=json.loads((d/"management/ports.json").read_text())
    pid=head["pid"];args=Path("/proc",str(pid),"cmdline").read_bytes().split(bytes(1))
    assert os.fsencode(d/"management/serve.py") in args
    assert roles["sv-elf"]["source_listens"]=="47325" and all(v["max_policy_lag"]==6 and v["full_pool"] and v["nostalgic"] for v in roles.values())
    status=json.loads((a.r/"collectors/windows-4090/status.json").read_text())
    value=dict(observed_at=time.time(),roles=roles,management_relay=dict(pid=pid,port=ports["relay"],primary_forward=ports["local"],upstream_weight_forward=span["forward"],upstream_codec="zstd",source_port=span["source"],installed=head["version"]),
        externally_managed_windows=dict(expected=status["expected_ranks"],last_observed_update=status["last_rank_audit_in_log"],verified_to=status["verified_log_through"]))
    label=sys.argv[1] if len(sys.argv)>1 else "optimized"
    assert label.replace("-","").isalnum()
    a.save(out/("topology-"+label+".json"),value)
    print({k:(v["pid"],v["version"],v.get("weight_route"),v.get("weight_codec")) for k,v in roles.items()},flush=True)
if __name__=="__main__":main()
