"""Verify the trained release, its actual optimizer contributors, and direct paths on the current hosts."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from package_course import here,t,read,record
from stage_course import m

def main(directory=here,write=record):
    start=m.current_learner()
    acceptance=read(directory/"g4-admission.json")
    assert acceptance["pid"]==start["pid"] and all(x["oldest"]>start["version"] for x in acceptance["ranks"].values())
    owner=read(m.c/"active-direct-state.json")
    assert owner["g4_boot"]==start["boot"]
    route=Path(owner["directory"])
    os.environ["FORESTCRAFT_DIRECT_ASSIGNMENT_STATE"]=str(route)
    sys.path.insert(0,str(t/"tpu-direct-serving"))
    sys.path.insert(0,str(t/"cloud-data"))
    import serving
    from origin import head
    source=head(start)
    assert source["version"]>start["version"] and source["learner_pid"]==start["pid"]
    direct=read(route/"serving.json")
    active=read(route/"active.json")
    assert direct["pair"]==active["pair"]
    broker=serving.o.info(active["pair"])
    assert broker["live"] and broker["ack_count"] and "T" in broker["roles"] and broker["ready"]["serving_weight_route"]=="origin47325"
    actor=serving.monitor_status()
    assert actor["boot"]==owner["tpu_boot"] and actor["rank"]==900 and actor["worlds"]==240
    assert actor["status"]["version"]>start["version"] and actor["status"]["connected"] and actor["status"]["sent"]>0
    donors={}
    for name,ranks in (("gce",{"500","501","502"}),("aws",{"600","601"})):
        proof=read(t/"cloud-data"/(name+"-admission.json"))
        assert proof["learner"]==start["pid"] and proof["binding"]["boot"]==start["boot"]
        assert proof["collector"]["connected"] and proof["collector"]["loopback"] and proof["cloud_ssh"]["correct"]
        assert set(proof["ranks"])==ranks
        assert all(sample["min_policy"]>start["version"] for sample in proof["ranks"].values())
        donors[name]=dict(pid=proof["collector"]["pid"],version=proof["collector"]["version"],port=47321,
                          cloud_ssh_pid=proof["cloud_ssh"]["ssh_pid"],ranks=proof["ranks"])
    units=["forestcraft-weight-relay-zstd","forestcraft-gce-tunnel","forestcraft-aws-tunnel"]
    assert all(subprocess.run(["systemctl","--user","is-active","--quiet",n]).returncode!=0 for n in units)
    write("cluster-direct",dict(learner_pid=start["pid"],release=start["release"],native=start["native"],origin=source,
        optimizer_ranks=acceptance["ranks"],tpu=dict(actor_pid=actor["pid"],worlds=actor["worlds"],pair=active["pair"],
        version=actor["status"]["version"],sent=actor["status"]["sent"],verified_acks=broker["ack_count"],
        transport=broker["ready"]["provider_transport"]),donors=donors,workstation_relays_inactive=units,at=time.time()))

if __name__=="__main__":main()
