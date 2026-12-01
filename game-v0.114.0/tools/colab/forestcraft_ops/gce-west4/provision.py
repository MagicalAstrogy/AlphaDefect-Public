"""Replace the one credit-funded N2 sampler, keeping its original price guard and termination date."""
import fcntl,importlib,ipaddress
from common import *
def budget():
    skus=read(w/"pricing.json");checked=read(old/"estimate.json");now=time.time()
    def price(key):
        rates=skus[key]["pricingInfo"][-1]["pricingExpression"]["tieredRates"]
        return max(int(r["unitPrice"].get("units",0))+r["unitPrice"].get("nanos",0)/1e9 for r in rates)
    compute=12*price("DA9A-6614-3548")+48*price("C1AD-7471-F6C1")
    disk=30*price("5CFD-16B2-4F41")/730;address=price("C054-7F72-A02E")
    low=price("B464-744E-3CB3");maximum=price("8FA2-1B74-3323");old_disk=checked["pd_per_h"]
    end=datetime.datetime.fromisoformat(checked["termination_utc"]).timestamp()
    since=datetime.datetime.fromisoformat(read(old/"created.json")[0]["creationTimestamp"]).timestamp()
    past=(now-since)/3600*checked["conservative_total_h"];future=(end-now)/3600
    conservative=compute+disk+address+2*maximum+old_disk
    total=(past+future*conservative+400)*1.1
    assert end>now+3600 and total<checked["provided_credit"] and future<192
    billing=info("billing","projects","describe",project);assert billing["billingEnabled"]
    glob=info("compute","project-info","describe");region_data=info("compute","regions","describe",region)
    global_q=next(q for q in glob["quotas"] if q["metric"]=="CPUS_ALL_REGIONS")
    qs={q["metric"]:q for q in region_data["quotas"]};current=vm(old_name,old_zone)
    assert current["id"]==read(c/"campaign-ownership.json")["gce"]["id"] and current["labels"]["workload"]=="forestcraft"
    assert current["machineType"].endswith("/n2-custom-12-49152") and current["scheduling"]["terminationTime"]==checked["termination_utc"]
    assert global_q["limit"]-global_q["usage"]+(12 if current["status"]=="RUNNING" else 0)>=12
    assert qs["N2_CPUS"]["limit"]-qs["N2_CPUS"]["usage"]>=12 and qs["IN_USE_ADDRESSES"]["limit"]>qs["IN_USE_ADDRESSES"]["usage"]
    rows=[json.loads(l) for l in (run/"collectors/gce-singapore/history.jsonl").read_bytes().splitlines(keepends=True) if l.endswith(b"\n")]
    window=read(t/"tpu-direct-serving/live-520-result.json")
    sample=[r for r in rows if window["first_time"]<=r.get("observed_at",0)<=window["last_time"]]
    outgoing=(sample[-1]["tx_bytes"]-sample[0]["tx_bytes"])/(sample[-1]["observed_at"]-sample[0]["observed_at"])*3600/2**30
    record("budget",dict(currency="JPY",credit_user_reported=checked["provided_credit"],credit_expires=checked["credit_expires"],termination_utc=checked["termination_utc"],
        provider_billing_enabled=True,region=region,machine="n2-custom-12-49152",vm_per_h=compute,disk_per_h=disk,ipv4_per_h=address,
        outgoing_gib_h_measured=outgoing,outgoing_gib_h_capped=2.0,expected_cost_per_h_range=[compute+disk+address+outgoing*p for p in (low,maximum)],
        retained_old_disk_per_h=old_disk,past_conservative=past,remaining_h=future,conservative_per_h_with_old_disk=conservative,
        cost_to_deadline_with_10pct_and_setup=total,credit_margin=checked["provided_credit"]-total,global_quota=global_q,
        region_quota={k:qs[k] for k in ("N2_CPUS","IN_USE_ADDRESSES","SSD_TOTAL_GB")},time=now))
    return current

def drain(before):
    assert (w/"release.json").exists() and (w/"budget.json").exists()
    assert before["id"]==read(c/"campaign-ownership.json")["gce"]["id"] and before["labels"]["workload"]=="forestcraft"
    if not (w/"old-conf").is_file():(w/"old-conf").write_bytes((old/"gce.conf").read_bytes())
    original=read(w/"source-process.json");old_control=w/"old-conf"
    subprocess.run(["systemctl","--user","stop","forestcraft-g4-gce-weight-retention.service"],check=True,timeout=35)
    sys.path.insert(0,str(t/"tpu-v6e1"));x=importlib.import_module("gce-own-weights")
    x.revert_key()
    body="""
from pathlib import Path
import json,os,subprocess,time
assert Path('/proc/sys/kernel/random/boot_id').read_text().strip()==boot
pid=int(subprocess.check_output(['systemctl','show',unit,'-p','MainPID','--value']))
if pid:
 args=(Path('/proc')/str(pid)/'cmdline').read_bytes().split(bytes(1))
 assert os.fsencode(expected) in args and args[args.index(b'--rank0')+1]==b'500'
 subprocess.run(['sudo','-n','systemctl','stop',unit],check=True,timeout=100)
assert subprocess.check_output(['systemctl','show',unit,'-p','MainPID','--value'],text=True).strip()=='0'
print(json.dumps(dict(old_pid=pid,boot=boot,stopped=True,at=time.time())))
"""
    pref="\n".join(k+"="+repr(a) for k,a in dict(boot=original["boot"],unit=unit,expected=next(a for a in original["argv"] if a.endswith("/remote_actors.py"))).items())+"\n"
    q=json.loads(ssh(old_control,pref+body,timeout=115));record("old-drained",dict(**q,old_id=before["id"],zone=old_zone))
    subprocess.run(["systemctl","--user","stop","forestcraft-gce-monitor.service","forestcraft-gce-tunnel.service"],check=True,timeout=65)

def new_instance():
    present=info("compute","instances","list","--filter=name="+new)
    if present:
        assert len(present)==1 and present[0]["labels"].get("workload")=="forestcraft" and present[0]["labels"].get("migration")=="euw4" and present[0]["zone"].split("/")[-1].startswith(region+"-")
        return present[0]
    for z in (zone,region+"-b",region+"-c"):
        try:
            cloud("compute","instances","create",new,"--zone="+z,"--machine-type=n2-custom-12-49152",
                  "--image=ubuntu-2404-noble-amd64-v20261125","--image-project=ubuntu-os-cloud","--boot-disk-type=pd-balanced",
                  "--boot-disk-size=30GB","--boot-disk-auto-delete","--subnet=default","--network-tier=PREMIUM","--no-service-account","--no-scopes",
                  "--labels=workload=forestcraft,role=collector,migration=euw4","--metadata=block-project-ssh-keys=TRUE,enable-guest-attributes=TRUE",
                  "--metadata-from-file=ssh-keys="+str(old/"ssh-metadata")+",startup-script="+str(w/"startup.sh"),
                  "--termination-time="+read(w/"budget.json")["termination_utc"],"--instance-termination-action=DELETE",timeout=300)
            return vm(new,z)
        except RuntimeError as e:
            if "resource_pool_exhausted" not in str(e).lower() and "enough resources" not in str(e).lower():raise
    raise RuntimeError("No N2 capacity across europe-west4 zones")

def main():
    lock=(w/"provision.lock").open("a");fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if (w/"created.json").exists():return
    old_vm=budget() if not (w/"budget.json").exists() else vm(old_name,old_zone)
    if old_vm["status"]=="RUNNING":
        if not (w/"old-drained.json").exists():drain(old_vm)
        assert old_vm["id"]==read(w/"old-drained.json")["old_id"];cloud("compute","instances","stop",old_name,"--zone="+old_zone,timeout=240)
    old_vm=vm(old_name,old_zone)
    assert old_vm["status"]=="TERMINATED" and old_vm["id"]==read(w/"old-drained.json")["old_id"]
    record("old-stopped",dict(name=old_name,id=old_vm["id"],zone=old_zone,status=old_vm["status"],boot_disk_retained=True,time=time.time()))
    for _ in range(25):
        if info("compute","instances","list","--filter=name="+new):break
        q=next(q for q in info('compute','project-info','describe')['quotas'] if q['metric']=='CPUS_ALL_REGIONS')
        if q['limit']-q['usage']>=12:break
        time.sleep(4)
    else:raise RuntimeError("Old instance is stopped but global quota release is still pending")
    v=new_instance();z=v["zone"].split("/")[-1];budget_doc=read(w/"budget.json")
    assert z.startswith(region+"-") and v["status"]=="RUNNING" and not v.get("serviceAccounts") and v["machineType"].endswith("/n2-custom-12-49152")
    assert v["scheduling"]["instanceTerminationAction"]=="DELETE" and v["scheduling"]["terminationTime"]==budget_doc["termination_utc"] and v["disks"][0]["autoDelete"]
    ip=str(ipaddress.ip_address(v["networkInterfaces"][0]["accessConfigs"][0]["natIP"]))
    receipt=dict(name=new,id=v["id"],zone=z,status=v["status"],machine="n2-custom-12-49152",creation_time=v["creationTimestamp"],
                 scheduling=v["scheduling"],disk_size_gib=int(v["disks"][0]["diskSizeGb"]),disk_auto_delete=True,public_address=ip,at=time.time())
    record("created",receipt)
    owner=read(c/"campaign-ownership.json");assert owner['gce']['id']==old_vm['id'];owner['retired_gce']=[dict(owner['gce'])];owner['gce']=dict(name=new,zone=z,id=v["id"]);save(c/"campaign-ownership.json",owner)
    print("Stopped",old_name,"and created",new,z,v["id"],flush=True)
if __name__=="__main__":main()
