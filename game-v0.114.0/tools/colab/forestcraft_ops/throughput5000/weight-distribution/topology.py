"""Inspect the actual campaign application, listener, weight source, and collector processes."""
import concurrent.futures,json,os,subprocess,sys,time
from pathlib import Path
d=Path(__file__).resolve().parent;t=d.parent;c=t.parent
sys.path.insert(0,str(c/"ritsu-06161"));from stage import remote,root,save
r=root/"python/runs/forestcraft_colab";out=r/"performance_5000/weight-distribution"
program='''
import hashlib,json,os,socket,subprocess,time
from pathlib import Path
import psutil
b=Path("/content/sv_rl");primary=node=="sv-elf";external=node in ("gce","aws")
pid=int(subprocess.check_output(["systemctl","show","forestcraft-"+node+"-collector","-p","MainPID","--value"])) if external else int((b/("forestcraft-job.pid" if primary else "collector.pid")).read_text())
q=psutil.Process(pid);args=q.cmdline();entry=next(x for x in args if x.endswith(("/train_defect.py","/remote_actors.py")))
config=json.loads(Path(args[args.index("--config")+1]).read_bytes())
st=json.loads((b/"runs"/("forestcraft/status.json" if primary else "collector/collector.json")).read_bytes())
listen=[s for s in psutil.net_connections("tcp") if s.status=="LISTEN" and s.laddr.port in (22,47321,47322)]
links=[dict(ip=s.laddr.ip,port=s.laddr.port,pid=s.pid) for s in listen]
ips=sorted({ad.address for iface,addrs in psutil.net_if_addrs().items() if iface!="lo" for ad in addrs if ad.family==socket.AF_INET})
rec=dict(pid=pid,state=q.status(),entry=entry,version=st.get("version"),boot=Path("/proc/sys/kernel/random/boot_id").read_text().strip(),listeners=links,assigned_ipv4=ips,
         max_policy_lag=config["max_policy_lag"],full_pool=config["full_card_pool"],nostalgic=config["nostalgic_cards"],actual_config_sha256=hashlib.sha256(Path(args[args.index("--config")+1]).read_bytes()).hexdigest())
if primary:
 src=next(s for s in listen if s.laddr.port==47322);assert src.pid and src.laddr.ip=="127.0.0.1"
 sa=psutil.Process(src.pid).cmdline();assert any(x.endswith("/collector_relay.py") for x in sa)
 rec.update(total_steps=st["total_steps"],source_pid=src.pid,source_entry=next(x for x in sa if x.endswith("collector_relay.py")),
            source_to_learner=sa[sa.index("--upstream-port")+1],source_listens=sa[sa.index("--listen-port")+1],local_ranks=list(range(st["actors"])),local_envs_per_actor=st["envs_per_actor"])
else:
 rec.update(shape={k:args[args.index("--"+k)+1] for k in ("host","port","rank0","actors","envs","device")},weight_delta=st.get("weight_delta"),
            weight_version=st.get("version"),last_wire_bytes=st.get("weight_wire_bytes"),last_transfer_s=st.get("weight_transfer_s"),connected=st.get("connected"))
print(json.dumps(rec))
'''
def check(node):
    source="node="+repr(node)+"\n"+program
    if node in ("gce","aws"):
        source="import os;p='/content/sv_rl/.venv/bin/python';os.execv(p,[p,'-I','-c',"+repr(source)+"])"
    for j in range(4):
        try:return node,json.loads(remote(node,source,timeout=39))
        except Exception:
            if j==3:raise
            time.sleep(3)
def main():
    owners=json.loads((c/"campaign-ownership.json").read_text());nodes=[*owners["colab"],"gce","aws"]
    with concurrent.futures.ThreadPoolExecutor(max_workers=5) as ex:roles=dict(ex.map(check,nodes))
    ports=json.loads((c/"ports.json").read_text());up=json.loads((c/"upstream-delta/ports.json").read_text());head=json.loads((t/"slow-weights/head.json").read_text())
    pid=head["pid"];assert any(x.endswith(b"/serve.py") for x in Path("/proc",str(pid),"cmdline").read_bytes().split(bytes(1)))
    rec=dict(observed_at=time.time(),roles=roles,management_relay=dict(pid=pid,listen=["127.0.0.1",ports["relay"]],source_forward=["127.0.0.1",up["forward"]],
             primary_source=up["source"],learner_forward=ports["local"],head_version=head["version"],history=head["recent"]))
    a=json.loads(remote("sv-elf",'''from pathlib import Path
import json
p=Path("/content/sv_rl/runs/forestcraft/log.jsonl")
with p.open("rb") as f:
 f.seek(max(0,p.stat().st_size-256000));f.readline();xs=[json.loads(line) for line in f if line.endswith(b"\\n")]
q=xs[-1];print(json.dumps(dict(version=q["version"],total_steps=q["total_steps"],ranks=q["rank_lag"],t_collect=q["t_collect"],t_ppo=q["t_ppo"])))'''))
    rec["latest_ppo"]=a;save(out/"topology-initial.json",rec)
    for n,v in roles.items():print(n,v["pid"],v["state"],v["version"],v.get("shape"),v["assigned_ipv4"],[(i["ip"],i["port"]) for i in v["listeners"]])
    print("relay",pid,rec["management_relay"]["listen"],up["forward"],roles["sv-elf"]["source_pid"],"commit",a["version"],list(a["ranks"]),flush=True)
if __name__=="__main__":main()
