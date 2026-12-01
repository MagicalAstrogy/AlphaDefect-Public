"""Measure optimizer-confirmed regional intake on fixed ranks using the same canonical game and policy."""
import importlib,statistics
from common import *
sys.path.insert(0,str(t/"tpu-v6e1"));m=importlib.import_module("tpu-control")
ranks=["500","501","502"];direct=t/"tpu-direct-serving"

def live():
    v=read(w/"created.json");host=read(w/"host.json");cut=read(w/"cut.json");stage=read(w/"active-stage.json")
    expected=read(w/"process.json")["pid"];limit=time.monotonic()+840
    prefix="\n".join(k+"="+repr(a) for k,a in dict(pid=expected,boot=host["boot"],dll=stage["engine_dll"],game=stage["game_dir"],unit=unit).items())+"\n"
    body="""
from pathlib import Path
import hashlib,json,os,subprocess,time
assert Path('/proc/sys/kernel/random/boot_id').read_text().strip()==boot
p=int(subprocess.check_output(['systemctl','show',unit,'-p','MainPID','--value']));assert p==pid
native=Path(dll);rt=Path(game)/'mods/STS2-RitsuLib/compat/0.114.0/STS2-RitsuLib.Runtime.dll'
def active(txt,path):
 return any(len(s:=x.split(maxsplit=5))==6 and s[-1]==str(path) and int(s[4])==path.stat().st_ino for x in txt.splitlines())
allp={};per={};mapped=0;rs=0
for pr in Path('/proc').iterdir():
 if not pr.name.isdigit():continue
 try:
  info=(pr/'stat').read_text().rsplit(')',1)[1].split();allp[int(pr.name)]=(int(info[1]),pr)
 except (OSError,ValueError,IndexError):continue
desc={pid};front={pid}
while front:
 front={p for p,(par,f) in allp.items() if par in front and p not in desc};desc.update(front)
for p in desc-{pid}:
 par,pr=allp[p]
 try:
  args=pr.joinpath('cmdline').read_bytes().split(bytes(1))
  if os.fsencode(dll) not in args:continue
  data=pr.joinpath('maps').read_text();per[par]=per.get(par,0)+1
  mapped+=active(data,native);rs+=active(data,rt)
 except (FileNotFoundError,ProcessLookupError):pass
status=Path('/content/sv_rl/runs/collector/collector.json')
s=json.loads(status.read_text()) if status.is_file() else {}
print(json.dumps(dict(pid=pid,boot=boot,by_actor=per,mapped=mapped,ritsu_mapped=rs,native_sha=hashlib.file_digest(native.open('rb'),'sha256').hexdigest(),
 ritsu_sha=hashlib.file_digest(rt.open('rb'),'sha256').hexdigest(),status={k:s.get(k) for k in ('version','weight_route','weight_port','weight_codec','weight_transfer_s','sent','alive','restarts','connected','trajectory_compression_level')},time=time.time())))
"""
    while time.monotonic()<limit:
        try:
            q=json.loads(remote(prefix+body,timeout=35));s=q["status"]
            if sorted(q["by_actor"].values())==[10,10,10] and q["mapped"]==q["ritsu_mapped"]==30 and s["weight_route"]=="direct" and s["weight_port"]==47324 and s["alive"]==3 and s["connected"] and s["restarts"]==0:
                assert q["native_sha"]==stage["native"] and q["ritsu_sha"]==read(w/"release.json")["ritsu"]
                audit=m.native(cut["version"]+1,node=m.leader);assert audit["pid"]==cut["learner"]
                proofs={}
                for r in audit["records"]:
                    if not r["epochs"] or r["skipped"] or sum(x[0] for x in r["ranks"].values())!=r["rows"]:continue
                    for k in ranks:
                        x=r["ranks"].get(k)
                        if x and x[0]>0 and x[1]>cut["version"] and k not in proofs:
                            proofs[k]=dict(version=r["version"],rows=x[0],oldest=x[1],newest=x[2],epochs=r["epochs"])
                if len(proofs)==3:
                    record("admission",dict(instance_id=v["id"],zone=v["zone"],learner=audit["pid"],cut=cut["version"],ranks=proofs,
                             release=stage["bundle"],host=q,accepted_at=time.time()));print("All regional ranks trained",proofs,flush=True);return
        except (RuntimeError,OSError,subprocess.SubprocessError,ValueError):pass
        time.sleep(7)
    raise RuntimeError("The new N2 has not proved timely rows on all three optimizer ranks")

def logs(p):
    with p.open("rb") as f:
        for line in f:
            if line.endswith(b"\n"):yield json.loads(line)

def segment(lo,hi,native,history):
    official={r["version"]:{k:r[k] for k in ("time","rank_lag","total_steps","t_collect","t_ppo","epochs","nan_skipped")} for r in logs(run/"log.jsonl") if lo-1<=r["version"]<=hi}
    native={r["version"]:r for r in logs(native) if lo<=r["version"]<=hi}
    assert len(official)==hi-lo+2 and len(native)==hi-lo+1
    a=official[lo-1]["time"];b=official[hi]["time"];wall=b-a;rank_counts={};valid_total=0
    for k in ranks:
        rank_counts[k]={"received":0,"stale":0,"used":0}
    for ver in range(lo,hi+1):
        r=official[ver];n=native[ver];assert r["total_steps"]-official[ver-1]["total_steps"]==n["rows"]==sum(z["used"] for z in n["ranks"].values())
        assert r["epochs"]==n["epochs"] and abs(r["nan_skipped"]-n["nan_skipped"])<1e-6
        valid=n["epochs"]>0 and n["nan_skipped"]==0
        if valid:valid_total+=n["rows"]
        for k,res in rank_counts.items():
            lag=r["rank_lag"].get(k,[0,0,0]);res["received"]+=lag[0];res["stale"]+=lag[1]
            if valid:res["used"]+=n["ranks"].get(k,{}).get("used",0)
    rh=[r for r in logs(history) if a<=r.get("observed_at",0)<=b];updates={v["version"]:v for row in rh if (v:=row.get("status") or {}).get("weights_t") and a<=v["weights_t"]<=b}
    gpu=[g for g in logs(run/"gpu_window.jsonl") if a<=g["start"] and g["end"]<=b]
    assert gpu and rh
    recv=sum(v["received"] for v in rank_counts.values());stale=sum(v["stale"] for v in rank_counts.values());used=sum(v["used"] for v in rank_counts.values())
    assert recv and all(v["used"] for v in rank_counts.values())
    return dict(versions=[lo,hi],start=a,end=b,seconds=wall,received=recv,stale=stale,timely_received=recv-stale,timely_fraction=(recv-stale)/recv,
                optimizer_rows=used,optimizer_sps=used/wall,cluster_optimizer_sps=valid_total/wall,rank_counts=rank_counts,
                net_egress_gib_h=(rh[-1]["tx_bytes"]-rh[0]["tx_bytes"])/(rh[-1]["observed_at"]-rh[0]["observed_at"])*3600/2**30 if len(rh)>1 else None,
                direct_observations=sum(v.get("weight_route")=="direct" for v in updates.values()),weight_observations=len(updates),
                median_weight_body_s=statistics.median(v["weight_transfer_s"] for v in updates.values()) if updates else None,
                collector_cpu=statistics.mean(vals) if (vals:=[v["resources"]["cpu_util"] for v in rh if isinstance(v.get("resources",{}).get("cpu_util"),(float,int))]) else None,
                learner_collection_share=sum(official[v]["t_collect"] for v in range(lo,hi+1))/wall,
                mean_gpu_pct=sum(v["gpu"]*v["n"] for v in gpu)/sum(v["n"] for v in gpu),at=time.time())

def compare():
    newwin=read(direct/"live-560-result.json");before=read(direct/"live-520-result.json");admit=read(w/"admission.json")
    assert newwin["versions"][0]>admit["cut"] and newwin["learner"]==admit["learner"] and newwin["first_time"]>=admit["accepted_at"]
    hist=run/"collectors/gce-singapore/history.jsonl";previous=m.g4report/"bounded-engine-start.json";stage=read(previous)["stage"]
    old_file=run/"native_updates"/Path(stage).name/"ppo-ranks.jsonl";new_file=run/"native_updates"/Path(read(t/"lycoris-rewards/g4-started.json")["stage"]).name/"ppo-ranks.jsonl"
    a=segment(*before["versions"],old_file,hist);b=segment(*newwin["versions"],new_file,report/"history.jsonl")
    assert abs(a["optimizer_sps"]-before["sources"]["GCE"]["sps"])<.001 and abs(b["optimizer_sps"]-newwin["sources"]["GCE"]["sps"])<.001
    drain=read(w/"old-drained.json")["at"];start=read(t/"lycoris-rewards/g4-started.json");same=[(r["version"],r["time"]) for r in logs(run/"log.jsonl") if r["version"]>start["version"] and r["time"]<=drain]
    same=[(v,ts) for v,ts in same if ts>=same[0][1]+120];same_before=segment(same[0][0],same[-1][0],new_file,hist)
    record("comparison",dict(previous=a,same_learner_before=same_before,replacement=b,timely_fraction_gain=b["timely_fraction"]-a["timely_fraction"],
                gce_effective_sps_gain=b["optimizer_sps"]-a["optimizer_sps"],old_region="asia-southeast1",new_region=region,
                previous_cluster_recycle_mib=520,current_cluster_recycle_mib=560,gce_actor_runtime_matched=True,ports=[47321,47324],ranks=ranks,at=time.time()))
    print("Regional comparison",a["timely_fraction"],b["timely_fraction"],a["optimizer_sps"],b["optimizer_sps"],flush=True)

if __name__=="__main__":
    while not (w/"process.json").exists():time.sleep(5)
    if not (w/"admission.json").exists():live()
    while not (direct/"live-560-result.json").exists():time.sleep(10)
    if not (w/"comparison.json").exists():compare()
