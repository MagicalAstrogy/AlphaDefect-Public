import json,subprocess,time
from package_course import read,here,record
from stage_course import m

def guest(role,action, *, directory=here, dropin="zzzzzzzzzz-forestcraft-boss-course.conf"):
    values=dict(inc=read(directory/(role+"-source.json")),pre=read(directory/(role+"-preflight.json")),role=role,action=action,dropin=dropin)
    body="\n".join(k+"="+repr(v) for k,v in values.items())+"\n"+(here/"cpu_guest.py").read_text()
    return json.loads(m.remote(role,body,timeout=200 if action!="observe" else 35))

def deploy(role, *, directory=here, write=record, dropin="zzzzzzzzzz-forestcraft-boss-course.conf"):
    file=directory/(role+"-admission.json")
    if file.is_file():return read(file)
    pre=read(directory/(role+"-preflight.json"));ranks=("500","501","502") if role=="gce" else ("600","601")
    process=guest(role,"switch",directory=directory,dropin=dropin);write(role+"-process",process)
    cutoff=directory/(role+"-cut.json");end=time.monotonic()+650
    while time.monotonic()<end:
        try:
            current=guest(role,"observe",directory=directory,dropin=dropin)
            if (current["pid"]==process["pid"] and current["maps"]==current["count"]==process["worlds"] and
                current["ritsu"]==pre["probe"]["ritsu"] and current["connected"] and current["alive"]==len(ranks)
                and current["sent"]>0 and current["port"]==47321 and time.time()-current["time"]<90):
                if not cutoff.is_file():
                    s=m.native(2**31,node=m.leader);write(role+"-cut",dict(version=s["version"],pid=s["pid"]))
                cut=read(cutoff);ledger=m.native(cut["version"]+1,node=m.leader);rows={}
                assert cut["pid"]==ledger["pid"]
                for row in ledger["records"]:
                    if not row["epochs"] or row["skipped"]:continue
                    for rank in ranks:
                        used,lo,hi=row["ranks"].get(rank,(0,0,0))
                        if used and lo>cut["version"]:rows.setdefault(rank,[used,lo,hi,row["version"]])
                if len(rows)==len(ranks):
                    proof=dict(current,ranks=rows,cut=cut["version"],learner=cut["pid"]);write(role+"-admission",proof);return proof
        except (RuntimeError,OSError,subprocess.SubprocessError):
            pass
        time.sleep(6)
    raise RuntimeError("Awaiting post-switch PPO contributions from "+role)
