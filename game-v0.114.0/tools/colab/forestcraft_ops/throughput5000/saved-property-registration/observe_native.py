"""Count recurrence of the saved-property error in the live learner's native stderr across a measured interval."""
import json
import sys
from pathlib import Path
from package_properties import here, t, run, read, record
sys.path.insert(0,str(t/"tpu-v6e1"))
import importlib
m=importlib.import_module("tpu-control")


def physical(baseline):
    learner=m.current_learner()
    accepted=read(here/"g4-started.json")
    assert learner["pid"]==accepted["pid"] and learner["release"]==accepted["release"]
    args=dict(learner=learner["pid"], boot=learner["boot"], stage=learner["stage"], baseline=baseline)
    code="""
import json,os,psutil,time
from pathlib import Path
base=Path('/content/sv_rl')
assert Path('/proc/sys/kernel/random/boot_id').read_text().strip()==boot
assert int((base/'forestcraft-job.pid').read_text())==learner
directory=base/'runs/forestcraft'
exe=base/stage/'release/game-v0.114.0/engine/Sts2Headless/bin/Release/net9.0/Sts2Headless.dll'
file=directory/'engine.log'
with file.open('rb') as handle:
    stat=os.fstat(handle.fileno())
    end=handle.seek(0,2)
    if end:
        handle.seek(end-1)
        complete=handle.read(1)==b'\\n'
    else:
        complete=True
    counts=dict(saved_property_errors=0, stuck_reports=0, engine_error_reports=0)
    if baseline:
        assert (baseline['boot'],baseline['pid'],baseline['device'],baseline['inode'])==(boot,learner,stat.st_dev,stat.st_ino)
        assert end>=baseline['offset']
        handle.seek(baseline['offset'])
        if not baseline['complete_line']:handle.readline(end-handle.tell())
        while handle.tell()<end:
            line=handle.readline(end-handle.tell())
            counts['saved_property_errors']+=line.count(b'SavedProperty name RitsuLib_ModelSavedData')
            counts['stuck_reports']+=line.count(b'[stuck-detail] ')
            counts['engine_error_reports']+=line.count(b'[error-detail] ')
    logged=0
    worlds=0
    for proc in psutil.Process(learner).children(recursive=True):
        try:
            if proc.name()!='dotnet' or str(exe) not in proc.cmdline():continue
            worlds+=1
            stream=(Path('/proc')/str(proc.pid)/'fd/2').stat()
            logged+= (stat.st_ino,stat.st_dev)==(stream.st_ino,stream.st_dev)
        except (FileNotFoundError,ProcessLookupError,psutil.NoSuchProcess):
            continue
    assert logged>0
    status=json.loads((directory/'status.json').read_bytes())
    assert status['pid']==learner
    print(json.dumps(dict(boot=boot,pid=learner,device=stat.st_dev,inode=stat.st_ino,offset=end,
          complete_line=complete,worlds=worlds,logging_worlds=logged,version=status['version'],
          steps=status['total_steps'],time=time.time(),**counts)))
"""
    return json.loads(m.remote(m.leader,"\n".join(k+"="+repr(v) for k,v in args.items())+"\n"+code,timeout=50))


def main(hour=False):
    key="property-field-baseline"
    duration=3600 if hour else 600
    name="property-field-hour" if hour else "property-field-10m"
    if not (here/(key+".json")).is_file():
        base=physical(None)
        record(key,base)
        print("Captured current native log offset",base["version"],base["logging_worlds"],flush=True)
        return
    base=read(here/(key+".json"))
    end_key="property-field-hour-end" if hour else "property-field-end"
    end_file=here/(end_key+".json")
    after=read(end_file) if end_file.is_file() else physical(base)
    if after["time"]-base["time"]<duration:
        print("Remaining observation seconds",round(duration-after["time"]+base["time"]))
        return
    if not end_file.is_file():
        record(end_key,after)
    start=read(here/"g4-started.json")
    ledger=run/"native_updates"/Path(start["stage"]).name/"ppo-ranks.jsonl"
    with ledger.open("rb") as stream:
        rows=[r for l in stream if l.endswith(b"\n") and base["version"]<(r:=json.loads(l))["version"]<=after["version"]]
    if not rows or rows[-1]["version"]<after["version"]:
        print("Waiting for the final measured PPO commit to synchronize",after["version"])
        return
    assert [r["version"] for r in rows]==list(range(base["version"]+1,after["version"]+1))
    assert all(r["epochs"]>0 and not r["nan_skipped"] for r in rows)
    assert sum(r["rows"] for r in rows)==after["steps"]-base["steps"]
    local=sum(z["used"] for r in rows for k,z in r["ranks"].items() if k in {str(i) for i in range(8)})
    rank0=sum(r["ranks"].get("0",{}).get("used",0) for r in rows)
    assert local>=rank0>0
    record(name,dict(first=base,last=after,seconds=after["time"]-base["time"],commits=len(rows),
          local_optimizer_rows=local,rank0_optimizer_rows=rank0,native=start["native"]))
    print("Native field window",len(rows),local,rank0,after["saved_property_errors"])


if __name__=="__main__":
    main(hour=sys.argv[1:]==["hour"])
