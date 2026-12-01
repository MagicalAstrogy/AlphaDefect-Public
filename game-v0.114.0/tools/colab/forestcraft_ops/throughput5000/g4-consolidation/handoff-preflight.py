"""Validate both endpoints and pre-position the fenced handoff helper without pausing a running trainer."""
import hashlib
import io
import json
import os
import tarfile
import time
from pathlib import Path

from controller import c,d,name,out,read,remote,remote_program,save

def main():
    owners=read(c/"campaign-ownership.json")
    old=owners.get("learner_session","sv-elf")
    assert old=="sv-elf"
    source=owners["colab"][old]
    target=read(d/"hardware.json")
    history=read(out/"history-staged.json")
    assert history["boot"]==target["boot"]
    old_dir="/content/sv_rl/throughput5000/g4-handoff-"+target["boot"][:8]
    check="""
from pathlib import Path
import hashlib,json,os,shutil,time
b=Path("/content/sv_rl");pid=int((b/"forestcraft-job.pid").read_text());pr=Path("/proc")/str(pid)
assert os.getsid(pid)==os.getpgid(pid)==pid and Path("/proc/sys/kernel/random/boot_id").read_text().strip()==expected
args=[os.fsdecode(v) for v in (pr/"cmdline").read_bytes().split(bytes(1)) if v]
entry=next(v for v in args if v.endswith("/train_defect.py"));cfg=Path(args[args.index("--config")+1]);assert cfg==b/"memory-update/train-config.json"
st=pr.joinpath("stat").read_text().rsplit(")",1)[1].split()
print(json.dumps(dict(source_boot=expected,source_pid=pid,source_ticks=int(st[19]),entry=entry,config=str(cfg),cfg_sha=hashlib.sha256(cfg.read_bytes()).hexdigest(),
 campaign=(b/".forestcraft-campaign-id").read_text().strip(),disk_available=shutil.disk_usage(b).free,at=time.time())))
"""
    intent=json.loads(remote(old,"expected="+repr(source["boot"])+"\n"+check))
    assert intent["campaign"]==owners["tag"] and intent["entry"].endswith("native-526567384b79/release/game-v0.114.0/python/train_defect.py")
    assert intent["disk_available"]>4*2**30
    intent.update(target_boot=target["boot"],target_session=name,old_dir=old_dir,history=history["tag"])
    inputs={"capture-boundary.py":(d/"capture-boundary.py").read_bytes(),
            "intent.json":json.dumps(intent).encode(),"previous-history.json":(d/"history/sv-elf-inventory.json").read_bytes()}
    buf=io.BytesIO()
    with tarfile.open(fileobj=buf,mode="w") as arc:
        for filename,val in inputs.items():
            t=tarfile.TarInfo(filename);t.size=len(val);arc.addfile(t,io.BytesIO(val))
    code=r'''
from pathlib import Path
import hashlib,io,json,os,subprocess,sys,tarfile
w=Path(place);w.mkdir(exist_ok=True,mode=0o700)
assert not (w/"held.json").exists()
with tarfile.open(fileobj=io.BytesIO(sys.stdin.buffer.read())) as arc:
 assert set(arc.getnames())==set(expected)
 for name,value in expected.items():
  data=arc.extractfile(name).read();assert hashlib.sha256(data).hexdigest()==value
  tmp=w/(name+".new");tmp.write_bytes(data);os.replace(tmp,w/name)
out=subprocess.check_output([sys.executable,"-I",str(w/"capture-boundary.py"),"check"],text=True);print(out.strip())
'''
    hashes={k:hashlib.sha256(v).hexdigest() for k,v in inputs.items()}
    state=json.loads(remote(old,"place="+repr(old_dir)+"\nexpected="+repr(hashes)+"\n"+code,buf.getvalue()))
    other=json.loads(remote(name,remote_program('''
hist=w/"migration-history"/history/"receipt.json";meta=json.loads((b/"recovery/restored.json").read_text())["generation"]
native=b/meta["runtime_stage"]/"release/game-v0.114.0/engine/Sts2Headless/bin/Release/net9.0/Sts2Headless.dll"
print(json.dumps(dict(history=json.loads(hist.read_text()),native=sha(native),disk_available=shutil.disk_usage(b).free,tag=(b/".forestcraft-campaign-id").read_text().strip(),
 canonical_exists=(b/"forestcraft-job.pid").is_file(),baseline_config=sha(b/"memory-update/train-config.json"))))
''',history=history["tag"])))
    assert other["history"]["tag"]==history["tag"] and not other["canonical_exists"]
    assert other["baseline_config"]==intent["cfg_sha"] and other["disk_available"]>5*2**30 and other["tag"]==owners["tag"]
    assert other["native"]==read(d/"kit/kit.json")["native_sha256"]
    save(d/"handoff-intent.json",intent)
    save(out/"handoff-preflight.json",dict(source=state,target=other,hashes=hashes,source_boot=source["boot"],target_boot=target["boot"],at=time.time()))
    print("Both owned endpoints and pre-positioned history verified",state)

if __name__=="__main__":
    main()
