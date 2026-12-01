"""Release the identified experimental GPU after its receipts have been captured."""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

h=Path(__file__).resolve().parent;c=h.parent.parent
sys.path.insert(0,str(c/"ritsu-06161"))
from stage import root,remote,save
from provider import inventory,name,official
out=root/"python/runs/forestcraft_colab/performance_5000/hardware"

def read(p):return json.loads(p.read_text())
def release(reason, *, name=name, out=out, suffixes=("monitor-gpu1","tunnels-gpu1")):
    owners=read(c/"campaign-ownership.json")
    assert name!="sv-elf" and name!=owners.get("learner_session","sv-elf")
    decision=out/"candidate-release.json"
    before=inventory()
    if name in before["active_names"]:
        expected=owners["colab"][name]
        proof=json.loads(remote(name,"tag="+repr(owners["tag"])+"\nboot="+repr(expected["boot"])+"\n"+r"""
from pathlib import Path
import json,os,time
b=Path('/content/sv_rl');w=b/'candidate'
assert (b/'.forestcraft-campaign-id').read_text().strip()==tag
assert Path('/proc/sys/kernel/random/boot_id').read_text().strip()==boot
assert not (b/'forestcraft-job.pid').exists()
def doc(p):return json.loads(p.read_text()) if p.is_file() else None
print(json.dumps(dict(boot=boot,release=(b/'.forestcraft-weight-revision').read_text().strip(),preflight=doc(w/'preflight.json'),
  calibration=doc(w/'pilot/calibration.json'),partial_pilots={p.parent.name:doc(p) for p in (w/'pilot').glob('*/measured.json')},
  production=doc(w/'collect-start.json'),collector=doc(b/'runs/collector/collector.json'),at=time.time())))
"""))
        assert proof["release"]==expected["release"]
        save(out/"candidate-final-receipts.json",proof)
        save(decision,dict(boot=expected["boot"],session=name,reason=reason,before=before,requested=time.time()))
        try:official(["stop","-s",name],timeout=120)
        except (RuntimeError,subprocess.TimeoutExpired):
            if name in inventory()["active_names"]:raise
    else:
        assert decision.is_file() and read(decision)["session"]==name
    end=time.monotonic()+75
    while name in (after:=inventory())["active_names"]:
        if time.monotonic()>end:raise RuntimeError("The provider still lists the measured candidate")
        time.sleep(5)
    result=read(decision);result.update(confirmed_absent=True,after=after);save(decision,result)
    if name in owners["colab"]:
        assert owners["colab"][name]["boot"]==result["boot"]
        del owners["colab"][name];save(c/"campaign-ownership.json",owners)
    for suffix in suffixes:
        subprocess.run(["systemctl","--user","stop","forestcraft-colab-"+suffix],capture_output=True)
    return result

if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("--reason",required=True);a=ap.parse_args()
    receipt=release(a.reason);print(receipt["session"],receipt["confirmed_absent"])
