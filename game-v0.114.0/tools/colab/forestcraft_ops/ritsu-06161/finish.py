"""Close only the deployment audit after independent proof and collect a precise handoff to performance work."""
import hashlib
import json
import time
from pathlib import Path

from stage import meta, reports, remote, save


def finish():
    report=reports/"acceptance.json"
    a=json.loads(report.read_text());digest=hashlib.sha256(report.read_bytes()).hexdigest()
    clr=json.loads((reports/"loaded-clr.json").read_text())
    assert sum(len(es) for es in clr.values())==130 and all(
        e["identities"]==["STS2-RitsuLib.Runtime, Version=0.6.16.1, Culture=neutral, PublicKeyToken=null"]
        for es in clr.values() for e in es)
    assert a["release"]==meta["bundle"] and a["loaded_checkpoint"]["optimizer_equal"] and a["curriculum_equal"]
    proof={"acceptance_sha256":digest,"ppo":a["first_accepted"]["version"],"post_end":a["after"]["end_version"],
           "release":a["release"],"expected_pid":a["checkpoint"]["new_pid"]}
    src=r"""
from pathlib import Path
import json,time,os
b=Path('/content/sv_rl');w=b/'ritsu-06161';p=int((b/'forestcraft-job.pid').read_text())
assert p==proof['expected_pid'] and b'/content/sv_rl/ritsu-06161/release/game-v0.114.0/python/train_defect.py' in Path(f'/proc/{p}/cmdline').read_bytes().split(bytes(1))
s=json.loads((b/'runs/forestcraft/status.json').read_text())
assert s['version']>=proof['post_end']
marker=w/'acceptance.complete'
if marker.exists():
    x=json.loads(marker.read_text());assert x['acceptance_sha256']==proof['acceptance_sha256']
else:
    x=dict(proof,at_version=s['version'],at_steps=s['total_steps'],at_time=time.time())
    t=marker.with_suffix('.pending');t.write_text(json.dumps(x,indent=2));os.replace(t,marker)
print(json.dumps(x))
"""
    done=json.loads(remote("sv-elf","proof="+repr(proof)+"\n"+src))
    save(reports/"completed.json",done)
    return done


if __name__=="__main__":
    print(finish())
