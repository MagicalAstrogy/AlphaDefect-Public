"""Reproduce every native stop and both step limits in the first 515 updates after the panel rollout."""
import collections
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

PROJECT_ROOT = Path(
    os.environ.get("FORESTCRAFT_PROJECT_ROOT") or Path(__file__).resolve().parents[5]
).expanduser().resolve()

here=Path(__file__).resolve().parent
t=here.parent
run=PROJECT_ROOT / "python/runs/forestcraft_colab"
before=json.loads((t/"boss-panel-parity/g4-started.json").read_bytes())
window=(before["version"]+1,38900)
rows=[r for line in (run/"stuck.jsonl").open() if window[0] <= (r:=json.loads(line))["version"] <= window[1]]
assert rows and all(r.get("rank") in range(8) and r["req"].get("op")=="reset" for r in rows)
versions=sorted({r["version"] for r in rows})
raw=t/"native-incidents-late"
arms={}
for arm,source in (("deployed",t/"boss-panel-parity"),("candidate",here)):
    release=json.loads((source/"g4-release.json").read_bytes())
    content=Path(release["directory"])/"extracted"
    label=f"panel-{window[0]}-{window[1]}-{arm}"
    if arm=="candidate":label+="-"+release["native"][:12]
    else:
        previous=run/"performance_5000/alberta-action/heldout-incidents.json"
        if previous.is_file():
            proof=json.loads(previous.read_bytes())
            assert all(r["deployed"]["native"]==release["native"] for r in proof["records"])
        else:
            label+="-"+release["native"][:12]
    result=raw/label/"result.json"
    if not result.exists():
        with (here/(label+".log")).open("wb") as f:
            subprocess.run([sys.executable,str(raw/"replay.py"),"--package",str(content),"--label",label,"--versions",*map(str,versions)],
                           stdout=f,stderr=subprocess.STDOUT,check=True,env=dict(os.environ,DOTNET_EnableWriteXorExecute="0",DOTNET_TieredPGO="1"))
    records=json.loads(result.read_bytes())
    assert len(records)==len(rows)
    arms[arm]={}
    for row in records:
        log=(raw/label/row["log"]).read_text(errors="replace")
        rec=dict(stuck=row["stuck"],done=row["done"],legal=row["decisions"],hp=row["hp"],floor=row["floor"],
                 input_error=row["error"],recovered=log.count("[finished-card-error]"),matched_steps=row["action_index"],
                 expected_steps=row["actions_expected"],native=release["native"],
                 error_lines=[s[:600] for s in log.splitlines() if s.startswith(("[error]","[game-error]","[finished-card-error]"))][:6])
        arms[arm][(row["version"],row["rank"])]=rec
records=[]
for row in rows:
    k=row["version"],row["rank"]
    a,b=arms["deployed"][k],arms["candidate"][k]
    records.append(dict(version=k[0],rank=k[1],mode=row["req"]["mode"],reason=row["reason"],deployed=a,candidate=b))
summary=dict(window=window,reported=len(rows),sampled_actions=sum(len(r["actions"]) for r in rows),
             exact_prefixes={arm:sum(r[arm]["matched_steps"]==r[arm]["expected_steps"] and not r[arm]["input_error"] for r in records) for arm in arms},
             restored_choices=sum(r["deployed"]["stuck"] and not r["candidate"]["stuck"] and r["candidate"]["legal"]>0 and r["candidate"]["recovered"]>0 for r in records),
             changed_terminals=sum(r["deployed"]["done"]!=r["candidate"]["done"] for r in records),records=records)
for folder in (here,run/"performance_5000"/here.name):
    path=folder/"heldout-incidents.json";tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(summary,indent=2,ensure_ascii=False)+"\n");os.replace(tmp,path)
