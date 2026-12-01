"""Inspect the canonical native state at the captured floor-49 transition."""
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(
    os.environ.get("FORESTCRAFT_PROJECT_ROOT") or Path(__file__).resolve().parents[5]
).expanduser().resolve()
TRAINING_PYTHON = os.path.expanduser(os.environ.get("FORESTCRAFT_PYTHON") or sys.executable)

d=Path(__file__).resolve().parent;t=d.parent
src=t/"native-profile/identity-reset/engine"
out=d/"eval3273-diagnostic";out.mkdir(exist_ok=True)
target=out/"engine"
shutil.copytree(src,target,dirs_exist_ok=True,ignore=shutil.ignore_patterns("bin","obj"))
old=(d/"inspected/engine/Sts2Headless/Engine/RunSession.cs").read_text()
a=old.index('            Console.Error.WriteLine("[incident-state]')
b=old.index("            }));",a)+len("            }));\n")
extra=old[a:b].replace("CombatOnly, IsOver, IsVictory,",'''CombatOnly, IsOver, IsVictory,
                totalErrors = GodotShim.ErrorTotal, consecutive = GodotShim.ConsecutiveSameError,
                errorsAtWin = _uiFlows?.ErrorsAtLastWin, priorErrors = _errorBase,
                hasCardChoice = Selector.Pending != null, cardReward = FakeScreens.CardReward != null,
                stateGameOver = s.IsGameOver, nativeResult = GameShim.LastRunVictory,''')
p=target/"Sts2Headless/Engine/RunSession.cs";source=p.read_text()
needle="        if (Fault() is { } why)\n        {\n";assert source.count(needle)==1
p.write_text(source.replace(needle,needle+extra))
pkg=t/"cpu-profile/release-identity/extracted";game=pkg/"game-v0.114.0"
with (out/"build.log").open("wb") as log:
 subprocess.run(["dotnet","publish","engine/Sts2Headless","-c","Release","-r","linux-x64","--self-contained","false",
                 "-p:PublishReadyToRun=true","-p:RuntimeFrameworkVersion=9.0.23","-p:Sts2GameDir="+str(game/"game/v0.114.0"),"-o",str(out/"publish")],
                cwd=out,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=160)
with (out/"replay.log").open("wb") as log:
 subprocess.run([TRAINING_PYTHON,"-I",str(d/"replay.py"),"--package",str(pkg),"--dll",str(out/"publish/Sts2Headless.dll"),
                 "--versions","3273","--label","eval3273-inspected"],stdout=log,stderr=subprocess.STDOUT,check=True,timeout=120)
result=json.loads((d/"eval3273/result.json").read_text())[0]
actual=json.loads((d/"eval3273-inspected/result.json").read_text())[0]
for key in ("seed","action_index","floor","hp","stuck","done","decision","recent"):assert result[key]==actual[key]
lines=(d/"eval3273-inspected/3273.log").read_text().splitlines()
states=[json.loads(line.split(" ",1)[1]) for line in lines if line.startswith("[incident-state]")]
assert states
evidence=dict(lineage=hashlib.sha256((game/"engine/Sts2Headless/bin/Release/net9.0/Sts2Headless.dll").read_bytes()).hexdigest(),
              captured_terminal={k:actual[k] for k in ("version","seed","action_index","floor","hp","stuck","done")},states=states)
proof=PROJECT_ROOT / "python/runs/forestcraft_colab/performance_5000/native-identity/eval3273-final-room.json"
proof.write_text(json.dumps(evidence,indent=2)+"\n")
print(states[-1],flush=True)
