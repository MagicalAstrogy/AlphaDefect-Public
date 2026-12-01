"""Record the native CombatWon and pending reward identities at the Calamity failure."""
import os
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

PROJECT_ROOT = Path(
    os.environ.get("FORESTCRAFT_PROJECT_ROOT") or Path(__file__).resolve().parents[5]
).expanduser().resolve()

here=Path(__file__).resolve().parent;t=here.parent;case=here/'calamity-reward';case.mkdir(exist_ok=True)
project=PROJECT_ROOT;src=case/'inspect';out=src/'published';spec=json.loads((t/'checkpoint-io/g4-release.json').read_text());folder=Path(spec['directory'])
if not src.exists():shutil.copytree(project/'engine',src/'engine',ignore=shutil.ignore_patterns('bin','obj','audit','card_stats'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
base=json.loads((folder/'source-hashes.json').read_text())
assert all(sha(project/'engine/Sts2Headless'/k)==v for k,v in base.items())
file=src/'engine/Sts2Headless/Engine/RunSession.cs';text=(project/'engine/Sts2Headless/Engine/RunSession.cs').read_text()
mark='        if (Fault() is { } why)\n        {\n'
assert text.count(mark)==1
new="""            Console.Error.WriteLine("[calamity-state] " + System.Text.Json.JsonSerializer.Serialize(new {
                combatOnly=CombatOnly, nativeRunOver=IsOver, nativeRunWin=IsVictory,
                inCombat=CombatManager.Instance.IsInProgress, starting=CombatManager.Instance.IsStarting,
                sameWonRoom=_uiFlows?.LastWonRoom != null && ReferenceEquals(_uiFlows.LastWonRoom,s.CurrentRoom),
                sameRewardRoom=RewardsFlow.Pending != null && ReferenceEquals(RewardsFlow.Pending.Set.Room,s.CurrentRoom),
                pendingRewards=RewardsFlow.Pending?.Set.Rewards.Select(x => x.GetType().Name).ToArray(),
                originAtWin=_uiFlows?.ErrorsAtLastWin, originBeforeAction=_errorBase,
                errors=GodotShim.ErrorTotal, sameErrors=GodotShim.ConsecutiveSameError,
                pendingCardChoice=Selector.Pending != null, hp=Me.Creature.CurrentHp,
                inflightFaults=_inflight.Count(x => x.Task.IsFaulted)
            }));
"""
file.write_text(text.replace(mark,mark+new))
game=folder/'extracted/game-v0.114.0'
with (case/'inspect-build.log').open('wb') as stream:
    subprocess.run(['dotnet','publish','engine/Sts2Headless','-c','Release','-r','linux-x64','--self-contained','false','-p:PublishReadyToRun=true',
        '-p:RuntimeFrameworkVersion=9.0.23','-p:UseSharedCompilation=false','-p:Sts2GameDir='+str(game/'game/v0.114.0'),'-o',str(out)],
        cwd=src,stdout=stream,stderr=subprocess.STDOUT,timeout=210,check=True)
subprocess.run([sys.executable,str(here/'replay.py'),'--package',str(folder/'extracted'),'--dll',str(out/'Sts2Headless.dll'),'--versions','12931','--label','calamity-reward/probe'],check=True,timeout=130)
rows=[json.loads(l.partition('] ')[2]) for l in (case/'probe/12931.log').read_text().splitlines() if l.startswith('[calamity-state] ')]
result=json.loads((case/'probe/result.json').read_text())[0]
assert rows and result['actions_expected']==result['action_index']==172 and result['stuck']
proof=dict(native_source=spec['native'],diagnostic=sha(out/'Sts2Headless.dll'),seed=result['seed'],steps=172,states=rows)
(case/'observed.json').write_text(json.dumps(proof,indent=2));print(rows[-1])
