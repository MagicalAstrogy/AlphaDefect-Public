"""Verify event, fault, and reward ordering on the native first-boss transition."""
import os
import json
from pathlib import Path
import shutil
import subprocess
import sys
import arrow_branches as b

PROJECT_ROOT = Path(
    os.environ.get("FORESTCRAFT_PROJECT_ROOT") or Path(__file__).resolve().parents[5]
).expanduser().resolve()

base=PROJECT_ROOT
d=b.here/'arrow-branches';stage=d/'diagnostic'
reference=json.loads((Path(b.release['directory'])/'source-hashes.json').read_text())
assert all(b.sha(base/'engine/Sts2Headless'/name)==value for name,value in reference.items())
src=stage/'engine'
shutil.copytree(base/'engine',src,dirs_exist_ok=True,ignore=shutil.ignore_patterns('bin','obj','audit','card_stats','catalog'))
file=src/'Sts2Headless/Engine/RunSession.cs'
mark='        if (Fault() is { } why)\n        {\n'
code=file.read_text();assert code.count(mark)==1
file.write_text(code.replace(mark,mark+'''            Console.Error.WriteLine("[arrow-state] " + System.Text.Json.JsonSerializer.Serialize(new {
                stage=Stage,next=_nextEncounter,win=IsVictory,hp=Me.Creature.CurrentHp,
                combatOnly=CombatOnly,runOver=s.IsGameOver,inCombat=CombatManager.Instance.IsInProgress,starting=CombatManager.Instance.IsStarting,
                sameWonRoom=_uiFlows?.LastWonRoom != null && ReferenceEquals(_uiFlows.LastWonRoom,s.CurrentRoom),
                sameRewardRoom=RewardsFlow.Pending != null && ReferenceEquals(RewardsFlow.Pending.Set.Room,s.CurrentRoom),
                atWin=_uiFlows?.ErrorsAtLastWin,before=_errorBase,errors=GodotShim.ErrorTotal,consecutive=GodotShim.ConsecutiveSameError,
                pendingCardChoice=Selector.Pending != null,inflightFaults=_inflight.Count(x => x.Task.IsFaulted)
            }));
'''))
with (stage/'build.log').open('wb') as f:
 subprocess.run(['dotnet','publish','engine/Sts2Headless','-c','Release','-r','linux-x64','--self-contained','false',
                 '-p:PublishReadyToRun=true','-p:RuntimeFrameworkVersion=9.0.23','-p:UseSharedCompilation=false',
                 '-p:Sts2GameDir='+str(b.game/'game/v0.114.0'),'-o',str(stage/'published')],cwd=stage,stdout=f,stderr=subprocess.STDOUT,check=True)
rows=[json.loads(l.split(' ',1)[1]) for l in (b.here/'search/engine_s0.log').open() if l.startswith('[stuck-detail]')]
with (stage/'observed.log').open('w') as log,b.Sts2Env(stage/'published/Sts2Headless.dll',labels=True,log=log) as env:
 b.vocab=env.vocab()
 for r in rows:assert b.replay(env,r,False)['reproduced']
states=[json.loads(l.split(' ',1)[1]) for l in (stage/'observed.log').open() if l.startswith('[arrow-state]')]
(d/'observed.json').write_text(json.dumps(dict(source=b.sha(b.dll),diagnostic=b.sha(stage/'published/Sts2Headless.dll'),cases=len(rows),states=states),indent=1)+'\n')
print(len(states),states[0])
