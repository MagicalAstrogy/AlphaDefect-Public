"""Replay three previously interrupted Victoria death hooks on the exact requested native engine."""
import hashlib,json,sys
from pathlib import Path
project=Path(sys.argv[1]);dll=Path(sys.argv[2]);sys.path.insert(0,str(project/'python'))
from sts2env import DecisionKind,Sts2Env
from sts2env.protocol import parse
cases=json.loads(sys.stdin.read());out=[]
with Sts2Env(labels=False,dll=dll) as env:
 for r in cases:
  env._proc.send(dict(r['req'],op='reset',labels=False,replay=r['actions']))
  o=parse(env._proc.recv());assert o.decision==DecisionKind.COMBAT and o.num_actions>0 and o.hp>0,(r['version'],o.decision.name,o.hp)
  out.append(dict(version=r['version'],actions=len(r['actions']),floor=o.floor,hp=o.hp,choices=o.num_actions))
print(json.dumps(dict(native=hashlib.sha256(dll.read_bytes()).hexdigest(),cases=out)))
