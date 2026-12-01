"""Verify the exact candidate files, native rules and complete checkpoint on the assigned learner host."""
import hashlib
import json
import sys
import time
from pathlib import Path
from release import build,here,previews,read,record,out,root,run,sha,t
sys.path.insert(0,str(t/'forest-training-mix'))
from preview_roll import expected_frames, g4, m, overlay, q

def suites():
    spec=build()
    archive=read(here/'g4-suite.json')
    assert archive['bundle']==spec['bundle'] and archive['passed']==52
    parts=[(here/('public-suite-'+n+'.log')).read_text().strip().splitlines()[-1] for n in 'abc']
    assert parts[0].startswith('1 passed in') and parts[1].startswith('53 passed, 1 skipped, 1 deselected in') and parts[2].startswith('2 passed in'), parts
    public=dict(invocations=parts,passed=56,skipped=1,native=spec['native'],python=spec['delta'],at=time.time())
    record('public-suite',public)
    return spec

def preflight():
    spec=suites();src=read(t/'step-continuation/started.json')
    prior=read(previews/'g4-preflight.json')
    assert prior['source_pid']==src['pid'] and prior['native']==spec['native']
    assert not read(run/'archetypes_state.json')['mastered']
    directory=Path(spec['directory']);img=directory/'extracted'
    fixture='game-v0.114.0/python/tests/fixtures/forestcraft_glade_boss_pair.json'
    payload={'native_probe.py':(q/'native_probe.py').read_bytes(),'probe_previews.py':(t/'forest-training-mix/probe_previews.py').read_bytes(),
             fixture:(img/fixture).read_bytes(),'file-hashes.json':(directory/'file-hashes.json').read_bytes(),'manifest.json':(directory/'manifest.json').read_bytes()}
    payload.update({k:(img/k).read_bytes() for k in spec['changes']})
    params=dict(role='g4',boot=src['boot'],pid=src['pid'],old_native=src['native'],native=spec['native'],stage=spec['runtime_stage'],
                source_stage=src['stage'],ritsu=prior['probe']['ritsu'],parent=src['release'],bundle=spec['bundle'],file_count=spec['files'],
                changes=spec['changes'],preview_expected=expected_frames(),payload={k:hashlib.sha256(v).hexdigest() for k,v in payload.items()})
    if not (here/'g4-preflight.json').exists():
        result=json.loads(m.remote(m.leader,g4.remote_program((q/'stage_guest.py').read_text(),plan=params),overlay(payload),timeout=270))
        assert result['bundle']==spec['bundle'] and result['native']==spec['native'] and result['files']==spec['files']
        assert result['probe']['previews']==expected_frames()
        record('g4-preflight',result)
    else:assert read(here/'g4-preflight.json')['bundle']==spec['bundle']
    if (here/'g4-checkpoint-probe.json').exists():return
    # Each write uses an isolated temporary path on the training filesystem and a pinned read-only snapshot.
    body=g4.remote_program("""
import psutil,tempfile
p=psutil.Process(pid);assert int((b/'forestcraft-job.pid').read_text())==pid and stage_old in str(p.cmdline())
source=b/'runs/forestcraft';dest=b/stage;project=dest/'release/game-v0.114.0/python'
assert sha(b/'memory-update/train-config.json')==old_cfg and sha(dest/'release'/member)==new_cfg
assert json.loads((dest/'release'/member).read_text())==dict(json.loads((b/'memory-update/train-config.json').read_text()),checkpoint_write_ahead=8)
assert psutil.virtual_memory().available>8*(2**30)
sys.path.insert(0,str(project))
import torch
from sts2rl.checkpoint_io import BufferedCheckpointWriter
torch.set_num_threads(1);torch.set_num_interop_threads(1)
def same(x,y):
 if isinstance(x,torch.Tensor):return x.dtype==y.dtype and x.shape==y.shape and torch.equal(x,y)
 if isinstance(x,dict):return x.keys()==y.keys() and all(same(v,y[k]) for k,v in x.items())
 if isinstance(x,(list,tuple)):return type(x)==type(y) and len(x)==len(y) and all(same(a,b) for a,b in zip(x,y))
 return x==y
with tempfile.TemporaryDirectory(dir=dest) as tmp:
 folder=Path(tmp);pin=folder/'source.pt';os.link(source/'latest.pt',pin)
 snapshot=torch.load(pin,mmap=True,weights_only=False,map_location='cpu')
 state=[len(snapshot['state']),len(snapshot['opt']['state']),len(snapshot['muon']['buf']),len(snapshot['ema'])]
 assert state==[163,124,38,162] and snapshot['obs_format']==30
 output=folder/'latest.pt';rows=[]
 for method in ('synchronous','buffered'):
  tic=time.monotonic()
  if method=='synchronous':
   torch.save(snapshot,output.with_suffix('.tmp'));os.replace(output.with_suffix('.tmp'),output);returned=time.monotonic()
  else:
   writer=BufferedCheckpointWriter(output,8);writer.save(snapshot);returned=time.monotonic();writer.close()
  done=time.monotonic();restored=torch.load(output,mmap=True,weights_only=False,map_location='cpu')
  assert same(snapshot,restored);del restored
  rows.append(dict(method=method,returned_s=returned-tic,published_s=done-tic,bytes=output.stat().st_size,equal=True));output.unlink()
 proof=dict(pid=pid,boot=boot,stage=stage,version=snapshot['version'],steps=snapshot['total_steps'],sha=sha(pin),state=state,rows=rows,at=time.time())
print(json.dumps(proof))
""",pid=src['pid'],stage_old=src['stage'],stage=spec['runtime_stage'],old_cfg=spec['previous_config'],new_cfg=spec['config_sha'],member=spec['config_member'])
    result=json.loads(m.remote(m.leader,body,timeout=300,nice=True));assert result['state']==[163,124,38,162]
    record('g4-checkpoint-probe',result)

if __name__=='__main__':preflight()
