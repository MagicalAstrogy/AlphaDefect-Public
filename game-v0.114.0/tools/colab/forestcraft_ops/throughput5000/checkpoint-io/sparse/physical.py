"""Measure identical checkpoint streams and physical block allocation on the currently assigned learner."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

lab=Path(__file__).resolve().parent;here=lab.parent;sys.path.insert(0,str(here))
from release import read,record,run,save
from stage_io import g4,m,overlay
work='sparse-checkpoint-trial'

def main():
    start=read(here/'g4-started.json')
    # Run this additional disk workload after the bounded before/after field comparison on the same VM.
    while not (here/'inode-trial-result.json').is_file():
        if read(run/'archetypes_state.json')['mastered']:return
        time.sleep(25)
    from release import root
    source=(root/'python/sts2rl/checkpoint_io.py').read_bytes()
    scripts={'checkpoint_bytes.py':source,
             'verify_bytes.py':(lab/'verify_bytes.py').read_bytes().replace(
                 b'from checkpoint_bytes import BLOCK_BYTES,write_checkpoint_bytes',
                 b'from checkpoint_bytes import _BLOCK_BYTES as BLOCK_BYTES, _write_checkpoint_bytes as write_checkpoint_bytes')}
    remote=g4.remote_program("""
import io,tarfile,psutil
assert int((b/'forestcraft-job.pid').read_text())==pid and psutil.virtual_memory().available>8*(2**30)
folder=b/stage/name;folder.mkdir(mode=0o700,exist_ok=True);record=folder/'started.json'
with tarfile.open(fileobj=io.BytesIO(sys.stdin.buffer.read())) as tar:
 assert set(tar.getnames())==set(digests)
 for n,h in digests.items():
  body=tar.extractfile(n).read();assert hashlib.sha256(body).hexdigest()==h;compile(body,n,'exec')
  dest=folder/n
  if dest.exists():assert sha(dest)==h
  else:dest.write_bytes(body)
if not record.exists():
 pin=folder/'source.pt'
 if not pin.exists():os.link(b/'runs/forestcraft/latest.pt',pin)
 assert pin.stat().st_size>400000000 and shutil.disk_usage(folder).free>4*(2**30)
 with (folder/'physical.json').open('wb') as out,(folder/'probe.log').open('ab') as log:
  child=subprocess.Popen(['nice','-n','15',sys.executable,'-u',str(folder/'verify_bytes.py'),str(pin),str(folder),'plain','sparse','sparse','plain'],
    cwd=folder,env=dict(os.environ,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1'),stdin=subprocess.DEVNULL,stdout=out,stderr=log,start_new_session=True)
 desc=dict(child=child.pid,learner=pid,at=time.time());record.write_text(json.dumps(desc))
else:desc=json.loads(record.read_text())
print(json.dumps(desc))""",stage=start['stage'],pid=start['pid'],name=work,digests={k:hashlib.sha256(v).hexdigest() for k,v in scripts.items()})
    job=json.loads(m.remote(m.leader,remote,overlay(scripts),timeout=75));record('sparse-probe',job)
    deadline=time.monotonic()+1050
    while time.monotonic()<deadline:
        check=g4.remote_program("""
folder=b/stage/name;f=folder/'physical.json';proc=Path('/proc')/str(child)/'cmdline'
if f.exists() and f.stat().st_size>0:
 try:
  data=json.loads(f.read_text())
 except ValueError:data=None
 if data:
  pin=folder/'source.pt'
  if pin.exists():
   assert sha(pin)==data['source_sha'];pin.unlink()
  print(json.dumps(data));sys.exit()
if proc.exists() and os.fsencode(folder/'verify_bytes.py') in proc.read_bytes().split(bytes(1)):print(json.dumps(dict(running=True)))
else:raise RuntimeError((folder/'probe.log').read_text()[-650:])""",stage=start['stage'],name=work,child=job['child'])
        try:data=json.loads(m.remote(m.leader,check,timeout=70))
        except (OSError,subprocess.TimeoutExpired):time.sleep(12);continue
        except RuntimeError as exc:
            if not any(word in str(exc).lower() for word in ('broken pipe','connection','mux_client','timed out','control socket')):raise
            time.sleep(12);continue
        if data.get('running'):time.sleep(14);continue
        assert data['counts']==[163,124,38,162] and data['edge_cases']==6 and len(data['rows'])==4
        plain=[r for r in data['rows'] if r['mode']=='plain'];sparse=[r for r in data['rows'] if r['mode']=='sparse']
        assert len({r['logical'] for r in data['rows']})==1
        data.update(pid=start['pid'],boot=start['boot'],release=start['release'],writer_source=hashlib.sha256(source).hexdigest(),
           allocation_fraction=max(r['allocated'] for r in sparse)/min(r['allocated'] for r in plain))
        record('sparse-physical',data);return
    raise TimeoutError('Sparse checkpoint comparison still running')
if __name__=='__main__':main()
