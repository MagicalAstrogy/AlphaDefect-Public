"""Run the bounded read-only filesystem observer on the existing G4 and retrieve its measurements."""
import collections,hashlib,importlib,json,subprocess,sys,time
from pathlib import Path
here=Path(__file__).resolve().parent;t=here.parent;sys.path.insert(0,str(t/'tpu-v6e1'));m=importlib.import_module('tpu-control');import controller as g
report=m.root/'python/runs/forestcraft_colab/performance_5000/checkpoint-io'

def main():
    current=m.current_learner();script=(here/'observe_guest.py').read_bytes();digest=hashlib.sha256(script).hexdigest()
    entry=g.remote_program('''
import psutil
assert int((b/'forestcraft-job.pid').read_text())==pid
folder=b/'throughput5000/checkpoint-io';folder.mkdir(mode=0o700,exist_ok=True);f=folder/'observe_guest.py';reading=folder/'observation.json';job=folder/'observer.json'
body=sys.stdin.buffer.read();assert hashlib.sha256(body).hexdigest()==digest
if f.exists():assert sha(f)==digest
else:f.write_bytes(body)
if reading.exists():print(json.dumps(dict(finished=True)));sys.exit()
old=json.loads(job.read_text()) if job.exists() else None
if old:
 p=Path('/proc')/str(old['pid'])/'cmdline'
 if p.is_file() and os.fsencode(f) in p.read_bytes().split(bytes(1)):print(json.dumps(old));sys.exit()
with (folder/'observation.log').open('ab') as log:
 child=subprocess.Popen([sys.executable,'-I','-u',str(f),str(pid),boot,stage,'620'],cwd=folder,stdin=subprocess.DEVNULL,stdout=log,stderr=log,start_new_session=True)
value=dict(pid=child.pid,learner=pid,at=time.time());job.write_text(json.dumps(value));print(json.dumps(value))''',pid=current['pid'],stage=current['stage'],digest=digest)
    launched=json.loads(m.remote(m.leader,entry,script,timeout=45));m.save(here/'process.json',launched)
    until=time.monotonic()+780
    while time.monotonic()<until:
        try:
            response=m.remote(m.leader,g.remote_program('''
folder=b/'throughput5000/checkpoint-io';f=folder/'observation.json'
if f.exists():sys.stdout.buffer.write(f.read_bytes())
else:
 d=json.loads((folder/'observer.json').read_text());p=Path('/proc')/str(d['pid'])/'cmdline';print(json.dumps(dict(running=p.is_file() and os.fsencode(folder/'observe_guest.py') in p.read_bytes().split(bytes(1)))))'''),timeout=45)
        except (RuntimeError,OSError,subprocess.SubprocessError):time.sleep(10);continue
        data=json.loads(response)
        if 'samples' in data:
            assert data['pid']==current['pid'] and data['boot']==current['boot'] and len(data['samples'])>=1000
            m.save(here/'observation.json',data)
            slow=[r for r in data['samples'] if r[2]>=3];k=collections.Counter((r[4],r[5],r[6]) for r in slow);durations=[r['end']-r['begin'] for r in data['events'] if r.get('begin') and 'end' in r]
            summary=dict(pid=data['pid'],boot=data['boot'],duration=data['duration'],rows=len(data['samples']),versions=[data['samples'][0][1],data['samples'][-1][1]],
                         captured_checkpoints=len(durations),write_durations_s=durations,samples_status_older_than_3s=len(slow),
                         slow_kernel_states=[[list(s),n] for s,n in k.most_common(18)],free_shm=data['free_shm'],free_run=data['free_run'],source=digest)
            m.save(here/'summary.json',summary);m.save(report/'summary.json',summary);return
        if not data.get('running'):raise RuntimeError('The bounded checkpoint observer ended without a complete sample')
        time.sleep(20)
    raise TimeoutError('Checkpoint observer did not finish')


if __name__=='__main__':main()
