"""Stage the previously validated episode-boundary recycling with the current GCE codec repair."""
import base64
import hashlib
import io
import json
from pathlib import Path
import sys
import tarfile
import time
from package_arrow import here,t,read,save,sha,record
sys.path.insert(0,str(t/'aws-memory'));import aws_roll
w=t/'weight-reconnect';memory=t/'aws-memory';src=here/'gce-source';candidate=here/'gce-candidate'
original=read(memory/'gce-observation.json');old=read(w/'admission.json')
assert old['pid']==original['pid'] and old['boot']==original['boot'] and old['role_dir']==original['project'] and old['maps']==30
newstage=Path('/content/sv_rl/throughput5000/gce-episode-arrow')/'role'
def prepare():
    src.mkdir(exist_ok=True);candidate.mkdir(exist_ok=True)
    members=['python/sts2rl/actor.py','python/sts2env/env.py','python/sts2rl/bridge.py','tools/remote/remote_actors.py']
    if not (src/'verified.json').exists():
        code="""from pathlib import Path
import io,tarfile,sys
assert Path('/proc/sys/kernel/random/boot_id').read_text().strip()==boot
b=Path(project);buf=io.BytesIO()
with tarfile.open(fileobj=buf,mode='w:gz',dereference=True) as arc:
 for name in members:arc.add(b/name,arcname=name,recursive=False)
sys.stdout.buffer.write(buf.getvalue())"""
        body=aws_roll.remote('gce','boot='+repr(old['boot'])+'\nproject='+repr(original['project'])+'\nmembers='+repr(members)+'\n'+code,timeout=24)
        with tarfile.open(fileobj=io.BytesIO(body)) as arc:
            assert set(arc.getnames())==set(members)
            for k in members:
                path=src/k;path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(arc.extractfile(k).read())
        pins={k:sha(src/k) for k in members}
        assert [pins[k] for k in members[:3]]==[original['actor_sha'],original['env_sha'],old['bridge']]
        save(src/'verified.json',pins)
    pins=read(src/'verified.json');assert all(sha(src/k)==v for k,v in pins.items())
    # The local implementation is the exact async-reset VecEnv already validated on TPU and AWS.
    (candidate/'env.py').write_bytes((memory/'candidate/env.py').read_bytes())
    code=(src/members[0]).read_text();line='env = VecEnv(n, log=open(os.path.join(cfg.run_dir, "engine.log"), "ab"), engine=cfg.engine)'
    assert code.count(line)==1
    code=code.replace(line,line[:-1]+',\n                 recycle_anon_mib=int(os.environ.get("STS2_ACTOR_ENGINE_RECYCLE_MIB", "0")))')
    compile(code,'actor.py','exec');(candidate/'actor.py').write_text(code)
    changes={k:sha(candidate/v) for k,v in aws_roll.names.items()}
    p=dict(source=original['project'],boot=old['boot'],initial=old['pid'],cfg=old['config'],old={k:pins[k] for k in changes},new=changes,
           native=old['native'],unit='forestcraft-gce-collector.service',worlds=30,ranks=[500,501,502],limit_mib=800,entry=members[-1],
           entry_sha=pins[members[-1]],dropin='zzzzzz-forestcraft-episode-arrow.conf')
    if (here/'gce-memory-staged.json').exists():
        prior=read(here/'gce-memory-staged.json')
        assert prior['new']==changes and prior['boot']==old['boot'] and prior['unchanged_data']['python/sts2rl/bridge.py']==old['bridge']
        return p
    edits={k:base64.b64encode((candidate/v).read_bytes()).decode() for k,v in aws_roll.names.items()}
    payload=json.dumps(edits).encode()
    doc=aws_roll.call('replacements=json.load(sys.stdin)\n'+aws_roll.STAGE,timeout=80,data=payload,host='gce',plan=p,directory=newstage)
    assert doc['unchanged_data']['python/sts2rl/bridge.py']==old['bridge'] and doc['old_pid']==old['pid']
    record('gce-memory-staged',doc);return p
def switch():
    p=prepare();pre=read(here/'gce-preflight.json')
    assert pre['source_pid']==p['initial'] and pre['previous']==p['native']
    p.update(next_dll=str(Path(pre['remote_directory'])/'Sts2Headless.dll'),next_native=pre['native'])
    doc=aws_roll.call(aws_roll.SWITCH,timeout=150,host='gce',plan=p,directory=newstage)
    assert doc['boot']==pre['boot'] and doc['limit_mib']==800
    note=dict(pid=doc['pid'],prior=doc['old'],boot=doc['boot'],service=p['unit'],config=doc['config'],worlds=30,native=pre['native'],
              sampler_directory=doc['role_dir'],sampler_sources=doc['new'],limit_mib=doc['limit_mib'],bridge=old['bridge'],time=doc['at'])
    record('gce-process',note);return note
if __name__=='__main__':prepare()
