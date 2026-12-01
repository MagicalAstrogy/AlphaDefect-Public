"""Resume the unchanged G4 learner at a committed, externally stored checkpoint on the corrected native."""
import json
from pathlib import Path
import sys
import time
from package_arrow import here,t,root,run,read,save,sha,record,source
import roll_roles as roles
sys.path.insert(0,str(t/'puppet-revival'))
import primary_roll as handoff
def call(body,payload=b'',timeout=70,**params):
    setup="""
work=b/'throughput5000/arrow-native-handoff'
work.mkdir(mode=0o700,exist_ok=True)
def value(p):return json.loads(p.read_text())
def atom(p,x):
 tmp=p.with_suffix('.incoming');tmp.write_text(json.dumps(x,indent=2));tmp.replace(p)
"""
    return json.loads(handoff.m.remote(handoff.m.leader,handoff.g4.remote_program(setup+body,**params),payload,timeout=timeout))
def main():
    current=read(t/'macro-cuts/g4-started.json');spec=read(here/'g4-release.json');parent=source('g4')
    assert spec['parent']==current['release']==parent['bundle'] and spec['config_sha']==current['config_sha']==parent['config_sha']
    assert spec['source_native']==current['native'] and spec['next_cap']==current['cap']
    # The existing handoff gate validates the cap, config, source PID, all slots and external backup.
    original=read(t/'puppet-revival/gate-source.json')
    assert original['source_sha']==sha(t/'sparse-primary/primary_guest.py')
    save(here/'gate-source.json',original)
    handoff.here=here;handoff.old=current;handoff.spec=spec;handoff.record=record;handoff.stage=roles.stage;handoff.call=call
    handoff.main()
if __name__=='__main__':main()
