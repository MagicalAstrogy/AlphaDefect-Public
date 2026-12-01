"""Verify the predecessor, both protocol versions, realized game effects, and source provenance."""
import hashlib
import json
import os
import struct
import subprocess
import sys
import time
from pathlib import Path

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent / 'glade-lesson'))
from build_roles import read, save, sha, root, run

work = here / 'conditional-previews'
public = run / 'performance_5000/learning-diagnostics'
parent = read(here.parent / 'glade-lesson/g4-release.json')
old = Path(parent['directory'])/'extracted/game-v0.114.0/engine/Sts2Headless/bin/Release/net9.0/Sts2Headless.dll'
new = work / 'published/Sts2Headless.dll'


def r2r(path):
    image = path.read_bytes()
    pe, = struct.unpack_from('<I',image,60)
    assert image[pe:pe+4] == b'PE\x00\x00'
    n, = struct.unpack_from('<H',image,pe+6)
    opt_size, = struct.unpack_from('<H',image,pe+20)
    opt = pe+24
    table = opt+opt_size
    def offset(rva):
        for i in range(n):
            span,base,raw_size,raw = struct.unpack_from('<IIII',image,table+40*i+8)
            if base <= rva < base + max(span,raw_size): return raw+rva-base
        raise ValueError('Invalid R2R relative offset')
    magic, = struct.unpack_from('<H',image,opt)
    data_directory = opt + {0x10b:96,0x20b:112}[magic]
    cli = offset(struct.unpack_from('<I',image,data_directory+8*14)[0])
    native = offset(struct.unpack_from('<I',image,cli+64)[0])
    sig,major,minor=struct.unpack_from('<IHH',image,native)
    assert sig == 0x00525452
    return [major,minor]


def gameplay(state):
    return {**state,'orbs':[(orb['kind'],orb['fields'][:3]) for orb in state['orbs']]}


def verify():
    assert sha(old)==parent['native'] and r2r(old)==r2r(new)
    report={}
    for fmt in (29,30):
        cases = []
        for label,dll in [('reference',old),('corrected',new)]:
            tag=f'{label}-v{fmt}'
            with (work/(tag+'.log')).open('w') as log:
                subprocess.run([sys.executable,str(here/'probe_previews.py'),tag,'--format',str(fmt),'--dll',str(dll)],
                               stdout=log,stderr=subprocess.STDOUT,check=True,timeout=120)
            result=read(public/f'conditional-previews-{tag}.json')
            assert result['native']==sha(dll)
            cases.append(result['cases'])
        reference,corrected=cases
        assert corrected.keys()==reference.keys()
        same_frames=0; actions=0
        for kind in corrected:
            for left,right in zip(reference[kind],corrected[kind],strict=True):
                assert left['format']==right['format']==fmt
                assert (left['action'],left['decision'],left['next_choices'])==(right['action'],right['decision'],right['next_choices'])
                assert all(gameplay(left[key])==gameplay(right[key]) for key in ('before','after'))
                same_frames += (left['frame']==right['frame'] and left['next_frame']==right['next_frame'])
                actions += 1
        if fmt==29: assert same_frames==actions
        else:
            assert corrected['wisp'][2]['preview'][4:9]==[0]*5
            assert reference['wisp'][2]['preview'][6]==1 and reference['wisp'][2]['preview'][8]==1
            assert corrected['springbloom'][0]['preview'][13]==1 and reference['springbloom'][0]['preview'][13]==0
            assert corrected['oberon'][-2]['preview'][6]==0 and corrected['oberon'][-2]['preview'][13]==1
            assert reference['oberon'][-2]['preview'][6]==58
            assert corrected['oberon'][-1]['preview'][4:7]==[58,2,116] and reference['oberon'][-1]['preview'][5:7]==[1,58]
            old_orb=reference['amulet'][-1]['after']['orbs'][0]
            orb=corrected['amulet'][-1]['after']['orbs'][0]
            assert old_orb['source']=='<pad>' and orb['source'].endswith('CARD_DARKHAVEN_GRACE')
        report[str(fmt)]=dict(identical_gameplay_actions=actions,identical_pre_and_post_frames=same_frames)
    ref_tree=here.parent/'native-incidents-late/glade-chain/source'
    def sources(directory):
        return {str(f.relative_to(directory)):sha(f) for f in (directory/'engine/Sts2Headless').rglob('*.cs')
                if not {'bin','obj'}.intersection(f.relative_to(directory).parts)}
    before,after=sources(ref_tree),sources(root)
    assert set(before)==set(after) and len(before)==85
    changed={k:{'before':before[k],'after':after[k]} for k in before if before[k]!=after[k]}
    assert len(changed)==7
    suite=(here/'preview-full-suite.log').read_text().splitlines()[-1]
    assert '53 passed, 1 skipped' in suite,suite
    proof=dict(incumbent=sha(old),candidate=sha(new),r2r=r2r(new),project_sources=len(after),changes=changed,
               new_test='python/tests/test_forestcraft_previews.py',test_sha=sha(root/'python/tests/test_forestcraft_previews.py'),
               suite=suite,protocol_comparison=report,verified_at=time.time())
    save(work/'verified.json',proof);save(public/'conditional-previews-verified.json',proof)


if __name__=='__main__': verify()
