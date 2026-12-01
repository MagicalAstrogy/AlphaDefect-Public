"""Run one CPU actor with the same live weights, optionally splitting a heavily padded batch."""
import json,os,time
from pathlib import Path
import numpy as np

def split_groups(lengths, width, pool_count):
    n=len(lengths)
    if n<2 or (width*n-int(lengths.sum()))<24:return None
    order=np.argsort(lengths,kind='stable');sorted_lengths=lengths[order]
    splits=np.flatnonzero(np.diff(sorted_lengths)>0)+1
    if not len(splits):return None
    cost=n*(width+pool_count)
    alternatives=splits*(sorted_lengths[splits-1]+pool_count)+(n-splits)*(width+pool_count)
    best=int(alternatives.argmin());saved=cost-int(alternatives[best])
    if saved<24 or saved<.35*cost:return None
    at=int(splits[best]);low=np.sort(order[:at]);high=np.sort(order[at:])
    return [(low,max(1,int(lengths[low].max()))),(high,width)]

def run_actor(rank,*args):
    import sts2rl.features as features
    from sts2rl.actor import run_actor as original
    assert original is not run_actor and rank in (600,601)
    native=features._groups;root=Path(__file__).resolve().parent
    active=False;epoch='';next_check=0.;calls=0;changed=0;rows=0;saved=0
    stats=root/f'rank-{rank}.json'
    def grouped(lengths,width):
        nonlocal active,epoch,next_check,calls,changed,rows,saved
        now=time.monotonic()
        if now>=next_check:
            state=json.loads((root/'assignment.json').read_text());mode=state['arm']
            if mode!=epoch:
                epoch=mode;calls=changed=rows=saved=0
            active=rank in state['treated'];next_check=now+2
            v=dict(rank=rank,pid=os.getpid(),arm=epoch,treated=active,batches=calls,changed=changed,rows=rows,tokens_saved=saved,time=time.time())
            t=stats.with_suffix('.next');t.write_text(json.dumps(v));os.replace(t,stats)
        calls+=1;rows+=len(lengths)
        if active and len(lengths)<features.MIN_GROUPED:
            splits=split_groups(lengths,width,features.N_POOLS)
            if splits:
                changed+=1;saved+=width*len(lengths)-sum(k*len(idx) for idx,k in splits);return splits
        return native(lengths,width)
    features._groups=grouped
    try:return original(rank,*args)
    finally:features._groups=native
