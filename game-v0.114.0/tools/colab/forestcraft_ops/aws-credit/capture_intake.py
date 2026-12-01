"""Keep a count-only receipt for the two AWS ranks until the learner-side comparison is complete."""
import json,runpy,sys,time
from pathlib import Path

def main():
    sys.argv = sys.argv[1:]
    script = Path(sys.argv[0]).resolve()
    sys.path.insert(0, str(script.parents[2] / 'python'))
    import numpy as np
    from sts2rl import bridge
    from sts2rl.actor import MODE_RUN
    original = bridge.encode
    base = Path('/content/sv_rl')
    receipt = (base/'intake.jsonl').open('a',encoding='utf-8',buffering=1)
    def encode(item):
        wire = original(item)
        if isinstance(item, (list,tuple)) and len(item)==3 and item[0]=='traj' and not (base/'acceptance.complete').exists():
            _,rank,t=item
            vers=np.asarray(t['vers'])
            deferred=t['mode']==MODE_RUN and bool(t.get('gid'))
            macro=np.asarray(t['macro'],dtype=bool) if deferred else np.zeros(len(vers),dtype=bool)
            counts=[[int(v),int(np.count_nonzero((vers==v)&~macro)),int(np.count_nonzero((vers==v)&macro))] for v in np.unique(vers)]
            rec=dict(rank=int(rank),n=int(t['len']),versions=counts,gid=t.get('gid') if deferred else None,segment=bool(t.get('segment')),time=float(t['t_send']))
            receipt.write(json.dumps(rec,separators=(',',':'))+'\n')
        return wire
    bridge.encode=encode
    runpy.run_path(str(script),run_name='__main__')
if __name__=='__main__':main()
