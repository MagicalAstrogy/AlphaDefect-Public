"""Audit actual complete full-run segments against their intact macro reward and value chains."""
from collections import Counter, defaultdict
import json
from pathlib import Path
import struct
import sys
from types import SimpleNamespace

import numpy as np

here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent/'glade-lesson'))
from build_roles import read, save, sha, run
release=read(here.parent/'glade-lesson/g4-release.json')
game=Path(release['directory'])/'extracted/game-v0.114.0'
sys.path.insert(0,str(game/'python'))
from sts2rl import bridge
from sts2rl.train import gae_macro,macro_defer


def distribution(values):
    a=np.asarray(values,dtype='float64')
    if not len(a):return None
    return dict(n=len(a),mean=float(a.mean()),q50=float(np.quantile(a,.5)),q90=float(np.quantile(a,.9)),q99=float(np.quantile(a,.99)),maximum=float(a.max()))


def cohort(label):
    path=here/'step-size'/label;design=read(path/'cohort.json')
    cfg=SimpleNamespace(macro_lam=.95,macro_seg_adv=False,macro_defer_lag=12)
    pending={};joined={};stats=Counter();diff=[];wait=[];errors=[];different_sign=[];by_act=defaultdict(list);cuts=Counter()
    version=design['version']
    for file in design['files']:
        if file['mode']!=1:continue
        body=(path/file['file']).read_bytes();h,_=struct.unpack_from('<QQ',body,4)
        assert __import__('hashlib').sha256(body).hexdigest()==file['sha']
        _,rank,item=bridge.decode(body[20:20+h],body[20+h:])
        gid=item['gid'];assert (item['vers']==version).all() and rank==0
        pending.setdefault(gid,[]).append(item)
        item['fresh']=np.ones(item['len'],bool)
        deferred=macro_defer(item,joined,version,cfg)
        if item.get('segment'):
            assert deferred is None
            continue
        pieces=pending.pop(gid)
        hdr=np.concatenate([j['ragged'].header for j in pieces]);assert hdr[0,13]==0 and (np.diff(hdr[:,13])==1).all()
        cat=lambda k:np.concatenate([j[k] for j in pieces])
        mm=cat('macro');rows=np.flatnonzero(mm);rewards=cat('rewards');vals=cat('values');forced=cat('forced')
        d=deferred;assert d is not None and len(rows)==d['len'] and d['fresh'].all()
        np.testing.assert_array_equal(d['actions'],cat('actions')[rows]);np.testing.assert_array_equal(d['vers'],cat('vers')[rows]);np.testing.assert_array_equal(d['ragged'].header,hdr[rows]);
        # Recompute the complete per-macro Bellman residuals directly from all raw step rewards.
        rr=np.asarray([rewards[i:j].astype(np.float64).sum() for i,j in zip(rows,[*rows[1:],len(mm)])]);v=vals[rows];target=np.zeros(len(rows));acc=0.
        for i in reversed(range(len(rows))):
            delta=rr[i]+(float(v[i+1]) if i+1<len(v) else 0)-float(v[i]);acc=delta+.95*acc;target[i]=acc
            if forced[rows[i]]:acc=0.
        errors.append(float(np.max(np.abs(target-d['adv']))));assert errors[-1]<2e-5
        segment=[];delays=[]
        for j in pieces:
            a=np.zeros(j['len'],np.float32);r=np.zeros_like(a)
            gae_macro(j['values'],j['rewards'],j['macro'],.95,a,r,j['forced'],float(j['boot']))
            segment.extend(a[j['macro']]);delays.extend([item['t_send']-j['t_send']]*int(j['macro'].sum()))
        distance=np.abs(target-segment);diff.extend(distance);different_sign.extend((target*np.asarray(segment)<0).tolist());wait.extend(delays)
        for act in np.unique(hdr[rows,6]):by_act[int(act)].extend(distance[hdr[rows,6]==act]);
        cuts.update({'macro_decisions':len(rows),'exploration_cuts':int(forced[rows].sum())})
        stats.update(episodes=1,wins=int(item['win']),segments=len(pieces),decisions=len(mm),macro_decisions=len(rows));
    return dict(version=version,cohort=sha(path/'cohort.json'),complete=stats,terminally_incomplete_at_capture_end=len(pending),
                unreconstructed_advantage_worst_abs=max(errors),whole_vs_segment_abs_advantage_change=distribution(diff),
                opposite_advantage_sign_fraction=float(np.mean(different_sign)),by_act={k:distribution(v) for k,v in by_act.items()},
                original_local_segment_to_terminal_seconds=distribution(wait),exploration=cuts)


if __name__=='__main__':
    save(run/'performance_5000/learning-diagnostics/macro-targets.json',dict(source=sha(game/'python/sts2rl/train.py'),
          train=cohort('train'),holdout=cohort('holdout'),measurement='Exact completed trajectories of a frozen v10865 actor in two local native worlds. Queue delays on the distributed learner and live admission by outcome are unmeasured.'))
