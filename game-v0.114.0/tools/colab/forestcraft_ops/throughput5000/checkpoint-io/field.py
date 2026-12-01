"""Measure all successive ten-minute intervals after the buffered learner's initial three minutes."""
from collections import Counter
import math
import statistics
import sys
import time
from release import here,read,record,run,t
sys.path.insert(0,str(t/'glade-lesson'))
from lesson_field import records,segment,training_rows

def complete():
    return read(run/'archetypes_state.json')['mastered']

def describe(lo,hi,hardware_archives=()):
    data=segment(lo,hi,hardware_archives=hardware_archives)
    rows=list(training_rows(lo-1,hi))
    assert len(rows)==hi-lo+2 and data['used']==sum(data['ranks'].values())
    recv=Counter();stale=Counter();prior_save=[];other=[];wall=[]
    for a,b in zip(rows,rows[1:]):
        delta=b['time']-a['time'];wall.append(delta)
        rem=delta-b['t_collect']-b['t_prep']-b['t_learn']
        (prior_save if a['version']%5==0 else other).append(rem)
        for k,q in b['rank_lag'].items():recv[k]+=q[0];stale[k]+=q[1]
    def stats(xs):
        vals=sorted(xs);return dict(n=len(xs),median=statistics.median(vals),p95=vals[math.ceil(.95*len(vals))-1],max=max(vals)) if xs else {}
    sources={}
    for name,ranks in [('G4',[str(v) for v in range(8)]),('GCE',['500','501','502']),('AWS',['600','601']),('TPU',['900','901'])]:
        used=sum(data['ranks'].get(k,0) for k in ranks)
        received=sum(recv[k] for k in ranks);late=sum(stale[k] for k in ranks)
        sources[name]=dict(used=used,sps=used/data['seconds'],received=received,stale=late,stale_fraction=late/received if received else None)
    assert sum(v['used'] for v in sources.values())==data['used'] or any(k in data['ranks'] for k in ('800','801'))
    return dict(**data,contributions=sources,commit_seconds=stats(wall),after_save_overhead_s=stats(prior_save),
                other_overhead_s=stats(other),collection_s=stats([b['t_collect'] for b in rows[1:]]),ppo_s=stats([b['t_ppo'] for b in rows[1:]]))

def measure(name,lo,hi,directory=here,write_receipt=record):
    f=directory/(name+'.json')
    if f.is_file():
        v=read(f);assert v['range']==[lo,hi];return v
    archives=[]
    history=directory/"hardware-history.json"
    if history.is_file():
        meta=read(history)
        if lo<=meta["version"]+1:
            archives.append((directory/meta["file"],meta["cutoff"]))
    data=describe(lo,hi,archives);write_receipt(name,data);return data

def previous_without_ranks(lo, start, gap, write_receipt):
    hi = start["version"]
    assert gap["exact_per_rank_optimizer_journal"] is False
    assert gap["pid"] == start["source_pid"] and gap["successor_pid"] == start["pid"]
    assert gap["restored_at_natural_limit"] == start["sha"] and gap["first_after"] <= lo <= hi == gap["last"]
    rows = list(training_rows(lo-1, hi))
    assert [r["version"] for r in rows] == list(range(lo-1, hi+1))
    assert rows[-1]["total_steps"] == start["steps"]
    seconds = rows[-1]["time"] - rows[0]["time"]
    assert seconds >= 600
    steps = [r["total_steps"] - prev["total_steps"] for prev, r in zip(rows, rows[1:])]
    assert all(n > 0 for n in steps)
    skipped = [r["version"] for r in rows[1:] if not r["epochs"] or r["nan_skipped"]]
    assert skipped == [v for v in gap["skipped"] if lo <= v <= hi]
    used = sum(n for n, r in zip(steps, rows[1:]) if r["version"] not in skipped)
    received = sum(q[0] for r in rows[1:] for q in r["rank_lag"].values())
    late = sum(q[1] for r in rows[1:] for q in r["rank_lag"].values())
    write_receipt("field-before", dict(range=[lo,hi], start=rows[0]["time"], end=rows[-1]["time"],
        seconds=seconds, used=used, valid_sps=used/seconds, skipped=skipped, pid=start["source_pid"],
        collection_fraction=sum(r["t_collect"] for r in rows[1:])/seconds, received=received, stale=late,
        stale_fraction=late/received if received else None, exact_per_rank_optimizer_journal=False,
        source="Committed learner log and verified predecessor checkpoint"))

def main(directory=here,write_receipt=record,*,board_limit_bytes=None,previous_rank_gap=None):
    start=read(directory/'g4-started.json');boundary=start['version'];origin=start['at']
    while not complete():
        rows={v['version']:v['time'] for v in training_rows(boundary-1100)}
        before=[v for v,ts in rows.items() if ts<=rows[boundary]-600]
        after=[v for v,ts in rows.items() if ts>=origin+180]
        if not before or not after:time.sleep(17);continue
        cut=min(after)
        try:
            if previous_rank_gap is None:
                measure('field-before',max(before)+1,boundary,directory,write_receipt)
            else:
                previous_without_ranks(max(before)+1,start,previous_rank_gap,write_receipt)
            measure('field-restart',boundary+1,cut,directory,write_receipt)
        except (ValueError,KeyError,AssertionError,FileNotFoundError):time.sleep(16);continue
        break
    else:return
    observed=[]
    while not complete():
        stamps={r['version']:r['time'] for r in training_rows(cut)}
        choices=[v for v,ts in stamps.items() if cut in stamps and ts>=stamps[cut]+600]
        if not choices:time.sleep(25);continue
        end=min(choices);name='field-window-'+str(len(observed)+1)
        try:v=measure(name,cut+1,end,directory,write_receipt)
        except (ValueError,KeyError,AssertionError,FileNotFoundError):time.sleep(15);continue
        if any(owner['pid']!=start['pid'] for owner in v['learners']):
            return  # The next learner owns the rest of the wall-clock interval.
        observed.append(v);cut=end
        if len(observed)>=3 and all(not z['skipped'] and z['valid_sps']>=5000 and
                (board_limit_bytes is None or z['hardware']['board_peak_gib']*2**30<board_limit_bytes) for z in observed[-3:]):
            window=observed[-3:];rows=sum(z['used'] for z in window);secs=window[-1]['end']-window[0]['start']
            write_receipt('field-throughput',dict(versions=[z['range'] for z in window],windows=[z['valid_sps'] for z in window],
                 previous_windows=[z['valid_sps'] for z in observed[:-3]],committed=rows,seconds=secs,valid_sps=rows/secs,
                 gpu_nvml_v1_peak_gib=max(z['hardware']['board_peak_gib'] for z in window),pid=start['pid'],at=time.time()))
            break
if __name__=='__main__':main()
