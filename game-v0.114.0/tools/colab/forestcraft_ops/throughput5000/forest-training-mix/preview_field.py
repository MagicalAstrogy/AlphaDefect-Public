"""Use committed optimizer records to measure the candidate's rollout and steady throughput."""
import argparse
import time
from preview_roll import checks, work, record, read, run, m
from lesson_field import records,segment


def done():return read(run/'archetypes_state.json')['mastered']


def anchor(name):
    dest=work/(name+'.json')
    if not dest.is_file():
        state=m.native(2**31,node=m.leader)
        record(name,dict(version=state['version'],pid=state['pid'],at=time.time()))
    return read(dest)['version']


def measured(lo,hi):
    owners=[read(work/'g4-started.json')] if (work/'g4-started.json').is_file() else []
    result=segment(lo,hi,owners)
    assert not result['skipped'] and result['used']==sum(result['ranks'].values())
    return result


def prior():
    checks();end=anchor('field-before-cut')
    while not done() and not (work/'field-before.json').is_file():
        if read(run/'status.json')['version']>=end:
            stamps={v['version']:v['time'] for v in records(run/'log.jsonl') if end-1300<=v['version']<=end}
            if end in stamps:
                earlier=[v for v,ts in stamps.items() if ts<=stamps[end]-600];assert earlier
                try:window=measured(max(earlier)+1,end)
                except (FileNotFoundError,KeyError,AssertionError):time.sleep(8);continue
                record('field-before',window);return
        time.sleep(8)


def subsequent():
    assert (work/'field-before.json').is_file()
    for role in ('aws','gce','tpu'):
        assert (work/(role+'-admission.json')).is_file()
    begin=read(work/'field-before-cut.json')['version'];cut=anchor('field-after-cut');intervals=[]
    while not done():
        name='field-window-'+str(len(intervals)+1)
        if (work/(name+'.json')).is_file():data=read(work/(name+'.json'))
        else:
            try:status=read(run/'status.json')
            except (ValueError,FileNotFoundError):time.sleep(3);continue
            stamps={r['version']:r['time'] for r in records(run/'log.jsonl') if cut<=r['version']<=status['version']}
            if cut not in stamps or max(stamps.values())<stamps[cut]+600:
                time.sleep(14);continue
            end=min(v for v,ts in stamps.items() if ts>=stamps[cut]+600)
            try:
                if not (work/'field-rollout.json').is_file():record('field-rollout',measured(begin+1,cut))
                data=measured(cut+1,end)
            except (FileNotFoundError,KeyError,AssertionError):time.sleep(12);continue
            record(name,data)
        assert data['range'][0]==cut+1 and (not intervals or data['start']==intervals[-1]['end'])
        intervals.append(data);cut=data['range'][-1]
        if len(intervals)>=3 and all(v['valid_sps']>=5000 for v in intervals[-3:]):
            window=intervals[-3:];dur=window[-1]['end']-window[0]['start'];rows=sum(v['used'] for v in window)
            record('field-throughput',dict(seconds=dur,committed=rows,valid_sps=rows/dur,
                  windows=[v['valid_sps'] for v in window],hardware_peak_gib=max(v['hardware']['board_peak_gib'] for v in window),
                  tpu_sps=sum(v['ranks']['900'] for v in window)/dur,ranges=[v['range'] for v in window]))
            return


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('op',choices=['before','after']);a=ap.parse_args()
    if a.op=='before':prior()
    else:subsequent()
