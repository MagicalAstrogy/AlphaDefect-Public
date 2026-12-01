"""Reconcile AWS actor receipts against committed learner versions and paired ten-minute windows."""
import os
import collections,gzip,hashlib,json,subprocess,time
from pathlib import Path

PROJECT_ROOT = Path(
    os.environ.get("FORESTCRAFT_PROJECT_ROOT") or Path(__file__).resolve().parents[4]
).expanduser().resolve()

d=Path(__file__).resolve().parent
run=PROJECT_ROOT / "python/runs/forestcraft_colab"
out=run/'collectors/aws-singapore'
def rows(p):
    with p.open('rb') as s:return [json.loads(b) for b in s if b.endswith(b'\n')]
def write(name,r):
    tmp=out/(name+'.partial');tmp.write_text(json.dumps(r,indent=2)+'\n');tmp.replace(out/name)
def main():
    out.mkdir(parents=True,exist_ok=True)
    logs=rows(run/'log.jsonl')
    ranks=('600','601')
    used_rows=[i for i,r in enumerate(logs) if any(k in r['rank_lag'] for k in ranks)]
    if not used_rows:print('Waiting for a completed learner update from AWS');return
    result=subprocess.run(['ssh','-F',str(d/'aws.conf'),'forestcraft-aws','cat','/content/sv_rl/intake.jsonl'],capture_output=True,check=True,timeout=40)
    intake={k:collections.deque() for k in ranks}
    for b in result.stdout.splitlines(keepends=True):
        if b.endswith(b'\n'):
            e=json.loads(b);intake[str(e['rank'])].append(e)
    cfg=json.loads((d/'train-config.json').read_text())
    assert cfg['macro_cross_segment'] and cfg['run_group']==1 and not cfg['long_keep_steps']
    proof=[];pending=collections.defaultdict(collections.Counter)
    begin=used_rows[0];by_v={r['version']:r for r in logs}
    for r in logs[begin:]:
        policy=r['version']-1
        rr={}
        for k in ranks:
            n,old,_=r['rank_lag'].get(k,(0,0,0));seen=stale=direct=released=trajs=0
            while seen<n:
                if not intake[k]:raise RuntimeError(f'Waiting for complete rank {k} ledger at v{policy+1}')
                e=intake[k].popleft();trajs+=1;seen+=e['n']
                assert e['n']==sum(a+b for _,a,b in e['versions'])
                for ver,a,b in e['versions']:
                    age=policy-ver
                    if 0<=age<=cfg['max_policy_lag']:direct+=a
                    else:stale+=a+b
                    if e['gid'] and b:pending[(k,e['gid'])][ver]+=b
                if e['gid'] and not e['segment']:
                    parts=pending.pop((k,e['gid']),{})
                    released+=sum(v for ver,v in parts.items() if 0<=policy-ver<=cfg['macro_defer_lag'])
            assert (seen,stale)==(n,old),(k,r['version'],seen,stale,n,old)
            rr[k]=dict(received=n,stale=old,direct=direct,deferred_released=released,used=direct+released,trajectories=trajs)
        attributed=sum(x['used'] for x in rr.values())
        earlier_fresh=sum(t[0]-t[1] for key,t in r['rank_lag'].items() if int(key)>=100 and key not in ranks)
        assert max(0,r['remote_used']-r['macro_deferred']-earlier_fresh)<=attributed<=r['remote_used']
        assert sum(x['deferred_released'] for x in rr.values())<=r['macro_deferred']
        proof.append(dict(version=r['version'],time=r['time'],total_steps=r['total_steps'],remote_used=r['remote_used'],remote_bad=r['remote_bad'],ranks=rr))
    both=next((r for r in proof if all(r['ranks'][k]['used']>0 for k in ranks)),None)
    if not both:print('Waiting for both ranks to train');return
    start=next((i for i in range(begin+1,len(logs)) if logs[i-1]['time']>=both['time']+120),None)
    write('first-update.json',both)
    if start is None or logs[-1]['time']-logs[start-1]['time']<600:
        elapsed=round(logs[-1]['time']-logs[start-1]['time']) if start is not None else 0
        print('Both ranks used',both['version'],{k:both['ranks'][k]['used'] for k in ranks},'post-warm seconds',elapsed,'of 600');return
    end=min(range(start,len(logs)),key=lambda i:abs(logs[i]['time']-logs[start-1]['time']-600))
    pre_end=begin-1
    pre_start=min(range(1,pre_end+1),key=lambda i:abs(logs[pre_end]['time']-logs[i-1]['time']-600))
    def window(left,right):
        v0,v1=logs[left]['version'],logs[right]['version']
        w=json.loads(subprocess.check_output(['python3',str(d.parent/'capacity.py'),str(v0),str(v1)],text=True))
        w['fresh_received_by_rank']=w.pop('used_by_rank')
        w['all_received']=sum(t[0] for r in logs[left:right+1] for t in r['rank_lag'].values())
        w['all_stale']=sum(t[1] for r in logs[left:right+1] for t in r['rank_lag'].values())
        w['stale_received_pct']=100*w['all_stale']/w['all_received']
        w['collect_pct']=100*sum(r['t_collect'] for r in logs[left:right+1])/(logs[right]['time']-logs[left-1]['time'])
        return w
    pre,post=window(pre_start,pre_end),window(start,end)
    witness=[r for r in proof if post['start_version']<=r['version']<=post['end_version']]
    trained={k:sum(r['ranks'][k]['used'] for r in witness) for k in ranks}
    assert all(v>0 for v in trained.values()) and 'aws-singapore' in post['collectors']
    health=rows(out/'history.jsonl')
    measured=[r for r in health if post['first_time']<=r['observed_at']<=post['last_time']]
    assert len(measured)>=10 and all(r['actual_shape']['live_engines']==20 and r['status'].get('connected') for r in measured)
    dt=measured[-1]['observed_at']-measured[0]['observed_at']
    sent=(measured[-1]['tx_bytes']-measured[0]['tx_bytes'])*3600/dt/1e9
    assert any(r['status'].get('weight_delta') for r in measured)
    report=dict(method='Pre window ends before the first AWS intake update. Post window starts at the first whole update boundary at least 120 seconds after both ranks first trained. Select the nearest complete interval to 600 seconds. collect_pct uses total t_collect over elapsed wall time, including learner intake processing.',
        attribution='FIFO per-rank frame lengths and pre-update policy versions matched every learner rank_lag count and stale count. Direct PPO steps plus released same-run deferred macro steps use the learner freshness rules. remote_used is checked on each committed update.',
        first_update=both,pre=pre,post=post,post_aws_used=trained,aws_egress_decimal_gb_h=sent,throughput_change_pct=100*(post['steps_per_second']/pre['steps_per_second']-1),observed_at=time.time(),updates=witness)
    ledger=out/'intake-counts.jsonl.gz'
    snap=ledger.with_suffix('.partial')
    snap.write_bytes(gzip.compress(result.stdout,compresslevel=3,mtime=0))
    snap.replace(ledger)
    report['ledger_gzip_sha256']=hashlib.sha256(ledger.read_bytes()).hexdigest()
    report['fully_reconciled_versions']=[proof[0]['version'],proof[-1]['version']]
    report['pricing_estimate_at_measured_traffic_usd_h']=.504+.005+30*.096/720+.12*sent
    report['pre_actor_start']=json.loads((out/'pre-actor-start.json').read_text())
    report['aws_cloudwatch_crosscheck']={k:json.loads((d/f'cloudwatch-{k}.json').read_text()) for k in ('cpu','network')}
    write('acceptance.json',report)
    print('ACCEPTED',json.dumps(dict(first=both['version'],pre=pre['steps_per_second'],post=post['steps_per_second'],trained=trained,gain=report['throughput_change_pct'])))
if __name__=='__main__':main()
