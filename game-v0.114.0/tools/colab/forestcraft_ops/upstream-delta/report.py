"""Summarize actual wide-area transfers and contiguous completed learner updates."""
import os
import json,math,re,statistics,subprocess,time
from pathlib import Path

PROJECT_ROOT = Path(
    os.environ.get("FORESTCRAFT_PROJECT_ROOT") or Path(__file__).resolve().parents[4]
).expanduser().resolve()

d=Path(__file__).resolve().parent;c=d.parent;run=PROJECT_ROOT / "python/runs/forestcraft_colab"
out=run/'weight_transport';cut=json.loads((d/'cutover.json').read_text())
baseline=json.loads((d/'baseline-full.json').read_text())
def window(rows,left,right):
 v0,v1=rows[left]['version'],rows[right]['version']
 w=json.loads(subprocess.check_output(['python3',str(c/'capacity.py'),str(v0),str(v1)],text=True))
 w['fresh_received_by_rank']=w.pop('used_by_rank')
 l=rows[left:right+1];w['received']=sum(x[0] for e in l for x in e['rank_lag'].values());w['stale_received_pct']=100*sum(x[1] for e in l for x in e['rank_lag'].values())/w['received']
 w['collect_pct']=100*sum(e['t_collect'] for e in l)/(rows[right]['time']-rows[left-1]['time'])
 return w
def main():
 data=[]
 for s in (d/'active.log').read_text().splitlines():
  m=re.match(r'Received v(\d+), (\d+) bytes in ([\d.]+)s \((\w+), raw=(\d+)\)',s)
  if m and int(m[1])>cut['serving']['have']:data.append((int(m[1]),int(m[2]),float(m[3]),m[4],int(m[5])))
 rows=[json.loads(s) for s in (run/'log.jsonl').read_bytes().splitlines()]
 a=next((i for i in range(1,len(rows)) if rows[i-1]['time']>=cut['confirmed']+120),None)
 if len(data)<40 or a is None or rows[-1]['time']<rows[a-1]['time']+600:
  print('Waiting for post-cutover evidence:',len(data),'transfers,',round(rows[-1]['time']-rows[a-1]['time']) if a is not None else 0,'of 600 seconds',flush=True);return
 finish=min(range(a,len(rows)),key=lambda i:abs(rows[i]['time']-rows[a-1]['time']-600))
 end0=next(i for i,x in enumerate(rows) if x['version']==756)
 start0=min(range(1,end0+1),key=lambda i:abs(rows[end0]['time']-rows[i-1]['time']-600))
 data=data[:40];count=len(data)
 sent=sum(x[1] for x in data);raw=sum(x[4] for x in data);v0,v1=data[0][0],data[-1][0]
 assert raw==baseline['bytes'] and any(x[3]=='delta' for x in data)
 pre=window(rows,start0,end0);post=window(rows,a,finish)
 ids={str(r) for r in (0,1,100,101,200,201,300,301,500,501,502,600,601)}
 assert set(post['fresh_received_by_rank'])==ids and all(post['fresh_received_by_rank'].values())
 rec=dict(time=time.time(),before=baseline,after=dict(samples=count,first_version=v0,last_version=v1,bytes=sent,raw_bytes=raw,delta_count=sum(x[3]=='delta' for x in data),median_seconds=statistics.median(x[2] for x in data),mean_seconds=statistics.mean(x[2] for x in data),per_version=data),fewer_wire_bytes_pct=100*(1-sent/raw),pre_cluster=pre,post_cluster=post,model='one live Forestcraft learner; all runs and collectors remained active through this transport change',comparison='Last 40 full snapshots before live testing vs first 40 deliveries after production cutover. Cluster windows use complete updates nearest ten minutes, with the post window starting at least two minutes after cutover. Weights were checked against the native publication SHA-256 at the source.')
 tmp=out/'comparison.tmp';tmp.write_text(json.dumps(rec,indent=2)+'\n');tmp.replace(out/'comparison.json')
 print('Verified',round(rec['fewer_wire_bytes_pct'],2),'percent fewer bytes,',rec['before']['median_seconds'],'->',rec['after']['median_seconds'],'s median;',pre['steps_per_second'],'->',post['steps_per_second'],'steps/s')
if __name__=='__main__':main()
