"""Paired real CPU actor test with a same-process reversal and optimizer-verified rows."""
import importlib,json,math,os,random,statistics,subprocess,sys,time
from pathlib import Path
d=Path(__file__).resolve().parent;t=d.parent;c=t.parent;sys.path[:0]=[str(d),str(t/'hardware'),str(t/'native-profile')]
from manage import get,out,root,save
from window import analyze,native,read
run=root/'python/runs/forestcraft_colab';p=run/'performance_5000';post=p/'native-identity/throughput-comparison.json'
suffix=os.environ.get('FORESTCRAFT_CPU_GROUPS_TRIAL','')
if suffix:
 assert suffix=='after-final-room'
 out=out/suffix;out.mkdir(exist_ok=True)
 while not (p/'weight-distribution/field-complete.json').exists():time.sleep(19)
while not post.is_file():
 if 'Traceback' in (t/'cpu-profile/identity-window.log').read_text():raise RuntimeError('Unable to confirm the primary comparison')
 time.sleep(15)
latest_field=p/'weight-distribution/fleet-weight-codec-comparison.json'
measured_rate=read(latest_field)['after']['committed_sps'] if suffix and latest_field.is_file() else read(post)['after']['committed_per_second']
if measured_rate>=5000:print('Goal rate in previous window; experiment skipped');sys.exit()
acc=read(p/'cpu-collectors/aws-fp32-groups.json')['accuracy'];assert acc['argmax_different']==0 and acc['prob_max']<1e-6
os.environ['FORESTCRAFT_ENGINE_RELEASE']='identity-reset'
roll=importlib.import_module('roll-collectors');ranks=['600','601'];endroot=p/'hardware'
def confirmed(arm,rank):
 for _ in range(55):
  v=get('status')
  if v['enabled'] and v['assignment']==dict(arm=arm,treated=[rank]):
   rows=v['ranks']
   if all(r and r['arm']==arm and time.time()-r['time']<35 and r['rows']>20 for r in rows) and all(r['treated']==(r['rank']==rank) for r in rows) and next(r for r in rows if r['rank']==rank)['changed']>0:return v
  time.sleep(6)
 raise RuntimeError('Dynamic rank assignments were not confirmed')
def full_arm(arm,rank):
 label='cpu-groups-'+('-'.join((suffix,arm)) if suffix else arm);startpath=out/(arm+'-started.json');endpath=out/(arm+'-ended.json')
 if endpath.is_file():return read(endpath)
 if not startpath.is_file():
  _=get('install' if arm=='a' else 'switch',arm,[rank]);v=confirmed(arm,rank)
  bound=native(2**31)['version'];v.update(cutoff=bound)
  if arm=='b':
   prev=read(out/'a-ended.json')['observed'];assert [q['pid'] for q in prev['ranks']]==[q['pid'] for q in v['ranks']] and prev['pid']==v['pid']
  save(startpath,v);print('Both CPU ranks acknowledged',arm,v['pid'],bound,flush=True)
 v=read(startpath);bound=v['cutoff'];expiry=time.monotonic()+2100
 while time.monotonic()<expiry:
  try:msg=analyze(label,ranks,bound,600)
  except (RuntimeError,OSError,subprocess.SubprocessError,ValueError):time.sleep(16);continue
  if msg.startswith('COMPLETE'):break
  time.sleep(22)
 else:raise RuntimeError('No contiguous committed measurement for '+arm)
 after=confirmed(arm,rank);assert [x['pid'] for x in v['ranks']]==[x['pid'] for x in after['ranks']]
 hw=read(endroot/(label+'.json'));w=hw['window'];parts=hw['confirmed_ppo_by_rank'];assert w['elapsed_s']>=600
 records=native(w['start_version'])['records'];ver={r['version']:r for r in records if r['version']<=w['end_version'] and r['epochs'] and not r['skipped']}
 with (run/'log.jsonl').open('rb') as stream:
  official={s['version']:s['time'] for line in stream if line.endswith(b'\n') for s in [json.loads(line)] if s['version'] in ver}
 # Keep each committed update whole. Minute blocks account for which actor supplied each row.
 blocks=[[0,0] for _ in range(10)]
 for version,rec in ver.items():
  j=min(9,max(0,int((official[version]-w['first_time'])/60)))
  for i,key in enumerate(ranks):blocks[j][i]+=rec['ranks'].get(key,[0])[0]
 assert [sum(b[i] for b in blocks) for i in range(2)]==[parts[k] for k in ranks]
 result=dict(observed=after,treated=rank,cutoff=bound,first=w['start_version'],last=w['end_version'],cluster_rate=w['steps_per_second'],seconds=w['elapsed_s'],
             committed={k:parts[k] for k in ranks},blocks=blocks,all_sources=sorted(parts),billing_before=hw['settings']['billing_before'],billing_after=hw['billing_after'])
 save(endpath,result);print('Complete paired arm',arm,result['committed'],flush=True);return result
def finish():
 arms=[full_arm('a',600),full_arm('b',601)]
 def ratio(parts):
  a,b=parts
  return math.sqrt((sum(x[0] for x in a)/sum(x[1] for x in a))*(sum(x[1] for x in b)/sum(x[0] for x in b)))
 data=[a['blocks'] for a in arms];r=ratio(data);rng=random.Random(19821)
 boot=sorted(ratio([[rng.choice(rows) for _ in rows] for rows in data]) for _ in range(3000))
 decision=dict(geometric_rate_ratio=r,conditional_block_interval=[boot[75],boot[-76]],treated_wins_by_minute=sum(b[j]>b[1-j] for j,arr in enumerate(data) for b in arr),
    arm_versions=[[a['first'],a['last']] for a in arms],evaluation='Two pretrained FP32 actor ranks on the same AWS node, unchanged processes and preserved snapshot pools across arm reversal. Per-rank source ratios address differing cluster intake; this does not establish an overall cluster gain.')
 save(out/'paired-result.json',decision);print(decision,flush=True)
 if r>1 and boot[75]>1:
  result=get('switch','both',[600,601]);save(out/'both-selected.json',dict(assignment=result['assignment'],pid=result['pid']));print('Both ranks selected after positive paired measurement',flush=True)
  # Future source integration removes this measurement wrapper after a verified normal release.
 else:
  save(out/'reverted.json',get('revert'));print('Stock serving restored',flush=True)
try:finish()
except BaseException:
 try:save(out/'reverted-on-failure.json',get('revert'))
 except Exception as exc:print('Inspect AWS service recovery',type(exc).__name__,flush=True)
 raise
