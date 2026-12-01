"""Check each recorded G4 failure at its exact reset and actions under all four native initializations."""
import gzip,json,sys
from pathlib import Path
from field_replay import here,game,replay,sha
cohort=here/'rank0-cases.json.gz';meta=json.loads((here/'cohort.json').read_bytes())
assert meta['matched']==416 and meta['sha']==sha(cohort.read_bytes())
cases=json.loads(gzip.decompress(cohort.read_bytes()))
before=game/'engine/Sts2Headless/bin/Release/net9.0/Sts2Headless.dll'
after=here/'published/Sts2Headless.dll'
assert before.is_file() and after.is_file()
different=[];stock_failed=[];corrected_stuck=[];frames=0;controls={}
for offset in range(0,len(cases),52):
 selection=cases[offset:offset+52];status={}
 for label,dll,miss in (('healthy',before,False),('pending',before,True),('ordinary',after,False),('repaired',after,True)):
  folder=here/'cohort';folder.mkdir(exist_ok=True)
  path=folder/(str(offset)+'-'+label+'.json')
  if path.is_file():
   q=json.loads(path.read_bytes());assert q['native']==sha(dll.read_bytes())
  else:
   q=replay(dll,label+'-'+str(offset),miss,cases=selection,write=False)
   tmp=path.with_suffix('.next');tmp.write_text(json.dumps(q,separators=(',',':')));tmp.replace(path)
  assert len(q['frames'])==sum(1+len(c['actions']) for c in selection) and q['cases']==[c['req']['spec']['seed'] for c in selection]
  status[label]=q
 base=status['healthy'];fault=status['pending']
 for label in ('ordinary','repaired'):
  trial=status[label]
  for key in ('hash','bits','pcount','names','finalized'):
   assert base['table'][key]==trial['table'][key]
  controls[label]=dict((k,trial['table'][k]) for k in ('hash','bits','pcount','names'))
 assert fault['table']['names'].get('RitsuLib_ModelSavedData') is None
 assert all('SavedProperty name RitsuLib_ModelSavedData' in e[0] for e in fault['errors'])
 i=0
 for case in selection:
  n=1+len(case['actions']);f={k:v['frames'][i:i+n] for k,v in status.items()}
  if f['pending'][-1].get('stuck'):stock_failed.append(case['seed'])
  if any(f[k]!=f['healthy'] for k in ('ordinary','repaired')):different.append(case['seed'])
  if any(z.get('stuck') or 'error' in z for z in f['repaired']):corrected_stuck.append(case['seed'])
  i+=n
 frames+=i
 print('compared',offset+len(selection),'frames',frames,'stock stuck',len(stock_failed),'fixed changes versus healthy',len(different),flush=True)
result=dict(input=meta,source=sha(before.read_bytes()),candidate=sha(after.read_bytes()),frames=frames,stock_stuck=len(stock_failed),
            corrected_stuck=len(corrected_stuck),different_vs_healthy=different,corrected_stuck_seeds=corrected_stuck,controls=controls)
(here/'cohort-verified.json').write_text(json.dumps(result,indent=2)+'\n')
