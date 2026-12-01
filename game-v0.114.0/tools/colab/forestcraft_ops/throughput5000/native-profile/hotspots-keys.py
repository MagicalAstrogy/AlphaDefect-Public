from collections import Counter
import json
from pathlib import Path
w=Path(__file__).resolve().parent;d=json.loads((w/'profiled-candidate/forest.speedscope.json').read_bytes())
names=[i['name'] for i in d['shared']['frames']]
q=d['profiles'][0]
stack=[];last=0;inc=Counter();exc=Counter();section={};groups=[('query','Observation.Build'),('step','RunSession.Choose'),('decision','GetDecision'),('response','Server.'),('bootstrap','Bootstrap.')];tot=Counter()
for e in q['events']:
 at=e['at'];dt=at-last
 if dt>0 and stack:
  frag=[names[i] for i in stack];name=next((title for title,pat in groups if any(pat in n for n in frag)),'other')
  tot[name]+=dt
  if name in ('query','step','decision','response'):
   leaf=next((n for n in reversed(frag) if n!='UNMANAGED_CODE_TIME'),frag[-1]);exc[leaf]+=dt
   for j in set(frag):inc[j]+=dt
   i,x=section.setdefault(name,(Counter(),Counter()));x[leaf]+=dt
   for j in set(frag):i[j]+=dt
 if e['type']=='O':stack.append(e['frame'])
 else:assert stack.pop()==e['frame']
 last=at
def format_table(c,k):
 for n,v in c.most_common(k):print(int(v),n[:155])
for keyword in ('SmartFormat','Sts2Headless.Observation','GetOwnerCandidates','ExpandOwnerHookListeners','IterateHookListeners','DynamicVar','GetDecision','ModifyDamageInternal','System.Linq','System.Reflection','GetFormattedText','LocString','ModModelIdentity','RawPreview','EmitKnap','GenerateCombats','GetHoverTips','Stack','GameHistory','ModelHookListenerDispatcher','ShouldReceiveCombatHooks','ShouldAllowHitting','TryModifyEnergyCost','GetPower','ComputeFullValue','ComputeValues','Observation.EncodeBody','MoveNext_Patch','Slugify','System.Text.RegularExpressions','CreateForNewRun','RitsuLib.Combat','UpdateCardPreview','IsValidTarget','ResolveCardTarget','IsAlive'):
 matches=[(v, n) for n,v in inc.items() if keyword in n]
 if matches:print('max',keyword,int(max(matches)[0]),max(matches)[1][:132])
print('totals',tot);format_table(exc,38);print('inclusive');format_table(inc,68)
for kind,(i,x) in section.items():
 print('SECTION',kind);format_table(i,38)
