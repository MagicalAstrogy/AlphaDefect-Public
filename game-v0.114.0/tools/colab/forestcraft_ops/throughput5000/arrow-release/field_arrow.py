"""Audit the canonical learner's committed steps, all collector ranks, and actual macro targets."""
import sys
import time
from package_arrow import here,t,read,run,record
def main():
    while not (here/'g4-started.json').exists():
        if read(run/'archetypes_state.json')['mastered']:return
        time.sleep(20)
    start=read(here/'g4-started.json')
    if sys.argv[-1]=='throughput':
        sys.path.insert(0,str(t/'checkpoint-io'));import field
        field.main(here,record);return
    sys.path.insert(0,str(t/'macro-cuts'));import field_cut
    for n in (200,600,1200,3600):
        tag='completed-intake-'+str(n)
        while not (here/(tag+'.json')).exists():
            if read(run/'archetypes_state.json')['mastered']:return
            status=read(run/"status.json")
            if status["version"]>start["version"] and status["pid"]!=start["pid"]:
                fences=[read(f) for f in (run/"performance_5000").glob("*/g4-fenced.json")]
                fence=next((f for f in fences if f.get("pid")==start["pid"] and f.get("source")==start["release"]),None)
                if fence:
                    count=fence["version"]-start["version"]-24
                    if count>0:
                        observed=field_cut.measure(start,count)
                        if observed is not None:
                            record("completed-intake-final",dict(observed,checkpoint=fence["sha"],planned_updates=n,successor=status["pid"]))
                return
            if status["version"]>=start["version"]+n+24:
                q=field_cut.measure(start,n)
                if q is not None:record(tag,q);break
            time.sleep(25)
if __name__=='__main__':main()
