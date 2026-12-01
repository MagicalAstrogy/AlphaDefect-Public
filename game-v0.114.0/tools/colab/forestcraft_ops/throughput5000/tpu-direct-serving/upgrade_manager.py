"""Reload the local owner around an existing live data broker without interrupting either cloud process."""
from pathlib import Path
import subprocess,time
import serving as s
def main():
    if (s.m.c/"campaign-direct-policy.json").is_file() and s.d==Path(s.read(s.m.c/"active-direct-state.json")["directory"]):
        unit="forestcraft-zone-direct.service";watch="forestcraft-zone-direct-watch.service"
    else:
        unit="forestcraft-g4-tpu-serving.service";watch="forestcraft-g4-tpu-serving-watch.service"
    cfg=s.read(s.d/'active.json');old=cfg['driver'];pair=cfg['pair']
    assert int(subprocess.check_output(['systemctl','--user','show',unit,'-p','MainPID','--value']))==old and s.o.same(old,cfg['driver_birth'])
    assert not (s.d/'maintenance').is_file() and not s.course_done() and s.assignments()
    current=s.o.info(pair);assert current['live'] and current['ready'] and current['ack_count'] and 'T' in current['roles']
    subprocess.run(['systemctl','--user','restart',watch],check=True,timeout=40)
    now=time.time();s.m.save(s.d/'manager-handoff.json',dict(pair=pair,driver=old,birth=cfg['driver_birth'],at=now,until=now+45))
    subprocess.run(['systemctl','--user','restart',unit],check=True,timeout=45)
    until=time.monotonic()+47
    while time.monotonic()<until:
        f=s.d/'manager-adopted.json'
        if f.is_file() and s.read(f)['pair']==pair and s.read(f)['old_driver']==old:
            q=s.o.info(pair);assert q['live'] and q['ack_count']>=current['ack_count']
            print('Same training connection observed after local owner upgrade',pair,q['ack_count']);return
        time.sleep(1)
    raise RuntimeError('The local owner has not confirmed the existing connection')
if __name__=='__main__':main()
