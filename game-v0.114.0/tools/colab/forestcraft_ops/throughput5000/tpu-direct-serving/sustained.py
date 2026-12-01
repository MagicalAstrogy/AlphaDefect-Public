"""Keep every consecutive ten-minute window until the last three exceed the requested production rate."""
import fcntl,time
import serving as srv
from continuity import adjacent
d=srv.d
def main():
    lock=(d/'sustained.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if (d/'sustained-5000.json').is_file():return
    names=['live-560','stable-second','stable-third']
    while not (d/'three-windows.json').is_file() or not (d/'manager-adopted.json').is_file():
        if srv.course_done():return
        time.sleep(5)
    prior=srv.read(d/'stable-third-result.json');wished=d/'planned-reconnect.json'
    if not wished.is_file():
        cfg=srv.read(d/'active.json');restored=srv.read(d/'serving.json')
        assert cfg['pair']==restored['pair']==srv.read(d/'manager-adopted.json')['pair']
        # Exercise a planned exchange in the middle of the next half hour, while the same two funded assignments are healthy.
        change=dict(pair=cfg['pair'],at=max(time.time()+90,prior['last_time']+900),reason='Validate single-slot handoff under production load')
        assert cfg['deadline']-change['at']>=120
        srv.rec('planned-reconnect',change);srv.m.save(d/'renew-request.json',change)
    rows=[srv.read(d/(n+'-result.json')) for n in names]
    while not srv.course_done():
        tag='continuity-'+str(len(rows)+1).zfill(3)
        result=d/(tag+'-result.json')
        q=srv.read(result) if result.is_file() else adjacent(tag,srv,prior=names[-1])
        if q is None:return
        assert q['versions'][0]==rows[-1]['versions'][-1]+1 and q['first_time']==rows[-1]['last_time']
        names.append(tag);rows.append(q);group=rows[-3:]
        srv.rec('continuity-history',dict(sps=[v['valid_sps'] for v in rows],versions=[v['versions'] for v in rows],since=rows[0]['first_time'],
                 latest=rows[-1]['last_time'],total_seconds=rows[-1]['last_time']-rows[0]['first_time'],time=time.time()))
        if all(v['achieved_5000'] for v in group):
            wall=group[-1]['last_time']-group[0]['first_time'];used=sum(v['valid_rows'] for v in group)
            renewals=[v for path in d.glob('renewed-one-*.json') if group[0]['first_time']<=(v:=srv.read(path))['verified']<=group[-1]['last_time']]
            srv.rec('sustained-5000',dict(sps=[v['valid_sps'] for v in group],versions=[v['versions'] for v in group],valid_rows=used,seconds=wall,
                     rate=used/wall,board_peak_gib=max(v['board_peak_gib'] for v in group),windows_seen=len(rows),
                     fresh_handoffs=[dict(previous=v['previous'],pair=v['pair'],version=v['first_ppo']['version']) for v in renewals],time=time.time()))
            return
if __name__=='__main__':main()
