"""Sample actual checkpoint generations and both GPU accounting interfaces during training."""
import json
import os
import subprocess
import sys
import time
from pathlib import Path
import psutil
import pynvml as nv
import torch

pid=int(sys.argv[1]);boot=sys.argv[2];stage=sys.argv[3];origin=int(sys.argv[4])
b=Path('/content/sv_rl');run=b/'runs/forestcraft';work=b/stage
assert Path('/proc/sys/kernel/random/boot_id').read_text().strip()==boot
assert int((b/'forestcraft-job.pid').read_text())==pid
p=psutil.Process(pid);birth=p.create_time()
assert any(str(work/'release') in a and a.endswith('/train_defect.py') for a in p.cmdline())
assert json.loads((b/'memory-update/train-config.json').read_text())['checkpoint_write_ahead']==8
torch.set_num_threads(1);nv.nvmlInit();handle=nv.nvmlDeviceGetHandleByIndex(0)
def cli():
    text=subprocess.check_output(['nvidia-smi','--query-gpu=memory.total,memory.reserved,memory.used,memory.free','--format=csv,noheader,nounits'],text=True,timeout=10).strip()
    return list(map(int,text.split(',')))
def atom(path,doc):
    tmp=path.with_suffix('.writing');tmp.write_text(json.dumps(doc,separators=(',',':')));tmp.replace(path)
def checkpoint():
    with (run/'latest.pt').open('rb') as f:
        stat=os.fstat(f.fileno())
        value=torch.load('/proc/self/fd/'+str(f.fileno()),mmap=True,map_location='cpu',weights_only=False)
        section=[len(value['state']),len(value['opt']['state']),len(value['muon']['buf']),len(value['ema'])]
        v=value['version']
        assert section==[163,124,38,162] and value['obs_format']==30 and (v==origin or value['config']['checkpoint_write_ahead']==8)
        return dict(inode=stat.st_ino,version=v,steps=value['total_steps'],bytes=stat.st_size,allocated=stat.st_blocks*512)
tic=time.monotonic();rows=[];changes=[];current=None;initial_cli=cli();measure=[];peak={};min_ram=None;max_rss=0;latest=origin;start=time.time()
columns=['time','version','checkpoint_version','board_v1_mib','v2_total_mib','v2_reserved_mib','v2_used_mib','v2_free_mib',
         'learner_mib','sum_process_mib','worker_rss_mib','available_gib','main_wchan']
while time.monotonic()-tic<2220:
    if not p.is_running() or p.create_time()!=birth or int((b/'forestcraft-job.pid').read_text())!=pid:break
    now=time.time();status=json.loads((run/'status.json').read_text())
    if status['pid']!=pid:time.sleep(.5);continue
    latest=status['version'];st=(run/'latest.pt').stat()
    if current is None or st.st_ino!=current['inode'] or st.st_mtime_ns!=modified:
        value=checkpoint()
        if current is None or current['version']!=value['version']:
            assert not current or value['version']>current['version']
            changes.append(dict(**value,seen=now,commit_at_observation=latest))
        current=value;modified=st.st_mtime_ns
    v1=nv.nvmlDeviceGetMemoryInfo(handle);v2=nv.nvmlDeviceGetMemoryInfo(handle,nv.nvmlMemory_v2)
    processes={q.pid:q.usedGpuMemory/2**20 for q in nv.nvmlDeviceGetComputeRunningProcesses(handle) if q.usedGpuMemory>=0}
    mem=psutil.virtual_memory().available/2**30;rss=p.memory_info().rss/2**20
    data=[now,latest,current['version'],v1.used/2**20,v2.total/2**20,v2.reserved/2**20,v2.used/2**20,v2.free/2**20,
          processes.get(pid,0),sum(processes.values()),round(rss,1),round(mem,3),Path('/proc',str(pid),'wchan').read_text().strip()]
    rows.append(data);min_ram=mem if min_ram is None else min(min_ram,mem);max_rss=max(max_rss,rss)
    if not peak or data[3]>peak['v1_mib']:
        peak=dict(time=now,version=latest,v1_mib=data[3],v2_reserved_mib=data[5],v2_used_mib=data[6],process_mib=processes,cli=cli())
    if not measure or now-measure[-1]['time']>30:
        measure.append(dict(time=now,version=latest,checkpoint=current['version'],cli=cli()))
        atom(work/'publication-status.json',dict(pid=pid,boot=boot,time=now,samples=len(rows),published=len(changes),version=latest,
             last_checkpoint=current,peak=peak,minimum_ram_gib=min_ram,max_learner_rss_mib=max_rss))
    time.sleep(.5)
atom(work/'publication-complete.json',dict(pid=pid,boot=boot,stage=stage,origin=origin,observed_s=time.monotonic()-tic,
    start=start,end=time.time(),columns=columns,rows=rows,checkpoints=changes,cli_order=['total','reserved','used','free'],start_cli=initial_cli,
    peak=peak,comparison=measure))
