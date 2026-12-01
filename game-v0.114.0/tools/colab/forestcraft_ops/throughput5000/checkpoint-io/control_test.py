"""Compare a bounded control read with and without concurrent data forwards on the same Colab tunnel."""
import json
from pathlib import Path
import subprocess
import time
from release import here,t,record,read
c=t.parent
ssh=['ssh','-S',str(c/'sv-elf-g4-one.sock'),'-o','ProxyCommand=false']
def run_check(args,timeout):
    now=time.monotonic()
    try:
        result=subprocess.run(args,capture_output=True,timeout=timeout)
        return dict(code=result.returncode,seconds=time.monotonic()-now,reply=result.stdout[:80].decode(errors='replace').strip())
    except subprocess.TimeoutExpired:return dict(code='timeout',seconds=time.monotonic()-now)
def service(action,name):
    subprocess.run(['systemctl','--user',action,name],check=True,timeout=35)
if __name__=='__main__':
    previous=read(c/'tunnel_statussv-elf-g4-one.json')['processes']['sv-elf-g4-one']['pid']
    command=[*ssh,'root@colab-runtime','cat /proc/sys/kernel/random/boot_id']
    before=run_check(command,11);boot=read(t/'step-continuation/started.json')['boot']
    if before.get('reply')==boot:
        record('control-latency',dict(before=before,available=True,at=time.time()))
    else:
        rows=[]
        try:
            service('stop','forestcraft-combined-g4-links.service')
            service('restart','forestcraft-g4-one-control.service')
            deadline=time.monotonic()+45
            while time.monotonic()<deadline:
                test=subprocess.run([*ssh,'-O','check','root@colab-runtime'],capture_output=True,timeout=3)
                if test.returncode==0 and str(previous).encode() not in test.stderr:break
                time.sleep(1)
            for _ in range(2):rows.append(run_check(command,15))
        finally:service('start','forestcraft-combined-g4-links.service')
        after=run_check(command,12)
        record('control-latency',dict(before=before,without_forwards=rows,after=after,expected=boot,at=time.time()))
