import concurrent.futures,json,os,subprocess,sys,time
from pathlib import Path

PROJECT_ROOT = Path(
    os.environ.get("FORESTCRAFT_PROJECT_ROOT") or Path(__file__).resolve().parents[5]
).expanduser().resolve()

d=Path(__file__).resolve().parent
r=PROJECT_ROOT / "python/runs/forestcraft_colab/performance_5000"
while not (r/'hardware/final-room-fleet.json').is_file():time.sleep(5)
def test(n):
 with (d/('live-'+n+'.log')).open('ab') as f:
  return n,subprocess.run([sys.executable,'-u',str(d/'webrtc-live.py'),n,'zlib'],cwd=d,stdout=f,stderr=subprocess.STDOUT).returncode
with concurrent.futures.ThreadPoolExecutor(2) as pool:
 result={}
 for n,code in pool.map(test,('sv-elf-gpu1','aws','sv-elf-cpu3','sv-elf-cpu')):
  result[n]=code;print(n,code,flush=True)
dest=r/'weight-distribution/rtc-lab-phase-ended.json';tmp=dest.with_suffix('.new');tmp.write_text(json.dumps(dict(ended=time.time(),returncodes=result)));os.replace(tmp,dest)
