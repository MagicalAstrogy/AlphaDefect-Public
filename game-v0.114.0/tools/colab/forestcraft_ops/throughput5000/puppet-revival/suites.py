import subprocess,sys
from pathlib import Path
here=Path(__file__).resolve().parent
for role in ('public','g4','tpu'):
 if (here/(role+'-suite.json')).exists():continue
 subprocess.run([sys.executable,'-u',str(here/'release.py'),role],cwd=here,check=True,timeout=1400)
