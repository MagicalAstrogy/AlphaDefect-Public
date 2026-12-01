from pathlib import Path
import json,subprocess,sys
d=Path(__file__).resolve().parent
for i,mode in enumerate(('stock','split35','split35','stock')):
 label=f'local-{i}-{mode}';res=d/('actor-'+label)/'result.json'
 if not res.is_file():
  subprocess.run([sys.executable,'-I','-u',str(d/'actor-groups.py'),mode,label],check=True,timeout=380)
 print(label,json.loads(res.read_text())['generated_sps'],flush=True)
