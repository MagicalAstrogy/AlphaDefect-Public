import os
import datetime as dt,json,subprocess,time
from pathlib import Path

PROJECT_ROOT = Path(
    os.environ.get("FORESTCRAFT_PROJECT_ROOT") or Path(__file__).resolve().parents[4]
).expanduser().resolve()

d=Path(__file__).resolve().parent
active=d.parent/'gce-west4/active-stage.json'
label='gce-europe-west4' if active.is_file() else 'gce-singapore'
out=PROJECT_ROOT / "python/runs/forestcraft_colab/collectors"/label
out.mkdir(parents=True,exist_ok=True)
end=dt.datetime.fromisoformat(json.loads((d/'estimate.json').read_text())['termination_utc']).timestamp()
while time.time()<end:
    try:
        cmd=['ssh','-F',str(d/'gce.conf'),'forestcraft-gce','/content/sv_rl/.venv/bin/python','/content/sv_rl/health.py']
        result=subprocess.run(cmd,capture_output=True,check=True,timeout=25)
        r=json.loads(result.stdout)
        tmp=out/'status.tmp';tmp.write_text(json.dumps(r,indent=2));tmp.replace(out/'status.json')
        with (out/'history.jsonl').open('a') as f:f.write(json.dumps(r)+'\n')
    except (OSError,ValueError,subprocess.SubprocessError) as e:print(type(e).__name__,flush=True)
    time.sleep(30)
