import datetime as dt,json,subprocess,sys,time
from pathlib import Path
d=Path(__file__).resolve().parent
sys.path.insert(0,str(d.parent))
from direct_routing import workstation_data_allowed
if not workstation_data_allowed(d.parent):sys.exit(0)
end=dt.datetime.fromisoformat(json.loads((d/'estimate.json').read_text())['termination_utc']).timestamp()
port=json.loads((d.parent/'ports.json').read_text())['relay']
args=['ssh','-NT','-F',str(d/'gce.conf'),'-o','ExitOnForwardFailure=yes','-R',f'127.0.0.1:47321:127.0.0.1:{port}','forestcraft-gce']
while time.time()<end:
    try:subprocess.run(args,timeout=max(1,end-time.time()))
    except subprocess.TimeoutExpired:break
    time.sleep(4)
