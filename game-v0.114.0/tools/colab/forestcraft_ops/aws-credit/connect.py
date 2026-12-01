import base64,hashlib,json,re,subprocess,time
from pathlib import Path
d=Path(__file__).resolve().parent
cli=['aws','--profile','forestcraft-credit','--region','ap-southeast-1','--no-cli-pager','ec2']
iid=json.loads((d/'instance.json').read_text())['InstanceId']
start=time.monotonic()
while time.monotonic()-start<150:
 ins=json.loads(subprocess.check_output(cli+['describe-instances','--instance-ids',iid,'--output','json'],timeout=20))['Reservations'][0]['Instances'][0]
 (d/'instance.json').write_text(json.dumps(ins,indent=2))
 ip=ins.get('PublicIpAddress')
 if ip and ins['State']['Name']=='running':
  keys=subprocess.run(['ssh-keyscan','-T','3','-t','ed25519',ip],capture_output=True,text=True,timeout=8)
  key=next((x.split()[2] for x in keys.stdout.splitlines() if ' ssh-ed25519 ' in x),None)
  if key:
   fp='SHA256:'+base64.b64encode(hashlib.sha256(base64.b64decode(key)).digest()).decode().rstrip('=')
   o=json.loads(subprocess.check_output(cli+['get-console-output','--instance-id',iid,'--latest','--output','json'],timeout=20)).get('Output','')
   if not o.lstrip().startswith('[') and 'SSH' not in o:
    try:o=base64.b64decode(o).decode(errors='replace')
    except Exception:pass
   if fp in o or 'ssh-ed25519 '+key in o:
    alias='forestcraft-aws';(d/'known_hosts').write_text(alias+' ssh-ed25519 '+key+'\n')
    (d/'aws.conf').write_text(f"""Host {alias}
  HostName {ip}
  HostKeyAlias {alias}
  User ubuntu
  IdentityFile {d}/id_ed25519
  IdentitiesOnly yes
  PasswordAuthentication no
  StrictHostKeyChecking yes
  UserKnownHostsFile {d}/known_hosts
  ConnectTimeout 8
  BatchMode yes
  ServerAliveInterval 15
  ServerAliveCountMax 3
""")
    print(iid,'pinned SSH host key from EC2 console',ins['Placement']['AvailabilityZone']);break
 time.sleep(4)
else:raise SystemExit('EC2 console/SSH not ready; inspect reported SSH key fingerprints')
