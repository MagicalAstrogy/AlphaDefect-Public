import base64,ipaddress,json,subprocess,sys,time
from pathlib import Path
d=Path(__file__).resolve().parent
region='ap-southeast-1';profile='forestcraft-credit';name='forestcraft-aws-cpu1';date='2026-12-03T12:00:00Z'
cli=['aws','--profile',profile,'--region',region,'--no-cli-pager']
tags=[{'Key':'Name','Value':name},{'Key':'ForestcraftCampaign','Value':'forestcraft-v30-20261127'}]
def cli_json(*args,data=None):
 cmd=[*cli,'ec2',*args,'--output','json']
 if data is not None:
  file=d/(args[0]+'.request.json');file.write_text(json.dumps(data,indent=2));cmd+=['--cli-input-json','file://'+str(file)]
 run=subprocess.run(cmd,text=True,capture_output=True,timeout=60)
 if run.returncode:raise RuntimeError(args[0]+': '+run.stderr.strip()[:1000])
 return json.loads(run.stdout or '{}')
def save(name,obj): (d/name).write_text(json.dumps(obj,indent=2))
def tagged(kind):return [{'ResourceType':kind,'Tags':tags}]
def find():
 rows=cli_json('describe-instances','--filters','Name=tag:Name,Values='+name,'Name=instance-state-name,Values=pending,running,stopping,stopped,shutting-down')['Reservations']
 instances=[i for r in rows for i in r['Instances']]
 if len(instances)>1:raise RuntimeError('More than one instance already uses this name')
 if instances:
  i=instances[0]
  assert i['InstanceType']=='m7i.2xlarge' and dict((t['Key'],t['Value']) for t in i['Tags']).get('ForestcraftCampaign')=='forestcraft-v30-20261127'
  return i
def main():
 i=find()
 if i:save('instance.json',i);print('Reused',i['InstanceId']);return
 ip=ipaddress.ip_address((d/'relay-source.tmp').read_text().strip());assert ip.version==4 and ip.is_global
 subnets=sorted(json.loads((d/'subnets.json').read_text()),key=lambda x:x['Zone'])
 zones=json.loads((d/'zones.json').read_text());subnets=[x for x in subnets if x['Zone'] in zones and x['Public'] and x['Available']>0];assert subnets
 vpc=subnets[0]['Vpc'];img=json.loads((d/'image.json').read_text())
 keys=cli_json('describe-key-pairs','--filters','Name=key-name,Values='+name)['KeyPairs']
 if not keys:
  cli_json('import-key-pair','--key-name',name,'--public-key-material','fileb://'+str(d/'id_ed25519.pub'),'--tag-specifications',json.dumps(tagged('key-pair')))
 group=name+'-ssh'
 sgs=cli_json('describe-security-groups','--filters','Name=group-name,Values='+group,'Name=vpc-id,Values='+vpc)['SecurityGroups']
 if sgs:sg=sgs[0]['GroupId']
 else:sg=cli_json('create-security-group',data={'GroupName':group,'Description':'SSH from the Forestcraft collector relay','VpcId':vpc,'TagSpecifications':tagged('security-group')})['GroupId']
 permissions=cli_json('describe-security-groups','--group-ids',sg)['SecurityGroups'][0]['IpPermissions']
 cidr=str(ip)+'/32'
 if not any(r.get('FromPort')==22 and r.get('ToPort')==22 and any(a['CidrIp']==cidr for a in r.get('IpRanges',[])) for r in permissions):
  cli_json('authorize-security-group-ingress',data={'GroupId':sg,'IpPermissions':[{'IpProtocol':'tcp','FromPort':22,'ToPort':22,'IpRanges':[{'CidrIp':cidr,'Description':'Forestcraft SSH relay'}]}]})
 script="""#!/bin/bash
set -eu
iface=$(ip -4 route show default | awk 'NR==1 {print $5}')
tc qdisc replace dev "$iface" root tbf rate 3000kbit burst 256kb latency 1200ms
cat > /etc/systemd/system/forestcraft-bandwidth.service <<EOF
[Unit]
Description=Forestcraft collector egress budget
After=network-online.target
Wants=network-online.target
[Service]
Type=oneshot
ExecStart=/usr/sbin/tc qdisc replace dev $iface root tbf rate 3000kbit burst 256kb latency 1200ms
RemainAfterExit=true
[Install]
WantedBy=multi-user.target
EOF
systemctl daemon-reload
systemctl enable --now forestcraft-bandwidth.service
"""
 cfg=dict(ImageId=img['ImageId'],InstanceType='m7i.2xlarge',KeyName=name,SecurityGroupIds=[sg],BlockDeviceMappings=[{'DeviceName':img['RootDevice'],'Ebs':{'VolumeSize':30,'VolumeType':'gp3','DeleteOnTermination':True,'Encrypted':True}}],MetadataOptions={'HttpTokens':'required','HttpEndpoint':'enabled'},InstanceInitiatedShutdownBehavior='terminate',UserData=base64.b64encode(script.encode()).decode(),TagSpecifications=tagged('instance')+tagged('volume'))
 templates=cli_json('describe-launch-templates','--filters','Name=launch-template-name,Values='+name)['LaunchTemplates']
 if templates:template=templates[0]
 else:template=cli_json('create-launch-template',data=dict(LaunchTemplateName=name,ClientToken='forestcraft-cpu1-20261127-template',LaunchTemplateData=cfg,TagSpecifications=tagged('launch-template')))['LaunchTemplate']
 fleets=cli_json('describe-fleets','--filters','Name=tag:Name,Values='+name)['Fleets']
 live=[f for f in fleets if f['FleetState'] not in ['deleted','deleted_running','deleted_terminating','failed']]
 if len(live)>1:raise RuntimeError('Multiple active fleet requests')
 if live:fid=live[0]['FleetId']
 else:
  f=cli_json('create-fleet',data=dict(ClientToken='forestcraft-cpu1-20261127-fleet',Type='request',TargetCapacitySpecification=dict(TotalTargetCapacity=1,OnDemandTargetCapacity=1,SpotTargetCapacity=0,DefaultTargetCapacityType='on-demand'),OnDemandOptions={'AllocationStrategy':'prioritized'},LaunchTemplateConfigs=[{'LaunchTemplateSpecification':{'LaunchTemplateId':template['LaunchTemplateId'],'Version':'1'},'Overrides':[{'SubnetId':s['Subnet'],'Priority':j+1} for j,s in enumerate(subnets)]}],ValidUntil=date,TerminateInstancesWithExpiration=True,TagSpecifications=tagged('fleet')))
  save('fleet-create.json',f);fid=f['FleetId']
 save('ownership.json',dict(fleet=fid,template=template['LaunchTemplateId'],group=sg,key=name,region=region,name=name,until=date))
 for n in range(50):
  fleet=cli_json('describe-fleets','--fleet-ids',fid)['Fleets'][0]
  assert fleet['TerminateInstancesWithExpiration'] and fleet['Type']=='request' and fleet['TargetCapacitySpecification']['OnDemandTargetCapacity']==1
  save('fleet.json',fleet)
  i=find()
  if i:
   save('instance.json',i);print(fid,i['InstanceId'],i['State']['Name'],i['Placement']['AvailabilityZone'],fleet['ValidUntil'],flush=True);return
  if n in [0,3,10,20,35,49]:print('fleet',fid,fleet['FleetState'],fleet.get('ActivityStatus'),flush=True)
  if fleet['FleetState'] in ['failed','deleted'] or fleet.get('ActivityStatus')=='error':raise RuntimeError('Fleet launch needs inspection')
  time.sleep(5)
 raise TimeoutError('Inspect the existing fleet request')
if __name__=='__main__':main()
