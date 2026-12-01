"""Maintain the G4's single IPv4 SSH rule on the existing Forestcraft EC2 security group."""
import ipaddress,json,os,shutil,subprocess,time
from pathlib import Path
here=Path(__file__).resolve().parent
c=here.parents[1]

def read(p):return json.loads(p.read_bytes())
def api(*args):
    cli=shutil.which('aws') or str(Path.home()/'.local/bin/aws')
    p=subprocess.run([cli,'--profile','forestcraft-credit','--region','ap-southeast-1','--output','json','ec2',*args],
        capture_output=True,text=True,timeout=24,env=dict(os.environ,AWS_PAGER='',AWS_MAX_ATTEMPTS='2'))
    if p.returncode:raise RuntimeError(p.stderr.strip()[-350:])
    return json.loads(p.stdout) if p.stdout.strip() else {}

def scope():
    owned=read(c/'aws-credit/ownership.json')
    i=read(c/'campaign-ownership.json')['aws']
    result=api('describe-instances','--instance-ids',i['id'])['Reservations'][0]['Instances'][0]
    tags={k['Key']:k['Value'] for k in result['Tags']}
    assert tags['Name']==i['name']==owned['name'] and tags['ForestcraftCampaign']==i['tag']
    assert tags['aws:ec2:fleet-id']==owned['fleet']==i['fleet'] and result['State']['Name']=='running'
    assert [g['GroupId'] for g in result['SecurityGroups']]==[owned['group']]
    return owned['group']

def rules(group):
    return api('describe-security-group-rules','--filters','Name=group-id,Values='+group)['SecurityGroupRules']

def ensure(boot,address):
    ip=ipaddress.ip_address(address);assert ip.version==4 and ip.is_global
    group=scope();cidr=str(ip)+'/32';desc='Forestcraft G4 cloud SSH '+boot
    def existing():
        return next((r for r in rules(group) if not r['IsEgress'] and r['IpProtocol']=='tcp' and
                     r.get('FromPort')==r.get('ToPort')==22 and r.get('CidrIpv4')==cidr),None)
    rule=existing()
    if not rule:
        permission=[dict(IpProtocol='tcp',FromPort=22,ToPort=22,IpRanges=[dict(CidrIp=cidr,Description=desc)])]
        api('authorize-security-group-ingress','--group-id',group,'--ip-permissions',json.dumps(permission))
        rule=existing()
    assert rule and rule['GroupId']==group
    return dict(boot=boot,group=group,rule=rule['SecurityGroupRuleId'],cidr=cidr,owned=rule.get('Description')==desc,desc=desc,time=time.time())

def revoke(q):
    if not q.get('owned'):return
    found=next((r for r in rules(q['group']) if r['SecurityGroupRuleId']==q['rule']),None)
    if not found:return
    assert (found['Description']==q['desc'] and found['CidrIpv4']==q['cidr'] and found['GroupId']==q['group']
            and not found['IsEgress'] and found['IpProtocol']=='tcp' and found['FromPort']==found['ToPort']==22)
    api('revoke-security-group-ingress','--group-id',q['group'],'--security-group-rule-ids',q['rule'])
    assert not any(r['SecurityGroupRuleId']==q['rule'] for r in rules(q['group']))
