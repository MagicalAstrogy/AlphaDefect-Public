import csv,io,json,sys,urllib.request,concurrent.futures
def select(svc):
 u=f'https://pricing.us-east-1.amazonaws.com/offers/v1.0/aws/{svc}/current/ap-southeast-1/index.csv'
 req=urllib.request.Request(u,headers={'Accept-Encoding':'identity'})
 with urllib.request.urlopen(req,timeout=35) as data:
  stream=io.TextIOWrapper(data,encoding='utf-8-sig')
  for line in stream:
   if line.startswith('"SKU"'):break
  reader=csv.DictReader(stream,fieldnames=next(csv.reader([line])))
  rows=[]
  for r in reader:
   if r.get('TermType')!='OnDemand':continue
   use=r.get('usageType',r.get('usagetype',r.get('UsageType','')))
   good=(r.get('Instance Type')=='m7i.2xlarge' and r.get('Operating System')=='Linux' and r.get('Tenancy')=='Shared' and r.get('Pre Installed S/W')=='NA' and r.get('CapacityStatus')=='Used' and r.get('operation')=='RunInstances') or use in ('APS1-EBS:VolumeUsage.gp3','APS1-DataTransfer-Out-Bytes','APS1-PublicIPv4:InUseAddress')
   if good:
    rows.append({k:r.get(k) for k in ('SKU','PriceDescription','StartingRange','EndingRange','Unit','PricePerUnit','Currency','usagetype','Instance Type')})
  return svc,rows
if __name__=='__main__':
 with concurrent.futures.ThreadPoolExecutor() as ex:
  for f in [ex.submit(select,s) for s in ('AmazonEC2','AWSDataTransfer','AmazonVPC')]:
   try:print(json.dumps(f.result()),flush=True)
   except Exception as e:print(json.dumps(['error',str(e)]),flush=True)
