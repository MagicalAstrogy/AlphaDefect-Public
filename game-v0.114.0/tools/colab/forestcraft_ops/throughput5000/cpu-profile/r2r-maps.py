import hashlib,json,os,subprocess
from pathlib import Path
d=Path(__file__).resolve().parent;exports=d/'r2r-symbols';expected=d.parent/'optimized-v2/extracted/game-v0.114.0/game/v0.114.0'
game=Path.home()/'.local/share/sls2/game/v0.114.0';pkg=Path.home()/'.nuget/packages';rid='linux-x64';runtime='9.0.23'
libs=pkg/f'microsoft.netcore.app.runtime.{rid}/{runtime}/runtimes/{rid}/lib/net9.0';cross=pkg/f'microsoft.netcore.app.crossgen2.{rid}/{runtime}/tools/crossgen2'
refs={p.name:p for p in game.glob('*.dll')};refs.update({p.name:p for p in (game/'mods').rglob('*.dll') if p.parent.name!='STS2-RitsuLib'});refs.update({p.name:p for p in libs.glob('*.dll')})
def h(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def sections(p):
 import struct
 data=p.read_bytes();pe=struct.unpack_from('<I',data,0x3c)[0];n,sz=struct.unpack_from('<H',data,pe+6)[0],struct.unpack_from('<H',data,pe+20)[0];out={}
 for i in range(n):
  pos=pe+24+sz+i*40;name=data[pos:pos+8].rstrip(b'\0').decode();vsize,rva,rsize,offset=struct.unpack_from('<IIII',data,pos+8);out[name]=dict(rva=rva,vsize=vsize,size=rsize,start=offset,digest=hashlib.sha256(data[offset:offset+rsize]).hexdigest())
 return out
result={}
for rel in ('mods/MinionLib/MinionLib.dll','mods/shadowversebydmod/shadowversebydmod.dll','sts2.dll'):
 src=game/rel;sub=exports/src.stem;sub.mkdir(parents=True,exist_ok=True);out=sub/src.name
 args=[str(cross),str(src),'-o:'+str(out),'--targetos:linux','--targetarch:x64','--Od','--parallelism:2','--perfmap','--perfmap-path:'+str(sub),*['-r:'+str(p) for k,p in sorted(refs.items()) if k!=src.name]]
 with (sub/'build.log').open('wb') as log:cp=subprocess.run(['nice','-n','12',*args],stdout=log,stderr=log,timeout=200)
 if cp.returncode:raise RuntimeError((sub/'build.log').read_text()[-580:])
 maps=[str(f) for f in sub.iterdir() if f.name not in (out.name,'build.log')]
 result[src.name]=dict(primary=h(expected/rel),with_symbols=h(out),maps=maps,original_sections=sections(expected/rel),new_sections=sections(out))
 print(src.name,result[src.name]['with_symbols']==result[src.name]['primary'],maps,flush=True)
(exports/'manifest.json').write_text(json.dumps(result,indent=2))
