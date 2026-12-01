"""Record assigned Google runtime proxy regions without writing endpoint names or authentication data."""
import os
import json,re,sys,time
from pathlib import Path
from urllib.parse import urlsplit
from colab_cli.auth import AuthProvider
from colab_cli.common import state
from colab_cli.client import ListedAssignment

PROJECT_ROOT = Path(
    os.environ.get("FORESTCRAFT_PROJECT_ROOT") or Path(__file__).resolve().parents[5]
).expanduser().resolve()

d=Path(__file__).resolve().parent
state.auth_provider=AuthProvider.ADC
region=r'(?<![a-z])(?:asia|africa|australia|europe|me|northamerica|southamerica|us)-[a-z]+\d+(?:-[a-z](?![a-z]))?'
cache=json.loads((d/"region-audit.json").read_text());roles={}
for name,previous in cache["roles"].items():
 s=state.store.get(name);assert s and s.name==name
 found=re.findall(region,(urlsplit(s.url).hostname or "").lower())
 roles[name]=dict(official_runtime_proxy_regions=found,public_egress_regions=previous["egress_region"],physical_zone=None)
res=dict(roles=roles,assignment_schema_has_region_or_zone=bool(set(ListedAssignment.model_fields)&{"location","zone","region"}),at=time.time())
for base in [d,PROJECT_ROOT / "python/runs/forestcraft_colab/performance_5000/tpu-v6e1"]:
 p=base/"official-regions.json";tmp=p.with_suffix(".tmp");tmp.write_text(json.dumps(res,indent=2)+"\n");tmp.replace(p)
print(res)
