from pathlib import Path
import hashlib
import importlib.metadata as md
import json
import sys
import time
import torch
import torch_xla
import torch_xla.runtime as xr
import torch_xla.debug.metrics as met
from torch_xla.backends import set_mat_mul_precision
import xxhash,psutil
try:from compression import zstd
except ImportError:from backports import zstd
assert xr.device_type()=="TPU",xr.device_type()
set_mat_mul_precision("highest")
dev=torch_xla.device();x=torch.arange(32*32,device=dev,dtype=torch.float32).reshape(32,32)
out=x@torch.eye(32,device=dev)
torch_xla.sync(wait=True)
assert out.device.type=="xla" and torch.equal(out.cpu(),torch.arange(1024,dtype=torch.float32).reshape(32,32))
info=dict(backend=xr.device_type(),device=str(dev),attributes=xr.runtime_device_attributes(str(dev)),addressable_runtime_devices=xr.addressable_runtime_device_count(),
          local_devices=xr.addressable_device_count(),torch=torch.__version__,torch_xla=torch_xla.__version__,libtpu=md.version("libtpu"),
          executed=int(met.metric_data("ExecuteTime")[0]),at=time.time())
assert info["executed"] and info["backend"]=="TPU"
Path(sys.argv[1]).write_text(json.dumps(info,indent=2))
