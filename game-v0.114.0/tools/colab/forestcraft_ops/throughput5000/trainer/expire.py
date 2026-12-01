"""Sweep only the temporary trainer benchmark when its one-hour measurement allowance has elapsed."""
import json
import time
from pathlib import Path
from probe import d,release
a=json.loads((d/"allocation.json").read_text())
if time.time()>=a["at"]+3600 and not (d/"released.json").exists():
    release("Independent one-hour expiry of the isolated trainer test")
