#!/bin/bash
set -eu
umask 022
iface=$(ip -4 route show default | awk 'NR==1 {print $5}')
tc qdisc replace dev "$iface" root tbf rate 4700kbit burst 256kb latency 1200ms
base=/content/sv_rl
mkdir -p "$base"
if test -f "$base/eu-deps.ready"; then exit 0; fi
export DEBIAN_FRONTEND=noninteractive
apt-get -o Acquire::Retries=3 -o DPkg::Lock::Timeout=120 -qq update
apt-get -o Acquire::Retries=3 -o DPkg::Lock::Timeout=120 -y -qq install python3-venv
python3 -m venv "$base/.venv"
"$base/.venv/bin/python" -m pip -q --disable-pip-version-check install --index-url https://download.pytorch.org/whl/cpu 'torch==2.14.1+cpu'
"$base/.venv/bin/python" -m pip -q --disable-pip-version-check install --index-url https://pypi.org/simple 'numpy==2.4.6' 'psutil==7.2.2' 'xxhash==4.0.2' 'backports.zstd==1.8.1'
"$base/.venv/bin/python" -I -c 'import torch,numpy,psutil,xxhash,backports.zstd; assert torch.__version__=="2.14.1+cpu"'
touch "$base/eu-deps.ready"
