#!/bin/bash
set -eu
iface=$(ip -4 route show default | awk 'NR==1 {print $5}')
tc qdisc replace dev "$iface" root tbf rate 4700kbit burst 256kb latency 1200ms
