"""Use the normal ICE negotiation on the two allocated Colab runtimes."""
import asyncio
import hashlib
import ipaddress
import json
import secrets
import struct
import time
import sys
from pathlib import Path

work = Path(__file__).resolve().parent
sys.path[:0] = [str(p) for p in sorted(work.glob("*.whl"))]
import aioice

async def main():
    left = sys.argv[1] == "learner"
    conn = aioice.Connection(ice_controlling=left, use_ipv6=False, stun_server=("stun.l.google.com",19302))
    try:
        await asyncio.wait_for(conn.gather_candidates(), 12)
        candidates=[c for c in conn.local_candidates if c.type in ("host","srflx") and ipaddress.ip_address(c.host).is_global]
        info=dict(username=conn.local_username,password=conn.local_password,candidates=[c.to_sdp() for c in candidates],
                  gathered=[c.type for c in conn.local_candidates])
        print(json.dumps(info), flush=True)
        peer=json.loads(await asyncio.wait_for(asyncio.to_thread(sys.stdin.readline),20))
        if not candidates or not peer["candidates"]:
            print(json.dumps(dict(connected=False,reason="no public ICE candidate for one or both nodes")),flush=True)
            return
        conn.remote_username=peer["username"]
        conn.remote_password=peer["password"]
        for item in peer["candidates"]:
            c=aioice.Candidate.from_sdp(item)
            assert c.type in ("host","srflx") and ipaddress.ip_address(c.host).is_global
            await conn.add_remote_candidate(c)
        await conn.add_remote_candidate(None)
        try:
            await asyncio.wait_for(conn.connect(),16)
        except (TimeoutError,ConnectionError) as exc:
            print(json.dumps(dict(connected=False,reason=type(exc).__name__)),flush=True)
            return
        if "rates" in sys.argv:
            packet_size=1150
            rates=(1,5,15)
            if left:
                sent=[];body=secrets.token_bytes(packet_size-6)
                for group,rate in enumerate(rates):
                    start=time.monotonic();n=0
                    while time.monotonic()-start<2.5:
                        due=int((time.monotonic()-start)*rate*1e6/(8*packet_size))
                        while n<=due:
                            await conn.send(b"D"+struct.pack("!BI",group,n)+body);n+=1
                        await asyncio.sleep(.003)
                    sent.append([n,time.monotonic()-start])
                for _ in range(4):
                    await conn.send(b"F");await asyncio.sleep(.12)
                report=dict(sent=sent)
            else:
                by=[set() for _ in rates];first=[None]*len(rates);last=first.copy()
                while True:
                    packet=await asyncio.wait_for(conn.recv(),14)
                    if packet==b"F":break
                    assert len(packet)==packet_size and packet[:1]==b"D"
                    group,seq=struct.unpack("!BI",packet[1:6]);now=time.monotonic()
                    by[group].add(seq)
                    if first[group] is None:first[group]=now
                    last[group]=now
                report=dict(received=[len(s) for s in by],arrival_span=[b-a if a is not None else None for a,b in zip(first,last)])
            print(json.dumps(dict(connected=True,rates_mbit=rates,packet_size=packet_size,measurement=report)),flush=True)
            return
        if left:
            packet=secrets.token_bytes(900);await conn.send(packet)
            assert await asyncio.wait_for(conn.recv(),4)==hashlib.sha256(packet).digest()
            digest=hashlib.sha256(packet).hexdigest()
        else:
            packet=await asyncio.wait_for(conn.recv(),4)
            assert len(packet)==900
            digest=hashlib.sha256(packet).hexdigest()
            await conn.send(bytes.fromhex(digest))
        print(json.dumps(dict(connected=True,challenge_bytes=900,sha256=digest)),flush=True)
    finally:
        await conn.close()

asyncio.run(main())
