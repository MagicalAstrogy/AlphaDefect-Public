"""Account for policy age already present inside each complete FIFO training packet."""
from collections import Counter
import gzip
import hashlib
import itertools
import json


def align_packets(rows,logs,rank,cut,end):
    """Reconcile sender-only packets across route changes before attributing any optimizer rows."""
    seq=[r for r in rows if str(r[0])==rank]
    if not seq:return None
    gaps=[v for v in range(cut,end) if logs[v]["time"]<seq[0][3]-5 and logs[v]["rank_lag"].get(rank,[0])[0]==0]
    if not gaps:return None
    prefix=list(itertools.accumulate((q[1] for q in seq),initial=0))
    offset={total:i for i,total in enumerate(prefix)}
    assert len(offset)==len(prefix)
    policies=[[(int(v),n) for v,n in q[2].items()] for q in seq]
    assert all(q[1]==sum(n for _,n in p) and all(n>0 for _,n in p) for q,p in zip(seq,policies))
    expected={v:logs[v]["rank_lag"].get(rank,[0,0])[:2] for v in range(max(gaps)+1,end+1)}
    def boundary(start,version):
        wanted,stale=expected[version]
        stop=offset.get(prefix[start]+wanted)
        if stop is None:return None
        late=0
        for p in policies[start:stop]:
            for v,n in p:
                age=version-1-v
                if age<0:return None
                if age>6:late+=n
            if late>stale:return None
        return stop if late==stale else None
    selected=[];skipped=[];cursor=0
    for version,(wanted,stale) in expected.items():
        stop=boundary(cursor,version)
        if stop is None:
            # Match four non-empty successive updates, retaining intervening zero-intake versions.
            # Search every possible remaining sender offset. Ambiguous matches provide no credit.
            check=[];positive=0
            for v in range(version,end+1):
                check.append(v);positive+=expected[v][0]>0
                if positive==4:break
            if positive<4:return None
            starts=[]
            for first in range(cursor+1,len(seq)):
                pos=first
                for v in check:
                    pos=boundary(pos,v)
                    if pos is None:break
                else:starts.append(first)
            if len(starts)!=1:
                raise ValueError(f"At update {version}, found {len(starts)} sender offsets matching rows, stale counts and policy bounds through {check[-1]}")
            first=starts[0];missing=seq[cursor:first]
            digest=hashlib.sha256(json.dumps(missing,separators=(",",":")).encode()).hexdigest()
            skipped.append(dict(version=version,sender_indices=[cursor,first],packets=first-cursor,rows=prefix[first]-prefix[cursor],
                                sent_times=[missing[0][3],missing[-1][3]],hash=digest,anchor_through=check[-1],matching_offsets=1))
            cursor=first;stop=boundary(cursor,version)
        selected.extend(seq[cursor:stop]);cursor=stop
    assert sum(r[1] for r in selected)==sum(v[0] for v in expected.values())
    return selected,skipped


class PacketAges:
    def __init__(self):
        self.totals={}

    def add(self,version,packet,counts,kept):
        newest=max(counts);consume=version-1
        assert consume>=newest and max(consume-v for v in counts)>=0
        aged=sum(n for v,n in counts.items() if newest-v>6)
        late=sum(n for v,n in counts.items() if consume-v>6)
        assert late==packet[1]-kept and aged<=late
        boss=packet[-1]
        group="other"
        if boss:
            group=("certified_" if boss[0] else "ordinary_")+("pair" if boss[7] else "boss")
        for name in ("all",group):
            stat=self.totals.setdefault(name,Counter())
            stat.update(packets=1,rows=packet[1],fresh=kept,stale=late,older_than_six_within_packet=aged,
                        remaining_stale=late-aged,rows_in_wholly_stale_packets=packet[1] if newest<consume-6 else 0,
                        packet_newest_lag_row_sum=(consume-newest)*packet[1])


def previous():
    from measure import here,t,ledger,read,record
    old=t/"certified-practice"
    previous=read(old/"intake.json");cut=read(old/"cut.json")["version"];end=previous["through_version"]
    logs=ledger.logs_from(cut-1,end)
    rows=[json.loads(l) for l in gzip.decompress((old/"wire-order.jsonl.gz").read_bytes()).splitlines()]
    ranks={};total=Counter()
    for rank,proof in previous["ranks"].items():
        probe=PacketAges()
        result=ledger.join_stream(rows,logs,rank,cut,end,on_packet=probe.add)
        assert result["matched_packets"]==proof["matched_packets"]==probe.totals["all"]["packets"]
        assert result["first_version"]==proof["first_version"]
        total.update(probe.totals["all"]);ranks[rank]=probe.totals
    record("gce-packet-ages",dict(first_cut=cut,through=end,matched=total,ranks=ranks,
                                  interpretation="The newest behavior version within a packet gives a lower bound on age accrued before that packet could have been sent. Remaining stale rows can also include actor weight freshness and learner queue delay."))
    print(total)


if __name__=="__main__":previous()
