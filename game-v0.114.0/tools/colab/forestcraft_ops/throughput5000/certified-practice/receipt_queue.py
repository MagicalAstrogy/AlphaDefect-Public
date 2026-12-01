class ReceiptQueue:
    """Record the collector's FIFO order so combat rows can be matched to learner updates."""

    def __init__(self, queue, directory):
        self.queue = queue
        self.file = (directory / f"practice-stream-{os.getpid()}.jsonl").open("x", buffering=1)
        self.until = time.monotonic() + 7200

    def get(self, *args, **kwargs):
        item = self.queue.get(*args, **kwargs)
        if item[0] == "traj" and self.file is not None:
            try:
                if time.monotonic() >= self.until:
                    self.file.close()
                    self.file = None
                else:
                    rank, t = item[1:]
                    counts = {}
                    for version in t["vers"].tolist():
                        counts[version] = counts.get(version, 0) + 1
                    boss = None
                    if t.get("slot") == "boss" and t["act"] == 2:
                        boss = [t.get("cert"), t["win"], t["stuck"], t["encounter"], t["real"],
                                t.get("probe"), t.get("second"), t.get("chain"), t["gid"]]
                    row = [rank, int(t["len"]), counts, t["t_send"], boss]
                    self.file.write(json.dumps(row, separators=(",", ":")) + "\n")
            except Exception as exc:
                print(f"Practice receipt ended: {type(exc).__name__}", file=sys.stderr, flush=True)
                self.file = None
        return item
