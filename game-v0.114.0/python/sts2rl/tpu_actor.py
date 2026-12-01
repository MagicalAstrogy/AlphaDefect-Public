"""Batched Forestcraft actor inference on a single PJRT TPU device."""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import torch

from .features import Batch, N_POOLS, Ragged, collate_ragged


def _configure_colab_v6e():
    """Colab SSH jobs need the assigned chip's runtime endpoints before PJRT starts."""
    if not Path("/var/colab").is_dir():
        return
    fields = {
        b"VBAR_CONTROL_SERVICE_URL", b"TBE_RUNTIME_ADDR", b"TPU_RUNTIME_METRICS_PORTS",
        b"TPU_SKIP_MDS_QUERY", b"TPU_ACCELERATOR_TYPE", b"TPU_HOST_BOUNDS",
        b"TPU_CHIPS_PER_HOST_BOUNDS", b"TPU_WORKER_ID", b"TPU_WORKER_HOSTNAMES", b"XRT_TPU_CONFIG",
    }
    try:
        records = Path("/proc/1/environ").read_bytes().split(b"\0")
    except OSError:
        return
    assigned = {}
    for record in records:
        key, _, value = record.partition(b"=")
        if key in fields:
            assigned[os.fsdecode(key)] = os.fsdecode(value)
    if assigned.get("TPU_ACCELERATOR_TYPE") != "v6e-1" or not assigned.get("VBAR_CONTROL_SERVICE_URL"):
        return
    for key, value in assigned.items():
        os.environ.setdefault(key, value)
    # The remote actor owns one chip in one process on this Colab runtime.
    for key, value in {
        "TPU_VISIBLE_CHIPS": "0", "TPU_CHIPS_PER_PROCESS_BOUNDS": "1,1,1", "TPU_PROCESS_BOUNDS": "1,1,1",
        "CLOUD_TPU_TASK_ID": "0", "TPU_PROCESS_ADDRESSES": "localhost:8476", "TPU_PROCESS_PORT": "8476",
    }.items():
        os.environ.setdefault(key, value)


def open_tpu(run_dir):
    if os.environ.setdefault("PJRT_DEVICE", "TPU").upper() != "TPU":
        raise RuntimeError("--device tpu requires PJRT_DEVICE=TPU")
    _configure_colab_v6e()
    import torch_xla
    import torch_xla.runtime as xr
    from torch_xla.backends import set_mat_mul_precision

    cache = Path(run_dir) / "xla-cache"
    cache.mkdir(exist_ok=True)
    xr.initialize_cache(str(cache))
    device = torch_xla.device()
    if device.type != "xla" or xr.device_type() != "TPU":
        raise RuntimeError(f"Requested TPU, got {device} with PJRT backend {xr.device_type()}")
    set_mat_mul_precision("highest")
    torch.backends.mha.set_fastpath_enabled(False)
    print(f"PyTorch/XLA {torch_xla.__version__}, {device}, {xr.runtime_device_attributes(str(device))}", flush=True)
    return device


def _capacity(size, minimum):
    """Grow an input bucket without clipping an unusual game state."""
    capacity = minimum
    while capacity < size:
        capacity *= 2
    return capacity


def padded_batch(batch: Batch, rows: int) -> Batch:
    """Route padding to a private token and a private step, outside every genuine observation."""
    count, core = batch.core_idx.shape
    if not 0 < count <= rows:
        raise ValueError(f"Cannot put {count} game states in {rows} rows")
    real_tokens = len(batch.tok_ints)
    sink = _capacity(real_tokens, rows * 128)
    groups = {}

    def pad(names, length, fills=None):
        for name in names.split():
            value = getattr(batch, name)
            if value is None:
                continue
            dest = np.full((length, *value.shape[1:]), (fills or {}).get(name, 0), value.dtype)
            dest[:len(value)] = value
            groups[name] = dest

    pad("tok_ints tok_feats", sink + 1)
    pad("pool_cnt draw_wsum decision mode macro has_cand", rows + 1, {"draw_wsum": 1})
    # Each edge list has its own bounds. Fictitious edges can only update the sink token or step.
    edges = (
        ("pw_src pw_dst", 48, {"pw_src": sink, "pw_dst": sink}),
        ("mv_src mv_dst", 16, {"mv_src": sink, "mv_dst": sink}),
        ("pool_tok pool_dst", 64, {"pool_tok": sink, "pool_dst": rows * N_POOLS}),
        ("gain_tok gain_id", 4, {"gain_tok": sink}),
        ("enc_src enc_dst", 32, {"enc_src": sink, "enc_dst": sink}),
        ("draw_tok draw_step draw_w", 32, {"draw_tok": sink, "draw_step": rows}),
        ("roll_tok roll_step", 4, {"roll_tok": sink, "roll_step": rows}),
        ("fut_tok fut_step fut_code fut_w", 48, {"fut_tok": sink, "fut_step": rows}),
        ("orc_tok orc_step orc_slot orc_sub orc_w", 40, {"orc_tok": sink, "orc_step": rows}),
        ("glob_tok glob_boss glob_hist glob_last glob_stage glob_draw glob_shop glob_v18 glob_v19 priv_enc priv_enc_step",
         1, {"glob_tok": sink, "priv_enc_step": rows}),
        ("cand_ints cand_feats cand_step cand_slot cand_a cand_b", 24, {"cand_step": rows, "cand_a": -1, "cand_b": -1}),
    )
    for names, per_row, fills in edges:
        entries = getattr(batch, names.split()[0])
        if entries is not None:
            pad(names, _capacity(len(entries), rows * per_row), fills)
    for name in ("cand_a", "cand_b"):
        refs = groups[name]
        refs[refs >= real_tokens] += sink + 1 - real_tokens

    core_width = _capacity(core, 96)
    core_idx = np.full((rows + 1, core_width), sink, dtype=np.int64)
    core_mask = np.zeros_like(core_idx, dtype=bool)
    core_idx[:count, :core] = np.where(batch.core_mask, batch.core_idx, sink)
    core_mask[:count, :core] = batch.core_mask
    return Batch(**(vars(batch) | groups | dict(
        core_idx=core_idx, core_mask=core_mask, groups=[(np.arange(rows + 1), core_width)],
        width=_capacity(batch.width, 32))))


class TpuActorInference:
    def __init__(self, net, device, rows=64):
        self.net = net
        self.device = device
        self.rows = rows
        self.reported = False
        self.compiled_policy = torch.compile(net.forward_phi, backend="openxla", fullgraph=True, dynamic=False)
        self.compiled_shapes = {}


    @torch.no_grad()
    def weights_loaded(self):
        import torch_xla

        self.net._content()
        # Keep weight transfer and the derived content table outside the repeatedly executed policy graph.
        torch_xla.sync(wait=True)

    def _policy(self, batch, bucket):
        from torch._dynamo.exc import Unsupported

        shape = (batch["width"], tuple((name, tuple(x.shape)) for name, x in batch.items() if torch.is_tensor(x)))
        first = bucket not in self.compiled_shapes
        if first:
            self.compiled_shapes[bucket] = shape
        # A rare large state still uses the ordinary TPU policy. At most one Dynamo graph is kept per row bucket.
        if self.compiled_shapes[bucket] == shape:
            batch["actor_content"] = self.net._content()
            try:
                result = self.compiled_policy(batch)
            except Unsupported:
                self.compiled_shapes[bucket] = None
                print(f"Using lazy TPU policy for the {bucket}-row bucket", flush=True)
            else:
                if first:
                    print(f"Compiled TPU policy for the {bucket}-row bucket", flush=True)
                return result
        return self.net.forward_phi(batch)

    @torch.no_grad()
    def forward(self, ragged: Ragged):
        import torch_xla

        from torch_xla.core.xla_model import send_cpu_data_to_device

        parts = []
        width = max(1, int(np.diff(ragged.cand_off).max()))
        for start in range(0, len(ragged), self.rows):
            stop = min(start + self.rows, len(ragged))
            chunk = ragged if stop - start == len(ragged) else ragged.select(np.arange(start, stop))
            host = collate_ragged(chunk)
            # Share one TPU call across ready games and keep small or trailing batches in a smaller bucket.
            bucket = min(self.rows, _capacity(len(chunk), 8))
            batch = send_cpu_data_to_device(padded_batch(host, bucket).to("cpu"), self.device)
            batch["padded_actor"] = True
            logits, value, phi = self._policy(batch, bucket)
            if not self.reported:
                devices = {t.device for t in (self.net.id_emb.weight, batch["tok_ints"], logits, value, phi)}
                if devices != {self.device}:
                    raise RuntimeError(f"TPU actor tensors span devices {devices}")
            # The three small outputs share the same host transfer for every decision batch.
            scores = torch.cat((logits, value[:, None], phi[:, None]), dim=1)
            torch_xla.sync()
            scores = scores.cpu()[:len(chunk)]
            output = scores[:, :host.width]
            if host.width < width:
                output = torch.nn.functional.pad(output, (0, width - host.width), value=-float("inf"))
            parts.append((output, scores[:, -2], scores[:, -1]))
            if not self.reported:
                print(f"Actor completed policy, value and shaping inference on {self.device} for {len(chunk)} game states", flush=True)
                self.reported = True
        return tuple(torch.cat(xs) for xs in zip(*parts))
