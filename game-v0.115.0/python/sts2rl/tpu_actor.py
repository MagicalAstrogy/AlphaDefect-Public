"""Batched Forestcraft actor inference on a single PJRT TPU device."""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import torch

from .features import Batch, N_POOLS, Ragged, collate_ragged


def open_tpu(run_dir):
    if os.environ.setdefault("PJRT_DEVICE", "TPU").upper() != "TPU":
        raise RuntimeError("--device tpu requires PJRT_DEVICE=TPU")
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


_EDGE_PADDING = (
    ("pw_src pw_dst", 48, {"pw_src": "token", "pw_dst": "token"}),
    ("mv_src mv_dst", 16, {"mv_src": "token", "mv_dst": "token"}),
    ("pool_tok pool_dst", 64, {"pool_tok": "token", "pool_dst": "pool"}),
    ("gain_tok gain_id", 4, {"gain_tok": "token"}),
    ("enc_src enc_dst", 32, {"enc_src": "token", "enc_dst": "token"}),
    ("draw_tok draw_step draw_w", 32, {"draw_tok": "token", "draw_step": "step"}),
    ("roll_tok roll_step", 4, {"roll_tok": "token", "roll_step": "step"}),
    ("fut_tok fut_step fut_code fut_w", 48, {"fut_tok": "token", "fut_step": "step"}),
    ("orc_tok orc_step orc_slot orc_sub orc_w", 40, {"orc_tok": "token", "orc_step": "step"}),
    ("glob_tok glob_boss glob_hist glob_last glob_stage glob_draw glob_shop glob_v18 glob_v19 priv_enc priv_enc_step",
     1, {"glob_tok": "token", "priv_enc_step": "step"}),
    ("cand_ints cand_feats cand_step cand_slot cand_a cand_b", 24, {"cand_step": "step", "cand_a": -1, "cand_b": -1}),
)


def padded_layout(batch, rows):
    count, core = batch.core_idx.shape
    if not 0 < count <= rows:
        raise ValueError(f"Cannot put {count} game states in {rows} rows")
    edge_counts = tuple(0 if (items := getattr(batch, names.split()[0])) is None
                        else _capacity(len(items), rows * per_row)
                        for names, per_row, _ in _EDGE_PADDING)
    return (rows, _capacity(len(batch.tok_ints), rows * 128), _capacity(core, 96),
            _capacity(batch.width, 32), edge_counts)


def _write_padded_fields(batch, layout, fields=None):
    """Write the actual fields and all padding, including any data left by the preceding batch."""
    rows, sink, core_width, _, capacities = layout
    result = {} if fields is None else fields
    fill_values = {"token": sink, "step": rows, "pool": rows * N_POOLS}

    def pad(names, length, fills):
        for name in names.split():
            a = getattr(batch, name)
            if a is None:
                continue
            if fields is None:
                result[name] = np.empty((length, *a.shape[1:]), dtype=a.dtype)
            target = result[name]
            target[:len(a)] = a
            fill = fills.get(name, 0)
            target[len(a):] = fill_values.get(fill, fill)

    pad("tok_ints tok_feats", sink + 1, {})
    pad("pool_cnt draw_wsum decision mode macro has_cand", rows + 1, {"draw_wsum": 1})
    for (names, _, fills), capacity in zip(_EDGE_PADDING, capacities):
        if capacity:
            pad(names, capacity, fills)
    real_tokens = len(batch.tok_ints)
    for name in ("cand_a", "cand_b"):
        refs = result[name][:len(batch.cand_a)]
        refs[refs >= real_tokens] += sink + 1 - real_tokens

    if fields is None:
        result["core_idx"] = np.empty((rows + 1, core_width), dtype=np.int64)
        result["core_mask"] = np.empty((rows + 1, core_width), dtype=bool)
    idx, mask = result["core_idx"], result["core_mask"]
    idx.fill(sink)
    mask.fill(False)
    count, core = batch.core_idx.shape
    np.copyto(idx[:count, :core], batch.core_idx, where=batch.core_mask)
    mask[:count, :core] = batch.core_mask
    return result


def padded_batch(batch: Batch, rows: int) -> Batch:
    """Route padding to a private token and a private step, outside every genuine observation."""
    layout = padded_layout(batch, rows)
    fields = _write_padded_fields(batch, layout)
    return Batch(**(vars(batch) | fields | dict(groups=[(np.arange(rows + 1), layout[2])], width=layout[3])))


class TpuActorInference:
    def __init__(self, net, device, rows=8):
        self.net = net
        self.device = device
        self.rows = rows
        self.reported = False

    @torch.no_grad()
    def weights_loaded(self):
        import torch_xla

        self.net._content()
        # Keep weight transfer and the derived content table outside the repeatedly executed policy graph.
        torch_xla.sync(wait=True)

    @torch.no_grad()
    def forward(self, ragged: Ragged):
        import torch_xla

        parts = []
        width = max(1, int(np.diff(ragged.cand_off).max()))
        for start in range(0, len(ragged), self.rows):
            stop = min(start + self.rows, len(ragged))
            chunk = ragged if stop - start == len(ragged) else ragged.select(np.arange(start, stop))
            host = collate_ragged(chunk)
            batch = padded_batch(host, self.rows).to(self.device)
            batch["padded_actor"] = True
            logits, value, phi = self.net.forward_phi(batch)
            if not self.reported:
                devices = {t.device for t in (self.net.id_emb.weight, batch["tok_ints"], logits, value, phi)}
                if devices != {self.device}:
                    raise RuntimeError(f"TPU actor tensors span devices {devices}")
            torch_xla.sync()
            # Sampling, legal-action slicing and shaping use the exact returned policy on the host.
            output = logits.cpu()[:len(chunk), :host.width]
            if host.width < width:
                output = torch.nn.functional.pad(output, (0, width - host.width), value=-float("inf"))
            parts.append((output, value.cpu()[:len(chunk)], phi.cpu()[:len(chunk)]))
            if not self.reported:
                print(f"Actor completed policy, value and shaping inference on {self.device} for {len(chunk)} game states", flush=True)
                self.reported = True
        return tuple(torch.cat(xs) for xs in zip(*parts))
