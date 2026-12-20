"""CUDA inference for asynchronous Forestcraft actors. The learner owns a separate model."""
from __future__ import annotations

from collections import Counter
import weakref

import numpy as np
import torch

from .features import N_POOLS, collate_ragged


def indexed_inputs(batch):
    arrays = {k: v for k, v in vars(batch).items() if isinstance(v, np.ndarray)}
    for prefix, mask in (("step", batch.macro), ("cand", batch.macro[batch.cand_step])):
        arrays[prefix + "_combat_rows"] = np.flatnonzero(~mask)
        arrays[prefix + "_macro_rows"] = np.flatnonzero(mask)
    for i, (idx, width) in enumerate(batch.groups):
        rows, cols = np.nonzero(batch.core_mask[idx, :width])
        arrays[f"group_{i}"] = idx
        arrays[f"dest_{i}"] = batch.core_idx[idx[rows], cols]
        arrays[f"src_{i}"] = rows * (width + N_POOLS) + cols
    return arrays


_DTYPES = {np.dtype("bool"): torch.bool, np.dtype("float32"): torch.float32,
           np.dtype("int64"): torch.int64, np.dtype("int32"): torch.int32}


def _aligned_size(nbytes):
    # Match PyTorch's separately allocated tensors so CUDA kernels see the usual alignment.
    return (nbytes + 511) // 512 * 512


class InputSlot:
    """One reusable pinned slab and its device mirror, with independent copy and compute fences."""
    def __init__(self):
        self.host = self.gpu = None
        self.copied = torch.cuda.Event(blocking=True)
        self.consumed = torch.cuda.Event()

    def stage(self, batch, stream):
        arrays = indexed_inputs(batch)
        total = sum(_aligned_size(v.nbytes) for v in arrays.values())
        if not self.copied.query():
            self.copied.synchronize()
        with torch.cuda.stream(stream):
            stream.wait_event(self.consumed)
            if self.host is None or total > self.host.numel():
                size = 1 << (total - 1).bit_length()
                self.host = torch.empty(size, dtype=torch.uint8, pin_memory=True)
                self.gpu = torch.empty(size, dtype=torch.uint8, device=stream.device)
            host = self.host.numpy()
            offset = 0
            values = dict(vars(batch))
            for key, a in arrays.items():
                end = offset + a.nbytes
                host[offset:end].view(a.dtype).reshape(a.shape)[...] = a
                values[key] = self.gpu[offset:end].view(_DTYPES[a.dtype]).view(a.shape)
                offset += _aligned_size(a.nbytes)
            self.gpu[:total].copy_(self.host[:total], non_blocking=True)
            self.copied.record(stream)
        values["groups"] = [(values.pop(f"group_{i}"), width) for i, (_, width) in enumerate(batch.groups)]
        values["actor_core_positions"] = [(values.pop(f"dest_{i}"), values.pop(f"src_{i}"))
                                          for i in range(len(batch.groups))]
        return values


class EncoderGraphs:
    """Capture the repeated Transformer block; sparse, game-specific input lists stay dynamic."""
    def __init__(self, net, device):
        self.net = net
        self.stream = torch.cuda.Stream(device=device)
        self.graphs = {}
        self.seen = Counter()
        self.weights = ()
        self.weights_loaded()

    def weights_loaded(self):
        # load_state_dict normally updates in place; replacement storage requires a fresh capture.
        addresses = tuple(p.data_ptr() for module in (self.net.encoder, self.net.norm)
                          for p in (*module.parameters(), *module.buffers()))
        if addresses != self.weights:
            self.graphs.clear()
            self.seen.clear()
            self.weights = addresses

    def eager(self, x, pad):
        return self.net.norm(self.net.encoder(x, src_key_padding_mask=pad))

    def __call__(self, x, pad):
        rows, length, _ = x.shape
        if rows > 32 or length > 160:
            return self.eager(x, pad)
        key = (rows, length, x.dtype)
        if key not in self.graphs:
            self.seen[key] += 1
            if self.seen[key] < 4 or len(self.graphs) >= 8:
                return self.eager(x, pad)
            static_x = x.clone()
            static_pad = pad.clone()
            self.stream.wait_stream(torch.cuda.current_stream(x.device))
            with torch.cuda.stream(self.stream):
                self.eager(static_x, static_pad)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=self.stream):
                out = self.eager(static_x, static_pad)
            self.graphs[key] = graph, static_x, static_pad, out
        graph, static_x, static_pad, out = self.graphs[key]
        static_x.copy_(x)
        static_pad.copy_(pad)
        graph.replay()
        return out


class PolicyGraph:
    """Fixed padded inputs and output storage for one captured actor batch shape."""
    def __init__(self, net, device, raw_batch, layout, content, stream):
        from .tpu_actor import padded_batch

        self.layout = layout
        batch = padded_batch(raw_batch, layout[0])
        arrays = {key: a for key, a in vars(batch).items() if isinstance(a, np.ndarray)}
        total = sum(_aligned_size(a.nbytes) for a in arrays.values())
        self.host = torch.empty(total, pin_memory=True, dtype=torch.uint8)
        self.device_input = torch.empty_like(self.host, device=device)
        host = self.host.numpy()
        self.fields = {}
        values = dict(vars(batch))
        offset = 0
        for key, a in arrays.items():
            self.fields[key] = np.ndarray(a.shape, a.dtype, buffer=host, offset=offset)
            values[key] = self.device_input[offset:offset + a.nbytes].view(_DTYPES[a.dtype]).view(a.shape)
            offset += _aligned_size(a.nbytes)

        values["groups"] = [(torch.as_tensor(idx, device=device), width) for idx, width in batch.groups]
        # Every padded core index points to the unused token at the end of the table.
        indices = values["core_idx"]
        rows, width = indices.shape
        positions = torch.arange(rows * (width + N_POOLS), device=device).view(rows, width + N_POOLS)
        values["actor_core_positions"] = [(indices.view(-1), positions[:, :width].reshape(-1))]
        values["dense_actor_heads"] = True
        values["actor_content"] = content
        self.values = values
        self.copied = torch.cuda.Event(blocking=True)
        self.consumed = torch.cuda.Event()
        self.stream = stream
        self.stage(raw_batch, stream)
        stream.wait_stream(torch.cuda.current_stream(device))
        with torch.cuda.stream(stream):
            for _ in range(3):
                net.forward_phi(values)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=stream):
            self.outputs = net.forward_phi(values)
        torch.cuda.current_stream(device).wait_stream(stream)

    def stage(self, batch, stream):
        if not self.copied.query():
            self.copied.synchronize()
        from .tpu_actor import _write_padded_fields
        _write_padded_fields(batch, self.layout, self.fields)
        with torch.cuda.stream(stream):
            stream.wait_event(self.consumed)
            self.device_input.copy_(self.host, non_blocking=True)
            self.copied.record(stream)
        self.staged = weakref.ref(batch)

    def forward(self, batch, rows, width):
        if batch is not self.staged():
            self.stage(batch, self.stream)
        stream = torch.cuda.current_stream(self.device_input.device)
        stream.wait_event(self.copied)
        self.graph.replay()
        self.consumed.record(stream)
        logits, values, phi = self.outputs
        return logits[:rows, :width], values[:rows], phi[:rows]


class PolicyGraphs:
    def __init__(self, net, device):
        self.net = net
        self.device = device
        self.graphs = {}
        self.seen = Counter()
        self.addresses = ()
        self.content = None
        self.weights_loaded()

    @torch.no_grad()
    def weights_loaded(self):
        addresses = tuple(t.data_ptr() for t in (*self.net.parameters(), *self.net.buffers()))
        content = self.net._content()
        if addresses != self.addresses:
            self.graphs.clear()
            self.seen.clear()
            self.addresses = addresses
            self.content = content.clone()
        else:
            # The graph reads a stable address. The projection itself changes with the policy.
            self.content.copy_(content)

    @torch.no_grad()
    def prepare(self, batch, stream):
        from .tpu_actor import padded_layout

        count, width = batch.core_idx.shape
        if (self.net.fast or self.net.cfg.recycle or count > 32 or width > 96 or
                batch.width > 64 or len(batch.tok_ints) > 256 * count):
            return None
        rows = ((count + 7) // 8) * 8
        layout = padded_layout(batch, rows)
        # Older observations may omit individual fields within a group of edges.
        # The core's live width varies inside a single padded layout.
        fields = tuple((name, a.dtype, a.shape[1:]) for name, a in vars(batch).items()
                       if isinstance(a, np.ndarray) and name not in ("core_idx", "core_mask"))
        shape = (layout, fields, batch.attend)
        graph = self.graphs.get(shape)
        if graph is None:
            if len(self.graphs) >= 6:
                return None
            self.seen[shape] += 1
            if self.seen[shape] < 3:
                return None
            graph = PolicyGraph(self.net, self.device, batch, layout, self.content, stream)
            self.graphs[shape] = graph
        else:
            graph.stage(batch, stream)
        return graph, (batch, count, batch.width)


class CudaActorInference:
    def __init__(self, net, device, *, graphs=False, full_graphs=False):
        self.net = net
        self.device = device
        self.copy_stream = torch.cuda.Stream(device=device)
        self.slots = [InputSlot(), InputSlot()]
        self.next_slot = 0
        self.encoder = EncoderGraphs(net, device) if graphs else None
        self.policy_graphs = PolicyGraphs(net, device) if full_graphs else None
        self.host_result = None
        self.result_ready = torch.cuda.Event(blocking=True)

    def weights_loaded(self):
        if self.encoder is not None:
            self.encoder.weights_loaded()
        if self.policy_graphs is not None:
            self.policy_graphs.weights_loaded()

    def prepare(self, ragged):
        host = collate_ragged(ragged)
        if self.policy_graphs is not None:
            prepared = self.policy_graphs.prepare(host, self.copy_stream)
            if prepared is not None:
                return prepared
        slot = self.slots[self.next_slot]
        self.next_slot ^= 1
        batch = slot.stage(host, self.copy_stream)
        if self.encoder is not None:
            batch["actor_encoder"] = self.encoder
        return slot, batch

    def forward(self, prepared):
        slot, batch = prepared
        if isinstance(slot, PolicyGraph):
            return slot.forward(*batch)
        stream = torch.cuda.current_stream(self.device)
        stream.wait_event(slot.copied)
        result = self.net.forward_phi(batch)
        slot.consumed.record(stream)
        return result

    def readback(self, acts, logp, values, logits, *, return_distribution, log_probs=None):
        # Store action bits exactly alongside the floating-point outputs in one DMA.
        columns = [acts.int().view(torch.float32)[:, None], logp.float()[:, None], values.float()[:, None]]
        if return_distribution:
            columns.append(log_probs if log_probs is not None else torch.log_softmax(logits.float(), dim=-1))
        packed = torch.cat(columns, 1)
        if self.host_result is None or self.host_result.numel() < packed.numel():
            self.host_result = torch.empty(packed.numel(), pin_memory=True, dtype=torch.float32)
        host = self.host_result[:packed.numel()].view_as(packed)
        host.copy_(packed, non_blocking=True)
        self.result_ready.record(torch.cuda.current_stream(self.device))
        return host

    def results(self, host):
        self.result_ready.synchronize()
        rows = host.numpy()
        return rows[:, 0].view(np.int32), rows[:, 1], rows[:, 2], rows[:, 3:] if rows.shape[1] > 3 else None
