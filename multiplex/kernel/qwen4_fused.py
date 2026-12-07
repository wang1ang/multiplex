"""Compiled hyper-connection + MoE blocks for qwen4_exp decode / verify widths.

At decode and verify widths a qwen4 decoder layer spends most of its time not
in the matmuls but in the many tiny dispatches around them. Those are the two
hyper-connection mixes (grouped RMS norm, low-rank gate, stream mean, inject
weights), the inject of each block output into the streams, and the MoE router
and combine. ``mx.compile`` fuses those chains without changing any op, so a
layer's output is bit-identical to the stock layer's. Only the parts that
mutate the cache stay outside the compiled graphs: the GDN / attention mixer
and the PLE block.

Per layer there are two graphs:
  pre(h)           -> attn_hyper_connection(h)
  mid(h, x, inj)   -> inject x, mlp_hyper_connection, MoE, inject its output

Widths above MAX_ROWS (prefill pieces) run the stock layer, since every new
shape is a new trace per layer. The small-M qmm patch (forward/logits only)
changes which kernel a QuantizedLinear call records, and a trace keeps what it
recorded, so each layer keeps one graph pair per patch state.

``merge`` (separate from ``install``) cuts matmul launches by concatenating
projections that read the same input under the same quantization: the GDN
in_proj qkv/z/b/a (see ``gdn_fused.merge_in_proj``), the routed experts'
gate/up (one gather_qmm over [E, 2N, K]) and the shared expert's gate/up.
Rows of a quantized matmul are independent, so decode (M=1) is bit-identical;
wider verify blocks can round differently by about one bf16 ulp because the
kernel tiling depends on N. A merge that does not apply (mixed quantization,
bias, unquantized weights) is skipped and the stock module stays.
"""
from __future__ import annotations

import os

import mlx.core as mx
import mlx.nn as nn
from mlx_lm.layers.moe import (QuantizedSwitchLinear, SwitchGLU, _gather_sort,
                               _scatter_unsort)
from mlx_lm.models.qwen4_exp.layers import MLP, DecoderLayer, SparseMoeBlock, _inject

from multiplex.lib.dspark import small_m_qmm

from . import gdn_fused

MAX_ROWS = 64


def _graphs(layer: DecoderLayer):
    attn_hc, mlp_hc, mlp = (layer.attn_hyper_connection,
                            layer.mlp_hyper_connection, layer.mlp)

    def pre(h):
        return attn_hc(h)

    def mid(h, x, inject):
        h = _inject(h, x, inject)
        x, inject = mlp_hc(h)
        return _inject(h, mlp(x), inject)

    return mx.compile(pre), mx.compile(mid)


class FusedDecoderLayer(DecoderLayer):
    """A qwen4_exp DecoderLayer whose cache-free parts run as compiled graphs.
    Installed by swapping an existing layer's class (see ``install``), so its
    parameters, module tree and checkpoint keys stay exactly the stock ones."""

    def __call__(self, h, *, mask, conv_mask, cache, ids):
        if h.shape[1] > MAX_ROWS:
            return DecoderLayer.__call__(self, h, mask=mask, conv_mask=conv_mask,
                                         cache=cache, ids=ids)
        graphs = self._mx_graphs
        key = small_m_qmm.active()
        if key not in graphs:
            graphs[key] = _graphs(self)
        pre, mid = graphs[key]
        if self.ple is not None:
            h = h + self.ple(h, ids, cache, mask=conv_mask)
        x, inject = pre(h)
        if self.layer_type == "linear_attention":
            x = self.linear_attn(x, conv_mask, cache)
        else:
            x = self.self_attn(x, mask, cache)
        return mid(h, x, inject)


def install(layers) -> int:
    """Switch every stock qwen4_exp DecoderLayer in ``layers`` to the fused
    class in place. Call once the weights are final: a trace captures the
    weight arrays it reads. Returns how many layers were switched."""
    n = 0
    for layer in layers:
        if type(layer) is DecoderLayer:
            layer.__class__ = FusedDecoderLayer
            # Not a module attribute: keep the graphs out of the parameter tree.
            object.__setattr__(layer, "_mx_graphs", {})
            n += 1
    return n


# ------------------------------------------------------------------ merges

def _quant_cfg(mod):
    return (mod.bits, mod.group_size, getattr(mod, "mode", "affine"))


class MergedSwitchGLU(SwitchGLU):
    """SwitchGLU with gate_proj/up_proj as one [E, 2N, K] gather_qmm
    (gate rows first). Same sort / unsort logic as the stock call."""

    def __call__(self, x, indices) -> mx.array:
        x = mx.expand_dims(x, (-2, -3))
        indices = mx.stop_gradient(indices)
        do_sort = indices.size >= 64
        idx = indices
        inv_order = None
        if do_sort:
            x, idx, inv_order = _gather_sort(x, indices)
        gu = self.gate_up_proj(x, idx, sorted_indices=do_sort)
        n = gu.shape[-1] // 2
        x = self.down_proj(self.activation(gu[..., n:], gu[..., :n]), idx,
                           sorted_indices=do_sort)
        if do_sort:
            x = _scatter_unsort(x, inv_order, indices.shape)
        return x.squeeze(-2)


class MergedMLP(MLP):
    """The shared expert with gate_proj/up_proj as one QuantizedLinear."""

    def __call__(self, x: mx.array) -> mx.array:
        gu = self.gate_up_proj(x)
        n = gu.shape[-1] // 2
        return self.down_proj(nn.silu(gu[..., :n]) * gu[..., n:])


def merge_switch_glu(sw) -> bool:
    if type(sw) is not SwitchGLU:
        return False
    g, u = sw.gate_proj, sw.up_proj
    if not all(type(p) is QuantizedSwitchLinear and "bias" not in p
               and getattr(p, "global_scale", None) is None for p in (g, u)):
        return False
    if _quant_cfg(g) != _quant_cfg(u) or g.weight.shape != u.weight.shape:
        return False
    merged = gdn_fused.concat_quantized([g, u], axis=1)
    del sw["gate_proj"], sw["up_proj"]      # free the originals: no growth
    sw.gate_up_proj = merged
    sw.__class__ = MergedSwitchGLU
    return True


def merge_mlp(mlp) -> bool:
    if type(mlp) is not MLP:
        return False
    g, u = mlp.gate_proj, mlp.up_proj
    if not all(type(p) is nn.QuantizedLinear and "bias" not in p for p in (g, u)):
        return False
    if _quant_cfg(g) != _quant_cfg(u) or g.weight.shape != u.weight.shape:
        return False
    merged = gdn_fused.concat_quantized([g, u], axis=0)
    del mlp["gate_proj"], mlp["up_proj"]
    mlp.gate_up_proj = merged
    mlp.__class__ = MergedMLP
    return True


def merge(layers) -> dict:
    """Apply every projection merge to the qwen4_exp layers in ``layers``.
    Run after the weights are final and before anything wraps the mixers
    (GDN capture proxies) or calibrates per-module kernels (small-M qmm).
    Returns how many modules of each kind were merged."""
    n = {"gdn": 0, "experts": 0, "shared": 0}
    for layer in layers:
        if not isinstance(layer, DecoderLayer):
            continue
        attn = getattr(layer, "linear_attn", None)
        if attn is not None and gdn_fused.unsupported_reason(attn) is None:
            n["gdn"] += gdn_fused.merge_in_proj(attn)
        mlp = layer.mlp
        if isinstance(mlp, SparseMoeBlock):
            n["experts"] += merge_switch_glu(mlp.switch_mlp)
            n["shared"] += merge_mlp(mlp.shared_expert)
        mx.clear_cache()
    return n


def _flag(name: str) -> bool:
    return os.environ.get(name, "1") not in ("0", "", "false", "False")


def prepare(layers) -> str | None:
    """The qwen4 trunk / MTP-head setup: ``merge`` (MULTIPLEX_QWEN4_MERGE) then
    ``install`` (MULTIPLEX_QWEN4_COMPILE), each on unless its variable is
    0/false. Call before anything wraps the mixers or calibrates per-module
    kernels. Returns a log line, or None if nothing applied."""
    done = []
    if _flag("MULTIPLEX_QWEN4_MERGE"):
        n = merge(layers)
        if any(n.values()):
            done.append("merged " + ", ".join(f"{k} {v}" for k, v in n.items()))
    if _flag("MULTIPLEX_QWEN4_COMPILE"):
        n = install(layers)
        if n:
            done.append(f"compiled HC+MoE {n} layers")
    return "; ".join(done) or None
