"""Fused GDN kernels must match mlx-lm's stock GatedDeltaNet chain (outputs,
conv state and fp32 delta state) at every routed width.

They were bit-identical until mlx 0.32.5 changed the rounding of conv1d / silu /
rms_norm; the stock chain now differs by about one bf16 ulp (fp32 state ~1e-5
relative), so the comparison allows that much, measured at the tensor's scale."""
import mlx.core as mx
import mlx.nn as nn
import pytest
from types import SimpleNamespace
from mlx.utils import tree_map
from mlx_lm.models.cache import ArraysCache
from mlx_lm.models.qwen3_5.config import TextModelArgs
from mlx_lm.models.qwen3_5.layers import GatedDeltaNet
from mlx_lm.models.qwen4_exp.layers import GatedDeltaNet as Qwen4GatedDeltaNet

from multiplex.kernel import gdn_fused

pytestmark = pytest.mark.skipif(not mx.metal.is_available(), reason="Metal kernels")


# Allowed |a - b| relative to max|a|: one bf16 ulp; fp32 state drifts ~1e-5.
_TOL = {mx.bfloat16: 2.0 ** -8, mx.float32: 1e-4}


def _assert_matches(a, b, bf16_tol=_TOL[mx.bfloat16]):
    assert a.dtype == b.dtype and a.shape == b.shape
    scale = mx.max(mx.abs(a.astype(mx.float32))).item()
    diff = mx.max(mx.abs(a.astype(mx.float32) - b.astype(mx.float32))).item()
    tol = bf16_tol if a.dtype == mx.bfloat16 else _TOL[a.dtype]
    assert diff <= tol * scale, (a.dtype, diff, scale)


# qwen3_5's GatedDeltaNet (silu gate) and qwen4_exp's (fp32 sigmoid gate in
# the checkpoints; silu is its other configurable gate).
KINDS = ["qwen3_5", "qwen4_sigmoid", "qwen4_silu"]


def _mixer(kind="qwen3_5"):
    geo = dict(hidden_size=256, rms_norm_eps=1e-6, linear_num_value_heads=6,
               linear_num_key_heads=2, linear_key_head_dim=128,
               linear_value_head_dim=128, linear_conv_kernel_dim=4)
    mx.random.seed(0)
    if kind == "qwen3_5":
        m = GatedDeltaNet(TextModelArgs(
            model_type="qwen3_5", intermediate_size=512, num_hidden_layers=1,
            num_attention_heads=2, num_key_value_heads=1, vocab_size=32, **geo))
    else:
        # The mixer reads only these fields of qwen4_exp's TextArgs.
        m = Qwen4GatedDeltaNet(SimpleNamespace(
            output_gate_type=kind.removeprefix("qwen4_"), **geo))
    m.update(tree_map(lambda p: (mx.random.normal(p.shape) * 0.2).astype(mx.bfloat16),
                      m.parameters()))
    m.A_log = m.A_log.astype(mx.bfloat16)
    m.eval()
    assert gdn_fused.unsupported_reason(m) is None
    return m


def _cache(m, B):
    c = ArraysCache(2)
    c[0] = (mx.random.normal((B, 3, m.conv_dim)) * 2).astype(mx.bfloat16)
    c[1] = mx.random.normal((B, 6, 128, 128)) * 0.1
    return c


@pytest.mark.parametrize("B", [1, 3])
@pytest.mark.parametrize("S", [1, 2, 4, 33])
@pytest.mark.parametrize("kind", KINDS)
def test_fused_matches_stock(B, S, kind):
    m = _mixer(kind)
    x = (mx.random.normal((B, S, 256)) * 2).astype(mx.bfloat16)
    ref, got = _cache(m, B), ArraysCache(2)
    got.cache = [v + 0 for v in ref.cache]
    assert gdn_fused.applies(x, None, got)
    y_ref = m(x, None, ref)
    y_got = gdn_fused.forward(m, x, got)
    for a, b in [(y_ref, y_got), (ref[0], got[0]), (ref[1], got[1])]:
        _assert_matches(a, b)


def test_routing_keeps_stock_for_masked_and_prefill_shapes():
    m = _mixer()
    c = _cache(m, 1)
    x = mx.zeros((1, 4, 256), dtype=mx.bfloat16)
    assert not gdn_fused.applies(x, mx.ones((1, 4), dtype=mx.bool_), c)
    assert not gdn_fused.applies(mx.zeros((1, gdn_fused.MAX_ROWS + 1, 256)), None, c)
    assert not gdn_fused.applies(x, None, ArraysCache(2))        # first prefill piece


@pytest.mark.parametrize("B", [1, 3])
@pytest.mark.parametrize("S,n", [(4, 1), (4, 3), (9, 5), (33, 32)])
@pytest.mark.parametrize("kind", KINDS)
def test_replay_matches_mixer_on_prefix(B, S, n, kind):
    """Rollback replay from recorded verify inputs == re-running the stock
    mixer on the committed prefix (conv state and fp32 delta state)."""
    m = _mixer(kind)
    x = (mx.random.normal((B, S, 256)) * 2).astype(mx.bfloat16)
    start = _cache(m, B)
    ref, got = ArraysCache(2), ArraysCache(2)
    ref.cache = [v + 0 for v in start.cache]
    got.cache = [v + 0 for v in start.cache]
    m(x[:, :n], None, ref)
    rec = {}
    gdn_fused.forward(m, x, got, rec)              # the verify call
    got.cache = [v + 0 for v in start.cache]       # restore_ssm
    gdn_fused.replay(m, rec, got, n)
    for a, b in [(ref[0], got[0]), (ref[1], got[1])]:
        _assert_matches(a, b)


MERGED_TOL = 2.0 ** -7


def _quantized(kind):
    m = _mixer(kind)
    nn.quantize(m, group_size=64, bits=8,
                class_predicate=lambda _, x: isinstance(x, nn.Linear))
    mx.eval(m.parameters())
    return m


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("B", [1, 3])
@pytest.mark.parametrize("S", [1, 2, 5, 33])
def test_merged_in_proj_matches_stock(kind, B, S):
    """One merged in_proj GEMV + offset reads == the unmerged fused path
    (four projections; itself checked against the stock mixer above); the stock modules (now row views) still give their own outputs.
    At M >= 5 the qmm tiling depends on N, so the merged projection can round
    differently by a sub-ulp; through the recurrence that shows up as at most
    one bf16 ulp of the largest state element (2^-7 relative)."""
    m = _quantized(kind)
    x = (mx.random.normal((B, S, 256)) * 2).astype(mx.bfloat16)
    before = [p(x) for p in (m.in_proj_qkv, m.in_proj_z, m.in_proj_b, m.in_proj_a)]
    start = _cache(m, B)

    def fresh():
        c = ArraysCache(2)
        c.cache = [v + 0 for v in start.cache]
        return c

    ref, rec_ref = fresh(), {}
    y_ref = gdn_fused.forward(m, x, ref, rec_ref if S > 1 else None)
    assert gdn_fused.merge_in_proj(m)
    after = [p(x) for p in (m.in_proj_qkv, m.in_proj_z, m.in_proj_b, m.in_proj_a)]
    for a, b in zip(before, after):
        assert mx.array_equal(a, b).item()
    got, rec = fresh(), {}
    y_got = gdn_fused.forward(m, x, got, rec if S > 1 else None)
    for a, b in [(y_ref, y_got), (ref[0], got[0]), (ref[1], got[1])]:
        _assert_matches(a, b, MERGED_TOL)
    if S > 1:   # rollback replay reads the merged row slices
        n = S - 1
        ref2, got2 = fresh(), fresh()
        gdn_fused.replay(m, rec_ref, ref2, n)
        gdn_fused.replay(m, rec, got2, n)
        for a, b in [(ref2[0], got2[0]), (ref2[1], got2[1])]:
            _assert_matches(a, b, MERGED_TOL)

def test_merge_refuses_mixed_quantization():
    m = _mixer("qwen4_sigmoid")
    nn.quantize(m, group_size=64, bits=8,
                class_predicate=lambda p, x: isinstance(x, nn.Linear) and "in_proj_z" not in p)
    assert not gdn_fused.merge_in_proj(m)
    assert "in_proj_merged" not in m
