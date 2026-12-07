"""Compiled qwen4 layers (hyper-connection + MoE graphs) must be bit-identical
to the stock DecoderLayer at every routed width, with float and quantized
weights, through prefill, decode and verify-width steps on a live cache."""
import copy

import pytest

mx = pytest.importorskip("mlx.core")
qwen4_exp = pytest.importorskip("mlx_lm.models.qwen4_exp")

import mlx.nn as nn  # noqa: E402
from mlx.utils import tree_map  # noqa: E402

from multiplex.kernel import qwen4_fused  # noqa: E402

from test_qwen4_engine import TEXT_CONFIG  # noqa: E402


def _models(quantize: bool):
    mx.random.seed(0)
    args = qwen4_exp.ModelArgs(model_type="qwen4_moe", text_config=dict(TEXT_CONFIG))
    stock = qwen4_exp.Model(args)
    stock.update(tree_map(lambda p: (p * 4).astype(mx.bfloat16)
                          if mx.issubdtype(p.dtype, mx.floating) else p,
                          stock.parameters()))
    if quantize:
        nn.quantize(stock, group_size=32, bits=4,
                    class_predicate=lambda _, m: hasattr(m, "to_quantized")
                    and not isinstance(m, nn.Embedding)
                    and m.weight.shape[-1] % 32 == 0)
    mx.eval(stock.parameters())
    fused = copy.deepcopy(stock)
    n = qwen4_fused.install(fused.language_model.model.layers
                            if hasattr(fused, "language_model") else fused.model.layers)
    assert n == TEXT_CONFIG["num_hidden_layers"]
    return stock, fused


def _trunk(model):
    return model.language_model.model if hasattr(model, "language_model") else model.model


@pytest.mark.parametrize("quantize", [False, True])
@pytest.mark.parametrize("B", [1, 2])
def test_fused_layers_bit_identical(quantize, B):
    stock, fused = _models(quantize)
    cs, cf = stock.make_cache(), fused.make_cache()
    mx.random.seed(1)
    # 20-token prompt (fused widths), then decode / verify widths; total past
    # the indexer budget so QSA block selection runs too.
    for S in [20, 1, 5, 1, 9, 33, 1]:
        ids = mx.random.randint(2, 256, (B, S))
        hs, hf = _trunk(stock)(ids, cache=cs), _trunk(fused)(ids, cache=cf)
        mx.eval(hs, hf)
        assert mx.array_equal(hs, hf).item(), (S, mx.max(mx.abs(hs - hf)).item())


def test_prefill_width_runs_stock():
    _, fused = _models(False)
    layer = _trunk(fused).layers[0]
    cache = fused.make_cache()
    _trunk(fused)(mx.zeros((1, qwen4_fused.MAX_ROWS + 1), mx.int32), cache=cache)
    assert layer._mx_graphs == {}          # no trace at prefill width
    _trunk(fused)(mx.zeros((1, 1), mx.int32), cache=cache)
    assert list(layer._mx_graphs) == [False]


def _nbytes(model):
    from mlx.utils import tree_flatten
    return sum(v.nbytes for _, v in tree_flatten(model.parameters()))


def test_merge_skips_unquantized():
    stock, _ = _models(False)
    assert qwen4_fused.merge(_trunk(stock).layers) == {"gdn": 0, "experts": 0, "shared": 0}


@pytest.mark.parametrize("compiled", [False, True])
@pytest.mark.parametrize("B", [1, 2])
def test_merged_moe_matches_stock(compiled, B):
    """Expert gate/up as one gather_qmm and shared-expert gate/up as one
    QuantizedLinear: no parameter growth, decode bit-identical, every other
    width within one bf16 ulp of the largest activation."""
    stock, fused = _models(True)
    if not compiled:
        fused = copy.deepcopy(stock)
    size = _nbytes(fused)
    n = qwen4_fused.merge(_trunk(fused).layers)
    L = TEXT_CONFIG["num_hidden_layers"]
    assert n["experts"] == L and n["shared"] == L
    assert _nbytes(fused) == size
    mlp = _trunk(fused).layers[0].mlp
    assert type(mlp.switch_mlp) is qwen4_fused.MergedSwitchGLU
    assert "gate_proj" not in mlp.switch_mlp and "up_proj" not in mlp.shared_expert
    cs, cf = stock.make_cache(), fused.make_cache()
    mx.random.seed(1)
    # 40 tokens x top-2 = 80 routed rows >= 64: the sorted gather path runs too.
    for S in [20, 1, 5, 1, 40, 1, 9, 1]:
        ids = mx.random.randint(2, 256, (B, S))
        hs, hf = _trunk(stock)(ids, cache=cs), _trunk(fused)(ids, cache=cf)
        mx.eval(hs, hf)
        if S == 1:
            assert mx.array_equal(hs, hf).item(), (S, mx.max(mx.abs(hs - hf)).item())
        else:
            a, b = hs.astype(mx.float32), hf.astype(mx.float32)
            diff = mx.max(mx.abs(a - b)).item()
            assert diff <= 2.0 ** -7 * mx.max(mx.abs(a)).item(), (S, diff)
