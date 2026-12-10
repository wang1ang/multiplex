"""Engine cache mechanics on a tiny random qwen4_exp model (no weights needed).

qwen4 differs from qwen3.x where the engine owns the cache:
  * full-attention layers hold a CacheList(attention KV, QSA indexer keys);
  * one GDN layer also carries a PLE block whose short-conv tail and n-gram
    history live in slots 2/3 of that layer's ArraysCache.
These tests check batch merge, speculative rollback and prefix-cache restore
against the plain sequential forward, with prompts longer than the indexer
budget so block selection is exercised.
"""

import os

import pytest

mx = pytest.importorskip("mlx.core")
qwen4_exp = pytest.importorskip("mlx_lm.models.qwen4_exp")

from mlx.utils import tree_flatten, tree_map  # noqa: E402

from multiplex.kernel import engine as E  # noqa: E402
from multiplex.kernel.prefixcache.state import PrefixCacheState  # noqa: E402

TEXT_CONFIG = dict(
    hidden_size=64,
    num_hidden_layers=8,
    num_attention_heads=4,
    num_key_value_heads=2,
    head_dim=32,
    vocab_size=256,
    rms_norm_eps=1e-6,
    num_experts=4,
    num_experts_per_tok=2,
    moe_intermediate_size=32,
    shared_expert_intermediate_size=32,
    linear_num_key_heads=2,
    linear_num_value_heads=4,
    linear_key_head_dim=16,
    linear_value_head_dim=16,
    linear_conv_kernel_dim=4,
    hc_count=2,
    hc_lowrank=16,
    indexer_n_heads=2,
    indexer_kv_heads=1,
    indexer_head_dim=16,
    indexer_budget=8,
    indexer_compress_ratio=4,
    ngram_size=3,
    heads_per_ngram=2,
    ngram_vocab_size_base=101,
    ple_embed_dim=64,
    ple_layer_ids=[2],
    eos_token_id=1,
    rope_parameters={"rope_theta": 10000000, "partial_rotary_factor": 0.25},
)

ATOL = 1e-4


@pytest.fixture(scope="module")
def eng(tmp_path_factory, monkeypatch_module):
    mx.random.seed(0)
    args = qwen4_exp.ModelArgs(model_type="qwen4_moe", text_config=dict(TEXT_CONFIG))
    model = qwen4_exp.Model(args)
    # Random init gives near-zero residual updates; widen them so tokens matter.
    model.update(tree_map(lambda p: p * 4, model.parameters()))
    mx.eval(model.parameters())
    monkeypatch_module.setattr(E, "load", lambda path, **kw: (model, None))
    monkeypatch_module.setenv("MULTIPLEX_SMALL_M", "0")
    # In-memory model: no checkpoint files for the n-gram tables to map.
    return E.Engine(str(tmp_path_factory.mktemp("qwen4")), ngram_offload=False)


@pytest.fixture(scope="module")
def monkeypatch_module():
    mp = pytest.MonkeyPatch()
    yield mp
    mp.undo()


def ids(n, seed):
    mx.random.seed(seed)
    out = mx.random.randint(2, 256, (n,)).tolist()
    out[n // 2] = 1  # an EOS mid-prompt resets the n-gram history
    return out


def fresh(eng, prompt):
    st = E.BatchState(cache=eng._make_empty_cache(), lengths=[0])
    h = eng.prefill(st, prompt)
    return st, h


def close(a, b):
    return float(mx.max(mx.abs(a.astype(mx.float32) - b.astype(mx.float32)))) < ATOL


def mixed(eng, h):
    """The engine's hidden is the pre-mixer stream stack; compare what the
    output projection sees."""
    return eng.final_mixer(h)


def test_layout(eng):
    assert eng._ple_layers and eng._ple_layers[0][0] == 1
    assert len(eng._gdn_layers) == 6


def test_logits_match_stock_model(eng):
    """Splitting the final mixer out of the trunk must not change logits."""
    p = mx.array([ids(12, 12)])
    st = E.BatchState(cache=eng._make_empty_cache(), lengths=[0])
    h = eng.forward(st, p)
    assert h.shape[-1] == eng.text_args.hc_count * eng.text_args.hidden_size
    tm = eng.text_model
    tap = tm.hyper_connection_mixer
    tm.hyper_connection_mixer = eng.final_mixer
    try:
        want = eng.model(p)               # stock mlx-lm forward, no cache
    finally:
        tm.hyper_connection_mixer = tap
    assert close(eng.logits(h), want)


def test_batch_matches_solo(eng):
    pa, pb = ids(29, 1), ids(22, 2)
    nxt = ids(6, 3)
    ref = []
    for p in (pa, pb):
        st, _ = fresh(eng, p)
        ref.append(mixed(eng, eng.forward(st, mx.array([nxt])))[0])
    sa, _ = fresh(eng, pa)
    sb, _ = fresh(eng, pb)
    merged = eng.merge_states([sa, sb])
    # Decode one token at a time (sparse S==1 path) and as one verify block.
    hb = eng.forward(merged, mx.array([nxt[:1], nxt[:1]]))
    hb = mx.concatenate([hb, eng.forward(merged, mx.array([nxt[1:], nxt[1:]]))], axis=1)
    hb = mixed(eng, hb)
    assert close(hb[0], ref[0]) and close(hb[1], ref[1])


def test_rollback_matches_committed_prefix(eng):
    p = ids(31, 4)
    block = ids(5, 5)          # primary + 4 drafts
    for m in (0, 2):
        st, _ = fresh(eng, p)
        snap = eng.snapshot_ssm(st)
        before = list(st.lengths)
        eng.forward(st, mx.array([block]))
        eng.trim_attention(st, len(block) - 1 - m)
        eng.rollback_ssm_replay(st, snap, m)
        st.lengths = [n + m + 1 for n in before]

        ref, _ = fresh(eng, p)
        eng.forward(ref, mx.array([block[:m + 1]]))
        for a, b in zip(st.cache, ref.cache):
            la = [v for _, v in tree_flatten(a.state) if isinstance(v, mx.array)]
            lb = [v for _, v in tree_flatten(b.state) if isinstance(v, mx.array)]
            # incl. PLE slots 2/3. m == 2 is bit-exact; at m == 0 the reference
            # runs the 1-wide decode path, whose forward differs from a column
            # of the wide verify by ~2e-2 even without rollback, so the states
            # drift by up to ~4e-4 (mlx 0.32.5); a missing PLE replay is ~5.
            if isinstance(a, E.ArraysCache):
                assert all(float(mx.max(mx.abs(x.astype(mx.float32) - y.astype(mx.float32)))) < 2e-3
                           for x, y in zip(la, lb))
        # The replay reads GDN/PLE inputs captured from the (k+1)-wide verify,
        # so the reference (fed m+1 wide) differs by chunking noise only:
        # ~2e-3 here, vs ~3e-2 between one block and token-by-token feeding of
        # the same prefix, vs ~5+ when the PLE state is not replayed.
        tail = ids(3, 6)
        out = mixed(eng, eng.forward(st, mx.array([tail])))
        want = mixed(eng, eng.forward(ref, mx.array([tail])))
        assert float(mx.max(mx.abs(out - want))) < 1e-2


def test_prefix_cache_restore(eng):
    p = ids(30, 7)
    st, _ = fresh(eng, p)
    pc = PrefixCacheState(eng)
    blocks = [pc.clone_attention_block(st, 0, 16), pc.clone_attention_block(st, 16, 30)]
    ssm = pc.clone_ssm(st.cache)
    restored = pc.restore_blocks(blocks, ssm, 30)
    tail = ids(4, 8)
    assert close(mixed(eng, eng.forward(restored, mx.array([tail]))),
                 mixed(eng, eng.forward(st, mx.array([tail]))))


def test_extract_filter(eng):
    pa, pb = ids(27, 9), ids(19, 10)
    sa, _ = fresh(eng, pa)
    sb, _ = fresh(eng, pb)
    merged = eng.merge_states([sa, sb])
    row = eng.extract_row(merged, 1)
    eng.filter(merged, [1])
    tail = ids(3, 11)
    ref, _ = fresh(eng, pb)
    want = mixed(eng, eng.forward(ref, mx.array([tail])))
    assert close(mixed(eng, eng.forward(row, mx.array([tail]))), want)
    assert close(mixed(eng, eng.forward(merged, mx.array([tail]))), want)


# --- MTP head (random weights: drafts are mostly wrong, which exercises the
# reject/rollback path; the invariant is that greedy output never changes) ---

from multiplex.kernel import mtp as M  # noqa: E402
from multiplex.kernel.scheduler import PrefillGroup, Req, Scheduler  # noqa: E402


@pytest.fixture(scope="module")
def drafter(eng):
    mx.random.seed(1)
    head = M.Qwen4MTPHead(eng.text_args, eng.project)
    head.update(tree_map(lambda p: p * 4, head.parameters()))
    head.embed = eng.text_model.embed_tokens
    mx.eval(head.parameters())
    return M.Drafter(eng, head)


def generate(eng, drafter, prompts, n, *, k, sched=None):
    s = sched or Scheduler(eng, drafter, eos_token_ids=set(), k=k, chunk=16,
                           dynamic_depth=False)
    out = {}
    for rid, p in enumerate(prompts):
        g = PrefillGroup(req=Req(rid=rid, prompt=list(p), max_tokens=n))
        while not s.prefill_chunk(g):
            pass
        for r, t in s.merge_ready(g):
            out.setdefault(r, []).append(t)
    while s.has_rows():
        for r, toks in s.step():
            out.setdefault(r, []).extend(toks)
    return [out[i] for i in range(len(prompts))], s


def test_mtp_head_shapes(eng, drafter):
    cache = drafter.make_cache()
    assert isinstance(cache[0], M.CacheList)
    hc_h = eng.text_args.hc_count * eng.text_args.hidden_size
    post = drafter.head(drafter.embed(mx.array([[3, 4]])), mx.ones((1, 2, hc_h)), cache)
    assert post.shape == (1, 2, hc_h)
    assert drafter.draft_logits(post).shape == (1, 2, eng.text_args.vocab_size)
    assert cache[0].size() == 2


@pytest.mark.parametrize("rows", [1, 2])
def test_mtp_greedy_matches_ar(eng, drafter, rows):
    prompts = [ids(29, 20), ids(23, 21)][:rows]
    want, _ = generate(eng, None, prompts, 20, k=0)
    got, s = generate(eng, drafter, prompts, 20, k=3)
    assert got == want
    assert s.cost_snapshot(), "MTP path never verified a draft"


def test_mtp_prefix_cache_hit_matches_ar(eng, drafter, monkeypatch):
    from multiplex.kernel.prefixcache import runtime
    monkeypatch.setattr(runtime, "PROMPT_CACHE_MIN_TOKENS", 16)
    p = ids(40, 22)
    want, _ = generate(eng, None, [p], 12, k=0)
    logs = []
    s = Scheduler(eng, drafter, eos_token_ids=set(), k=3, chunk=16,
                  dynamic_depth=False, debug=True, log=logs.append)
    first, _ = generate(eng, drafter, [p], 12, k=3, sched=s)
    again, _ = generate(eng, drafter, [p], 12, k=3, sched=s)  # restores blocks
    assert any("PREFIX HIT reuse=" in m for m in logs), logs
    assert first == want and again == want


def test_draft_cache_merge_extract_clone(eng, drafter):
    hc_h = eng.text_args.hc_count * eng.text_args.hidden_size

    def history(seed, n):
        mx.random.seed(seed)
        c = drafter.make_cache()
        drafter.append_history(c, mx.random.normal((1, n, hc_h)), mx.array([ids(n, seed)]))
        return c

    h = mx.random.normal((2, 1, hc_h))
    tok = mx.array([5, 9])
    solo = [drafter.draft(h[i:i + 1], tok[i:i + 1], 3, history(30 + i, n))
            for i, n in enumerate((13, 7))]
    merged = drafter.merge_caches([history(30, 13), history(31, 7)])
    both = drafter.draft(h, tok, 3, merged)
    assert both.tolist() == [solo[0][0].tolist(), solo[1][0].tolist()]

    # A row extracted from a batch, and a cache rebuilt from cloned blocks,
    # draft like the original.
    merged = drafter.merge_caches([history(30, 13), history(31, 7)])
    row = drafter.extract_cache_row(merged, 0)
    assert drafter.draft(h[:1], tok[:1], 3, row).tolist() == solo[0].tolist()
    c = history(30, 13)
    blocks = [drafter.clone_cache_block(c, 0, 8), drafter.clone_cache_block(c, 8, 14)]
    restored = drafter.restore_cache_blocks(blocks)
    assert drafter.draft(h[:1], tok[:1], 3, restored).tolist() == solo[0].tolist()


def test_fix_qwen4_weights():
    """The vision tower is dropped, and oMLX's shared n-gram weight_scale folds
    exactly into affine scales/biases."""
    p = "language_model.model.layers.1.ple.ple_embedding.ngram_embedding."
    w = mx.random.normal((8, 64))
    q, s, b = mx.quantize(w, group_size=32, bits=4)
    weights = {p + "shards.0.weight": q, p + "shards.0.scales": s,
               p + "shards.0.biases": b, p + "weight_scale": mx.array([0.5]),
               "model.vision_tower.blocks.0.attn.qkv.weight": mx.zeros((4, 4))}
    out = E._fix_qwen4_weights(dict(weights))
    assert p + "weight_scale" not in out
    assert not any(k.startswith("model.vision_tower.") for k in out)
    got = mx.dequantize(out[p + "shards.0.weight"], out[p + "shards.0.scales"],
                        out[p + "shards.0.biases"], group_size=32, bits=4)
    assert close(got, 0.5 * mx.dequantize(q, s, b, group_size=32, bits=4))
    with pytest.raises(ValueError):
        E._fix_qwen4_weights({p + "weight_scale": mx.array([1.0])})
