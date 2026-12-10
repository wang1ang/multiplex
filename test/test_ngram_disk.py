"""qwen4 n-gram tables served from SSD (kernel/ngram_disk.py) must give the same
embeddings as the resident tables, through the n-gram history cache too."""

import json

import pytest

mx = pytest.importorskip("mlx.core")
nn = pytest.importorskip("mlx.nn")
qwen4_exp = pytest.importorskip("mlx_lm.models.qwen4_exp")

from mlx.utils import tree_flatten  # noqa: E402
from mlx_lm.models.cache import ArraysCache  # noqa: E402

from multiplex.kernel import ngram_disk  # noqa: E402
from test_qwen4_engine import TEXT_CONFIG  # noqa: E402

PREFIX = "model.layers.1.ple.ple_embedding"


def _model(ple_embed_dim):
    mx.random.seed(0)
    cfg = dict(TEXT_CONFIG, ple_embed_dim=ple_embed_dim)
    return qwen4_exp.Model(qwen4_exp.ModelArgs(model_type="qwen4_moe", text_config=cfg))


def _tables(model, quantized):
    emb = model.model.layers[1].ple.ple_embedding
    if quantized:
        nn.quantize(emb, group_size=64, bits=8)
    mx.eval(emb.parameters())
    return {f"{PREFIX}.{k}": v for k, v in tree_flatten(emb.parameters())}


def _save(tmp_path, tables):
    # One file per head, like the ple8 checkpoint.
    weight_map = {}
    for h in {k.split(".")[-2] for k in tables}:
        name = f"ngram-{h}.safetensors"
        part = {k: v for k, v in tables.items() if k.split(".")[-2] == h}
        mx.save_safetensors(str(tmp_path / name), part)
        weight_map.update({k: name for k in part})
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": weight_map}))


@pytest.mark.parametrize("quantized", [True, False])
def test_disk_lookup_matches_resident(tmp_path, quantized):
    # head_dim 128 (4 heads) so the tables can be 8-bit quantized in groups of 64.
    resident = _model(512)
    tables = _tables(resident, quantized)
    _save(tmp_path, tables)

    disk = _model(512)
    if quantized:
        nn.quantize(disk.model.layers[1].ple.ple_embedding, group_size=64, bits=8)
    assert ngram_disk.offload(disk.model.layers, str(tmp_path)) == 1
    emb_d = disk.model.layers[1].ple.ple_embedding
    emb_r = resident.model.layers[1].ple.ple_embedding
    assert isinstance(emb_d, ngram_disk.DiskNGramEmbedding)
    assert not tree_flatten(emb_d.parameters())

    mx.random.seed(1)
    ids = mx.random.randint(0, 256, (2, 40))
    ids[0, 7] = 1  # EOS resets the n-gram history
    cr, cd = ArraysCache(4), ArraysCache(4)
    for a, b in ((0, 25), (25, 26), (26, 40)):   # prefill, decode, verify-sized
        r = emb_r(ids[:, a:b], cr)
        d = emb_d(ids[:, a:b], cd)
        assert r.dtype == d.dtype and r.shape == d.shape
        assert mx.array_equal(r, d).item()


def test_offload_refuses_tables_stored_under_other_names(tmp_path):
    tables = _tables(_model(512), False)
    _save(tmp_path, {k.replace("ngram_embedding.", "shards."): v for k, v in tables.items()})
    with pytest.raises(ValueError, match="per-head table layout"):
        ngram_disk.offload(_model(512).model.layers, str(tmp_path))


def test_offload_refuses_mismatched_tables(tmp_path):
    _save(tmp_path, _tables(_model(512), True))   # 8-bit on disk, float model
    with pytest.raises(ValueError, match="model expects"):
        ngram_disk.offload(_model(512).model.layers, str(tmp_path))
