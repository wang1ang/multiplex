"""qwen4 n-gram (Engram) tables served from SSD instead of unified memory.

The per-layer n-gram embedding of qwen4 holds ~10M rows per head; at 8 bits the
16 tables are ~21 GB, more than half of a 4-bit 35B-A3B. Each token reads one
row per head, so the tables stay in their checkpoint files, memory-mapped: a
lookup hashes on the GPU, syncs the row ids to the host, gathers the rows from
the maps (OS page cache, one thread per head) and dequantizes them on the GPU.
The rows are the checkpoint's own values, so the output equals the resident
lookup bit for bit.

``offload`` runs on a lazily loaded model, before its parameters are evaluated:
the tables it replaces are never read into memory.
"""
from __future__ import annotations

import json
import os
import struct
from concurrent.futures import ThreadPoolExecutor

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx_lm.models.qwen4_exp.layers import NGramEmbedding, _keep_last

# safetensors dtype -> (host dtype of the raw bytes, MLX dtype)
_DTYPES = {"U32": (np.uint32, mx.uint32), "BF16": (np.uint16, mx.bfloat16),
           "F16": (np.float16, mx.float16), "F32": (np.float32, mx.float32)}


def _header(path: str) -> tuple[dict, int]:
    with open(path, "rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        return json.loads(f.read(n)), 8 + n


def _weight_files(model_dir: str) -> dict[str, str]:
    index = os.path.join(model_dir, "model.safetensors.index.json")
    if os.path.exists(index):
        with open(index) as f:
            return {k: os.path.join(model_dir, v) for k, v in json.load(f)["weight_map"].items()}
    single = os.path.join(model_dir, "model.safetensors")
    return {k: single for k in _header(single)[0] if k != "__metadata__"}


def _map(path: str, key: str, like: mx.array) -> tuple[np.memmap, mx.Dtype]:
    """Memory-map tensor ``key`` of ``path``; it must match ``like`` (the
    parameter it replaces) in shape and dtype."""
    header, base = _header(path)
    meta = header[key]
    host, dtype = _DTYPES.get(meta["dtype"], (None, None))
    if dtype != like.dtype or tuple(meta["shape"]) != like.shape:
        raise ValueError(f"{key}: file has {meta['dtype']} {meta['shape']}, "
                         f"model expects {like.dtype} {like.shape}")
    begin, _ = meta["data_offsets"]
    return np.memmap(path, dtype=host, mode="r", offset=base + begin, shape=like.shape), dtype


class DiskTables:
    """The per-head tables of one n-gram embedding, as memory maps."""

    def __init__(self, tables: list, keys: list[str], files: dict[str, str]):
        quantized = {isinstance(t, nn.QuantizedEmbedding) for t in tables}
        if len(quantized) != 1:
            raise ValueError("n-gram heads mix quantized and float tables")
        self.quant = None
        if quantized.pop():
            q = {(t.group_size, t.bits, t.mode) for t in tables}
            if len(q) != 1 or next(iter(q))[2] != "affine":
                raise ValueError(f"n-gram tables need one affine quantization, got {q}")
            self.quant = dict(zip(("group_size", "bits"), next(iter(q))[:2]))
        self.heads = []
        for table, key in zip(tables, keys):
            maps = {}
            for leaf, param in table.parameters().items():
                if f"{key}.{leaf}" not in files:
                    raise ValueError(f"{key}.{leaf}: not in the checkpoint under this name "
                                     "(SSD offload needs the per-head table layout)")
                maps[leaf] = _map(files[f"{key}.{leaf}"], f"{key}.{leaf}", param)
            self.heads.append(maps)
        self._pool = ThreadPoolExecutor(max_workers=len(tables), thread_name_prefix="ngram")

    def lookup(self, rows: mx.array) -> mx.array:
        """``rows`` ``[..., heads]`` -> ``[..., heads*dim]``, head h in slice h."""
        flat = np.array(rows).reshape(-1, len(self.heads))

        def gather(h):   # host only: MLX streams are per thread
            return {k: np.take(m, flat[:, h], axis=0) for k, (m, _) in self.heads[h].items()}

        out = []
        for maps, got in zip(self.heads, self._pool.map(gather, range(len(self.heads)))):
            p = {k: mx.array(v).view(maps[k][1]) for k, v in got.items()}
            out.append(mx.dequantize(p["weight"], p["scales"], p["biases"], **self.quant)
                       if self.quant else p["weight"])
        return mx.concatenate(out, axis=-1).reshape(*rows.shape[:-1], -1)


class DiskNGramEmbedding(NGramEmbedding):
    def __call__(self, ids, cache=None):
        """The stock ``__call__`` line for line, with the per-head table
        lookups replaced by one ``DiskTables.lookup``."""
        n, eos = self.ngram_size, self.eos_token_id
        if cache is not None and cache[3] is not None:
            prev = cache[3] ^ eos
        else:
            prev = mx.full((ids.shape[0], n - 1), eos, ids.dtype)
        history = mx.concatenate([prev, ids], axis=1)
        if cache is not None:
            cache[3] = _keep_last(history, n=n - 1, lengths=cache.lengths) ^ eos
        tokens = self._ngram_tokens(history.astype(mx.int64))
        mixed = tokens[0] * self._mults[0]
        rows = []
        for s in range(1, n):
            mixed = mx.bitwise_xor(mixed, tokens[s] * self._mults[s])
            lo = (s - 1) * self.heads_per_ngram
            rows.append(mixed[..., None] % self._sizes[lo : lo + self.heads_per_ngram])
        return self._disk.lookup(mx.concatenate(rows, axis=-1))


def offload(layers, model_dir: str) -> int:
    """Serve the n-gram embeddings of a lazily loaded qwen4 trunk (``layers``,
    stored as ``model.layers.*``) from the checkpoint files in ``model_dir``.
    Returns how many were moved (0 for a trunk without them). Raises when the checkpoint does not store the tables
    per head under the module's own names (e.g. the 128-shard layout, which
    mlx-lm's sanitize regroups in memory)."""
    files = None
    moved = 0
    for i, layer in enumerate(layers):
        emb = getattr(getattr(layer, "ple", None), "ple_embedding", None)
        if emb is None:
            continue
        if type(emb) is not NGramEmbedding:
            raise TypeError(f"layer {i}: unexpected n-gram module {type(emb).__name__}")
        files = files or _weight_files(model_dir)
        prefix = f"model.layers.{i}.ple.ple_embedding.ngram_embedding"
        tables = emb.ngram_embedding
        emb._disk = DiskTables(tables, [f"{prefix}.{h}" for h in range(len(tables))], files)
        emb.ngram_embedding = []
        emb.__class__ = DiskNGramEmbedding
        moved += 1
    return moved
