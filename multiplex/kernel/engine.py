"""L1 — engine layer.

The lowest layer. Its only job: run correct forward passes and manage the
batched cache. It does NOT sample or make scheduling decisions. It gives
whatever token tensor it is fed a correct forward.

Two capabilities, nothing more:
  * serial prefill: feed one prompt piece into one row.
  * batched decode/verify: feed q tokens per row and return all q positions'
    logits (q=1 and q>1 are the same primitive here).

Correctness facts (verified by experiment):
  * Batched decode/verify of this hybrid SSM+attention model is numerically
    EXACT vs single-sequence when rows are equal length. Verified token-for-token.
  * Residual divergence between a batched row and the same sequence run alone is
    pure floating-point accumulation (batch reduction order differs from B=1).
    This is inherent to batched inference — NOT a bug — and both trajectories are
    valid. It shows up only after many steps as an occasional token flip.
  * The cache is ours to roll back: ``snapshot_ssm`` / ``restore_ssm`` save &
    restore SSM recurrent state (it can't be trimmed), and ``trim_attention``
    trims attention KV.
"""

from __future__ import annotations

import importlib
import json
import os
import sys
import time
from dataclasses import dataclass
from typing import Any

import mlx.core as mx
import mlx.nn as nn
from mlx_lm import load
from mlx_lm.models.cache import (
    ArraysCache,
    BatchKVCache,
    BatchRotatingKVCache,
    CacheList,
    KVCache,
    RotatingKVCache,
)

from multiplex.lib.dspark import small_m_qmm

from . import gdn_fused
from . import ngram_disk
from . import qwen4_fused


def make_batch_cache(model, left_padding: list[int]) -> list:
    """Batch-aware per-layer cache for ``model``.

    Same contract as mlx-lm's private ``generate._make_cache(model, lp, None)``,
    which mlx-lm 0.32 removed; built only from the public cache classes so it
    works across mlx-lm versions.
    """

    def to_batch(c):
        if type(c) is KVCache:
            return BatchKVCache(left_padding)
        if isinstance(c, ArraysCache):
            # No padding => no SSM mask (an all-true mask is a no-op, and a
            # None mask lets the fused GDN kernels take the call).
            if any(left_padding):
                c.left_padding = mx.array(left_padding)
            return c
        if isinstance(c, RotatingKVCache):
            if c.keep > 0:
                raise ValueError("RotatingKVCache with keep tokens is not supported.")
            return BatchRotatingKVCache(c.max_size, left_padding)
        if isinstance(c, CacheList):
            return CacheList(*(to_batch(sub) for sub in c.caches))
        raise ValueError(f"{type(c)} does not yet support batching")

    if hasattr(model, "make_cache"):
        return [to_batch(c) for c in model.make_cache()]
    return [BatchKVCache(left_padding) for _ in model.layers]


# A fresh model_type string whose weights follow a schema mlx-lm already ships
# (the Qwen3.6-as-qwen3_5 precedent, expected to repeat for the next Qwen). Map
# the architectures class the config names to the implementing mlx-lm module.
_ARCH_ALIAS_MODULES: tuple[tuple[str, str], ...] = (
    ("qwen3_5", "qwen3_5"),
    ("qwen3_6", "qwen3_5"),
    ("qwen3_next", "qwen3_5"),
    ("qwen4", "qwen4_exp"),
)


def text_stack(model) -> tuple[Any, Any]:
    """The text decoder stack of an mlx-lm ``Model`` and its text args.

    The stack is the module that maps ids (or ``input_embeddings``) plus a
    cache to final hidden states and owns ``embed_tokens`` and ``layers``:
    ``model.model``, which multimodal models wrap as
    ``model.model.language_model`` (qwen3_5, gemma4). The output projection is
    ``model.lm_head`` unless the embeddings are tied. Multimodal args keep the
    text config under ``args.text``.
    """
    inner = model.model
    inner = getattr(inner, "language_model", inner)
    args = getattr(model.args, "text", model.args)
    return inner, args


def env_flag(name: str, default: str) -> bool:
    """A boolean environment switch: unset uses ``default``; 0/false/empty is off."""
    return os.environ.get(name, default) not in ("0", "", "false", "False")


def _small_m_supported() -> bool:
    """skinny_qmm runs on Metal up to M4-class GPUs (applegpu_g13..g16); upstream
    disables it on M5+ (g17+), where the kernel stalls."""
    if not mx.metal.is_available():
        return False
    arch = str(mx.device_info().get("architecture", ""))
    digits = "".join(ch for ch in arch.removeprefix("applegpu_g") if ch.isdigit())
    return bool(digits) and int(digits) <= 16


def row_kv(c):
    """Return (valid_keys, valid_values, length) for a SINGLE-row attention
    cache, skipping any existing left_padding. Handles both a plain KVCache
    (from extract; scalar offset, no padding) and a 1-row BatchKVCache (from
    a prior merge; [1] offset with left_padding)."""
    off = c.offset
    if hasattr(off, "shape") and off.shape:      # BatchKVCache (1 row)
        pad = int(c.left_padding[0])
        end = int(c._idx)
        return c.keys[:, :, pad:end, :], c.values[:, :, pad:end, :], end - pad
    n = int(off)                                  # plain KVCache
    return c.keys[..., :n, :], c.values[..., :n, :], n


def assign_kv(c, keys, values) -> None:
    """Load one row's ``[1, H, L, D]`` K/V into an empty attention cache. mlx-lm
    0.32's KVCache state carries the offset: ``(keys, values, offset)``."""
    if isinstance(c, BatchKVCache):
        c.keys, c.values = keys, values
        c.offset = mx.array([keys.shape[2]])
        c.left_padding = mx.array([0])
        c._idx = keys.shape[2]
    elif type(c) is KVCache:
        c.state = (keys, values, keys.shape[2])
    else:
        raise TypeError(f"cannot load K/V into {type(c).__name__}")


def concat_kv(parts):
    """Join per-block ``[k, v]`` deltas along the sequence axis into new
    arrays (a single part is copied, never aliased)."""
    if len(parts) > 1:
        return (mx.concatenate([p[0] for p in parts], axis=2),
                mx.concatenate([p[1] for p in parts], axis=2))
    return parts[0][0] + 0, parts[0][1] + 0


# Tokenizers that ship only as checkpoint remote code (tokenizer_config.json
# auto_map). Opt in per class, after reading the code, rather than trusting any
# checkpoint: Qwen4Tokenizer is tiktoken + the Qwen4 chat encoder.
_REMOTE_CODE_TOKENIZERS = {"Qwen4Tokenizer"}


def _tokenizer_kwargs(load_path: str) -> dict:
    path = os.path.join(load_path, "tokenizer_config.json")
    if not os.path.isfile(path):
        return {}
    with open(path, encoding="utf-8") as f:
        cls = json.load(f).get("tokenizer_class")
    if cls in _REMOTE_CODE_TOKENIZERS:
        return {"tokenizer_config": {"trust_remote_code": True}}
    return {}


def _fix_qwen4_weights(weights: dict[str, mx.array]) -> dict[str, mx.array]:
    """Normalize qwen4 checkpoints that mlx-lm's sanitize does not cover.

    * mlx-community conversions keep the vision tower under
      ``model.vision_tower.``; mlx-lm only drops ``model.visual.``,
      ``visual.`` and ``vision_tower.``, so a strict load fails on them.
    * oMLX checkpoints carry one ``ngram_embedding.weight_scale`` per sharded
      n-gram table: a scalar the runtime multiplies into each looked-up row
      (oMLX ``mlx_vlm_qwen4_exp_compat/virtual_ple.py``). mlx-lm has no such
      parameter, so fold it into the table: affine dequant is ``s*q + b``, so
      scaling scales and biases (or a float weight) by c is exact."""
    weights = {k: v for k, v in weights.items()
               if not k.startswith("model.vision_tower.")}
    for key in [k for k in weights if k.endswith("ngram_embedding.weight_scale")]:
        c = weights.pop(key)
        if c.size != 1:
            raise ValueError(f"{key}: expected a scalar, got shape {c.shape}")
        prefix = key[: -len("weight_scale")] + "shards."
        shard_keys = [k for k in weights if k.startswith(prefix)]
        quantized = any(k.endswith(".scales") for k in shard_keys)
        targets = [k for k in shard_keys
                   if k.endswith((".scales", ".biases") if quantized else ".weight")]
        if not targets:
            raise ValueError(f"{key}: no n-gram shards found under {prefix}*")
        if c.item() == 1.0:
            continue
        for k in targets:
            weights[k] = (weights[k] * c.reshape(())).astype(weights[k].dtype)
    return weights


def _install_checkpoint_fixups() -> None:
    try:
        from mlx_lm.models.qwen4_exp import model as qwen4_model
    except ImportError:
        return
    cls = qwen4_model.Model
    if getattr(cls.sanitize, "_multiplex_fixup", False):
        return
    stock = cls.sanitize

    def sanitize(self, weights):
        return stock(self, _fix_qwen4_weights(weights))

    sanitize._multiplex_fixup = True
    cls.sanitize = sanitize


def _maybe_register_model_type_alias(load_path: str) -> None:
    """Let a checkpoint with an unknown ``model_type`` but a known ``architectures``
    schema load through the implementing module.

    mlx-lm resolves the model class from ``model_type`` alone
    (``importlib.import_module(f"mlx_lm.models.{model_type}")``), so a renamed
    config that keeps a supported architecture (e.g. Qwen3.6 shipped as
    ``model_type: qwen3_5``, the precedent the next Qwen is expected to repeat)
    passes discovery but hard-fails at load with "Model type X not supported".
    When that happens, register a ``sys.modules`` alias to the module whose
    ``architectures`` class matches — the same shim mechanism transformers uses.
    An unknown model_type with an unknown architecture is left to fail loudly.
    """
    cfg_path = os.path.join(load_path, "config.json")
    if not os.path.isfile(cfg_path):
        return
    try:
        with open(cfg_path, encoding="utf-8") as f:
            cfg = json.load(f)
    except (OSError, json.JSONDecodeError):
        return
    model_type = cfg.get("model_type")
    if not isinstance(model_type, str) or not model_type:
        return

    from mlx_lm.utils import MODEL_REMAPPING

    resolved = MODEL_REMAPPING.get(model_type, model_type)
    module_name = f"mlx_lm.models.{resolved}"
    try:
        importlib.import_module(module_name)
        return  # native model_type — nothing to alias
    except ImportError:
        pass

    architectures = cfg.get("architectures") or []
    text_cfg = cfg.get("text_config") or {}
    if isinstance(text_cfg, dict):
        architectures = list(architectures) + list(text_cfg.get("architectures") or [])
    markers = " ".join(str(a).lower() for a in architectures)
    if not markers:
        return
    for needle, impl in _ARCH_ALIAS_MODULES:
        if needle in markers:
            impl_module = importlib.import_module(f"mlx_lm.models.{impl}")
            if not (hasattr(impl_module, "Model") and hasattr(impl_module, "ModelArgs")):
                return
            sys.modules[module_name] = impl_module
            return


def pair_layout(model_path: str) -> dict | None:
    """Return an assistant-pair bundle's ``layout`` dict, or None if the model
    at ``model_path`` is not a pair bundle. A pair bundle has ``mtplx_pair.json``
    at its root pointing at ``target/`` and ``assistant/`` subdirectories."""
    pair = os.path.join(os.path.expanduser(model_path), "mtplx_pair.json")
    if not os.path.isfile(pair):
        return None
    try:
        with open(pair, encoding="utf-8") as f:
            layout = (json.load(f).get("layout") or {})
    except (OSError, json.JSONDecodeError):
        return None
    return layout if isinstance(layout, dict) else {}


def _resolve_load_path(model_path: str) -> str:
    """An MTPLX assistant-pair bundle has no config.json at its root — the
    runnable text model lives under a subdirectory named by mtplx_pair.json's
    ``layout.target`` (default ``target/``). Point the loader there. A plain
    single-model directory (config.json at root) is returned unchanged."""
    layout = pair_layout(model_path)
    if layout is None:
        return model_path
    target = os.path.join(model_path, str(layout.get("target") or "target"))
    if os.path.isfile(os.path.join(target, "config.json")):
        return target
    return model_path


@dataclass
class BatchState:
    """Batched cache + per-row bookkeeping for B aligned sequences."""

    cache: list[Any]        # batched per-layer caches (BatchKVCache / ArraysCache)
    lengths: list[int]      # committed token count per row

    @property
    def batch_size(self) -> int:
        return len(self.lengths)


class _TapLayer:
    """Transparent proxy around a trunk decoder layer that records its output
    into a shared store slot. Delegates everything else to the real layer, so
    the model's forward is unchanged except that the layer's output is observed.
    Used only when ``Engine.enable_hidden_taps`` is on."""

    def __init__(self, layer, slot: int, store: list):
        self._layer = layer
        self._slot = slot
        self._store = store

    def __call__(self, *args, **kwargs):
        out = self._layer(*args, **kwargs)
        self._store[self._slot] = out[0] if isinstance(out, tuple) else out
        return out

    def __getattr__(self, name):
        return getattr(self._layer, name)


class _GDNMixerProxy:
    """Transparent proxy around a GatedDeltaNet (SSM) mixer that records its
    input (the post-layernorm hidden and mask) into the engine on every call
    when capture is armed. A speculative rollback uses the captured input to
    rebuild the recurrent state by replaying ONLY the committed prefix through
    this mixer, instead of re-running the whole trunk. Delegates everything
    else to the real mixer."""

    def __init__(self, mixer, engine, idx: int, fused: bool):
        self._mixer = mixer
        self._eng = engine
        self._idx = idx
        self._fused = fused

    def __call__(self, inputs, mask=None, cache=None):
        fused = self._fused and gdn_fused.applies(inputs, mask, cache)
        if self._eng._gdn_capture_on:
            # Fused S>=2 calls record their projected recurrence inputs, so
            # the rollback replays only the recurrence; others keep the raw
            # mixer input and replay the whole mixer.
            if fused and inputs.shape[1] > 1:
                rec = {}
                self._eng._gdn_inputs[self._idx] = ("fused", rec)
                return gdn_fused.forward(self._mixer, inputs, cache, rec)
            self._eng._gdn_inputs[self._idx] = ("mixer", (inputs, mask))
        if fused:
            return gdn_fused.forward(self._mixer, inputs, cache)
        return self._mixer(inputs, mask, cache)

    def __getattr__(self, name):
        return getattr(self._mixer, name)


class _PLEProxy:
    """Transparent proxy around a per-layer-embedding block (qwen4) that
    records its inputs on the verify forward, like ``_GDNMixerProxy``. The PLE
    keeps recurrent state in its layer's ArraysCache (slot 2: short-conv tail,
    slot 3: n-gram token history), so a speculative rollback must re-advance it
    over the committed prefix too."""

    def __init__(self, ple, engine, idx: int):
        self._ple = ple
        self._eng = engine
        self._idx = idx

    def __call__(self, hidden, ids, cache=None, *, mask=None):
        if self._eng._gdn_capture_on:
            self._eng._ple_inputs[self._idx] = (hidden, ids, mask)
        return self._ple(hidden, ids, cache, mask=mask)

    def __getattr__(self, name):
        return getattr(self._ple, name)


class _PreMixerTap(nn.Module):
    """Stands in for a hyper-connection trunk's final mixer so the trunk returns
    its pre-mixer streams ``[B, L, hc*H]``: that is the hidden the MTP head reads
    (vLLM qwen4_exp MTP). ``Engine.logits`` applies the real mixer, kept here so
    its weights stay in the model tree."""

    def __init__(self, mixer):
        super().__init__()
        self.mixer = mixer

    def __call__(self, h):
        return h


class Engine:
    """Loads a model. Runs correct batched forwards. Nothing else."""

    def __init__(self, model_path: str, *, ngram_offload: bool = True):
        # A local-path argument that doesn't exist would otherwise be treated as
        # an HF repo id and fail with an opaque huggingface validation error —
        # catch it here with a clear message. Only absolute (/…) or home/relative
        # (~ ./ ../) forms are treated as local paths; a bare "namespace/repo" is
        # a valid HF id and is left for mlx-lm to download.
        looks_local = model_path.startswith(("/", "~", "./", "../"))
        if looks_local:
            expanded = os.path.expanduser(model_path)
            if not os.path.isdir(expanded):
                raise FileNotFoundError(f"model directory not found: {expanded}")
            model_path = expanded
        t0 = time.time()
        load_path = _resolve_load_path(model_path)
        _maybe_register_model_type_alias(load_path)
        _install_checkpoint_fixups()
        # Lazy, so the qwen4 n-gram tables can move to SSD before anything
        # reads them (ngram_disk.py); every other parameter is evaluated here.
        self.model, self.tokenizer = load(load_path, lazy=True,
                                          **_tokenizer_kwargs(load_path))
        self.text_model, self.text_args = text_stack(self.model)
        if ngram_offload:
            ngram_disk.offload(self.text_model.layers, load_path)
        mx.eval(self.model.parameters())
        # Hyper-connection trunks (qwen4): "hidden" is the pre-mixer stream
        # stack; logits() mixes it down before the output projection.
        self.final_mixer = None
        mixer = getattr(self.text_model, "hyper_connection_mixer", None)
        if mixer is not None:
            self.text_model.hyper_connection_mixer = _PreMixerTap(mixer)
            self.final_mixer = mixer
        self.model_path = load_path
        self.load_seconds = time.time() - t0
        # The most recent forward's trunk cache. An external drafter (Gemma
        # shared-KV) borrows the trunk's live K/V from here at draft time; the
        # native-head path never reads it.
        self.last_trunk_cache = None
        # Optional intermediate-hidden taps (DFlash conditions on the trunk's
        # hidden states at specific layer ids). Default OFF: no wrapping, and
        # ``last_hidden_taps`` stays None, so the MTP/AR paths are unaffected.
        # When enabled, every forward/prefill sets ``last_hidden_taps`` to the
        # tapped layers' outputs concatenated on the feature axis: ``[B,L,ΣH]``.
        self._hidden_tap_ids = None
        self._hidden_tap_store = None
        self._hidden_tap_mixers = None
        self.last_hidden_taps = None
        # GDN (SSM) input capture, for cheap speculative rollback. The SSM
        # recurrent state can't be trimmed like positional KV, so after a
        # partial-accept round it must be rolled back and re-advanced to the
        # committed position. Rather than re-forward the whole trunk (which also
        # wrongly re-appends attention KV), we capture each GDN mixer's input on
        # the verify forward and replay ONLY the GDN layers over the committed
        # prefix. Default idle: capture is armed only inside ``forward``.
        self._gdn_capture_on = False
        self._gdn_inputs: dict = {}
        self._gdn_layers: list = []
        self._ple_inputs: dict = {}
        self._ple_layers: list = []
        # qwen4: merged projections + compiled HC/MoE graphs (qwen4_fused).
        # Before the capture proxies wrap the mixers and before small-M
        # calibration sees the modules.
        done = qwen4_fused.prepare(getattr(self.text_model, "layers", []))
        if done:
            print(f"[engine] qwen4: {done}", file=sys.stderr, flush=True)
        self._setup_gdn_capture()
        # Small-M quantized matmul for verify widths 5..16 (multiplex/lib/dspark):
        # calibrated per shape at load (numerics + speed race on this chip), then
        # patched in around forward()/logits(). Not bit-identical to stock (1-2
        # bf16 ulps); MULTIPLEX_SMALL_M=0 keeps the stock kernel everywhere.
        self.small_m_ids = frozenset()
        if env_flag("MULTIPLEX_SMALL_M", "1") and _small_m_supported():
            t1 = time.time()
            shapes = small_m_qmm.measure_shapes(self.model)
            self.small_m_ids = small_m_qmm.ids_for_shapes(shapes, self.model)
            print(f"[engine] small-M qmm: {len(self.small_m_ids)} modules on "
                  f"{','.join(shapes) or 'no shapes'} ({time.time() - t1:.1f}s)",
                  file=sys.stderr, flush=True)

    def enable_hidden_taps(self, layer_ids) -> None:
        """Capture the outputs of trunk decoder layers ``layer_ids`` on every
        forward, exposing them (concatenated on the last axis) as
        ``self.last_hidden_taps``. Wraps the layer objects in a lightweight
        capturing proxy — the same mechanism the DFlash reference uses, but
        instance-scoped rather than a global monkey-patch. Idempotent."""
        if self._hidden_tap_ids is not None:
            return
        layers = self.text_model.layers
        ids = [int(i) for i in layer_ids]
        # Hyper-connection trunks (qwen4) emit hc streams per layer; the draft
        # reads layer ``lid`` as layer lid+1's attention-input mix of them
        # (Qwen4-35B-A3B-Dflash2: 3.7/7 drafts accepted; stream mean 1.9).
        mixers = None
        if self.final_mixer is not None:
            if max(ids) + 1 >= len(layers):
                raise ValueError(f"hyper-connection tap needs a next layer: {ids}")
            mixers = [layers[lid + 1].attn_hyper_connection for lid in ids]
        store: list = [None] * len(ids)
        for slot, lid in enumerate(ids):
            layers[lid] = _TapLayer(layers[lid], slot, store)
        self._hidden_tap_ids = ids
        self._hidden_tap_store = store
        self._hidden_tap_mixers = mixers

    def _collect_taps(self):
        """Concatenate the current forward's tapped hidden states, or None if
        taps are disabled / not all fired (never expected on a normal pass)."""
        store = self._hidden_tap_store
        if store is None or any(p is None for p in store):
            return None
        parts = list(store)
        if self._hidden_tap_mixers is not None:
            parts = [mix(p)[0] for mix, p in zip(self._hidden_tap_mixers, parts)]
        return mx.concatenate(parts, axis=-1)

    def logits(self, hidden: mx.array) -> mx.array:
        """Trunk head over hidden -> logits ``[..., vocab]``. Mirrors mlx-lm's
        own tie handling: tied models project through the embedding, untied use
        a separate lm_head.

        This projects every sequence position.  Call :meth:`last_logits` when
        only the final position is needed (for example after prefill).
        """
        with small_m_qmm.small_m_matmul(self.small_m_ids):
            if self.final_mixer is not None:
                hidden = self.final_mixer(hidden)
            return self.project(hidden)

    def project(self, hidden: mx.array) -> mx.array:
        """The output projection alone, over a mixed-down ``[..., H]`` hidden
        (an MTP head with its own final mixer projects through this)."""
        with small_m_qmm.small_m_matmul(self.small_m_ids):
            if self.text_args.tie_word_embeddings:
                return self.text_model.embed_tokens.as_linear(hidden)
            return self.model.lm_head(hidden)

    def last_logits(self, hidden: mx.array) -> mx.array:
        """Project only the final hidden position to vocabulary logits.

        Prefill produces hidden states for the complete prompt, but generation
        only needs the logits for its last token.  Slicing before the lm-head
        avoids materializing an otherwise very large ``[B, L, vocab]`` tensor.
        The returned shape remains ``[B, 1, vocab]`` so callers can use the
        same indexing as :meth:`logits`.
        """
        if hidden.ndim != 3 or int(hidden.shape[1]) < 1:
            raise ValueError("hidden must have shape [batch, sequence, hidden]")
        last = hidden[:, -1:, :]
        return self.logits(last)

    def _make_empty_cache(self) -> list:
        """A fresh single-row cache (all layers) to prefill into from scratch."""
        return make_batch_cache(self.model, [0])

    def warmup(self, *, prompt_length: int = 512) -> None:
        """Compile the common prefill shape before serving requests.

        Warmup is input-independent: one zero-token prompt is fully evaluated,
        including the final-position vocabulary projection. Decode/MTP shapes
        are deliberately not warmed here because measurements showed no stable
        generation benefit.
        """
        prompt_length = max(1, int(prompt_length))
        state = BatchState(cache=self._make_empty_cache(), lengths=[0])
        hidden = self.prefill(state, [0] * prompt_length)
        mx.eval(self.last_logits(hidden), *(c.state for c in state.cache))
        mx.clear_cache()

    def prefill(self, state: BatchState, ids: list[int]) -> mx.array:
        """Feed one prefill piece into a single-row state."""
        piece = mx.array([ids], dtype=mx.int32)
        h = self.text_model(piece, cache=state.cache)
        mx.eval(h, *(c.state for c in state.cache))
        state.lengths[0] += len(ids)
        self.last_trunk_cache = state.cache
        self.last_hidden_taps = self._collect_taps()
        return h

    def prefill_embeds(self, state: BatchState, embeds: mx.array) -> mx.array:
        """Feed one prefill piece given precomputed input embeddings instead of
        token ids. ``embeds`` is ``[1, L, H]`` (modality-agnostic: L4 builds it
        from spliced text+image embeds). The trunk already accepts
        ``input_embeddings`` and applies its own embed_scale, so this is a thin
        passthrough parallel to ``prefill``. Advances the row by L."""
        h = self.text_model(None, cache=state.cache,
                                             input_embeddings=embeds)
        mx.eval(h, *(c.state for c in state.cache))
        state.lengths[0] += int(embeds.shape[1])
        self.last_trunk_cache = state.cache
        self.last_hidden_taps = self._collect_taps()
        return h

    def forward(self, state: BatchState, tokens: mx.array) -> mx.array:
        """Feed ``tokens`` (``[B, k]``) per row, return hidden ``[B, k, H]``.

        Returns ALL k positions' hidden (pre-lm_head; use ``logits()``); does
        not slice or sample. Advances the cache by k.
        """
        k = int(tokens.shape[1])
        self._gdn_capture_on = bool(self._gdn_layers)
        with small_m_qmm.small_m_matmul(self.small_m_ids):
            h = self.text_model(tokens, cache=state.cache)
        self._gdn_capture_on = False
        state.lengths = [n + k for n in state.lengths]
        self.last_trunk_cache = state.cache
        self.last_hidden_taps = self._collect_taps()
        return h

    def snapshot_ssm(self, state: BatchState) -> list:
        """Clone the SSM (ArraysCache) recurrent state of every SSM layer.

        SSM state can't be trimmed because it evolves sequentially. Attention
        layers are skipped (they trim instead). The clone forces evaluation off
        the lazy graph (``v + 0``) so later cache writes don't mutate the
        snapshot.
        """
        snap = []
        for c in state.cache:
            if isinstance(c, ArraysCache):
                snap.append([None if v is None else v + 0 for v in c.cache])
            else:
                snap.append(None)
        return snap

    def restore_ssm(self, state: BatchState, snap: list) -> None:
        """Write a snapshot_ssm() result back into the SSM layers."""
        for c, s in zip(state.cache, snap):
            if s is not None:
                c.cache = [None if v is None else v + 0 for v in s]

    def _setup_gdn_capture(self) -> None:
        """Wrap every GatedDeltaNet (SSM) mixer so its input can be captured on
        the verify forward, enabling GDN-only speculative rollback. No-op for
        models without GDN layers (their rollback needs no SSM replay)."""
        try:
            layers = self.text_model.layers
        except AttributeError:
            return
        want_fused = env_flag("MULTIPLEX_GDN_FUSED", "1")
        for i, layer in enumerate(layers):
            mixer = getattr(layer, "linear_attn", None)
            if mixer is not None and type(mixer).__name__ == "GatedDeltaNet":
                why = gdn_fused.unsupported_reason(mixer) if want_fused else "MULTIPLEX_GDN_FUSED=0"
                if why is not None and not self._gdn_layers:
                    print(f"[multiplex] fused GDN kernels off: {why}", flush=True)
                proxy = _GDNMixerProxy(mixer, self, i, fused=why is None)
                layer.linear_attn = proxy
                self._gdn_layers.append((i, proxy))
            ple = getattr(layer, "ple", None)
            if ple is not None:
                if mixer is None or type(mixer).__name__ != "GatedDeltaNet":
                    raise NotImplementedError(
                        f"layer {i}: PLE outside a GatedDeltaNet layer has no rollback")
                proxy = _PLEProxy(ple, self, i)
                layer.ple = proxy
                self._ple_layers.append((i, proxy))

    def rollback_ssm_replay(self, state: BatchState, snap: list, m: int) -> None:
        """Roll the GDN (SSM) recurrent state back to the committed position
        after a partial-accept round, by replaying ONLY the committed prefix
        (m+1 tokens) through each GDN mixer — not the whole trunk.

        Restores the pre-round snapshot, then re-runs each ``linear_attn`` over
        its captured verify input sliced to the committed length. Attention KV
        is handled separately by ``trim_attention``; this touches only the
        ArraysCache layers, so it neither re-appends attention KV (the bug the
        whole-trunk re-forward caused) nor pays for attention/MLP compute.
        Layers on the fused path replay only the recurrence from the inputs
        recorded during verify (``gdn_fused.replay``), skipping in_proj too.
        Requires a prior ``forward`` (verify) to have captured the inputs.
        PLE blocks (qwen4) share their GDN layer's ArraysCache and are replayed
        the same way, from their captured inputs.
        """
        self.restore_ssm(state, snap)
        self._gdn_capture_on = False
        n = m + 1
        for idx, ple in self._ple_layers:
            hidden, ids, mask = self._ple_inputs[idx]
            ple(hidden[:, :n], ids[:, :n], state.cache[idx],
                mask=None if mask is None else mask[..., :n])
        for idx, mixer in self._gdn_layers:
            kind, rec = self._gdn_inputs[idx]
            if kind == "fused":
                gdn_fused.replay(mixer._mixer, rec, state.cache[idx], n)
                continue
            inp, mask = rec
            inp = inp[:, :n, :]
            if mask is not None and mask.shape[-1] >= n:
                mask = mask[..., :n]
            mixer(inp, mask, state.cache[idx])
        mx.eval(*[v for idx, _ in self._gdn_layers
                  for v in state.cache[idx].cache if v is not None])

    def has_rotating_cache(self, state: BatchState) -> bool:
        """True if any attention layer uses a sliding-window (rotating) KV cache.

        A rotating cache reuses a fixed-size ring buffer and its ``trim`` only
        rewinds the write index — it does NOT restore the buffer contents. So a
        rejected speculative tail cannot be rolled back by trimming; the round
        must instead be fully rewound and the committed prefix replayed."""
        return any(
            isinstance(c, (BatchRotatingKVCache, RotatingKVCache))
            for c in state.cache
        )

    def trim_attention(self, state: BatchState, n: int) -> None:
        """Trim n positions off every attention (KVCache) layer. SSM layers are
        left untouched — restore them with restore_ssm()."""
        if n <= 0:
            return
        for c in state.cache:
            if not isinstance(c, ArraysCache):
                c.trim(n)

    def filter(self, state: BatchState, keep: list[int]) -> None:
        """Keep only rows ``keep`` (by row index) in the batched cache."""
        for c in state.cache:
            c.filter(keep)
        state.lengths = [state.lengths[i] for i in keep]

    def extract_row(self, state: BatchState, i: int) -> BatchState:
        """Pull row ``i`` out of a batched state into its own single-row state,
        WITHOUT modifying ``state``."""
        cache = [c.extract(i) for c in state.cache]
        return BatchState(cache=cache, lengths=[state.lengths[i]])

    def merge_states(self, states: list[BatchState]) -> BatchState:
        """Merge several single-row states into one batched state.

        Attention: rows may differ in length, so left-pad every row's KV to the
        max length (per-row left_padding). SSM (ArraysCache): recurrent state is
        fixed-size, so just stack along the batch dim.
        """
        nlayers = len(states[0].cache)
        merged = []
        for li in range(nlayers):
            merged.append(self._merge_layer([s.cache[li] for s in states]))
        lengths = [s.lengths[0] for s in states]
        self.last_trunk_cache = merged
        return BatchState(cache=merged, lengths=lengths)

    def _merge_layer(self, caches):
        if isinstance(caches[0], CacheList):
            return CacheList(*(
                self._merge_layer([c.caches[i] for c in caches])
                for i in range(len(caches[0].caches))
            ))
        if isinstance(caches[0], ArraysCache):
            out = ArraysCache(len(caches[0].cache))
            out.cache = [
                mx.concatenate([c.cache[si] for c in caches], axis=0)
                if caches[0].cache[si] is not None else None
                for si in range(len(caches[0].cache))
            ]
            return out
        # Attention: left-pad each row's valid KV to the max length.
        views = [row_kv(c) for c in caches]
        lengths = [v[2] for v in views]
        max_len = max(lengths)
        B = len(caches)
        k0 = caches[0].keys
        H, Dk, Dv = k0.shape[1], k0.shape[3], caches[0].values.shape[3]
        keys = mx.zeros((B, H, max_len, Dk), dtype=k0.dtype)
        values = mx.zeros((B, H, max_len, Dv), dtype=k0.dtype)
        padding = [max_len - n for n in lengths]
        for i, (vk, vv, n) in enumerate(views):
            keys[i:i + 1, :, padding[i]:padding[i] + n] = vk
            values[i:i + 1, :, padding[i]:padding[i] + n] = vv
        out = BatchKVCache(padding)
        out.keys, out.values = keys, values
        out.offset = out.offset + max_len
        out._idx = max_len
        return out
