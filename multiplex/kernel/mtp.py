"""L2 — MTP speculative decoding (batched, take-min aligned).

The model ships an MTP (multi-token prediction) head in ``mtp.safetensors`` that
mlx-lm does not load. This module loads it and runs BATCHED speculative decode:
draft k tokens per row, verify with the trunk, accept each row's longest correct
prefix, take the min across rows so caches stay aligned. B=1 is just a batch of 1
— there is no separate single-sequence path (no routing in this layer).

The head is one full-attention transformer layer:
    [embed(next_token) ‖ trunk_hidden]  (each RMS-normed)
      -> fc (2H -> H)
      -> DecoderLayer, REUSING the trunk's own layer class (dense or MoE,
         whichever the trunk is — nothing model-specific is hardcoded here)
      -> norm
      -> trunk output head (engine.logits: tied embedding or lm_head)
The head loads generically from config: MoE vs dense follows the trunk, and a
prequantized head is quantized to the config's scheme before load (see Drafter).
Its KV cache is a plain KVCache (pure attention, no SSM), independent of the
trunk cache.
"""

from __future__ import annotations

import os
import json

import mlx.core as mx
import mlx.nn as nn
from mlx_lm.models.cache import KVCache, BatchKVCache, CacheList
from mlx_lm.layers.attention import create_attention_mask
from mlx_lm.models.qwen3_5.config import TextModelArgs
from mlx_lm.models.qwen3_5.layers import DecoderLayer

from .engine import assign_kv, concat_kv, pair_layout, row_kv


def find_mtp(model_path: str) -> str | None:
    """Return the model's MTP sidecar path, or None for pure AR/headless."""
    model_dir = os.path.expanduser(model_path)
    candidates = []

    # Accept a portable config-level sidecar declaration before consulting
    # MTPLX-specific runtime metadata.
    config_path = os.path.join(model_dir, "config.json")
    try:
        with open(config_path, encoding="utf-8") as f:
            cfg = json.load(f)
        extra = cfg.get("mlx_lm_extra_tensors", {})
        for value in (cfg.get("mtp_file"), extra.get("mtp_file") if isinstance(extra, dict) else None):
            if isinstance(value, str) and value:
                candidates.append(os.path.join(model_dir, value))
    except Exception:
        pass

    runtime = os.path.join(model_dir, "mtplx_runtime.json")
    if os.path.exists(runtime):
        try:
            with open(runtime, encoding="utf-8") as f:
                data = json.load(f)
            for key in ("mtp_sidecar_file", "mtp_file"):
                value = data.get(key)
                if isinstance(value, str):
                    candidates.append(os.path.join(model_dir, value))
        except Exception:
            pass

    candidates.extend([
        os.path.join(model_dir, "mtp.safetensors"),
        os.path.join(model_dir, "mtp", "weights.safetensors"),
    ])
    for path in candidates:
        if os.path.exists(path):
            return path
    return None


def _stack_experts(weights: dict, n_experts: int) -> dict:
    """Turn numbered experts (mlp.experts.N.proj) into stacked switch_mlp.proj.

    mlx-lm's MoE block expects switch_mlp.{gate,up,down}_proj with a leading
    expert axis; the checkpoint stores them per-expert. Stack them.
    """
    out = {}
    per_expert: dict[str, list] = {}
    for k, v in weights.items():
        if ".mlp.experts." in k:
            head, tail = k.split(".mlp.experts.")
            idx, proj = tail.split(".", 1)          # "12", "gate_proj.weight"
            per_expert.setdefault(f"{head}.mlp.switch_mlp.{proj}", {})[int(idx)] = v
        else:
            out[k] = v
    for key, by_idx in per_expert.items():
        out[key] = mx.stack([by_idx[i] for i in range(n_experts)])
    return out


def _quant_config(model_path: str) -> dict:
    """Quantization scheme for the MTP head.

    Some artifacts quantize the draft head differently from the trunk body
    (e.g. Qwen3.6-27B uses an INT4 group-32 MTP sidecar with a group-64 trunk),
    so prefer the explicit MTP block and only fall back to the body default.
    """
    with open(os.path.join(model_path, "config.json")) as f:
        cfg = json.load(f)
    q = cfg.get("mtplx_mtp_quantization") or cfg.get("quantization") or {}
    return {"group_size": int(q.get("group_size", 64)),
            "bits": int(q.get("bits", 4)),
            "mode": str(q.get("mode", "affine"))}


def _mtp_norms_are_delta_encoded(model_path: str) -> bool:
    """Detect the MTP norm encoding from metadata, with a safe fallback.

    MTPLX artifacts historically used a delta-coded RMSNorm convention but
    some packages omitted the private metadata flag.  Prefer explicit fields;
    when absent, inspect the MTP sidecar's norm statistics so Multiplex can
    load a portable artifact without requiring MTPLX-only config keys.
    """
    with open(os.path.join(model_path, "config.json")) as f:
        cfg = json.load(f)
    mtp_quant = cfg.get("mtplx_mtp_quantization")
    values = [
        cfg.get("mtplx_mtp_norm_encoding"),
        cfg.get("mtp_norm_encoding"),
    ]
    if isinstance(mtp_quant, dict):
        values.extend([
            mtp_quant.get("norm_encoding"),
            mtp_quant.get("norm_weight_encoding"),
        ])
    if any(
        str(value).strip().lower() in {"delta", "delta_plus_one", "mlx_delta"}
        for value in values
        if value is not None
    ):
        return True
    # Portable fallback: delta-coded norms have values around zero (and often
    # negative entries), while ordinary RMSNorm weights are centered near 1.
    sidecar = find_mtp(model_path)
    if sidecar is None:
        return False
    try:
        raw = mx.load(sidecar)
        probes = [v for k, v in raw.items()
                  if k.endswith("norm.weight") or k.endswith("q_norm.weight")
                  or k.endswith("k_norm.weight")]
        if not probes:
            return False
        mx.eval(*probes)
        means = [float(mx.mean(v)) for v in probes]
        minima = [float(mx.min(v)) for v in probes]
        return sum(means) / len(means) < 0.9 or min(minima) < -0.05
    except Exception:
        return False


def _num_mtp_layers(model_path: str) -> int:
    """Draft-layer count the sidecar declares. The Qwen MTP contract is N-generic
    in the vLLM reference (``mtp_num_hidden_layers`` stacked full-attention draft
    layers); a checkpoint that omits the key is the depth-1 template. Returns at
    least 1 so a headless config still builds one layer."""
    with open(os.path.join(model_path, "config.json")) as f:
        cfg = json.load(f)
    tcfg = cfg.get("text_config", cfg)
    n = (
        tcfg.get("mtp_num_hidden_layers")
        or tcfg.get("num_nextn_predict_layers")
        or cfg.get("mtp_num_hidden_layers")
        or cfg.get("num_nextn_predict_layers")
        or 0
    )
    try:
        return max(int(n), 1)
    except (TypeError, ValueError):
        return 1


def _infer_prequant_group_size(weights: dict, bits: int) -> int | None:
    """Infer the sidecar's real quantization group size from packed tensors."""
    if bits <= 0 or 32 % bits:
        return None
    unpack = 32 // bits
    group_sizes = set()
    for key, scales in weights.items():
        if not key.endswith(".scales"):
            continue
        weight = weights.get(key[: -len(".scales")] + ".weight")
        if weight is None or not getattr(weight, "shape", None):
            continue
        groups = int(scales.shape[-1])
        if groups <= 0:
            continue
        input_dims = int(weight.shape[-1]) * unpack
        if input_dims % groups == 0:
            group_sizes.add(input_dims // groups)
    if len(group_sizes) == 1:
        return group_sizes.pop()
    return None


class MTPHead(nn.Module):
    """The MTP draft stack. Reuses the trunk's embed_tokens and lm_head (not owned).

    The vLLM Qwen contract is N-generic: ``fc`` and the pre/post RMS norms are a
    single shared set, and ``mtp_num_hidden_layers`` full-attention DecoderLayers
    are stacked after ``fc`` and run in sequence. ``n_layers == 1`` is the
    depth-1 template and is byte-identical to the previous single-layer head.
    """

    def __init__(self, targs: TextModelArgs, n_layers: int = 1):
        super().__init__()
        eps = targs.rms_norm_eps
        self.pre_fc_norm_embedding = nn.RMSNorm(targs.hidden_size, eps=eps)
        self.pre_fc_norm_hidden = nn.RMSNorm(targs.hidden_size, eps=eps)
        self.fc = nn.Linear(targs.hidden_size * 2, targs.hidden_size, bias=False)
        # Stacked full-attention draft layers: layer_idx = full_attention_interval - 1
        # (the same full-attention slot for every draft layer).
        fa_idx = targs.full_attention_interval - 1
        self.layers = [DecoderLayer(targs, fa_idx) for _ in range(max(int(n_layers), 1))]
        self.norm = nn.RMSNorm(targs.hidden_size, eps=eps)

    def __call__(self, embed: mx.array, hidden: mx.array, cache) -> mx.array:
        """Return post-norm hidden ``[B, L, H]`` for the drafted position(s).

        ``cache`` is the per-layer draft-cache list (one KVCache per draft layer);
        all draft caches advance in lockstep, so the mask from the first layer's
        offset is valid for every layer.
        """
        e = self.pre_fc_norm_embedding(embed)
        h = self.pre_fc_norm_hidden(hidden)
        x = self.fc(mx.concatenate([e, h], axis=-1))
        mask = create_attention_mask(x, cache[0])
        for layer, layer_cache in zip(self.layers, cache):
            x = layer(x, mask=mask, cache=layer_cache)
        return self.norm(x)


def _require_all_weights_consumed(head: nn.Module, weights: dict, mtp_path: str) -> None:
    """Raise if any sidecar tensor has no matching parameter in ``head``."""
    from mlx.utils import tree_flatten

    params = {k for k, _ in tree_flatten(head.parameters())}
    unused = sorted(k for k in weights if k not in params)
    if not unused:
        return
    hint = ""
    if any("gate_up_proj" in k for k in unused):
        hint = (
            "\nLikely cause: this sidecar stores MoE experts in the FUSED layout "
            "(mlp.experts.gate_up_proj = gate_proj and up_proj concatenated, one "
            "tensor for all experts; MTPLX #574 / newer HF Qwen3.5-MoE exports). "
            "_stack_experts only understands NUMBERED experts "
            "(mlp.experts.<N>.{gate,up,down}_proj). Fix: in _stack_experts, split "
            "gate_up_proj in half along its output axis into "
            "switch_mlp.gate_proj / switch_mlp.up_proj (and map experts.down_proj "
            "to switch_mlp.down_proj), including the .scales/.biases of a "
            "prequantized head."
        )
    raise ValueError(
        f"MTP sidecar {mtp_path}: {len(unused)} tensor(s) have no matching "
        f"parameter in the MTP head and would be silently dropped "
        f"(head left at random init). First unmatched: {unused[:8]}{hint}"
    )


def build_qwen_head(engine, mtp_path: str):
    """Build the Qwen native-MTP head from a ``mtp.safetensors`` sidecar.

    Returns an object exposing ``__call__(embed, hidden, cache) -> post_hidden``
    and ``embed`` (the trunk's embed_tokens), which is all ``Drafter`` needs. The
    head reuses the trunk's own decoder-layer class and shares its output
    projection via ``engine.logits``.
    """
    cfg = engine.model.args.text_config
    targs = TextModelArgs.from_dict(cfg)
    head = MTPHead(targs, n_layers=_num_mtp_layers(engine.model_path))
    head.embed = engine.text_model.embed_tokens
    qc = _quant_config(engine.model_path)

    raw = mx.load(mtp_path)
    weights = {k[len("mtp."):]: v for k, v in raw.items() if k.startswith("mtp.")}
    # MoE trunks store per-expert weights; stack them. Dense heads have no
    # experts (num_experts falsy) — nothing to stack.
    if getattr(targs, "num_experts", None):
        weights = _stack_experts(weights, targs.num_experts)

    # A prequantized head ships .scales/.biases; those exact modules must be
    # quantized to the SAME scheme BEFORE loading (mirrors mlx-lm's quantized
    # load). Quantization is MIXED — only the modules that actually carry a
    # .scales weight are quantized (e.g. fc / norms stay full precision), so
    # drive it by a predicate over the weight keys, not a blanket quantize.
    prequant = any(k.endswith(".scales") for k in weights)
    if prequant:
        inferred_group_size = _infer_prequant_group_size(weights, qc["bits"])
        if inferred_group_size is not None:
            qc["group_size"] = inferred_group_size

        scaled = {k[: -len(".scales")] for k in weights if k.endswith(".scales")}

        def is_quantized(path, _module):
            return path in scaled and {"group_size": qc["group_size"],
                                       "bits": qc["bits"], "mode": qc["mode"]}

        nn.quantize(head, class_predicate=is_quantized)

    # strict=False only lets the module keep parameters the checkpoint does not
    # ship (it varies by architecture). The reverse — a checkpoint tensor with no
    # matching parameter — would be dropped silently and leave that module at
    # random init (garbage drafts, ~0 acceptance), so refuse it loudly.
    _require_all_weights_consumed(head, weights, mtp_path)
    head.load_weights(list(weights.items()), strict=False)
    if _mtp_norms_are_delta_encoded(engine.model_path):
        for _, m in head.named_modules():
            if isinstance(m, nn.RMSNorm):
                m.weight = m.weight + 1.0
    # A non-prequantized head is quantized to the model's own scheme (bits
    # follow the model, not a user knob); prequantized heads are done above.
    if not prequant:
        nn.quantize(head, group_size=qc["group_size"], bits=qc["bits"],
                    mode=qc["mode"])
    head.eval()
    return head


def _weight_map(model_path: str) -> dict[str, str]:
    """The safetensors index's tensor -> shard map; {} for a single-file model."""
    index = os.path.join(model_path, "model.safetensors.index.json")
    if not os.path.isfile(index):
        return {}
    with open(index, encoding="utf-8") as f:
        return json.load(f).get("weight_map", {})


def _embedded_mtp_shards(model_path: str) -> list[str]:
    """Shards of a checkpoint that carries ``mtp.*`` inside its main weights
    (no sidecar); [] when there are none."""
    return sorted({os.path.join(model_path, v)
                   for k, v in _weight_map(model_path).items() if k.startswith("mtp.")})


class Qwen4MTPHead(nn.Module):
    """Qwen4 (qwen4_exp) MTP head, per vLLM ``qwen4_exp/nvidia/mtp.py``.

    The trunk hidden it reads is the pre-mixer hyper-connection stack
    ``[B, L, hc*H]`` (the engine's hidden for this family). It is RMS-normed as
    one ``hc*H`` vector, each stream goes through the shared ``fc_hidden``, and
    ``fc_embedding(norm(embed))`` is added to every stream with unit weight
    (as the trunk tiles its embeddings). One QSA full-attention DecoderLayer
    (no PLE) follows; its output stack chains into the next draft step, and the
    head's own mixer feeds the trunk's output projection for draft logits.
    """

    def __init__(self, targs, project, n_layers: int = 1):
        super().__init__()
        from mlx_lm.models.qwen4_exp.layers import (
            DecoderLayer as Qwen4Layer, GatedResidual, RMSNorm as Qwen4RMSNorm)

        d, eps = targs.hidden_size, targs.rms_norm_eps
        self.hc = targs.hc_count
        self.pre_fc_norm_embedding = Qwen4RMSNorm(d, eps=eps)
        self.pre_fc_norm_hidden = Qwen4RMSNorm(self.hc * d, eps=eps)
        self.fc_embedding = nn.Linear(d, d, bias=False)
        self.fc_hidden = nn.Linear(d, d, bias=False)
        # Build the draft layer from a full-attention trunk slot without PLE.
        slot = next(i for i, t in enumerate(targs.layer_types)
                    if t == "full_attention" and i + 1 not in targs.ple_layer_ids)
        self.layers = [Qwen4Layer(targs, layer_idx=slot)
                       for _ in range(max(int(n_layers), 1))]
        self.hyper_connection_mixer = GatedResidual(targs, use_combine=False)
        self._project = project

    @staticmethod
    def make_layer_cache():
        return CacheList(KVCache(), KVCache())

    def __call__(self, embed: mx.array, hidden: mx.array, cache) -> mx.array:
        b, l, _ = hidden.shape
        e = self.fc_embedding(self.pre_fc_norm_embedding(embed))
        h = self.pre_fc_norm_hidden(hidden).reshape(b, l, self.hc, -1)
        x = (self.fc_hidden(h) + e[:, :, None, :]).reshape(b, l, -1)
        mask = create_attention_mask(e, cache[0][0])
        for layer, layer_cache in zip(self.layers, cache):
            x = layer(x, mask=mask, conv_mask=None, cache=layer_cache, ids=None)
        return x

    def logits(self, post: mx.array) -> mx.array:
        return self._project(self.hyper_connection_mixer(post))


def _qwen4_norms_folded(keys) -> bool:
    """Whether checkpoint norms already hold ``1 + w``: the rule mlx-lm's
    qwen4_exp sanitize applies to the trunk (HF / mlx-vlm layouts store ``w``)."""
    return not any(
        k.startswith("model.language_model.")
        or (k.startswith("language_model.") and ".ngram_embedding.shards." in k)
        for k in keys)


def build_qwen4_head(engine, shards: list[str]):
    """Build the Qwen4 MTP head from the ``mtp.*`` tensors of the main shards."""
    from mlx_lm.models.qwen4_exp.checkpoint import _FOLD_ONE, _merge_linears

    with open(os.path.join(engine.model_path, "config.json")) as f:
        cfg = json.load(f)
    targs = engine.text_args
    head = Qwen4MTPHead(targs, engine.project,
                        n_layers=_num_mtp_layers(engine.model_path))

    weights = {}
    for path in shards:
        weights.update({k[len("mtp."):]: v for k, v in mx.load(path).items()
                        if k.startswith("mtp.")})
    # As the trunk sanitize does: the block inject is the tail of the mix down.
    for k in [k for k in weights if k.endswith("block_inject_weight.weight")]:
        p = k[: -len("block_inject_weight.weight")]
        _merge_linears(weights, [p + "input_mix_weight_down",
                                 p + "block_inject_weight"],
                       target=p + "input_mix_weight_down")

    # Every norm in the head is a (1 + w) RMSNorm (vLLM: GemmaRMSNorm, and the
    # trunk's _FOLD_ONE set). Fold unless the checkpoint already did; refuse a
    # checkpoint whose norm statistics contradict its layout.
    folded = _qwen4_norms_folded(_weight_map(engine.model_path).keys())
    fold_names = _FOLD_ONE + ("pre_fc_norm_embedding.weight", "pre_fc_norm_hidden.weight")
    norms = [k for k in weights if k.endswith(fold_names)]
    stray = [k for k in weights if "norm" in k.rsplit(".", 2)[-2] and k not in norms]
    if stray:
        raise ValueError(f"MTP norms with unknown encoding: {stray}")
    # Learned w can be large (hc_norm means reach ~3), so magnitude says
    # nothing; a non-positive mean scale, though, is impossible once folded.
    nonpos = [k for k in norms if float(mx.mean(weights[k].astype(mx.float32))) <= 0]
    if folded and nonpos:
        raise ValueError(
            f"MTP norms: layout says folded (1 + w) but {nonpos} have a "
            f"non-positive mean scale; refusing to guess the encoding")
    if not folded:
        for k in norms:
            weights[k] = 1.0 + weights[k]

    # Mixed precision: per-module overrides in config.quantization, else the
    # checkpoint default. Only modules that ship .scales are quantized.
    q = cfg.get("quantization") or {}
    default = {"group_size": int(q.get("group_size", 64)),
               "bits": int(q.get("bits", 4)), "mode": q.get("mode", "affine")}
    scaled = {k[: -len(".scales")] for k in weights if k.endswith(".scales")}

    def is_quantized(path, _module):
        if path not in scaled:
            return False
        o = q.get("mtp." + path)
        return dict(o) if isinstance(o, dict) else dict(default)

    nn.quantize(head, class_predicate=is_quantized)
    _require_all_weights_consumed(head, weights, shards[0])
    head.load_weights(list(weights.items()), strict=True)
    head.embed = engine.text_model.embed_tokens
    head.eval()
    from multiplex.kernel import qwen4_fused
    qwen4_fused.prepare(head.layers)
    return head


class GemmaHead:
    """Gemma 4 external-drafter MTP head (MTPLX assistant-backed).

    The Gemma drafter is a 4-layer transformer whose attention layers own no
    K/V — they must borrow the target's (shared-KV). Unlike Qwen's native head,
    it keeps NO KV cache of its own: every draft step re-reads the target's live
    K/V straight from ``engine``'s trunk cache. So the ``cache`` argument that
    ``Drafter`` threads through (a plain ``KVCache``) is used only as a position
    counter here — the head writes a 1-wide dummy per token to keep ``Drafter``'s
    trim/append bookkeeping consistent, but never attends to it.

    The assistant forward (``mtplx.backends.gemma4_assistant``) is reused as-is;
    this class only adapts it to ``Drafter``'s ``head(embed, hidden, cache)``
    step interface and wires the shared-KV extraction.
    """

    def __init__(self, engine, assistant, *, sliding_src: int, full_src: int):
        self.engine = engine
        self.assistant = assistant
        # Source layers whose cached K/V the drafter's sliding / full-attention
        # layers borrow: the LAST trunk layer of each attention type. This
        # mirrors MTPLX's forward_with_state, where the shared_kv_states dict
        # ends up holding the last-written K/V per layer_type.
        self._sliding_src = int(sliding_src)
        self._full_src = int(full_src)
        text_model = engine.text_model
        self.embed = text_model.embed_tokens
        self._embed_scale = float(getattr(text_model, "embed_scale", 1.0))
        self._last_logits = None
        # Position within the current draft block. Draft step i predicts the
        # token at sequence position off+i, so its query position is off-1+i:
        # it must ADVANCE across a multi-token draft block, not stay pinned at
        # off-1 (which is only correct for the first drafted token). Drafter
        # resets this at the start of each block via begin_draft().
        self._draft_step = 0

    def begin_draft(self) -> None:
        """Reset the per-block draft position counter (called once per block)."""
        self._draft_step = 0

    def _shared_kv(self, cache):
        ks, vs, _ = row_kv(cache[self._sliding_src])
        kf, vf, _ = row_kv(cache[self._full_src])
        return {"sliding_attention": (ks, vs), "full_attention": (kf, vf)}

    def _trunk_cache(self):
        """The live trunk KV cache the drafter borrows from. The engine stashes
        the cache of its most recent forward on ``last_trunk_cache``; at draft
        time that is the current committed decode cache."""
        cache = getattr(self.engine, "last_trunk_cache", None)
        if cache is None:
            raise RuntimeError("Gemma drafter: no trunk cache to borrow shared-KV from")
        return cache

    def _trunk_offset(self, cache) -> int:
        off = cache[self._full_src].offset
        return int(off.item()) if hasattr(off, "shape") and off.shape else int(off)

    def __call__(self, embed: mx.array, hidden: mx.array, cache) -> mx.array:
        """One (or L) draft step(s). ``embed`` is ``self.embed(tok)`` for the
        token(s) being predicted from, ``hidden`` the trunk hidden of the same
        position(s). Returns the drafter's post-hidden, shaped like ``hidden``.

        ``cache`` is the draft-cache list; the shared-KV Gemma head keeps no real
        draft KV, so it uses only ``cache[0]`` as a position counter. Attention
        borrows the trunk's live shared-KV at its current offset; the query
        position is pinned to ``offset-1`` (the position of the primary token
        that produced ``hidden``), matching the MLX-VLM/MTPLX drafter.
        """
        counter = cache[0]
        trunk = self._trunk_cache()
        off = self._trunk_offset(trunk)
        # Query position advances within the draft block: step i (0-based) drafts
        # the token at sequence position off+i, whose query position is off-1+i.
        # Pinning at off-1 is only correct for step 0 (k=1); k>=2 needs the shift
        # or the 2nd+ drafted token gets the wrong RoPE position and diverges.
        pos = max(off - 1 + self._draft_step, 0)
        self.assistant.set_shared_kv(
            self._shared_kv(trunk), off,
            position=pos, kv_valid_len=off,
        )
        self._draft_step += 1
        # embed arrives already scaled? No — Drafter calls self.embed(tok) which
        # is the raw nn.Embedding; apply the trunk's embed_scale here (mirrors
        # the assistant's own draft_step, which scales the token embedding).
        inputs_embeds = mx.concatenate([embed * self._embed_scale, hidden], axis=-1)
        post, logits = self.assistant(inputs_embeds)
        # Drafts come from the assistant's OWN vocab head, not the trunk's — the
        # trunk output projection expects trunk-space hidden, whereas ``post`` is
        # the assistant's backbone-space chaining state. Stash the step's logits
        # for Drafter to read via ``self.logits`` immediately after this call.
        self._last_logits = logits
        # Keep Drafter's KVCache position counter in step with the trunk without
        # ever attending to it: write one dummy slot per input token.
        L = int(inputs_embeds.shape[1])
        dummy = mx.zeros((inputs_embeds.shape[0], 1, L, 1), dtype=post.dtype)
        counter.update_and_fetch(dummy, dummy)
        return post

    def logits(self, post: mx.array) -> mx.array:
        """The assistant's logits for the step ``__call__`` just computed. The
        ``post`` argument (chaining hidden) is ignored — Drafter calls this right
        after ``__call__`` in the same step, so the stashed logits are current."""
        return self._last_logits


def _import_gemma_assistant():
    """Return MTPLX's ``load_gemma4_assistant_model``.

    The Gemma assistant model class + its shared-KV forward live in MTPLX, which
    is a sibling checkout rather than an installed dependency. Import it directly
    if it is already on the path; otherwise add the checkout root (from
    ``MTPLX_ROOT`` or a sibling ``../MTPLX``) and retry."""
    import importlib
    import sys

    def _load():
        mod = importlib.import_module("mtplx.backends.gemma4_assistant")
        return mod.load_gemma4_assistant_model

    try:
        return _load()
    except ModuleNotFoundError:
        pass
    candidates = []
    env_root = os.environ.get("MTPLX_ROOT")
    if env_root:
        candidates.append(os.path.expanduser(env_root))
    here = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    candidates.append(os.path.join(os.path.dirname(here), "MTPLX"))
    for root in candidates:
        if os.path.isdir(os.path.join(root, "mtplx")) and root not in sys.path:
            sys.path.insert(0, root)
    return _load()


def build_gemma_head(engine, assistant_dir: str):
    """Build a Gemma 4 external-drafter head from a pair bundle's assistant dir.

    Loads the MTPLX assistant (which honours its own 4-bit quant config), binds
    it to the trunk (for shared-KV geometry + input embedding), and returns a
    head exposing ``__call__(embed, hidden, cache) -> post_hidden`` and ``embed``
    — the same contract as the Qwen head. The assistant's 4-layer transformer
    forward is reused verbatim; nothing here re-implements it.
    """
    load_gemma4_assistant_model = _import_gemma_assistant()

    assistant = load_gemma4_assistant_model(assistant_dir)
    # bind() wires the trunk's embed_tokens/embed_scale and reads layer_types
    # from ``target.text_model`` when present: hand it the engine, whose
    # text_model is the resolved text stack (mlx-lm 0.32 nests it per model).
    assistant.bind(engine)

    text_model = engine.text_model
    layer_types = [l.layer_type for l in text_model.layers]
    full_src = max(i for i, t in enumerate(layer_types) if t == "full_attention")
    sliding_src = max(i for i, t in enumerate(layer_types) if t == "sliding_attention")
    return GemmaHead(engine, assistant, sliding_src=sliding_src, full_src=full_src)


def _merge_draft(caches: list):
    if isinstance(caches[0], CacheList):
        return CacheList(*(_merge_draft([c.caches[i] for c in caches])
                           for i in range(len(caches[0].caches))))
    return BatchKVCache.merge(caches)


def _extract_draft_row(c, row: int):
    if isinstance(c, CacheList):
        return CacheList(*(_extract_draft_row(sub, row) for sub in c.caches))
    if hasattr(c, "extract"):
        return c.extract(row)
    single = KVCache()
    if c.keys is not None:
        single.keys = mx.contiguous(c.keys[row:row + 1, :, :c.offset, :])
        single.values = mx.contiguous(c.values[row:row + 1, :, :c.offset, :])
        single.offset = int(c.offset)
    return single


def _filter_draft(c, keep: list[int]) -> None:
    """Plain KVCache has no filter(), so slice its [B, H, L, D] keys/values."""
    if isinstance(c, CacheList):
        for sub in c.caches:
            _filter_draft(sub, keep)
    elif hasattr(c, "filter"):
        c.filter(keep)
    elif c.keys is not None:
        c.keys = c.keys[keep]
        c.values = c.values[keep]


def _restore_draft(c, parts: list) -> None:
    if isinstance(c, CacheList):
        for i, sub in enumerate(c.caches):
            _restore_draft(sub, [p[i] for p in parts])
        return
    keys, values = concat_kv(parts)
    mx.eval(keys, values)
    assign_kv(c, keys, values)


class Drafter:
    """Drafts tokens against a trunk model using an injected MTP ``head``.

    The head is model-specific (Qwen native head, Gemma assistant, …) and only
    needs to expose ``__call__(embed, hidden, cache) -> post_hidden`` plus an
    ``embed`` attribute. Everything else here — draft-cache management, the draft
    loop, committed-history append, verify hand-off — is model-agnostic.

    Draft tokens are read from ``self.draft_logits(post)``. A native head (Qwen)
    shares the trunk's output projection, so this defaults to ``engine.logits``.
    An external drafter with its own vocab head (Gemma assistant) instead exposes
    a ``logits`` method returning ITS logits for the step it just computed; the
    head's ``post_hidden`` is then only the chaining state, not a trunk hidden.
    """

    def __init__(self, engine, head):
        self.head = head
        self.embed = head.embed
        # A native head stacks ``mtp_num_hidden_layers`` draft layers, each with
        # its own KV cache; an external drafter (Gemma shared-KV) keeps no real
        # draft KV and uses a single dummy cache as a position counter.
        self.n_layers = len(getattr(head, "layers", None) or [None])
        # External drafters project drafts through their own head; native heads
        # reuse the trunk's (engine.logits). Predicate: head advertises .logits.
        self.draft_logits = getattr(head, "logits", None) or engine.logits

    # --- generic drafter capabilities (see docs/ARCHITECTURE.md) -------
    # MTP is the AR-chained, final-hidden implementation of the drafter contract.
    wants_taps = False            # reads the trunk's FINAL hidden, not taps
    tap_layer_ids = None
    supports_dynamic_depth = True
    # Adaptive-verify: draft a fixed-width block but let the scheduler verify
    # only a (smaller) prefix of it. Off for MTP, whose draft width already IS
    # the verify width and is governed by dynamic depth instead.
    supports_adaptive_verify = False
    supports_prefix_reuse = True
    supports_batching = True

    def make_cache(self) -> list:
        make = getattr(self.head, "make_layer_cache", None) or KVCache
        return [make() for _ in range(self.n_layers)]

    def update_prefill_context(self, engine, hidden, previous):
        return hidden[:, -1:, :]

    def update_context_after_commit(self, engine, hidden, accepted):
        return hidden

    def merge_context(self, ctxs):
        """Combine per-row contexts on join. MTP context is a [rows,1,H] array,
        so this is a row concatenation (each element is already a row slice)."""
        return mx.concatenate(ctxs, axis=0)

    def filter_context(self, ctx, keep):
        """Keep only rows ``keep`` on leave."""
        return ctx[mx.array(keep)]

    @staticmethod
    def trim_cache_to(cache: list, size: int) -> None:
        target = max(0, int(size))
        for c in cache:
            cur = int(c.size())
            if cur > target:
                c.trim(cur - target)

    def merge_caches(self, caches: list[list]) -> list:
        if not caches:
            return self.make_cache()
        if len(caches) == 1:
            return caches[0]
        n = len(caches[0])
        return [_merge_draft([cache[li] for cache in caches]) for li in range(n)]

    @staticmethod
    def extract_cache_row(cache: list, row: int) -> list:
        return [_extract_draft_row(c, row) for c in cache]

    @staticmethod
    def filter_cache(cache: list, keep: list[int]) -> None:
        """Keep only rows ``keep`` in every draft-layer cache."""
        for c in cache:
            _filter_draft(c, keep)

    @staticmethod
    def _row_view(c, row: int | None = None):
        if isinstance(c, BatchKVCache):
            if row is None:
                if int(c.left_padding.shape[0]) != 1:
                    raise ValueError("row is required for batched MTP cache blocks")
                row = 0
            pad = int(c.left_padding[row])
            end = int(c._idx)
            return (
                c.keys[row:row + 1, :, pad:end, :],
                c.values[row:row + 1, :, pad:end, :],
                end - pad,
            )
        n = int(c.offset)
        if row is None:
            return c.keys[..., :n, :], c.values[..., :n, :], n
        return c.keys[row:row + 1, :, :n, :], c.values[row:row + 1, :, :n, :], n

    def clone_cache_block(self, cache: list, start: int, pos: int, *,
                          row: int | None = None):
        """Clone MTP KV deltas needed for trunk prefix ``[start:pos]``, per layer.

        MTP history for a trunk prefix of length ``pos`` contains transitions
        for token positions ``1..pos-1``. A trunk cache block ``[start:pos]``
        therefore contributes MTP slots ``max(1, start)..pos-1``. Returns a
        per-layer list (one ``[k, v]`` block per draft layer, or ``None`` per
        layer when the slice is empty) — ``n_layers == 1`` yields the previous
        single-block layout.
        """
        start = int(start)
        pos = int(pos)
        mtp_start = max(1, start) - 1
        mtp_end = max(0, pos - 1)
        if mtp_end <= mtp_start:
            return [None] * len(cache)
        leaves = []

        def clone(c):
            # A CacheList layer (qwen4: attention KV + QSA indexer keys) clones
            # each sub-cache over the same positions.
            if isinstance(c, CacheList):
                return [clone(sub) for sub in c.caches]
            keys, values, length = self._row_view(c, row=row)
            if mtp_end > length:
                raise ValueError(
                    f"invalid MTP block slice [{mtp_start}:{mtp_end}] "
                    f"for length={length}"
                )
            k = keys[..., mtp_start:mtp_end, :] + 0
            v = values[..., mtp_start:mtp_end, :] + 0
            leaves.extend([k, v])
            return [k, v]

        blocks = [clone(c) for c in cache]
        mx.eval(*leaves)
        return blocks

    def restore_cache_blocks(self, blocks: list) -> list:
        """Rebuild a per-layer draft cache by concatenating each layer's chunk
        deltas across the restored blocks. Mirrors the trunk attention restore."""
        cache = self.make_cache()
        for layer_idx, c in enumerate(cache):
            parts = [
                block[layer_idx]
                for block in blocks
                if layer_idx < len(block) and block[layer_idx] is not None
            ]
            if not parts:
                continue
            _restore_draft(c, parts)
        return cache

    def append_history(self, cache: list, hidden: mx.array, tokens) -> None:
        """Append committed MTP-history transitions without sampling drafts."""
        if hidden is None or int(hidden.shape[1]) == 0:
            return
        tok = tokens if hasattr(tokens, "shape") else mx.array(tokens, dtype=mx.int32)
        if len(tok.shape) == 1:
            tok = tok[None, :]
        if int(tok.shape[1]) == 0:
            return
        # A stateless shared-KV head (Gemma) keeps no draft KV of its own — it
        # re-reads the trunk's live K/V each step — so there is no MTP history to
        # append, and running the head here would only perturb its block-position
        # counter. The native head (Qwen) has no begin_draft and needs the append.
        if hasattr(self.head, "begin_draft"):
            return
        post = self.head(self.embed(tok), hidden, cache)
        mx.eval(post, *[s for c in cache for s in c.state])

    def draft(self, hidden: mx.array, tokens: mx.array, k: int, cache: list) -> mx.array:
        """Draft k tokens per row (greedy). Returns draft tokens ``[B, k]``.

        hidden: [B, 1, H] trunk hidden of the last committed position.
        tokens: [B]       the next (committed) token id per row.
        Chains the head: each step feeds the head's own previous hidden and the
        token it just drafted.
        """
        # Remember the committed length before the speculative chain so commit()
        # can trim back to it without L3 tracking a 'base'.
        self._base = int(cache[0].size())
        if k == 0:                                  # no draft -> pure AR
            return mx.zeros((tokens.shape[0], 0), dtype=tokens.dtype)
        # Shared-KV heads track a query position that advances across this block;
        # reset it at the block start. Native heads (Qwen) don't define this.
        if hasattr(self.head, "begin_draft"):
            self.head.begin_draft()
        h = hidden
        tok = tokens[:, None]                       # [B, 1]
        drafts = []
        for _ in range(k):
            post = self.head(self.embed(tok), h, cache)   # [B, 1, H]
            tok = mx.argmax(self.draft_logits(post)[:, -1, :], axis=-1)[:, None]  # [B, 1]
            drafts.append(tok)
            h = post
        return mx.concatenate(drafts, axis=1)

    def commit(self, cache: list, m: int, draft_ids, hidden) -> None:
        """Fold this round's committed draft(s) into the draft cache.

        L3 signals the commit event; the mechanism is MTP's own: trim the
        speculative tail written during draft() back to the committed length
        (``base`` captured in draft), then append the ``m`` accepted transitions
        as MTP history. ``draft_ids`` is a list of per-row draft-token lists and
        ``hidden`` the verify hidden ``[rows, k+1, H]`` for those rows.
        """
        self.trim_cache_to(cache, self._base + 1)
        if m:
            accepted = mx.array([row[:m] for row in draft_ids], dtype=mx.int32)
            self.append_history(cache, hidden[:, :m, :], accepted)


def find_drafter(engine, mtp_path: str | None = None):
    """Build the right MTP drafter for a loaded model, or None for pure AR.

    Unified entry point over the drafter zoo: it picks a head builder by what the
    model ships, wraps it in the model-agnostic ``Drafter``, and returns that.
    Add a new MTP family by adding a head builder + a branch here — the draft
    loop, cache management, and scheduler contract stay shared.
      * ``mtp.safetensors`` sidecar  -> Qwen native MTP head (build_qwen_head)
      * assistant-pair bundle        -> Gemma external drafter (build_gemma_head)
    """
    # ``mtp_path`` is normally discovered beside the model, but the server's
    # --mtp option may point at a sidecar stored elsewhere.
    mtp_path = mtp_path or find_mtp(engine.model_path)
    if engine.final_mixer is not None:
        # Hyper-connection trunk (qwen4): the head lives in the main shards.
        if mtp_path is not None:
            raise ValueError(f"{mtp_path}: an MTP sidecar for a hyper-connection "
                             "trunk is not supported; expected embedded mtp.*")
        shards = _embedded_mtp_shards(engine.model_path)
        return Drafter(engine, build_qwen4_head(engine, shards)) if shards else None
    if mtp_path is not None:
        return Drafter(engine, build_qwen_head(engine, mtp_path))

    # A pair bundle points at target/ (already the load path) + assistant/. The
    # engine loaded the target; the drafter is the sibling assistant dir. The
    # bundle root is the parent of the resolved target load path.
    bundle_root = os.path.dirname(os.path.normpath(engine.model_path))
    layout = pair_layout(bundle_root)
    if layout is not None:
        assistant_dir = os.path.join(
            bundle_root, str(layout.get("assistant") or "assistant"))
        if os.path.isfile(os.path.join(assistant_dir, "config.json")):
            return Drafter(engine, build_gemma_head(engine, assistant_dir))
    return None
