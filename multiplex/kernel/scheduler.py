"""L3 — dynamic-batch mechanism (live decode batch + serial chunked prefill).

MECHANISM ONLY. L3 offers the operations; L4 (the hub) decides policy — which
request to prefill, when, and routes output. L3 never keeps a waiting queue.

Operations:
  * ``prefill_chunk(group)``  — advance one request's prefill by one chunk.
  * ``merge_ready(group)``    — merge a prefilled request into the live decode batch.
  * ``step()``                — one speculative round over the live batch (推),
    dropping EOS/max rows (出). Speculation IS generation (k=0 = pure AR).

Everything runs on one thread (MLX GPU stream is thread-bound); L4 owns that
thread and calls these in a loop.
"""

from __future__ import annotations

from collections import deque
from pathlib import Path
import functools
import os
import random
import sys
import time
from dataclasses import dataclass, field

import mlx.core as mx

from .engine import Engine, BatchState, env_flag
from .context_copy import ContextCopy
from .mtp import Drafter
from .prefixcache.runtime import PrefixCacheRuntime


# Shared prefill chunk geometry used by scheduling and startup warmup.
DEFAULT_PREFILL_CHUNK = 512
ADVANCE_WINDOW = 16   # decode rounds behind the ADVANCE log's tok/s


@dataclass
class Req:
    rid: int
    prompt: list[int]
    max_tokens: int
    temperature: float | None = None
    top_p: float | None = None
    top_k: int | None = None
    # Optional precomputed prefill input embeddings [1, L, H] (L == len(prompt)).
    # Set by L4 for multimodal (image) requests: the prompt token ids still
    # describe the sequence (image-placeholder positions included) for MTP
    # history + EOS logic, but the trunk is fed these spliced text+image embeds
    # instead of embed_tokens(ids). None for ordinary text requests.
    embeds: object = None
    # L4 marks chat/session requests so L3 can store generated block snapshots.
    # Direct callers/tests can leave this off and only use prompt block caching.
    session_cache: bool = False
    out: list[int] = field(default_factory=list)
    session_cache_pos: set[int] = field(default_factory=set)
    output_log_started: bool = False
    output_log_chars: int = 0
    # (tokens, seconds) of the last ADVANCE_WINDOW decode rounds, for the log's
    # tok/s: a window, so one slow round (the first after prefill) fades out.
    advance_window: deque = field(
        default_factory=lambda: deque(maxlen=ADVANCE_WINDOW))
    accept_counts: list[int] = field(default_factory=list)
    accept_trials_by_depth: list[int] = field(default_factory=list)
    context_copy: ContextCopy | None = None       # built lazily by the copy lane
    finish_reason: str | None = None   # "stop" (EOS) or "length" (max_tokens)


@dataclass(frozen=True)
class DepthDecision:
    """One adaptive-depth observation and the depth selected for next round."""

    previous: int
    current: int
    full_acceptance: float
    samples: int
    reason: str | None = None


class DynamicDepthController:
    """Select Dmin upward from recent full-depth acceptance.

    ``max_depth=None`` deliberately leaves native MTP unbounded. The scheduler
    commits the minimum accepted prefix across a live batch, so
    observations use that effective batch acceptance rather than averaging
    independent rows. A low full-depth rate steps down. A high rate may step up
    after a cooldown; the asymmetric thresholds and cooldown prevent a prompt
    near a boundary from oscillating between adjacent depths.
    """

    def __init__(
        self,
        max_depth: int | None,
        *,
        min_depth: int = 1,
        window: int = 32,
        min_samples: int = 8,
        up_threshold: float = 0.80,
        down_threshold: float = 0.05,
        retry_cooldown: int = 24,
        initial_depth: int | None = None,
    ) -> None:
        max_depth = None if max_depth is None else max(1, int(max_depth))
        min_depth = max(0, int(min_depth))
        if max_depth is not None:
            min_depth = min(min_depth, max_depth)
        if initial_depth is None:
            initial_depth = max_depth if max_depth is not None else min_depth
        initial_depth = max(min_depth, int(initial_depth))
        if max_depth is not None:
            initial_depth = min(initial_depth, max_depth)
        window = max(1, int(window))
        min_samples = max(1, min(int(min_samples), window))
        if not 0.0 <= down_threshold < up_threshold <= 1.0:
            raise ValueError(
                "dynamic depth requires 0 <= down_threshold < "
                "up_threshold <= 1"
            )
        self.max_depth = max_depth
        self.min_depth = min_depth
        self.window = window
        self.min_samples = min_samples
        self.up_threshold = float(up_threshold)
        self.down_threshold = float(down_threshold)
        self.retry_cooldown = max(0, int(retry_cooldown))
        self.initial_depth = initial_depth
        self.current = initial_depth
        self._full_hits: deque[int] = deque(maxlen=window)
        self._cooldown = 0
        # Ceiling on the depth while set (see limit_to()).
        self.cap: int | None = None

    @property
    def full_acceptance(self) -> float:
        if not self._full_hits:
            return 0.0
        return sum(self._full_hits) / len(self._full_hits)

    @property
    def samples(self) -> int:
        return len(self._full_hits)

    @property
    def cooldown(self) -> int:
        return self._cooldown

    def reset(self, *, restart_at_initial: bool = False) -> None:
        """Discard evidence after a live-batch composition change."""
        self._full_hits.clear()
        if restart_at_initial:
            self.current = self.initial_depth
            self._cooldown = 0

    def limit_to(self, cap: int | None) -> None:
        """Keep the depth at or below ``cap``; ``None`` lifts the limit.

        A deeper current depth drops to ``cap`` and its evidence is discarded,
        since it was gathered at a different depth.
        """
        if cap == self.cap:
            return
        self.cap = cap
        if cap is not None and self.current > cap:
            self.current = cap
            self._full_hits.clear()

    def observe(self, accepted: int) -> DepthDecision:
        previous = self.current
        self._full_hits.append(int(accepted >= previous))
        if self._cooldown:
            self._cooldown -= 1

        rate = self.full_acceptance
        samples = self.samples
        reason = None
        if samples >= self.min_samples:
            cap = self.cap
            if previous > self.min_depth and rate < self.down_threshold:
                self.current = previous - 1
                self._cooldown = self.retry_cooldown
                reason = "low_acceptance"
            elif (
                (self.max_depth is None or previous < self.max_depth)
                and (cap is None or previous < cap)
                and self._cooldown == 0
                and rate >= self.up_threshold
            ):
                self.current = previous + 1
                reason = "high_acceptance"

        decision = DepthDecision(
            previous=previous,
            current=self.current,
            full_acceptance=rate,
            samples=samples,
            reason=reason,
        )
        if self.current != previous:
            self._full_hits.clear()
        return decision


@dataclass
class PrefillGroup:
    """One request being prefetched before it joins the live decode batch."""
    req: Req
    first: int | None = None
    last_h: object = None
    state: BatchState | None = None               # single-row chunked prefill
    pos: int = 0
    cacheable: bool = False
    cached_h: object = None
    dcache: object = None
    mtp_prev_h: object = None
    drafter_ctx: object = None
    started: bool = False


class Scheduler:
    def __init__(self, engine: Engine, drafter: Drafter | None, *,
                 eos_token_ids, k=3, chunk=DEFAULT_PREFILL_CHUNK, prefix_cache="8GiB",
                 prefix_cache_dir=None, output_log_dir=None,
                 output_decode=None, debug=False, log=None,
                 # Tuned on an M3 Max / 27B 4-bit with the small-M verify
                 # kernel: one more draft costs almost nothing there, so a
                 # depth pays off even when its full-depth hit rate is ~15%
                 # (prose at D4). Step down only when nearly every round
                 # rejects early; a wide window keeps short bad stretches
                 # from dropping a good depth.
                 dynamic_depth=True, dynamic_depth_window=32,
                 dynamic_depth_min_samples=8,
                 dynamic_depth_up_threshold=0.80,
                 dynamic_depth_down_threshold=0.05,
                 dynamic_depth_retry_cooldown=24,
                 adaptive_verify_start=7,
                 per_row_commit=None):
        self.eng = engine
        self.dr = drafter
        # Per-row (ragged) commit bypass: each row commits its OWN accepted depth
        # instead of the batch min (take-min). Opt-in and reversible so the
        # default decode path is byte-identical; gated to pure-attention trunks
        # (SSM / rotating-KV rollback is not per-row and falls back to take-min).
        # Default from MULTIPLEX_PER_ROW_COMMIT (0/1); explicit arg wins.
        if per_row_commit is None:
            self.per_row_commit = env_flag("MULTIPLEX_PER_ROW_COMMIT", "0")
        else:
            self.per_row_commit = bool(per_row_commit)
        self._per_row_fallback_logged = False
        self._clear_cache_mark = 0
        # Context-copy block speculation (prompt n-gram lookup, see
        # context_copy.py). On by default; MULTIPLEX_CONTEXT_COPY=0 disables.
        # Runs only where the draft-history bookkeeping is known: no drafter
        # (pure AR) or the native MTP head; DFlash (not a Drafter) and the
        # Gemma shared-KV head (begin_draft) keep their own lanes.
        self.context_copy = (
            env_flag("MULTIPLEX_CONTEXT_COPY", "1")
            and (drafter is None
                 or (isinstance(drafter, Drafter) and not hasattr(drafter.head, "begin_draft")))
        )
        # ``k`` is the dynamic controller's starting depth. Native MTP chains
        # its head autoregressively, so dynamic MTP deliberately has no ceiling.
        self.initial_k = max(int(k), 0) if drafter is not None else 0
        self.max_k = self.initial_k
        supports_dyn = (
            getattr(drafter, "supports_dynamic_depth", True)
            if drafter is not None else True
        )
        # A drafter trained for a fixed block (DFlash) pins its own draft depth
        # and cannot adapt it; honour that over --depth/dynamic-depth.
        if drafter is not None and not supports_dyn:
            self.max_k = int(getattr(drafter, "max_draft_len", self.max_k))
            self.initial_k = self.max_k
            dynamic_depth = False
        # Adaptive-verify: the draft width stays pinned at the fixed block, but
        # the depth controller picks a (smaller) trunk-verify width. Build the
        # controller for such a drafter even though dynamic depth is off, so we
        # stop verifying the full block in low-acceptance regions.
        self.adaptive_verify = bool(
            drafter is not None
            and not supports_dyn
            and getattr(drafter, "supports_adaptive_verify", False)
            and self.max_k > 1
        )
        # Native MTP may fall back to D0 (pure AR) when even one draft token
        # is unprofitable. Keep a controller at max_k == 1 for that case too.
        self.dynamic_depth = bool(dynamic_depth and self.max_k > 0)
        self.depth_controller = (
            DynamicDepthController(
                None if self.dynamic_depth and supports_dyn else self.max_k,
                min_depth=0 if self.dynamic_depth else 1,
                window=dynamic_depth_window,
                min_samples=dynamic_depth_min_samples,
                up_threshold=dynamic_depth_up_threshold,
                down_threshold=dynamic_depth_down_threshold,
                retry_cooldown=dynamic_depth_retry_cooldown,
                initial_depth=self.initial_k,
            )
            if (self.dynamic_depth or self.adaptive_verify)
            else None
        )
        self.k = (
            self.depth_controller.current
            if self.depth_controller is not None
            else self.initial_k
        )
        # Adaptive-verify warms up near DFlash's typical accepted width, not the
        # full block: starting at max_k would spend a whole short generation
        # stepping the verify width down (one level per window) before reaching
        # steady state, so short requests would never benefit. Start mid-block
        # and let the controller climb back up in predictable regions.
        if self.adaptive_verify and self.depth_controller is not None:
            self._adaptive_verify_start = max(
                1, min(int(adaptive_verify_start), self.max_k)
            )
            self.depth_controller.current = self._adaptive_verify_start
            self.k = self.depth_controller.current
        else:
            self._adaptive_verify_start = None
        self.chunk = chunk
        self.eos = set(eos_token_ids)
        self.debug = debug
        self.log = log
        self._t = 0
        self.output_log_dir = Path(output_log_dir) if output_log_dir else None
        self.output_decode = output_decode
        # Online cost observations for replacing threshold-only depth control:
        # each depth records round wall time, committed tokens, and acceptance.
        self.cost_stats: dict[int, dict[str, float | int]] = {}
        self.prefix_cache = PrefixCacheRuntime(
            engine, drafter=drafter, budget=prefix_cache, disk_dir=prefix_cache_dir,
            chunk=chunk, log=self._log,
        )

        # live decode batch
        self.state: BatchState | None = None
        self.h = None
        self.primary = None
        # DFlash-style drafters condition on the trunk's TAPPED hiddens rather
        # than the final hidden; ``ctx`` threads that (opaque, drafter-owned)
        # context. None for MTP, which drafts from ``self.h`` directly.
        self.ctx = None
        self.dcache = drafter.make_cache() if drafter is not None else None
        self.rows: list[Req] = []      # row i -> Req

    def _log(self, msg):
        if self.debug:
            line = f"[sched t={self._t}] {msg}"
            if self.log is not None:
                self.log(line)
            else:
                print(line, file=sys.stderr, flush=True)

    def has_rows(self):
        return bool(self.rows)

    def cost_snapshot(self) -> dict[int, dict[str, float | int]]:
        """Return immutable-ish per-depth timing/acceptance observations."""
        out = {}
        for depth, stat in self.cost_stats.items():
            row = dict(stat)
            rounds = max(int(row["rounds"]), 1)
            trials = max(int(row["draft_trials"]), 1)
            row["seconds_per_round"] = float(row["seconds"]) / rounds
            row["tokens_per_second"] = int(row["committed_tokens"]) / max(float(row["seconds"]), 1e-9)
            row["acceptance"] = int(row["accepted_drafts"]) / trials
            out[int(depth)] = row
        return out

    def live_rids(self) -> set[int]:
        return {r.rid for r in self.rows}

    # --- prefill mechanism -------------------------------------------------
    def prefill_chunk(self, group: PrefillGroup, cancelled=None):
        """Advance one request's prefill.

        Returns False after one unfinished chunk, True when the request is ready
        to merge, or None if the client was cancelled mid-prefill.

        ``cancelled(rid)`` (optional) is polled between prefill chunks so a long
        prompt for a departed client stops instead of running to completion."""
        req = group.req
        ids = req.prompt
        eng = self.eng

        # Multimodal (image) request: L4 precomputed the spliced text+image
        # embeds. Prefill them in one shot through the engine's embeds ingress.
        # Prefix caching is bypassed (image embeds aren't token-cacheable), but
        # MTP history is still populated from ids+hidden so decode keeps its
        # speculative speedup — vision is a prefill-only branch (see docs/VISION).
        if req.embeds is not None:
            return self._prefill_embeds(group, cancelled)

        if not group.started:
            self.prefix_cache.begin_prefill(req, group)
            group.started = True

        if self._prefill_cancelled(req, cancelled):
            return None

        h = group.cached_h if group.pos == len(ids) else None
        if h is None:
            start = group.pos
            end = min(start + self.chunk, len(ids)) if self.chunk else len(ids)
            t0 = time.time()
            h = eng.prefill(group.state, ids[start:end])
            group.pos = end
            dt = max(time.time() - t0, 1e-9)
            self._log(
                f"prefill {group.state.lengths[0]}/{len(ids)} tok "
                f"{(end - start) / dt:.0f} tok/s"
            )
            self._append_prefill_mtp_history(group, ids, start, end, h)
            if self.dr is not None:
                group.drafter_ctx = self.dr.update_prefill_context(
                    self.eng, h, group.drafter_ctx
                )
            self.prefix_cache.store_prompt_block(req, group, ids, start, end, h)
            if self._prefill_cancelled(req, cancelled):
                return None
            if group.pos < len(ids):
                return False

        # A full prefix-cache hit runs no chunk, so the context starts here.
        if self.dr is not None and group.drafter_ctx is None:
            group.drafter_ctx = self.dr.update_prefill_context(eng, h, None)
        return self._finish_prefill(group, h)

    def _prefill_embeds(self, group: PrefillGroup, cancelled=None):
        """Single-shot prefill from precomputed input embeddings (image request).

        Returns True (ready to merge) or None (cancelled). No chunking: the
        spliced embeds must be fed in one contiguous pass so the image positions
        keep their computed features. MTP history is seeded from the prompt ids
        + hidden exactly as the token path does, so decode can still speculate.
        """
        req = group.req
        eng = self.eng
        if not group.started:
            group.state = BatchState(cache=eng._make_empty_cache(), lengths=[0])
            if self.dr is not None:
                group.dcache = self.dr.make_cache()
            group.started = True
        if self._prefill_cancelled(req, cancelled, prune=False):
            return None

        ids = req.prompt
        t0 = time.time()
        h = eng.prefill_embeds(group.state, req.embeds)
        dt = max(time.time() - t0, 1e-9)
        self._log(f"prefill(embeds) {len(ids)} tok {len(ids) / dt:.0f} tok/s")
        # Seed MTP history over the whole prompt (start=0, end=len(ids)).
        self._append_prefill_mtp_history(group, ids, 0, len(ids), h)
        if self.dr is not None:
            group.drafter_ctx = self.dr.update_prefill_context(
                self.eng, h, group.drafter_ctx
            )

        if self._prefill_cancelled(req, cancelled, prune=False):
            return None
        return self._finish_prefill(group, h)

    def _finish_prefill(self, group: PrefillGroup, h) -> bool:
        """Emit the first token from the last prefill position; ready to merge."""
        req = group.req
        # Only the final prefill position can produce the first token. Avoid
        # projecting the whole prompt through the vocabulary head.
        first = int(mx.argmax(self.eng.last_logits(h)[0, -1]))
        req.out.append(first)
        self._log_output(req, [first])
        group.first = first
        group.last_h = h[:, -1:, :]
        return True

    def _prefill_cancelled(self, req: Req, cancelled, *, prune=True) -> bool:
        if not (cancelled and cancelled(req.rid)):
            return False
        self._log(f"PREFILL CANCELLED rid={req.rid}")
        if prune:
            self.prefix_cache.prune_unreferenced()
        return True

    def merge_ready(self, group: PrefillGroup) -> list[tuple[int, int]]:
        """Merge one prefilled request into the live batch."""
        r = group.req
        joined = [(r.rid, group.first)]

        # First row can keep its single-row cache; avoid rebuilding long KV.
        if not self.rows:
            self.state = group.state
            self.h = group.last_h
            self.primary = mx.array([group.first])
            self.rows = [r]
            if self.dr is not None:
                self.dcache = group.dcache or self.dr.make_cache()
                self.ctx = group.drafter_ctx
            self._log(f"JOIN {[j[0] for j in joined]} -> {len(self.rows)} rows")
            return joined

        singles, hs, prims, reqs, dcaches, ctxs = [], [], [], [], [], []
        for i, req in enumerate(self.rows):        # existing rows -> singles
            singles.append(self.eng.extract_row(self.state, i))
            hs.append(self.h[i:i + 1])
            prims.append(self.primary[i:i + 1])
            reqs.append(req)
            if self.dr is not None:
                dcaches.append(self.dr.extract_cache_row(self.dcache, i))
                if self.ctx is not None:
                    ctxs.append(self.ctx[i:i + 1])
        singles.append(group.state)
        hs.append(group.last_h)
        prims.append(mx.array([group.first]))
        reqs.append(r)
        if self.dr is not None:
            dcaches.append(group.dcache or self.dr.make_cache())
            if self.ctx is not None:
                ctxs.append(group.drafter_ctx)
        self.state = self.eng.merge_states(singles)
        self.h = mx.concatenate(hs, axis=0)
        self.primary = mx.concatenate(prims, axis=0)
        self.rows = reqs
        if self.dr is not None:
            self.dcache = self.dr.merge_caches(dcaches)
            # self.ctx is the drafter's opaque per-row context (MTP: final
            # hidden; DFlash is single-stream so this multi-row path is never
            # taken for it). Rebuild it row-aligned with self.h so the next
            # draft() sees a matching batch dimension.
            if self.ctx is not None:
                self.ctx = self.dr.merge_context(ctxs)
        self._reset_dynamic_depth(restart_at_initial=False)
        self._log(f"JOIN {[j[0] for j in joined]} -> {len(self.rows)} rows")
        return joined

    # Long-generation allocator bound (port of MTPLX 2.10 live clear_cache latch).
    # Once the live context (prompt + generated) of any row passes the threshold,
    # release MLX's buffer cache every CLEAR_CACHE_EVERY tokens; otherwise the
    # cache keeps growing inside a single long answer (upstream saw 8.6 GB and
    # decode falling 86 -> 25 tok/s over 34k tokens). Pure memory housekeeping:
    # no effect on computed tokens.
    # Long-context verify width. MLX's split-K vector attention kernel only
    # takes query lengths <= 8 with length x GQA <= 32; wider verifies fall
    # back to kernels that sweep the whole KV serially, which at ~50k context
    # made a D8 / copy-24 round take over a second (5 tok/s). Past this live
    # context the depth is capped so a verify (primary + drafts) fits that
    # kernel: D4 for GQA 6 (Qwen3.6-27B), D3 for GQA 8 (Qwen4-35B-A3B). Copy
    # blocks get the same cap.
    LONG_CONTEXT_TOKENS = 8192
    VECTOR_SDPA_MAX_QUERY = 8
    VECTOR_SDPA_MAX_ROWS = 32

    def _long_context(self, state) -> bool:
        return bool(state.lengths) and max(state.lengths) >= self.LONG_CONTEXT_TOKENS

    @functools.cached_property
    def long_context_depth(self) -> int:
        args = self.eng.text_args
        kv_heads = [n for n in (args.num_key_value_heads,
                                getattr(args, "num_global_key_value_heads", None))
                    if n]
        gqa = args.num_attention_heads // min(kv_heads)
        width = min(self.VECTOR_SDPA_MAX_QUERY, self.VECTOR_SDPA_MAX_ROWS // gqa)
        return max(width - 1, 0)

    def _apply_long_context_limit(self, state) -> None:
        ctl = self.depth_controller
        if ctl is None or not self.dynamic_depth or self.adaptive_verify:
            return
        ctl.limit_to(self.long_context_depth if self._long_context(state) else None)
        self.k = ctl.current

    CLEAR_CACHE_CONTEXT_THRESHOLD = 16384
    CLEAR_CACHE_EVERY = 1024

    def _maybe_clear_allocator_cache(self, state) -> None:
        live = max(state.lengths) if state.lengths else 0
        if live < self._clear_cache_mark:   # rows changed: restart the cadence
            self._clear_cache_mark = 0
        if (live >= self.CLEAR_CACHE_CONTEXT_THRESHOLD
                and live - self._clear_cache_mark >= self.CLEAR_CACHE_EVERY):
            mx.clear_cache()
            self._clear_cache_mark = live

    # --- context-copy round: verify a prompt-copied block -----------------
    def _copy_round(self, t0):
        """One context-copy round over all live rows, or None when some row's
        prompt has no match (the caller then runs the normal MTP round).

        Same verify/accept/rollback as an MTP round with the copied blocks in
        place of the drafts, so the committed stream follows the same law
        (greedy: identical tokens). Rows share one verify width, so every
        block is cut to the shortest; commit is take-min like an MTP round, so
        the cut loses no committed tokens. Each row's own accepted depth still
        feeds its copy policy. The MTP head did not draft, so its history gets
        the committed transitions appended directly: (primary, h) plus one per
        committed block token.
        """
        rows = self.rows
        if any(req.embeds is not None for req in rows):
            return None
        blocks = []
        for req in rows:
            if req.context_copy is None:
                req.context_copy = ContextCopy(req.prompt)
            budget = req.max_tokens - len(req.out)
            if self._long_context(self.state):
                budget = min(budget, self.long_context_depth)
            block = req.context_copy.propose(req.out, budget)
            if not block:
                return None
            blocks.append(block)
        T = min(len(b) for b in blocks)
        blocks = [b[:T] for b in blocks]
        eng, dr, B = self.eng, self.dr, len(rows)
        state, prev_h, prev_primary = self.state, self.h, self.primary
        snap = eng.snapshot_ssm(state)
        lengths_before = list(state.lengths)
        verify_in = mx.concatenate([prev_primary[:, None],
                                    mx.array(blocks, dtype=prev_primary.dtype)], axis=1)
        vhidden = eng.forward(state, verify_in)
        trunk_logits = eng.logits(vhidden)
        trunk_pred = mx.argmax(trunk_logits, axis=-1)
        accs = []
        for i, req in enumerate(rows):
            a = 0
            while a < T and self._accept_draft(req, trunk_logits[i, a, :],
                                               int(trunk_pred[i, a]), blocks[i][a]):
                a += 1
            req.context_copy.observe(len(req.out), T, a)
            accs.append(a)
        m = min(accs)
        emitted, finished = [], []
        for i, req in enumerate(rows):
            toks, done = self._emit(req, blocks[i][:m] + [int(trunk_pred[i, m])])
            if done:
                finished.append(i)
            emitted.append((req.rid, toks))

        primary = trunk_pred[:, m]
        state, h = self._rollback(state, snap, lengths_before, verify_in,
                                  blocks, vhidden, m, T)
        if dr is not None:
            hist_h = mx.concatenate([prev_h, vhidden[:, :m, :]], axis=1) if m else prev_h
            dr.append_history(self.dcache, hist_h, verify_in[:, :m + 1])
            self.ctx = dr.update_context_after_commit(eng, h, m)
        self._finish_step(state, h, primary, rows, emitted, finished, accs, m,
                          self.k, trunk_logits, trunk_pred, t0, copy_block=T)
        return emitted

    def _emit(self, req: Req, toks: list[int]) -> tuple[list[int], bool]:
        """Append a round's committed tokens to ``req.out``, cut at EOS or
        max_tokens; returns (tokens kept, request finished)."""
        done = False
        for j, t in enumerate(toks):
            if t in self.eos or len(req.out) + j + 1 >= req.max_tokens:
                toks, done = toks[: j + 1], True
                req.finish_reason = "stop" if t in self.eos else "length"
                break
        req.out.extend(toks)
        self._log_output(req, toks)
        return toks, done

    # --- decode mechanism: one speculative round (推 + 出) ------------------
    def step(self) -> list[tuple[int, list[int]]]:
        self._t += 1
        if not self.rows:
            return []
        eng, dr, k = self.eng, self.dr, self.k
        state, h, primary, rows = self.state, self.h, self.primary, self.rows
        self._maybe_clear_allocator_cache(state)
        self._apply_long_context_limit(state)
        k = self.k
        B = len(rows)
        t0 = time.perf_counter()
        if self.context_copy:
            emitted = self._copy_round(t0)
            if emitted is not None:
                return emitted

        if k == 0:                                  # no head -> no draft
            draft_ids = [[] for _ in range(B)]
            if dr is not None:
                # D0 still commits one token per row. The draft cache must keep
                # the (hidden, token) transition draft() would have written, or
                # it falls behind the trunk: later drafts condition on a stale
                # history and the prefix cache slices past its end.
                dr.append_history(self.dcache, self.ctx, primary[:, None])
        else:
            # Adaptive-verify drafters (DFlash) always draft the full fixed-width
            # block they were trained on, then we VERIFY only a k-long prefix of
            # it. For every other drafter the draft width already IS k.
            draft_k = self.max_k if self.adaptive_verify else k
            drafts = dr.draft(self.ctx, primary, draft_k, self.dcache)
            draft_ids = [[int(x) for x in drafts[i]][:k] for i in range(B)]

        snap = eng.snapshot_ssm(state) if k else None
        lengths_before = list(state.lengths)
        verify_in = mx.array([[int(primary[i])] + draft_ids[i] for i in range(B)])
        vhidden = eng.forward(state, verify_in)
        trunk_logits = eng.logits(vhidden)
        trunk_pred = mx.argmax(trunk_logits, axis=-1)

        accs = []
        for i in range(B):
            a = 0
            for j in range(k):
                if self._accept_draft(rows[i], trunk_logits[i, j, :],
                                      int(trunk_pred[i, j]), draft_ids[i][j]):
                    a += 1
                else:
                    break
            accs.append(a)
            if k:
                if len(rows[i].accept_counts) < k:
                    rows[i].accept_counts.extend([0] * (k - len(rows[i].accept_counts)))
                if len(rows[i].accept_trials_by_depth) < k:
                    rows[i].accept_trials_by_depth.extend(
                        [0] * (k - len(rows[i].accept_trials_by_depth))
                    )
                for n in range(k):
                    rows[i].accept_trials_by_depth[n] += 1
                for n in range(a):
                    rows[i].accept_counts[n] += 1
        m = min(accs)

        # Per-row (ragged) commit is only sound where the round can be rolled
        # back per row: a pure-attention trunk trims its committed KV directly.
        # Hybrid SSM and rotating-KV trunks roll back by rewind-and-replay of a
        # single shared prefix, which take-min needs, so fall back there.
        use_per_row = (
            self.per_row_commit
            and k != 0
            and B > 1
            and min(accs) != max(accs)
            and not eng.has_rotating_cache(state)
            and not (snap is not None and any(s is not None for s in snap))
            and getattr(dr, "supports_batching", True)
        )
        if self.per_row_commit and not use_per_row and not self._per_row_fallback_logged and B > 1:
            self._per_row_fallback_logged = True
            self._log("PER-ROW COMMIT unavailable on this trunk/round; using take-min")

        # Tokens each row commits this round: its own accepted depth (per-row) or
        # the batch minimum (take-min). Emission, KV, and the draft cache all key
        # off this so the two paths share one loop.
        commit_counts = list(accs) if use_per_row else [m] * B

        emitted, finished = [], []
        for i in range(B):
            c = commit_counts[i]
            toks, done = self._emit(rows[i], draft_ids[i][:c] + [int(trunk_pred[i, c])])
            if done:
                finished.append(i)
            emitted.append((rows[i].rid, toks))

        if use_per_row:
            state, h, primary = self._commit_per_row(
                state, vhidden, trunk_pred, draft_ids, accs,
                lengths_before, k)
            self.ctx = dr.update_context_after_commit(eng, h, accs)
            self._finish_step(state, h, primary, rows, emitted, finished,
                              accs, m, k, trunk_logits, trunk_pred, t0)
            return emitted

        primary = trunk_pred[:, m]
        if k != 0:
            # Post-verify draft-cache update is the drafter's own mechanism
            # (MTP: trim the speculative tail + append committed history; DFlash:
            # a no-op, since it never wrote the block to its cache). L3 only
            # signals the commit event; it does not know 'base+1' or 'append'.
            dr.commit(self.dcache, m, draft_ids, vhidden)
        state, h = self._rollback(state, snap, lengths_before, verify_in,
                                  draft_ids, vhidden, m, k)
        if dr is not None:
            self.ctx = dr.update_context_after_commit(eng, h, m)
        self._finish_step(state, h, primary, rows, emitted, finished,
                          accs, m, k, trunk_logits, trunk_pred, t0)
        return emitted

    def _rollback(self, state, snap, lengths_before, verify_in, draft_ids,
                  vhidden, m, k):
        """Keep primary + ``m`` of the ``k`` verified tokens; return (state, h)."""
        eng, B = self.eng, len(lengths_before)
        if m == k:
            h = vhidden[:, -1:, :]
        elif snap is not None and any(s is not None for s in snap):
            # Hybrid SSM+attention trunk: SSM recurrent state can't be partially
            # trimmed. Trim the attention KV to the committed prefix (positional,
            # exact), then roll the SSM state back and re-advance it by replaying
            # ONLY the committed prefix through the GDN layers — not the whole
            # trunk. h comes straight from the verify hidden. Re-forwarding the
            # whole trunk here would both cost an extra full pass and wrongly
            # re-append the committed attention KV (offset drifting past length).
            eng.trim_attention(state, k - m)
            eng.rollback_ssm_replay(state, snap, m)
            state.lengths = [n + m + 1 for n in lengths_before]
            h = vhidden[:, m:m + 1, :]
        elif eng.has_rotating_cache(state):
            # Sliding-window (rotating) attention trunk (e.g. Gemma): a rotating
            # KV cache CANNOT be rolled back by a pointer trim. Its
            # ``trim`` only rewinds the write index; the physical K/V buffer
            # still holds the rejected tail, and repeated verify-then-trim
            # rounds let that buffer drift from the K/V a clean forward would
            # produce — a divergence that surfaces as a one-token phase shift in
            # repeated-token stretches. So fully rewind the round and replay the
            # committed prefix (primary + m accepted), rebuilding the rotating
            # KV exactly. This mirrors the reference drafter, whose rollback
            # cache replays the committed prefix rather than trimming in place.
            eng.trim_attention(state, k + 1)
            state.lengths = list(lengths_before)
            commit_in = mx.array([[int(verify_in[i, 0])] + draft_ids[i][:m] for i in range(B)])
            h = eng.forward(state, commit_in)[:, -1:, :]
        else:
            # Pure-attention trunk (no SSM, non-rotating KV): the verify pass
            # already wrote the committed KV, so just drop the rejected tail
            # (k - m positions) and take the committed hidden straight from
            # vhidden. Re-forwarding here would double-append the committed
            # tokens.
            eng.trim_attention(state, k - m)
            state.lengths = [n + m + 1 for n in lengths_before]
            h = vhidden[:, m:m + 1, :]
        return state, h

    def _commit_per_row(self, state, vhidden, trunk_pred, draft_ids, accs,
                        lengths_before, k):
        """Ragged commit: row i keeps its OWN accepted depth ``accs[i]`` instead
        of the batch minimum. Decomposes the batch into single-row states (the
        same primitive ``merge_ready`` uses), trims each row's committed KV to
        its own length, advances its own draft cache, then re-merges. Only valid
        for pure-attention trunks (the caller gates SSM / rotating)."""
        eng, dr = self.eng, self.dr
        B = len(accs)
        singles, hs, prims, dcaches = [], [], [], []
        for i in range(B):
            a = accs[i]
            single = eng.extract_row(state, i)          # len = before_i + k + 1
            eng.trim_attention(single, k - a)           # drop this row's rejected tail
            single.lengths = [lengths_before[i] + a + 1]
            singles.append(single)
            hs.append(vhidden[i:i + 1, a:a + 1, :])     # row i's committed hidden
            prims.append(trunk_pred[i:i + 1, a])        # row i's bonus token
            if dr is not None:
                drow = dr.extract_cache_row(self.dcache, i)
                dr.commit(drow, a, [draft_ids[i]], vhidden[i:i + 1])
                dcaches.append(drow)
        state = eng.merge_states(singles)
        h = mx.concatenate(hs, axis=0)
        primary = mx.concatenate(prims, axis=0)
        if dr is not None:
            self.dcache = dr.merge_caches(dcaches)
        return state, h, primary

    def _finish_step(self, state, h, primary, rows, emitted, finished,
                     accs, m, k, trunk_logits, trunk_pred, t0, copy_block=None):
        """Shared step tail: telemetry, dynamic-depth observation, session-block
        capture, and dropping finished rows. Identical for take-min and per-row
        (``m == min(accs)`` is the acceptance signal fed to the depth controller
        either way)."""
        B = len(rows)
        mx.eval(h, primary)
        dt = max(time.perf_counter() - t0, 1e-9)
        # A copy round is not an MTP-depth sample: keep it out of the per-depth
        # cost stats and the depth controller.
        if copy_block is None:
            stat = self.cost_stats.setdefault(k, {
                "rounds": 0, "seconds": 0.0, "committed_tokens": 0,
                "accepted_drafts": 0, "draft_trials": 0,
            })
            stat["rounds"] += 1
            stat["seconds"] += dt
            stat["committed_tokens"] += sum(len(toks) for _, toks in emitted)
            stat["accepted_drafts"] += sum(accs)
            stat["draft_trials"] += k * B
        emitted_by_rid = {rid: toks for rid, toks in emitted}
        for req in rows:
            req.advance_window.append((len(emitted_by_rid.get(req.rid, ())), dt))
        total_tokens = sum(n for req in rows for n, _ in req.advance_window)
        total_seconds = sum(t for req in rows for _, t in req.advance_window)
        tok_s = total_tokens / max(total_seconds, 1e-9)
        prob = self._bonus_probs(trunk_logits, trunk_pred, m) if self.debug else None
        prob_text = f" prob={prob}" if prob is not None else ""
        depth_text = f" depth=D{k}" if copy_block is None else f" copy={copy_block}"
        decision = None
        if self.depth_controller is not None and copy_block is None:
            decision = self.depth_controller.observe(m)
            self.k = decision.current
            depth_text += (
                f" full={decision.full_acceptance:.3f}"
                f" n={decision.samples}"
            )
        self._log(
            f"ADVANCE {[r.rid for r in rows]} accept={accs} min={m}"
            f"{depth_text}{prob_text} {tok_s:.0f} tok/s"
        )
        if decision is not None and decision.current != decision.previous:
            self._log(
                f"DEPTH D{decision.previous}->D{decision.current} "
                f"reason={decision.reason} "
                f"full={decision.full_acceptance:.3f} n={decision.samples}"
            )
        self.state, self.h, self.primary = state, h, primary
        self.prefix_cache.capture_session_blocks(rows, state, dcache=self.dcache, h=h)

        if finished:
            exits = [
                f"{rows[i].rid} acc_rate="
                f"{self._acceptance_rates(rows[i])}"
                for i in finished
            ]
            self._log(f"EXIT {exits}")
            self._keep([i for i in range(B) if i not in finished])
            self.prefix_cache.prune_unreferenced()

    def _append_prefill_mtp_history(self, group: PrefillGroup, ids: list[int],
                                    start: int, end: int, h) -> None:
        if self.dr is None or group.dcache is None or getattr(self.dr, "wants_taps", False):
            return
        hidden_parts = []
        token_parts = []
        if start > 0 and group.mtp_prev_h is not None:
            hidden_parts.append(group.mtp_prev_h)
            token_parts.append(int(ids[start]))
        local = max(0, end - start - 1)
        if local:
            hidden_parts.append(h[:, :local, :])
            token_parts.extend(int(t) for t in ids[start + 1:end])
        if hidden_parts:
            hidden = mx.concatenate(hidden_parts, axis=1) \
                if len(hidden_parts) > 1 else hidden_parts[0]
            self.dr.append_history(group.dcache, hidden, token_parts)
        group.mtp_prev_h = h[:, -1:, :]

    def _bonus_probs(self, logits, pred, pos: int) -> list[float]:
        probs = mx.softmax(logits[:, pos, :], axis=-1)
        return [
            round(float(probs[i, int(pred[i, pos])]), 4)
            for i in range(int(pred.shape[0]))
        ]

    def _accept_draft(self, req: Req, logits, best: int, draft: int) -> bool:
        """Accept draft with probability ``p_draft / p_max``.

        ``top_k`` and ``top_p`` are hard filters. ``temperature`` only scales
        the verifier distribution; non-positive values keep strict argmax.
        """
        temp = req.temperature
        if temp is None or temp <= 0:
            return draft == best

        probs = mx.softmax(logits / temp, axis=-1)
        p_draft = float(probs[draft])
        p_max = max(float(probs[best]), 1e-12)

        if not self._passes_top_k(probs, draft, req.top_k):
            return False
        if not self._passes_top_p(probs, draft, req.top_p):
            return False
        return random.random() < min(1.0, p_draft / p_max)

    @staticmethod
    def _passes_top_k(probs, draft: int, top_k: int | None) -> bool:
        if top_k is None or top_k <= 0:
            return True
        top = mx.topk(probs, min(top_k, int(probs.shape[-1])))
        return float(probs[draft]) >= float(top[-1])

    @staticmethod
    def _passes_top_p(probs, draft: int, top_p: float | None) -> bool:
        if top_p is None or top_p <= 0 or top_p >= 1:
            return True
        order = mx.argsort(-probs)
        sorted_probs = probs[order]
        cumsum = mx.cumsum(sorted_probs)
        rank = int(mx.argmax(order == draft))
        return rank == 0 or float(cumsum[rank - 1]) < top_p

    def _log_output(self, req: Req, toks: list[int]) -> None:
        if self.output_log_dir is None or self.output_decode is None:
            return
        try:
            self.output_log_dir.mkdir(parents=True, exist_ok=True)
            text_path = self.output_log_dir / f"req-{req.rid}.output.log"
            if not req.output_log_started:
                text_path.write_text("", encoding="utf-8")
                req.output_log_started = True

            raw = self.output_decode(req.out)
            delta = raw[req.output_log_chars:]
            if delta:
                with text_path.open("a", encoding="utf-8") as f:
                    f.write(delta)
                req.output_log_chars = len(raw)
        except Exception:
            pass

    @staticmethod
    def _acceptance_rates(req: Req) -> list[float]:
        trials = req.accept_trials_by_depth
        return [
            round(count / trials[index], 3) if index < len(trials) and trials[index] else 0.0
            for index, count in enumerate(req.accept_counts)
        ]

    def _reset_dynamic_depth(self, *, restart_at_initial: bool) -> None:
        if self.depth_controller is None:
            return
        self.depth_controller.reset(restart_at_initial=restart_at_initial)
        # Adaptive-verify restarts at its warm-start width, not the full block,
        # so a batch composition change doesn't reintroduce the slow descent.
        if restart_at_initial and self._adaptive_verify_start is not None:
            self.depth_controller.current = self._adaptive_verify_start
        self.k = self.depth_controller.current

    def _keep(self, keep: list[int]) -> None:
        """Retain only the given row indices in the live batch, dropping the
        rest from every parallel structure (state cache, draft cache, primary,
        hidden, rows). Empty keep clears the batch."""
        if keep:
            self.eng.filter(self.state, keep)
            if self.dr is not None:
                self.dr.filter_cache(self.dcache, keep)
            self.primary = self.primary[mx.array(keep)]
            self.h = self.h[mx.array(keep)]
            if self.ctx is not None:
                self.ctx = self.dr.filter_context(self.ctx, keep)
            self.rows = [self.rows[i] for i in keep]
            self._reset_dynamic_depth(restart_at_initial=False)
        else:
            self.state = self.h = self.primary = None
            self.ctx = None
            self.rows = []
            self.dcache = self.dr.make_cache() if self.dr is not None else None
            self._reset_dynamic_depth(restart_at_initial=True)

    def drop(self, rids) -> None:
        """Remove rows for the given request ids (client disconnected)."""
        rids = set(rids)
        self._log(f"DROP {list(rids)}")
        self._keep([i for i, r in enumerate(self.rows) if r.rid not in rids])
        self.prefix_cache.prune_unreferenced()

    def cancel(self, rids) -> None:
        """Notify L3 that request ids were cancelled upstream."""
        live = self.live_rids() & set(rids)
        if live:
            self.drop(live)
        else:
            self.prefix_cache.prune_unreferenced()
