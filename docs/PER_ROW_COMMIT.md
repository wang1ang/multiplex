# Per-row (ragged) commit bypass — status & handoff

Status: **experimental, half-wired, off by default.** Safe to leave in the tree;
does not affect the default decode path. Not yet useful on the flagship model.
Written 2026-08-12.

## What it is

An opt-in alternative to the scheduler's **take-min** commit. Today `step()`
commits `min(accs)+1` tokens for *every* row in the live batch:

```python
m = min(accs)
toks = draft_ids[i][:m] + [int(trunk_pred[i, m])]   # every row capped at m+1
```

So if row A accepted 5 drafts and row B accepted 1, both commit only 1: A's 4
extra verified tokens are trimmed and re-drafted next round. A high-acceptance
request is throttled to the batch's slowest and its verified work is discarded.

The bypass lets each row commit **its own** accepted depth:

```python
commit_counts = list(accs) if use_per_row else [m] * B   # A commits 5, B commits 1
```

## Switch

- Env: `MULTIPLEX_PER_ROW_COMMIT=1` (accepts anything except `0`/empty/`false`).
- Constructor: `Scheduler(..., per_row_commit=True)` (explicit arg wins over env).
- Default (`0` / unset): `commit_counts = [m]*B` — **byte-identical** to the
  previous take-min path. Unit tests (23) pass unchanged with it off.

## What was implemented (commit `65f4ff2`, `multiplex/kernel/scheduler.py`)

- `_commit_per_row(...)`: decomposes the batch into single-row states with the
  existing `engine.extract_row` (the same primitive `merge_ready` uses), trims
  each row's committed KV to its own `accs[i]+1`, advances each row's draft
  cache / hidden / bonus token per row, then `engine.merge_states(...)` re-pads
  the ragged rows back into one batch via `BatchKVCache` left-padding.
- `_finish_step(...)`: the shared step tail (telemetry, dynamic-depth
  observation, session-block capture, finished-row eviction), factored out so
  take-min and per-row reuse it.
- `use_per_row` gate in `step()` — see limitations.

## Why it is a half-measure (three gaps)

1. **Does not engage on Qwen3.5/3.6 (the flagship).** These trunks are hybrid
   SSM (GatedDelta) + attention. SSM recurrent state cannot be rolled back
   per-row (it is a sequential recurrence; you cannot mask/trim one row's tail
   like KV). Per-row SSM rollback would need per-row rewind+replay = B separate
   single-row forwards, which defeats batching. So the gate excludes SSM and
   rotating-KV trunks and **falls back to take-min** (logs once). On Qwen3.5/3.6
   every step has SSM layers → per-row **never runs**. The switch is inert there.

   Gate (only runs when all true):
   ```python
   self.per_row_commit and k != 0 and B > 1
   and min(accs) != max(accs)                       # rows actually diverge
   and not eng.has_rotating_cache(state)            # not sliding-window (Gemma)
   and not (snap is not None and any(s is not None for s in snap))  # not SSM
   ```

2. **Alignment uses the expensive per-round re-merge.** `_commit_per_row` does
   `extract_row → trim → merge_states` **every round**. `merge_states`
   physically allocates a fresh `[B, H, max_len, D]` tensor and copies every
   row's KV into it (left-padded). For long context / large batch this copy can
   rival the forward. It is *not* the cheap "append-in-place via per-row offset"
   design. Chosen deliberately: reuses tested primitives, small diff, no
   `BatchKVCache` internals touched (kept clear of the dflash agent's area), and
   is fine for *measuring* the alignment cost. `BatchKVCache` currently shares a
   single `_idx` (end pointer) across rows, so it has no native per-row end
   length — an offset-based ragged design would need to change that.

3. **No real-model validation.** No weights on the dev machine; unit tests only
   cover "default path unchanged when off". The per-row path's correctness and
   speedup are **unverified on a real model**.

## What "finishing" it requires

- **Per-row SSM rollback + replay** so it engages on Qwen3.5/3.6. This is the
  crux — if SSM per-row replay is infeasible/too costly, the whole path is not
  worth pursuing and `65f4ff2` should be reverted. **Evaluate this first.**
- **Offset-based in-place alignment** (append via per-row `left_padding`,
  physical copy only on join/leave/grow) to remove the per-round re-merge. Needs
  `BatchKVCache` to support per-row end lengths, not a shared `_idx`.
- **Real-model gates**: batch-equivalence / exactness check that per-row output
  matches take-min output, plus a concurrent heterogeneous-acceptance benchmark
  (mix a high-accept and a low-accept request) measuring per-request tok/s and
  KV re-copy cost.

## Recommendation

- Low-risk to leave as-is (default off, harmless).
- Before investing more, **evaluate per-row SSM rollback+replay feasibility**.
  It is the gate on everything else; if it does not pass, revert `65f4ff2` and
  keep only the take-min path.
- If it does pass: (1) SSM replay, (2) offset alignment, (3) validation, in
  that order.

## The truly correct design (read this before touching it again)

The half-measure above is "correct output, wrong performance, wrong coverage."
Here is what a *right* per-row commit looks like end to end, and why each piece
is needed. Three independent problems: (A) ragged length bookkeeping, (B) KV
alignment cost, (C) SSM/recurrent rollback. Solve all three or don't ship it.

### The core invariant

After a verify forward of width `k+1`, every row's cache physically holds `k+1`
new positions. Row `i` should *keep* `accs[i]+1` of them and *forget* the rest.
"Forget" must be exact for correctness: the kept state has to be bit-identical to
what a clean forward of just the committed tokens would have produced. KV allows
this by pointer trim (drop the tail). SSM does **not** — that is the whole
difficulty.

### (A) Ragged lengths — represent, don't re-pack

Wrong (what the half-measure does): every round, extract each row, trim, and
`merge_states` into a fresh `[B,H,max_len,D]` tensor. That is a full KV copy per
token.

Right: keep one persistent batched buffer and let rows have **different valid
lengths inside it**, tracked by per-row offsets. New tokens are written in place
at each row's own next slot. No re-pack per round. You only pay a real copy on
composition change (row joins, row leaves, or the buffer must grow).

What this needs from the cache object: `BatchKVCache` today has per-row
`left_padding` (per-row *start*) but a single shared `_idx` (one *end* for all
rows). Per-row commit needs a **per-row end** too. Two ways:

- Right-align rows and reuse `left_padding` as the only per-row var: allocate
  `max_len`, keep every row flush to the right edge, and encode "row i has L_i
  valid tokens" as `left_padding[i] = max_len - L_i`. Appending a token to a
  shorter row means it stays left-padded; the write index is still shared but
  each row masks its own pad. Attention already honors `left_padding` in the
  mask, so ragged reads are correct. The cost is wasted attention FLOPs over the
  padding span (bounded by the max length spread — cap it, see below).
- Or add a per-row `_end`/valid-length array to `BatchKVCache` and teach the
  attention mask + `update_and_fetch` + `trim`/`filter`/`extract`/`merge` to use
  it. More invasive, but no right-alignment gymnastics.

Either way: **the every-round `merge_states` must go.** Physical copies happen
only at join/leave/grow.

### (B) Bounding the alignment waste

Ragged attention computes over `max_len` (including each row's pad). If a fast
row runs far ahead of a slow row, the spread — and the wasted FLOPs and wasted
KV memory — grows without bound. Cap it: don't let a row lead the batch by more
than a small window; when it would exceed the cap, either stop drafting it that
round (let the others catch up) or evict it to finish solo. This is exactly what
MTPLX's cohort "width sealing" is for. Attention is not the decode bottleneck
(weights/MLP are), so a small bounded spread costs little; an unbounded one does
not.

### (C) SSM / recurrent rollback — the crux

KV: `trim(n)` drops the last `n` positions, exact. Done.

SSM (GatedDelta / ArraysCache): the recurrent state after the forward already
folded in all `k+1` steps for every row. There is no "drop the tail" — the state
is a running summary, not an appendable log. To commit only `accs[i]+1` you must
rewind and replay:

1. Before the round, snapshot the SSM state (already done: `snapshot_ssm`).
2. After deciding per-row acceptance, restore the pre-round SSM state
   (`restore_ssm`).
3. Replay each row's committed prefix (`primary_i` + its `accs[i]` accepted
   drafts) through the SSM layers so the state advances by exactly the committed
   count.

The take-min path does exactly this **once, for a shared width `m`**, in one
batched forward (`commit_in` is `[B, m+1]`). Per-row breaks because the replay
widths differ per row (`accs[i]+1`), and an SSM cannot be replayed at ragged
widths in a single batched recurrence — the recurrence is sequential and every
lane must step together.

Three ways out, in rough order of effort/pay-off:

- **Padded batched replay.** Replay all rows at width `max(accs)+1` in one
  batched forward, but for a row that committed fewer, feed pad tokens for the
  extra steps and **discard the SSM contribution of those pad steps.** This is
  the hard part: an SSM's state after step `t` depends on all prior steps, so
  you cannot simply mask out the last few. You would need the recurrence to
  support a per-lane "stop advancing at step s_i" (a per-lane valid length that
  freezes state after its committed prefix). If GatedDelta's MLX kernel can take
  a per-lane step count / write mask, this is one batched forward and is the
  right answer. If it cannot, this option is out without a kernel change.
- **Group by committed width.** Bucket rows by `accs[i]` and do one batched
  replay per distinct width (e.g. rows that committed 1, rows that committed 3,
  ...). At most `k` small batched forwards instead of B. Correct with today's
  kernels; cost scales with how many distinct depths appear.
- **Per-row solo replay.** One single-row forward per row. Correct, trivial,
  but B forwards — usually worse than take-min. Only sensible as a fallback for
  the rare divergent round.

Until one of these lands, the honest gate is what the half-measure has: **skip
per-row on SSM trunks.** On Qwen3.5/3.6 that means skip always.

### Correct `step()` flow (target)

```
draft k per row (batched)
snapshot SSM
verify forward width k+1 (batched)          # shared, this is the batching win
per-row accept -> accs[i]
if not per_row (or gated off): take-min as today
else:
    # KV: per-row keep accs[i]+1 via per-row end/offset, IN PLACE (no re-merge)
    # SSM: restore pre-round state, then replay committed prefixes
    #      via padded-batched OR width-grouped replay (see C)
    # draft cache: same per-row treatment (trim to base+1, append accs[i])
    # emit accs[i]+1 tokens per row
    # cap the max length spread (see B); evict/leave rows that finish
_finish_step(...)   # telemetry, dynamic depth, session capture, eviction
```

### Decision gate for "is it worth it at all"

1. Can GatedDelta's MLX recurrence take a **per-lane valid length / write mask**
   (freeze a lane's state after step `s_i`)? If yes -> padded batched replay is
   feasible -> the whole path is worth building. If no -> width-grouped replay
   is the ceiling (bounded extra forwards); measure whether its cost beats
   take-min's throttle loss on a real heterogeneous batch before committing.
2. Only after (1) is a yes/acceptable: do offset alignment (B) and drop the
   per-round `merge_states`.
3. Validate: per-row output == take-min output (exactness gate), then the
   heterogeneous-acceptance throughput benchmark.

If (1) is a hard no and width-grouped replay does not beat take-min: **revert
`65f4ff2`** and keep only take-min. Do not leave a path that can never engage.

## Related work in the tree

- `73...` era take-min logic: `multiplex/kernel/scheduler.py::step()`.
- Ragged merge primitives: `engine.py::extract_row`, `merge_states`,
  `_merge_layer` (already left-pads).
- DFlash speculative decoding (separate agent, commit `c7f6a89`):
  `multiplex/kernel/dflash.py`, `docs/DFLASH.md` — single-sequence today,
  "Batched-scheduler wiring deferred". If DFlash later wires into the batched
  scheduler, it will touch the same `step()` commit region — coordinate.
