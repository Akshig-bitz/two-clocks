"""Optimized engine for "Drafts on Two Clocks".

Every mechanism here is built so that the committed tokens stay identical to the oracle
(each request alone, batch 1, 128-token prefill chunks, greedy argmax).

1. Exact batched decode (`decode_mode="exact"`; ablation: `"single"`).
   One pass advances every running request.  Measured on the T4: a normal batched matrix
   product rounds a row differently than the same row alone, so plain batching is NOT exact.
   A batched product of 1-row matrices (`torch.bmm` with the weight shared) IS exact for the
   five large linear layers (q, o, gate, up, down), so they use it; k_proj and v_proj and the
   vocabulary projection (lm_head), which were not exact that way, run one row at a time, and
   RMSNorm takes its one sum (the mean of squares) row by row.  RMSNorm, rotary embeddings, residual adds and attention were verified
   to be exact when batched / are computed per request.  At warm-up the engine compares a
   batched step with one-request-at-a-time bit for bit and falls back to one request per
   pass if anything differs.  (`decode_mode="batched"` keeps the faster, inexact variant for
   comparison only.)
2. Layer-split prefill.  A 128-token chunk is a pass through 28 decoder layers.  The engine
   may run only some of those layers in one step and continue in a later step.  The same
   operations run on the same shapes, so the result is bit-identical; only *when* changes.
3. Time-budget scheduler.  The engine measures how long decode steps and prefill layers
   take and fills each step with as many prefill layers as fit into
   `gap_factor x (decode time)`, but never less than `min_step_ms` in total, so prefill is not
   starved while only a few requests are decoding (and, if set, never more than `max_step_ms`).
   With `plan_next=1` the prefill budget is planned against the *next* decode pass, which is what
   ends the gap a stream sees: budget = target - est_decode(writers next step), and each prompt
   that finishes during the prefill (and so joins the next pass) uses up the extra decode time it
   adds.  With `finish_ms` > 0, a prompt whose last chunk would need at most that much more than the
   budget is finished in the same step, so its first token is not pushed to the next step.
   With nothing decoding it prefills for up to `idle_ms`.
   Prefill is served in arrival order.
4. Prefix reuse (`prefix_cache=1`).  Attention state at every 128-token boundary and the
   first token of each complete prompt are remembered; a later request with the same leading
   blocks copies them instead of recomputing.  Only inputs seen in the current replay are used.
5. Preallocated attention memory.  Each request gets one KV buffer for its whole life
   (prompt + output length is known at admission), so a decode step never re-allocates or
   copies the growing history.
6. Spike removal.  One-time warm-up of every batch size and chunk length on synthetic tokens;
   Python's garbage collector is paused inside `step`.

`FastQwen` mirrors transformers' Qwen2 forward op-for-op (same modules, same SDPA arguments).
"""
from __future__ import annotations

import gc
import random
import time
from collections import OrderedDict, deque

import torch
import torch.nn.functional as F

PREFILL_CHUNK = 128
_WARM: dict = {}        # per process and model: measured costs and self-check result (no request data)


def _rotate_half(x):
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2:]
    return torch.cat((-x2, x1), dim=-1)


def _rope(q, k, cos, sin):
    cos, sin = cos.unsqueeze(1), sin.unsqueeze(1)
    return (q * cos) + (_rotate_half(q) * sin), (k * cos) + (_rotate_half(k) * sin)


def _repeat_kv(h, n):
    if n == 1:
        return h
    b, kvh, s, d = h.shape
    return h[:, :, None, :, :].expand(b, kvh, n, s, d).reshape(b, kvh * n, s, d)


def _sync(dev):
    if torch.device(dev).type == "cuda":
        torch.cuda.synchronize()


def _median(xs):
    xs = sorted(xs)
    return xs[len(xs) // 2]


# ---------------------------------------------------------------------------------------------
# KV memory
# ---------------------------------------------------------------------------------------------
class KV:
    """One request's attention memory, allocated once: [layers, K/V, 1, kv_heads, capacity, dim].
    K of layer l for the first L tokens is the view buf[l, 0, :, :, :L]."""
    __slots__ = ("buf", "cap")

    def __init__(self, fast, cap):
        self.cap = int(cap)
        self.buf = torch.empty((fast.n_layers, 2, 1, fast.kvh, self.cap, fast.D),
                               dtype=fast.dtype, device=fast.device)

    def append(self, layer, k, v, at):
        n = k.shape[2]
        self.buf[layer, 0, :, :, at:at + n].copy_(k)
        self.buf[layer, 1, :, :, at:at + n].copy_(v)
        return self.buf[layer, 0, :, :, :at + n], self.buf[layer, 1, :, :, :at + n]

    def copy_prefix(self, src, n):
        self.buf[:, :, :, :, :n].copy_(src.buf[:, :, :, :, :n])


# ---------------------------------------------------------------------------------------------
# model
# ---------------------------------------------------------------------------------------------
class PrefillJob:
    """one 128-token chunk of one request, possibly spread over several steps."""
    __slots__ = ("x", "cos", "sin", "past", "n", "layer", "mask")

    def __init__(self, past, n, mask):
        self.x = self.cos = self.sin = None
        self.past, self.n, self.layer, self.mask = past, n, 0, mask


class FastQwen:
    """Op-for-op re-implementation of Qwen2ForCausalLM.forward with per-request KV buffers."""

    def __init__(self, hf):
        inner = hf.model
        self.embed, self.norm, self.rotary = inner.embed_tokens, inner.norm, inner.rotary_emb
        self.layers, self.lm_head = list(inner.layers), hf.lm_head
        self.n_layers = len(self.layers)
        attn0 = self.layers[0].self_attn
        self.D, self.groups, self.scaling = attn0.head_dim, attn0.num_key_value_groups, attn0.scaling
        self.kvh = attn0.k_proj.out_features // self.D
        self.H = attn0.q_proj.out_features // self.D
        self.hidden = self.embed.weight.shape[1]
        self.dtype = self.embed.weight.dtype
        self.device = self.embed.weight.device

    def new_kv(self, cap):
        return KV(self, cap)

    # ---- shared pieces ---------------------------------------------------------------------
    @staticmethod
    def _lin(mod, x, exact):
        """linear layer.  exact=True and B>1: B one-row products in one call (bmm with the
        weight shared), which reproduces each row's batch-1 numbers on the T4."""
        B = x.shape[0]
        if not exact or B == 1:
            return mod(x)
        wt = mod.weight.t().unsqueeze(0).expand(B, -1, -1)
        if mod.bias is not None:
            return torch.baddbmm(mod.bias.view(1, 1, -1).expand(B, 1, -1), x, wt)
        return torch.bmm(x, wt)

    @staticmethod
    def _rows(mod, x, exact):
        """linear layer one row at a time (exact by definition).  Used for k_proj and v_proj:
        measured on the T4, their batched one-row products were NOT always exact."""
        if not exact or x.shape[0] == 1:
            return mod(x)
        return torch.cat([mod(x[i:i + 1]) for i in range(x.shape[0])], 0)

    NORM_GROUP = 3      # rows per mean-of-squares call; measured exact on the T4 for 1-3 rows

    def _norm(self, mod, x, exact):
        """RMSNorm exactly as transformers computes it.  exact=True and B>1: the one sum in it
        (the mean of squares) is taken for at most NORM_GROUP rows per call; measured on the T4,
        a mean over 4 or more rows is added up in a different order than over one row, while
        1-3 rows match.  Everything else is element by element."""
        B = x.shape[0]
        if not exact or B == 1:
            return mod(x)
        dt = x.dtype
        h = x.to(torch.float32)
        sq = h.pow(2)
        g = max(1, int(self.NORM_GROUP))
        var = torch.cat([sq[i:i + g].mean(-1, keepdim=True) for i in range(0, B, g)], 0)
        h = h * torch.rsqrt(var + mod.variance_epsilon)
        return mod.weight * h.to(dt)

    def _embed_rope(self, ids, pos):
        x = self.embed(ids)
        cos, sin = self.rotary(x, pos)
        return x, cos, sin

    def _pre(self, li, x, cos, sin, exact=False):
        at = self.layers[li].self_attn
        B, n = x.shape[0], x.shape[1]
        h = self._norm(self.layers[li].input_layernorm, x, exact)
        shape = (B, n, -1, self.D)
        q = self._lin(at.q_proj, h, exact).view(shape).transpose(1, 2)
        k = self._rows(at.k_proj, h, exact).view(shape).transpose(1, 2)
        v = self._rows(at.v_proj, h, exact).view(shape).transpose(1, 2)
        q, k = _rope(q, k, cos, sin)
        return q, k, v

    def _post(self, li, x, a, exact=False):
        """a: attention output in SDPA layout [B, heads, n, dim]."""
        layer = self.layers[li]
        B, n = x.shape[0], x.shape[1]
        a = a.transpose(1, 2).contiguous()
        res = x
        x = res + self._lin(layer.self_attn.o_proj, a.reshape(B, n, -1).contiguous(), exact)
        res = x
        h = self._norm(layer.post_attention_layernorm, x, exact)
        if not exact or B == 1:
            return res + layer.mlp(h)
        m = layer.mlp                                        # Qwen2MLP: down(act(gate(h)) * up(h))
        return res + self._lin(m.down_proj, m.act_fn(self._lin(m.gate_proj, h, True)) * self._lin(m.up_proj, h, True), True)

    def _head(self, x, exact=False):
        h = self._norm(self.norm, x, exact)
        if exact and x.shape[0] > 1:                         # lm_head one row at a time
            logits = torch.cat([self.lm_head(h[i:i + 1]) for i in range(x.shape[0])], 0)[:, 0, :]
        else:
            logits = self.lm_head(h)[:, 0, :]
        return logits, torch.argmax(logits, dim=-1)          # lowest index wins ties

    def _sdpa(self, q, K, V, past, mask=None):
        """the SDPA call transformers makes for one request (batch 1)."""
        n = q.shape[2]
        gqa = {"enable_gqa": True} if self.groups > 1 else {}
        if n == 1:                                          # decode: no mask
            return F.scaled_dot_product_attention(q, K, V, attn_mask=None, dropout_p=0.0,
                                                  scale=self.scaling, is_causal=False, **gqa)
        if past == 0:                                       # first chunk: is_causal
            return F.scaled_dot_product_attention(q, K, V, attn_mask=None, dropout_p=0.0,
                                                  scale=self.scaling, is_causal=True, **gqa)
        return F.scaled_dot_product_attention(q, _repeat_kv(K, self.groups), _repeat_kv(V, self.groups),
                                              attn_mask=mask, dropout_p=0.0,
                                              scale=self.scaling, is_causal=False)

    # ---- prefill, resumable layer by layer ---------------------------------------------
    @torch.inference_mode()
    def start_prefill(self, ids, past):
        n = len(ids)
        mask = None
        if n > 1 and past > 0:                              # explicit causal mask, as transformers builds it
            L = past + n
            mask = (torch.arange(L, device=self.device)[None, :]
                    <= (torch.arange(n, device=self.device)[:, None] + past)).view(1, 1, n, L)
        job = PrefillJob(past, n, mask)
        ids_t = torch.tensor([ids], device=self.device)
        pos = (torch.arange(n, device=self.device) + past).unsqueeze(0)
        job.x, job.cos, job.sin = self._embed_rope(ids_t, pos)
        return job

    @torch.inference_mode()
    def run_layers(self, kv, job, k):
        """run up to k more decoder layers of `job`; returns how many were run."""
        end = min(job.layer + k, self.n_layers)
        for li in range(job.layer, end):
            q, kk, v = self._pre(li, job.x, job.cos, job.sin)
            K, V = kv.append(li, kk, v, job.past)
            job.x = self._post(li, job.x, self._sdpa(q, K, V, job.past, job.mask))
        ran = end - job.layer
        job.layer = end
        return ran

    @torch.inference_mode()
    def finish_prefill(self, job):
        """logits of the last position (lm_head over all rows, like transformers)."""
        return self.lm_head(self.norm(job.x))[0, -1]

    def prefill(self, kv, ids, past, need_logits):
        job = self.start_prefill(ids, past)
        self.run_layers(kv, job, self.n_layers)
        return self.finish_prefill(job) if need_logits else None

    # ---- batched decode ---------------------------------------------------------------
    @torch.inference_mode()
    def decode(self, kvs, toks, pasts, exact=True, return_logits=False):
        """one token step for B requests at once -> LongTensor [B] of greedy next tokens.
        exact=True: exact batching (see `_lin`, `_head`); exact=False: plain batched products."""
        B = len(toks)
        x, cos, sin = self._embed_rope(torch.tensor([[t] for t in toks], device=self.device),
                                       torch.tensor(pasts, device=self.device).unsqueeze(1))
        for li in range(self.n_layers):
            q, k, v = self._pre(li, x, cos, sin, exact)
            outs = []
            if B == 1:
                K, V = kvs[0].append(li, k, v, pasts[0])
                outs.append(self._sdpa(q, K, V, pasts[0]))
            else:
                # store every request's new K and V with ONE call (plain copies, so exact),
                # instead of two calls per request
                dst = [kv.buf[li, 0, :, :, p:p + 1] for kv, p in zip(kvs, pasts)] + \
                      [kv.buf[li, 1, :, :, p:p + 1] for kv, p in zip(kvs, pasts)]
                src = [k[i:i + 1] for i in range(B)] + [v[i:i + 1] for i in range(B)]
                torch._foreach_copy_(dst, src)
                for i in range(B):                          # attention stays per request
                    kb = kvs[i].buf
                    outs.append(self._sdpa(q[i:i + 1], kb[li, 0, :, :, :pasts[i] + 1],
                                           kb[li, 1, :, :, :pasts[i] + 1], pasts[i]))
            x = self._post(li, x, outs[0] if B == 1 else torch.cat(outs, 0), exact)
        logits, tok = self._head(x, exact)
        return (tok, logits) if return_logits else tok


# ---------------------------------------------------------------------------------------------
# one-time warm-up: self-check of exact batching, costs
# ---------------------------------------------------------------------------------------------
def verify_exact_batching(fast, max_batch, rng, rounds=3):
    """compare an exact-batched decode step with each request decoded alone, bit for bit
    (logits and stored K/V), for every batch size 2..max_batch, on synthetic tokens."""
    vocab = fast.embed.weight.shape[0]
    rid = lambda: rng.randrange(min(1000, vocab // 2), vocab)        # noqa: E731
    for _ in range(rounds):
        lens = [rng.randrange(1, 400) for _ in range(max_batch)]
        base = []
        for L in lens:
            kv = fast.new_kv(L + 2)
            fast.prefill(kv, [rid() for _ in range(L)], 0, need_logits=False)
            base.append(kv)

        def clone(kv):
            c = fast.new_kv(kv.cap)
            c.buf.copy_(kv.buf)
            return c

        for B in range(2, max_batch + 1):
            toks = [rid() for _ in range(B)]
            kb = [clone(base[i]) for i in range(B)]
            _, lb = fast.decode(kb, toks, lens[:B], exact=True, return_logits=True)
            for i in range(B):
                one = clone(base[i])
                _, l1 = fast.decode([one], [toks[i]], [lens[i]], exact=True, return_logits=True)
                w = lens[i] + 1                 # compare only positions that were written:
                same_kv = torch.equal(kb[i].buf[..., :w, :], one.buf[..., :w, :])   # the rest is unused memory
                if not torch.equal(lb[i:i + 1], l1) or not same_kv:
                    return f"batch {B}, row {i} differs"
    return None


def warm_up(fast, max_batch=8, reps=3):
    """one-time, per process: verify exact batching, run every decode batch size and every
    prefill chunk length on synthetic tokens, and measure costs.  Uses no request data."""
    key = id(fast.lm_head.weight)
    if key in _WARM:
        return _WARM[key]
    dev, L = fast.device, fast.n_layers
    problem = verify_exact_batching(fast, max_batch, random.Random(1234))
    exact_ok = problem is None
    tok = 17
    base = []
    for _ in range(max_batch):
        kv = fast.new_kv(64 + 2 * reps + 4)
        fast.prefill(kv, [tok] * 64, 0, need_logits=False)
        base.append(kv)

    decode_ms = {}
    for B in range(1, max_batch + 1):
        ts = []
        for r in range(reps + 1):
            _sync(dev)
            t0 = time.perf_counter()
            fast.decode(base[:B], [tok] * B, [64 + r] * B, exact=True).tolist()
            ts.append((time.perf_counter() - t0) * 1e3)
        decode_ms[B] = _median(ts[1:])

    def layer_ms(n, past):
        ts = []
        for _ in range(reps + 1):
            kv = fast.new_kv(past + n)
            if past:
                kv.copy_prefix(base[0], past)
            _sync(dev)
            t0 = time.perf_counter()
            fast.prefill(kv, [tok] * n, past, need_logits=True)
            _sync(dev)
            ts.append((time.perf_counter() - t0) * 1e3 / L)
        return _median(ts[1:])

    full = max(layer_ms(PREFILL_CHUNK, 0), layer_ms(PREFILL_CHUNK, 64))
    part = layer_ms(32, 64)
    for n in range(1, PREFILL_CHUNK):                       # touch every chunk length once
        for past in (0, 64):
            kv = fast.new_kv(past + n)
            if past:
                kv.copy_prefix(base[0], past)
            fast.prefill(kv, [tok] * n, past, need_logits=True)
    _sync(dev)
    _WARM[key] = dict(decode_ms=decode_ms, layer_ms_full=full, layer_ms_part=part,
                      exact_batching="verified" if exact_ok else "failed self-check: " + problem)
    return _WARM[key]


# ---------------------------------------------------------------------------------------------
# engine
# ---------------------------------------------------------------------------------------------
class _Req:
    __slots__ = ("rid", "prompt", "n_out", "kv", "pos", "emitted", "last", "done", "job")

    def __init__(self, a, kv):
        self.rid, self.prompt, self.n_out = a["request_id"], list(a["prompt_ids"]), int(a["output_tokens"])
        self.kv, self.pos, self.emitted, self.last, self.done, self.job = kv, 0, 0, None, False, None

    @property
    def prefilling(self):
        return self.pos < len(self.prompt) or self.job is not None

    @property
    def length(self):                       # tokens currently held in the KV buffer
        return len(self.prompt) + max(self.emitted - 1, 0)


class OptimizedEngine:
    def __init__(self, context, decode_mode="exact", gap_factor=1.25, idle_ms=80.0, min_step_ms=130.0,
                 max_step_ms=0.0, plan_next=0, finish_ms=0.0,
                 chunk=PREFILL_CHUNK, prefix_cache=1, cache_tokens=32768, prewarm=1,
                 record_trace=1):
        assert decode_mode in ("exact", "batched", "single")
        self.fast = FastQwen(context.target)
        self.dev = context.device
        self.max_active = int(context.max_active)
        self.decode_mode, self.chunk = decode_mode, int(chunk)
        self.gap_factor, self.idle_ms = float(gap_factor), float(idle_ms)
        self.min_step_ms = float(min_step_ms)
        self.max_step_ms, self.plan_next = float(max_step_ms), bool(int(plan_next))
        self.finish_ms = float(finish_ms)
        costs = warm_up(self.fast, self.max_active) if int(prewarm) else None
        self.decode_ms = dict(costs["decode_ms"]) if costs else {}
        self.layer_ms = {"full": costs["layer_ms_full"] if costs else 1.0,
                         "part": costs["layer_ms_part"] if costs else 0.5}
        self.exact_status = costs["exact_batching"] if costs else "not checked"
        if decode_mode == "exact" and costs and not self.exact_status == "verified":
            self.decode_mode = "single"             # never risk a wrong token: one request per pass
        self.waiting: deque[_Req] = deque()
        self.active: list[_Req] = []
        self.prefix_on, self.cache_cap = bool(int(prefix_cache)), int(cache_tokens)
        self.cache: OrderedDict = OrderedDict()     # (kind, tokens) -> (KV, length[, token])
        self.held: dict = {}                        # id(KV) -> [capacity, references]
        self.cached_tokens = 0
        self.trace = [] if int(record_trace) else None
        self.t0 = None
        self.counters = dict(steps=0, decode_rounds=0, decode_rows=0, decode_forwards=0,
                             max_decode_batch=0, prefill_chunks=0, prefill_layers=0,
                             split_chunks=0, prefix_hits=0, full_hits=0, reused_tokens=0,
                             max_step_ms=0.0, decode_mode=self.decode_mode,
                             exact_batching=self.exact_status)
        gc.collect()

    # ---- cost model -----------------------------------------------------------------------
    def _est_decode(self, B):
        if B in self.decode_ms:
            return self.decode_ms[B]
        return max(self.decode_ms.values()) if self.decode_ms else 1.0

    def _est_layer(self, n):
        return self.layer_ms["full" if n > PREFILL_CHUNK // 2 else "part"]

    @staticmethod
    def _ema(old, new, a=0.3):
        return (1 - a) * old + a * new

    # ---- prefix reuse ------------------------------------------------------------------
    def _remember(self, kind, tokens, kv, length, tok=None):
        key = (kind, tokens)
        if key in self.cache:
            self.cache.move_to_end(key)
            return
        self.cache[key] = (kv, length, tok)
        h = self.held.setdefault(id(kv), [kv.cap, 0])
        if h[1] == 0:
            self.cached_tokens += h[0]
        h[1] += 1
        while self.cached_tokens > self.cache_cap and len(self.cache) > 1:
            _, (old, _, _) = self.cache.popitem(last=False)
            h = self.held[id(old)]
            h[1] -= 1
            if h[1] == 0:
                self.cached_tokens -= h[0]
                del self.held[id(old)]

    def _try_reuse(self, r, emit):
        """adopt cached state for r (only between chunks). True if r's prefill is complete."""
        if not self.prefix_on or r.job is not None:
            return False
        n = len(r.prompt)
        hit = self.cache.get(("f", tuple(r.prompt)))
        if hit is not None:                                   # identical prompt seen before
            src, length, tok = hit
            self.counters["full_hits"] += 1
            self.counters["reused_tokens"] += n - r.pos
            r.kv.copy_prefix(src, length)
            r.pos = n
            self._commit(r, tok, emit)
            return True
        for m in range((n - 1) // self.chunk, r.pos // self.chunk, -1):   # keep last chunk: need logits
            hit = self.cache.get(("p", tuple(r.prompt[:m * self.chunk])))
            if hit is not None:
                src, length, _ = hit
                self.counters["prefix_hits"] += 1
                self.counters["reused_tokens"] += m * self.chunk - r.pos
                r.kv.copy_prefix(src, length)
                r.pos = m * self.chunk
                break
        return False

    # ---- commit / decode / prefill --------------------------------------------------------
    def _commit(self, r, tok, emit):
        emit(r.rid, int(tok))
        r.emitted += 1
        r.last = int(tok)
        if r.emitted >= r.n_out:
            r.done, r.kv = True, None

    def _decode_round(self, emit):
        dec = [r for r in self.active if not r.prefilling and not r.done]
        if not dec:
            return 0, 0.0
        groups = [[r] for r in dec] if self.decode_mode == "single" else [dec]
        t0 = time.perf_counter()
        for g in groups:
            ts = time.perf_counter()
            toks = self.fast.decode([r.kv for r in g], [r.last for r in g], [r.length for r in g],
                                    exact=self.decode_mode != "batched")
            toks = toks.tolist()                       # one host sync per forward
            B, dt = len(g), (time.perf_counter() - ts) * 1e3
            self.decode_ms[B] = self._ema(self.decode_ms.get(B, dt), dt)
            self.counters["decode_forwards"] += 1
            self.counters["max_decode_batch"] = max(self.counters["max_decode_batch"], B)
            for r, t in zip(g, toks):
                self._commit(r, t, emit)
        self.counters["decode_rounds"] += 1
        self.counters["decode_rows"] += len(dec)
        return len(dec), (time.perf_counter() - t0) * 1e3

    def _next_prefill(self, emit):
        """oldest request that still needs prefill work (serving prefix hits on the way)."""
        for r in self.active:
            if r.done or not r.prefilling:
                continue
            if r.job is None and self._try_reuse(r, emit):
                continue
            if r.prefilling:
                return r
        return None

    def _prefill(self, budget_ms, emit, n_next=None):
        """spend about budget_ms on prefill layers; at least one layer if any prefill exists."""
        spent, layers = 0.0, 0
        while True:
            r = self._next_prefill(emit)
            if r is None:
                break
            if r.job is None:
                piece = r.prompt[r.pos:r.pos + self.chunk]
                r.job = self.fast.start_prefill(piece, r.pos)
                r.pos += len(piece)
            job = r.job
            per = self._est_layer(job.n)
            k = job_left = self.fast.n_layers - job.layer
            if layers > 0 or budget_ms < per * job_left:     # does not fit completely
                room = max(budget_ms - spent, 0.0)
                if self.finish_ms > 0 and r.pos >= len(r.prompt) and per * job_left <= room + self.finish_ms:
                    k = job_left        # last chunk of this prompt nearly fits: finish it now, so its
                                        # first token comes this step instead of next (step may run
                                        # over the budget by at most finish_ms)
                else:
                    k = int(room // per)
                    if layers == 0:
                        k = max(k, 1)                         # always make progress
                    k = min(k, job_left)
            if k <= 0:
                break
            ts = time.perf_counter()
            first_part = job.layer == 0
            self.fast.run_layers(r.kv, job, k)
            done = job.layer == self.fast.n_layers
            tok = None
            if done:
                final = r.pos >= len(r.prompt)
                if final:
                    tok = int(torch.argmax(self.fast.finish_prefill(job)).item())
                else:
                    _sync(self.dev)
                if not first_part:
                    self.counters["split_chunks"] += 1
                r.job = None
                self.counters["prefill_chunks"] += 1
                if self.prefix_on:
                    if r.pos % self.chunk == 0:
                        self._remember("p", tuple(r.prompt[:r.pos]), r.kv, r.pos)
                    if final:
                        self._remember("f", tuple(r.prompt), r.kv, r.pos, tok)
                if final:
                    self._commit(r, tok, emit)
                    if n_next is not None and n_next < self.max_active:
                        # this request joins the next decode pass and makes it longer
                        budget_ms -= self._est_decode(n_next + 1) - (self._est_decode(n_next) if n_next else 0.0)
                        n_next += 1
            else:
                _sync(self.dev)
            dt = (time.perf_counter() - ts) * 1e3
            key = "full" if job.n > PREFILL_CHUNK // 2 else "part"
            self.layer_ms[key] = self._ema(self.layer_ms[key], dt / k)
            spent += dt
            layers += k
            self.counters["prefill_layers"] += k
            if spent >= budget_ms:
                break
        return layers, spent

    def step(self, arrivals, emit) -> None:
        gc_on = gc.isenabled()
        gc.disable()
        try:
            t_step = time.perf_counter()
            if self.t0 is None:
                self.t0 = t_step
            self.counters["steps"] += 1
            for a in arrivals:
                cap = len(a["prompt_ids"]) + int(a["output_tokens"])
                self.waiting.append(_Req(a, self.fast.new_kv(cap)))
            while self.waiting and len(self.active) < self.max_active:
                self.active.append(self.waiting.popleft())

            n_dec, dec_ms = self._decode_round(emit)            # 1) every decoding request
            if n_dec:                                           # 2) prefill within the gap budget
                single = self.decode_mode == "single"
                target = self.gap_factor * self._est_decode(1 if single else n_dec) * (n_dec if single else 1)
                target = max(target, self.min_step_ms)
                if self.max_step_ms > 0:
                    target = min(target, self.max_step_ms)
                if self.plan_next and not single:
                    n_next = sum(1 for r in self.active if not r.done and not r.prefilling)
                    budget = max(target - (self._est_decode(n_next) if n_next else 0.0), 0.0)
                else:
                    n_next = None
                    budget = max(target - dec_ms, 0.0)
            else:
                budget, n_next = self.idle_ms, None
            layers, pre_ms = self._prefill(budget, emit, n_next)
            self.active = [r for r in self.active if not r.done]
            step_ms = (time.perf_counter() - t_step) * 1e3
            self.counters["max_step_ms"] = max(self.counters["max_step_ms"], step_ms)
            if self.trace is not None:
                self.trace.append(((t_step - self.t0) * 1e3, n_dec, round(dec_ms, 3),
                                   layers, round(pre_ms, 3), round(step_ms, 3)))
        finally:
            if gc_on:
                gc.enable()
