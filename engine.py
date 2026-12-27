"""Optimized engine for "Drafts on Two Clocks".

Every mechanism here is built so that the committed tokens stay identical to the oracle
(each request alone, batch 1, 128-token prefill chunks, greedy argmax).

1. Exact batched decode (`decode_mode="exact"`; ablation: `"single"`).
   One pass advances every running request.  Measured on the T4: a normal batched matrix
   product rounds a row differently than the same row alone, so plain batching is NOT exact.
   A batched product of 1-row matrices (`torch.bmm` with the weight shared) IS exact for the
   five large linear layers (q, o, gate, up, down), so they use it.  k_proj and v_proj were not
   exact that way, so they run one row at a time.  RMSNorm takes its one sum (the mean of
   squares) over at most 3 rows per call, which was exact.  Rotary embeddings, activations and
   residual adds are element by element, and attention is computed per request.  At warm-up the
   engine compares a batched step with one-request-at-a-time bit for bit and falls back to one
   request per pass if anything differs.  (`decode_mode="batched"` keeps the faster, inexact
   variant for comparison only.)
2. Quick vocabulary projection (`fast_head=1`), part of batched decode.  The last product, hidden
   state times vocabulary matrix, is not exact when batched either, and one row at a time it
   took 19 of 133 ms for 8 requests.  Only its best token is needed, so one ordinary batched
   product scores all rows.  Batched and one-row scores differ by at most 0.016 on the T4; if the
   best token leads by more than `head_margin` = 0.25, rounding cannot change the winner.  Any
   closer row is computed again alone, exactly like the oracle.
3. Fewer GPU launches.  A decode step for one request spends more time launching operations than
   computing them.  `FastQwen` does the same arithmetic as transformers' Qwen2 with fewer GPU
   operations per layer: q and k are rotated together, and views of the attention memory are
   made once per request.  Bit-identical to transformers (tests/bit_identical.py).
4. Layer-split prefill.  A 128-token chunk is a pass through 28 decoder layers.  The engine
   may run only some of those layers in one step and continue in a later step.  The same
   operations run on the same shapes, so the result is bit-identical; only *when* changes.
5. Time-budget scheduler.  The engine measures how long decode steps and prefill layers
   take and fills each step with as many prefill layers as fit into
   `gap_factor x (decode time)`, but never less than `min_step_ms` in total, so prefill is not
   starved while only a few requests are decoding.  With nothing decoding it prefills for up to
   `idle_ms`.  Prefill is served in arrival order.
6. Prefix reuse (`prefix_cache=1`).  Attention state at every 128-token boundary and the
   first token of each complete prompt are remembered; a later request with the same leading
   blocks copies them instead of recomputing.  Only inputs seen in the current replay are used.
7. Preallocated attention memory.  Each request gets one KV buffer for its whole life
   (prompt + output length is known at admission), so a decode step never re-allocates or
   copies the growing history.
8. Spike removal.  One-time warm-up of every batch size and chunk length on synthetic tokens;
   Python's garbage collector is paused inside `step`.

Options that were tried on the T4 and are switched off:
- `slice_kb`: cut the large weight matrices into slices that fit the GPU's 4 MB cache, so the
  requests of a batch share one read.  Exact, and the MLP products got 30-40% faster, but the
  extra launches made a whole pass slower for 4-6 requests and only 5-7% faster for 7-8
  (results/decode_costs.txt).
- `plan_next`, `max_step_ms`: plan the prefill budget against the *next* decode pass, which is what
  ends the gap a stream sees, with a cap on the step length.
- `finish_ms`: let a step run over its budget by this much to finish a prompt's last chunk.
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
_SLICES: dict = {}      # per process and model: views of the fixed weights (see `_weight_slices`)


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
    k[l] and v[l] are ready-made views of layer l, so a step only cuts them to the current length."""
    __slots__ = ("buf", "cap", "k", "v")

    def __init__(self, fast, cap):
        self.cap = int(cap)
        self.buf = torch.empty((fast.n_layers, 2, 1, fast.kvh, self.cap, fast.D),
                               dtype=fast.dtype, device=fast.device)
        self.k, self.v = self.buf[:, 0].unbind(0), self.buf[:, 1].unbind(0)

    def append(self, layer, k, v, at):
        """store K and V of the tokens from position `at` on; returns K and V of all tokens so far"""
        n, K, V = k.shape[2], self.k[layer], self.v[layer]
        torch._foreach_copy_([K.narrow(2, at, n), V.narrow(2, at, n)], [k, v])
        return K.narrow(2, 0, at + n), V.narrow(2, 0, at + n)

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


class _Layer:
    """weights of one decoder layer: (weight, bias) of each linear layer, (weight, eps) of each norm"""

    def __init__(self, layer):
        at, mlp = layer.self_attn, layer.mlp
        self.q, self.k, self.v, self.o = [(m.weight, m.bias) for m in (at.q_proj, at.k_proj, at.v_proj, at.o_proj)]
        self.gate, self.up, self.down = [(m.weight, m.bias) for m in (mlp.gate_proj, mlp.up_proj, mlp.down_proj)]
        self.norm1, self.norm2 = [(m.weight, m.variance_epsilon)
                                  for m in (layer.input_layernorm, layer.post_attention_layernorm)]
        self.act = mlp.act_fn


class FastQwen:
    """Qwen2ForCausalLM.forward with per-request KV buffers and fewer GPU launches per layer.
    It does the same arithmetic on the same shapes, so its numbers equal transformers' bit for bit
    (tests/bit_identical.py).  What it leaves out are extra launches: q and k are rotated
    together, and views of the KV buffers are made once per request instead of in every step."""

    def __init__(self, hf):
        inner = hf.model
        self.embed, self.norm, self.rotary = inner.embed_tokens, inner.norm, inner.rotary_emb
        self.last_norm = (inner.norm.weight, inner.norm.variance_epsilon)
        self.lm_head = hf.lm_head
        self.layers = [_Layer(layer) for layer in inner.layers]
        self.n_layers = len(self.layers)
        attn0 = inner.layers[0].self_attn
        self.D, self.groups, self.scaling = attn0.head_dim, attn0.num_key_value_groups, attn0.scaling
        self.kvh = attn0.k_proj.out_features // self.D
        self.H = attn0.q_proj.out_features // self.D
        self.hidden = self.embed.weight.shape[1]
        self.dtype = self.embed.weight.dtype
        self.device = self.embed.weight.device
        # weight slices (tried, off): size, fewest requests, fewest outputs per slice
        self.slice_kb, self.slice_min_rows, self.slice_min_out = 0, 4, 64
        self.fast_head, self.head_margin = False, 0.25  # quick vocabulary projection (see `_head_quick`)
        self.head_rows = self.head_rechecks = 0

    def new_kv(self, cap):
        return KV(self, cap)

    # ---- shared pieces ---------------------------------------------------------------------
    def _weight_slices(self, lin, B):
        """weight and bias cut into groups of output rows of at most slice_kb each, as views
        shared by B rows (nothing is copied).  One view of everything if slicing is off."""
        w, b = lin
        kb = self.slice_kb if B >= self.slice_min_rows else 0
        key = (id(w), B, kb, self.slice_min_out)
        if key not in _SLICES:
            n = w.shape[0]
            if kb:
                m = int(kb * 1024 // (w.shape[1] * w.element_size())) // 64 * 64
                n = m if m >= self.slice_min_out else n     # too few outputs per slice: keep it whole
            _SLICES[key] = (w, [                            # keeping w itself makes id(w) safe as a key
                (w[a:a + n].t().unsqueeze(0).expand(B, -1, -1),
                 None if b is None else b[a:a + n].view(1, 1, -1).expand(B, 1, -1))
                for a in range(0, w.shape[0], n)])
        return _SLICES[key][1]

    def _lin(self, lin, x, exact):
        """linear layer.  exact=True and B>1: B one-row products in one call (bmm with the
        weight shared), which reproduces each row's batch-1 numbers on the T4.
        A large weight matrix does not fit in the GPU's 4 MB cache, so each of the B products
        reads it from GPU memory again.  With slice_kb set, the matrix is used in cache-sized
        slices: all B rows use one slice before the next one is read.  Every output is still the
        same one-row product; only the order of memory reads changes."""
        B = x.shape[0]
        if not exact or B == 1:
            return F.linear(x, *lin)
        ys = [torch.bmm(x, w) if b is None else torch.baddbmm(b, x, w)
              for w, b in self._weight_slices(lin, B)]
        return ys[0] if len(ys) == 1 else torch.cat(ys, -1)

    @staticmethod
    def _rows(lin, x, exact):
        """linear layer one row at a time (exact by definition).  Used for k_proj and v_proj:
        measured on the T4, their batched one-row products were NOT always exact."""
        if not exact or x.shape[0] == 1:
            return F.linear(x, *lin)
        return torch.cat([F.linear(row, *lin) for row in x.split(1)], 0)

    NORM_GROUP = 3      # rows per mean-of-squares call; measured exact on the T4 for 1-3 rows

    def _norm(self, norm, x, exact):
        """RMSNorm exactly as transformers computes it.  exact=True and B>1: the one sum in it
        (the mean of squares) is taken for at most NORM_GROUP rows per call; measured on the T4,
        a mean over 4 or more rows is added up in a different order than over one row, while
        1-3 rows match.  Everything else is element by element."""
        weight, eps = norm
        h = x.to(torch.float32)
        sq = h.pow(2)
        if exact and x.shape[0] > self.NORM_GROUP:
            var = torch.cat([g.mean(-1, keepdim=True) for g in sq.split(self.NORM_GROUP)], 0)
        else:
            var = sq.mean(-1, keepdim=True)
        return weight * (h * torch.rsqrt(var + eps)).to(x.dtype)

    def _embed_rope(self, ids, pos):
        """embeddings, and cos / sin of the rotary positions, shaped [B, n, 1, dim].  The first
        half of sin is negated here, once per pass, instead of negating half of q and k per layer."""
        x = self.embed(ids)
        cos, sin = self.rotary(x, pos)
        half = self.D // 2
        return x, cos.unsqueeze(2), torch.cat((-sin[..., :half], sin[..., half:]), -1).unsqueeze(2)

    def _pre(self, li, x, cos, sin, exact=False):
        """norm, projections and rotary positions -> q, k, v as [B, heads, n, dim]"""
        L, B, n = self.layers[li], x.shape[0], x.shape[1]
        h = self._norm(L.norm1, x, exact)
        q = self._lin(L.q, h, exact).view(B, n, self.H, self.D)
        k = self._rows(L.k, h, exact).view(B, n, self.kvh, self.D)
        v = self._rows(L.v, h, exact).view(B, n, self.kvh, self.D)
        qk = torch.cat((q, k), 2)                       # q and k are rotated the same way: do it once
        qk = qk * cos + torch.roll(qk, self.D // 2, -1) * sin       # roll swaps the two halves
        q, k = qk.transpose(1, 2).split((self.H, self.kvh), 1)
        return q, k, v.transpose(1, 2)

    def _post(self, li, x, a, exact=False):
        """output projection and MLP.  a: attention output in SDPA layout [B, heads, n, dim]."""
        L, B, n = self.layers[li], x.shape[0], x.shape[1]
        x = x + self._lin(L.o, a.transpose(1, 2).reshape(B, n, -1), exact)
        h = self._norm(L.norm2, x, exact)
        return x + self._lin(L.down, L.act(self._lin(L.gate, h, exact)) * self._lin(L.up, h, exact), exact)

    def _head(self, x, exact=False):
        h = self._norm(self.last_norm, x, exact)
        if exact and x.shape[0] > 1:                         # lm_head one row at a time
            logits = torch.cat([self.lm_head(h[i:i + 1]) for i in range(x.shape[0])], 0)[:, 0, :]
        else:
            logits = self.lm_head(h)[:, 0, :]
        return logits, torch.argmax(logits, dim=-1)          # lowest index wins ties

    def _head_quick(self, x):
        """the greedy tokens of B>1 rows without B separate vocabulary products -> list of ints.
        One ordinary batched product scores all rows.  Its scores can differ from the exact
        one-row scores in the last digits (at most a few hundredths of a logit), so its best token
        is accepted only if it beats every other token by more than head_margin.  Any closer row
        is computed again alone, exactly like the oracle."""
        h = self._norm(self.last_norm, x, True)
        z = self.lm_head(h)[:, 0, :].float()
        best, tok = z.max(dim=-1)
        near = (z >= (best - self.head_margin).unsqueeze(1)).sum(dim=-1)     # 1 = a clear winner
        tok, near = torch.stack((tok, near)).tolist()                        # one host sync
        self.head_rows += len(tok)
        for i, n in enumerate(near):
            if n != 1:
                tok[i] = int(torch.argmax(self.lm_head(h[i:i + 1])[0, 0]).item())
                self.head_rechecks += 1
        return tok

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
        """one token step for B requests at once -> list of the B greedy next tokens
        (return_logits=True: token tensor and exact logits instead).
        exact=True: exact batching (see `_lin`, `_head`); exact=False: plain batched products."""
        B, pasts = len(toks), list(pasts)
        x, cos, sin = self._embed_rope(torch.tensor([[t] for t in toks], device=self.device),
                                       torch.tensor(pasts, device=self.device).unsqueeze(1))
        for li in range(self.n_layers):
            q, k, v = self._pre(li, x, cos, sin, exact)
            K, V = [kv.k[li] for kv in kvs], [kv.v[li] for kv in kvs]
            # store every request's new K and V with one call (plain copies, so exact)
            torch._foreach_copy_([t.narrow(2, p, 1) for t, p in zip(K + V, pasts + pasts)],
                                 k.split(1) + v.split(1))
            outs = [self._sdpa(r, Ki.narrow(2, 0, p + 1), Vi.narrow(2, 0, p + 1), p)    # attention stays
                    for r, Ki, Vi, p in zip(q.split(1), K, V, pasts)]                   # per request
            x = self._post(li, x, outs[0] if B == 1 else torch.cat(outs, 0), exact)
        if exact and B > 1 and self.fast_head and not return_logits:
            return self._head_quick(x)
        logits, tok = self._head(x, exact)
        return (tok, logits) if return_logits else tok.tolist()

    @torch.inference_mode()
    def head_error(self, rng, groups=8):
        """largest difference between the batched and the one-row vocabulary scores, on
        8 x `groups` final hidden states of a synthetic prompt."""
        vocab = self.embed.weight.shape[0]
        ids = [rng.randrange(min(1000, vocab // 2), vocab) for _ in range(8 * groups)]
        job = self.start_prefill(ids, 0)
        self.run_layers(self.new_kv(len(ids)), job, self.n_layers)
        h = self.norm(job.x)[0].unsqueeze(1)                                 # [rows, 1, hidden]
        worst = 0.0
        for g in range(0, len(ids), 8):
            one = torch.cat([self.lm_head(h[i:i + 1]) for i in range(g, g + 8)], 0)
            worst = max(worst, float((self.lm_head(h[g:g + 8]).float() - one.float()).abs().max()))
        return worst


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
    key = (id(fast.lm_head.weight), fast.slice_kb, fast.slice_min_rows, fast.slice_min_out, fast.fast_head)
    if key in _WARM:
        return _WARM[key]
    dev, L = fast.device, fast.n_layers
    problem = verify_exact_batching(fast, max_batch, random.Random(1234))
    if problem and fast.slice_kb:                           # try again with whole weight matrices
        fast.slice_kb = 0
        problem = verify_exact_batching(fast, max_batch, random.Random(1234))
    exact_ok = problem is None
    head_err = fast.head_error(random.Random(5)) if fast.fast_head else 0.0
    fast.head_margin = max(0.25, 8 * head_err)              # far above any rounding difference seen
    fast.fast_head = fast.fast_head and head_err <= 0.1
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
            fast.decode(base[:B], [tok] * B, [64 + r] * B, exact=True)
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
                      exact_batching="verified" if exact_ok else "failed self-check: " + problem,
                      slice_kb=fast.slice_kb, fast_head=fast.fast_head, head_margin=fast.head_margin,
                      head_error=head_err)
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
    def __init__(self, context, decode_mode="exact", gap_factor=1.25, idle_ms=80.0, min_step_ms=110.0,
                 max_step_ms=0.0, plan_next=0, finish_ms=0.0,
                 chunk=PREFILL_CHUNK, prefix_cache=1, cache_tokens=32768, prewarm=1,
                 record_trace=1, fast_head=1, slice_kb=0, slice_min_rows=4, slice_min_out=64):
        assert decode_mode in ("exact", "batched", "single")
        self.fast = FastQwen(context.target)
        self.fast.fast_head = bool(int(fast_head))
        self.fast.slice_kb, self.fast.slice_min_rows = int(slice_kb), int(slice_min_rows)
        self.fast.slice_min_out = int(slice_min_out)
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
        if costs:                                   # what the self-check allowed
            self.fast.slice_kb, self.fast.fast_head = costs["slice_kb"], costs["fast_head"]
            self.fast.head_margin = costs["head_margin"]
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
                             exact_batching=self.exact_status, slice_kb=self.fast.slice_kb,
                             head_rows=0, head_rechecks=0,
                             head_margin=self.fast.head_margin if self.fast.fast_head else None,
                             head_error=costs["head_error"] if costs else None)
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
                                    exact=self.decode_mode != "batched")       # waits for the GPU
            B, dt = len(g), (time.perf_counter() - ts) * 1e3
            self.decode_ms[B] = self._ema(self.decode_ms.get(B, dt), dt)
            self.counters["decode_forwards"] += 1
            self.counters["max_decode_batch"] = max(self.counters["max_decode_batch"], B)
            for r, t in zip(g, toks):
                self._commit(r, t, emit)
        self.counters["decode_rounds"] += 1
        self.counters["decode_rows"] += len(dec)
        self.counters["head_rows"] = self.fast.head_rows
        self.counters["head_rechecks"] = self.fast.head_rechecks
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
