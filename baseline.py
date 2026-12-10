"""Baseline engine: the contest's slow reference.

Rules: at most 8 requests at once (others wait in line, first come first served).
Each step: (1) every request that is already writing gets one new word, one request per
GPU pass; (2) the oldest request still reading its prompt gets one 128-word piece read.
The first word of a request comes from its last prompt piece.
"""
from __future__ import annotations

from collections import deque

import torch
from transformers import DynamicCache

PREFILL_CHUNK = 128


class _Req:
    """order card for one request"""
    __slots__ = ("rid", "prompt", "n_out", "cache", "pos", "emitted", "last", "done")

    def __init__(self, a):
        self.rid = a["request_id"]
        self.prompt = list(a["prompt_ids"])
        self.n_out = int(a["output_tokens"])
        self.cache = DynamicCache()   # this request's notes
        self.pos = 0                  # how many prompt words are already read
        self.emitted = 0              # how many words were handed to the judge
        self.last = None              # last word written (input of the next pass)
        self.done = False

    @property
    def prefilling(self):
        return self.pos < len(self.prompt)


class BaselineEngine:
    def __init__(self, context, chunk: int = PREFILL_CHUNK):
        self.model = context.target
        self.device = context.device
        self.max_active = int(context.max_active)
        self.chunk = chunk
        self.waiting: deque[_Req] = deque()   # the line outside the kitchen
        self.active: list[_Req] = []          # at most 8, in order of arrival
        self.counters = dict(steps=0, forwards=0, prefill_forwards=0, decode_forwards=0)

    @torch.inference_mode()
    def _forward(self, req: _Req, ids: list[int], need_token: bool):
        """one GPU pass for ONE request; returns the top-scoring next word"""
        x = torch.tensor([ids], device=self.device)
        out = self.model(input_ids=x, past_key_values=req.cache, use_cache=True)
        self.counters["forwards"] += 1
        if not need_token:
            return None
        return int(torch.argmax(out.logits[0, -1]).item())   # smaller number wins a tie

    def _commit(self, req: _Req, tok: int, emit):
        """hand one word to the judge"""
        emit(req.rid, tok)
        req.emitted += 1
        req.last = tok
        if req.emitted >= req.n_out:
            req.done = True
            req.cache = None          # free the notes

    def step(self, arrivals, emit) -> None:
        """one decision round"""
        self.counters["steps"] += 1
        for a in arrivals:                                    # new orders join the line
            self.waiting.append(_Req(a))
        while self.waiting and len(self.active) < self.max_active:
            self.active.append(self.waiting.popleft())       # up to 8 in the kitchen

        # 1) every writer gets one new word, one GPU pass each
        for req in [r for r in self.active if not r.prefilling and not r.done]:
            tok = self._forward(req, [req.last], need_token=True)
            self.counters["decode_forwards"] += 1
            self._commit(req, tok, emit)

        # 2) the oldest reader gets one 128-word piece
        for req in self.active:
            if req.prefilling:
                piece = req.prompt[req.pos:req.pos + self.chunk]
                req.pos += len(piece)
                final = not req.prefilling
                tok = self._forward(req, piece, need_token=final)
                self.counters["prefill_forwards"] += 1
                if final:
                    self._commit(req, tok, emit)
                break

        self.active = [r for r in self.active if not r.done]